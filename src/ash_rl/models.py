"""Entity-centric Transformer Actor-Critic network with strict action masking."""

from __future__ import annotations

from typing import Any

import torch
import torch.nn as nn
from torch.distributions import Categorical

from ash_core.actions import (
    CHOICE_FEAT_DIM,
    GLOBAL_DIM,
    NUM_RICH_ACTIONS,
    SHOP_FEAT_DIM,
    TEAMMATE_FEAT_DIM,
    UNIT_FEAT_DIM,
)

MASK_FILL_VALUE = -1e9


def _orthogonal_init(layer: nn.Linear, std: float = 1.41421356) -> nn.Linear:
    nn.init.orthogonal_(layer.weight, gain=std)
    if layer.bias is not None:
        nn.init.zeros_(layer.bias)
    return layer


class StrongholdEntityPolicy(nn.Module):
    """Entity Transformer encoding global, shop, unit, choice, and teammate tokens.

    Produces masked categorical action distributions over the 44 rich discrete actions
    and scalar state-value estimates V(s).
    """

    def __init__(
        self,
        d_model: int = 128,
        nhead: int = 4,
        num_layers: int = 2,
        dim_feedforward: int = 256,
    ) -> None:
        super().__init__()
        self.d_model = d_model

        self.global_proj = nn.Sequential(
            _orthogonal_init(nn.Linear(GLOBAL_DIM, d_model)),
            nn.LayerNorm(d_model),
            nn.GELU(),
        )
        self.shop_proj = nn.Sequential(
            _orthogonal_init(nn.Linear(SHOP_FEAT_DIM, d_model)),
            nn.LayerNorm(d_model),
            nn.GELU(),
        )
        self.unit_proj = nn.Sequential(
            _orthogonal_init(nn.Linear(UNIT_FEAT_DIM, d_model)),
            nn.LayerNorm(d_model),
            nn.GELU(),
        )
        self.choice_proj = nn.Sequential(
            _orthogonal_init(nn.Linear(CHOICE_FEAT_DIM, d_model)),
            nn.LayerNorm(d_model),
            nn.GELU(),
        )
        self.teammate_proj = nn.Sequential(
            _orthogonal_init(nn.Linear(TEAMMATE_FEAT_DIM, d_model)),
            nn.LayerNorm(d_model),
            nn.GELU(),
        )

        # Learned slot embedding: 1 global + 5 shop + 18 units + 6 choices + 3 teammates
        self.slot_embed = nn.Parameter(torch.randn(1, 33, d_model) * 0.02)

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=dim_feedforward,
            dropout=0.0,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.transformer = nn.TransformerEncoder(
            encoder_layer, num_layers=num_layers, enable_nested_tensor=False
        )
        self.out_norm = nn.LayerNorm(d_model * 2)

        self.actor_head = nn.Sequential(
            _orthogonal_init(nn.Linear(d_model * 2, d_model)),
            nn.GELU(),
            _orthogonal_init(nn.Linear(d_model, NUM_RICH_ACTIONS), std=0.01),
        )
        self.critic_head = nn.Sequential(
            _orthogonal_init(nn.Linear(d_model * 2, d_model)),
            nn.GELU(),
            _orthogonal_init(nn.Linear(d_model, 1), std=1.0),
        )

    def encode(self, obs: dict[str, torch.Tensor]) -> torch.Tensor:
        """Encode structured entity dict into a (B, 2 * d_model) latent vector."""
        g = self.global_proj(obs["global_vec"]).unsqueeze(1)  # (B, 1, D)
        shop = self.shop_proj(obs["shop_tokens"])  # (B, 5, D)
        units = self.unit_proj(obs["unit_tokens"])  # (B, 18, D)
        choices = self.choice_proj(obs["choice_tokens"])  # (B, 6, D)
        team = self.teammate_proj(obs["teammate_tokens"])  # (B, 3, D)

        tokens = torch.cat([g, shop, units, choices, team], dim=1) + self.slot_embed  # (B, 33, D)

        bsz = g.shape[0]
        g_valid = torch.ones((bsz, 1), device=g.device, dtype=torch.bool)
        valid_mask = torch.cat(
            [
                g_valid,
                obs["shop_mask"] > 0,
                obs["unit_mask"] > 0,
                obs["choice_mask"] > 0,
                obs["teammate_mask"] > 0,
            ],
            dim=1,
        )
        key_padding_mask = ~valid_mask

        encoded = self.transformer(tokens, src_key_padding_mask=key_padding_mask)
        cls_out = encoded[:, 0, :]

        weights = valid_mask.unsqueeze(-1).to(encoded.dtype)
        mean_pool = (encoded * weights).sum(dim=1) / weights.sum(dim=1).clamp(min=1.0)
        latent: torch.Tensor = self.out_norm(torch.cat([cls_out, mean_pool], dim=-1))
        return latent

    def forward(self, obs: dict[str, torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor]:
        """Return (masked_logits [B, 44], value [B])."""
        latent = self.encode(obs)
        logits = self.actor_head(latent)
        action_mask = obs["action_mask"] > 0
        # Fallback: if an empty mask ever occurs, unmask action 43 (ready) to prevent NaNs
        has_any = action_mask.any(dim=-1, keepdim=True)
        safe_mask = action_mask.clone()
        safe_mask[:, -1] = safe_mask[:, -1] | (~has_any.squeeze(-1))
        masked_logits = logits.masked_fill(~safe_mask, MASK_FILL_VALUE)
        value = self.critic_head(latent).squeeze(-1)
        return masked_logits, value

    def get_action_and_value(
        self,
        obs: dict[str, torch.Tensor],
        action: torch.Tensor | None = None,
        deterministic: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Sample or evaluate actions under the masked categorical distribution."""
        masked_logits, value = self.forward(obs)
        dist = Categorical(logits=masked_logits)
        if action is None:
            action = (
                masked_logits.argmax(dim=-1) if deterministic else dist.sample()  # type: ignore[no-untyped-call]
            )
        log_prob: torch.Tensor = dist.log_prob(action)  # type: ignore[no-untyped-call]
        entropy: torch.Tensor = dist.entropy()  # type: ignore[no-untyped-call]
        return action, log_prob, entropy, value

    def param_count(self) -> int:
        """Return total trainable parameter count."""
        return sum(p.numel() for p in self.parameters() if p.requires_grad)


def obs_numpy_to_torch(
    obs: dict[str, Any],
    device: torch.device,
) -> dict[str, torch.Tensor]:
    """Convert batched numpy observation dict to torch tensors on target device."""
    out: dict[str, torch.Tensor] = {}
    for key, val in obs.items():
        tensor = torch.as_tensor(val, device=device)
        if tensor.dtype in (torch.float64,):
            tensor = tensor.float()
        out[key] = tensor
    return out
