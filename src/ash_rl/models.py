"""Pointer-Aware Entity Transformer (Tiny 1M -> MoE 4B / Dense 4B) with Dual-Head Critic.

Architecture highlights:
  - Pre-LN RMSNorm + SwiGLU + FlashAttention (``fn.scaled_dot_product_attention``)
  - Optional Sparse Top-2 MoE FFN layers (4.1B total / ~630M active params for fast B20Z PPO)
  - Optional Gradient Checkpointing for 4B dense training in BF16
  - Shared EntityID Embeddings + continuous attributes (zero-crash cross-version transfer)
  - Pointer-Attention Actor Heads over shop/unit/equip/choice tokens (permutation equivariant)
  - Decoupled Dual-Head Critic: ``V_coop(s)`` (survival/clear) + ``V_comp(s)`` (Boss DPS share MVP)
"""

from __future__ import annotations

import pathlib
import pickle
import sys
import types
from dataclasses import dataclass
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as fn
from torch.distributions import Categorical
from torch.utils.checkpoint import checkpoint as grad_checkpoint

from ash_core.actions import (
    ACTION_AUTO_EQUIP,
    ACTION_END_PREP_READY,
    ACTION_FREEZE,
    ACTION_LAYOUT_BASE,
    ACTION_REFRESH,
    ACTION_UPGRADE,
    ACTION_USE_COMMAND,
    BOND_FEAT_DIM,
    CHOICE_FEAT_DIM,
    ENTITY_VOCAB_SIZE,
    GLOBAL_DIM,
    NUM_BOND_SLOTS,
    NUM_CHOICE_SLOTS,
    NUM_GLOBAL_IDS,
    NUM_RICH_ACTIONS,
    NUM_SHOP_SLOTS,
    NUM_TEAMMATE_SLOTS,
    NUM_UNIT_SLOTS,
    SHOP_FEAT_DIM,
    TEAMMATE_FEAT_DIM,
    UNIT_FEAT_DIM,
)

MASK_FILL_VALUE = -1e4  # Safe in BF16 / FP16 without overflow while zeroing softmax prob
_GLOBAL_ACTION_INDICES: tuple[int, ...] = (
    ACTION_REFRESH,
    ACTION_UPGRADE,
    ACTION_FREEZE,
    ACTION_USE_COMMAND,
    ACTION_AUTO_EQUIP,
    ACTION_LAYOUT_BASE,
    ACTION_LAYOUT_BASE + 1,
    ACTION_LAYOUT_BASE + 2,
    ACTION_LAYOUT_BASE + 3,
    ACTION_END_PREP_READY,
)
_TOTAL_TOKENS = (
    1 + NUM_BOND_SLOTS + NUM_SHOP_SLOTS + NUM_UNIT_SLOTS + NUM_CHOICE_SLOTS + NUM_TEAMMATE_SLOTS
)


@dataclass(frozen=True)
class ModelPreset:
    """Named backbone scaling preset (RTX 4060 debug -> 4x B20Z 4B training)."""

    name: str
    d_model: int
    nhead: int
    num_layers: int
    ffn_dim: int
    id_embed_dim: int = 32
    num_experts: int = 0
    top_k: int = 2
    moe_ffn_dim: int = 0


MODEL_PRESETS: dict[str, ModelPreset] = {
    "tiny_1m": ModelPreset(
        name="tiny_1m",
        d_model=128,
        nhead=4,
        num_layers=2,
        ffn_dim=384,
        id_embed_dim=24,
    ),
    "base_15m": ModelPreset(
        name="base_15m",
        d_model=384,
        nhead=6,
        num_layers=6,
        ffn_dim=1024,
        id_embed_dim=32,
    ),
    "small_4m": ModelPreset("small_4m", 192, 6, 5, 512, 24),
    "base_8m": ModelPreset("base_8m", 256, 8, 6, 704, 24),
    "medium_12m": ModelPreset("medium_12m", 320, 8, 6, 832, 24),
    "large_16m": ModelPreset("large_16m", 384, 6, 6, 1024, 24),
    "medium_40m": ModelPreset(
        name="medium_40m",
        d_model=512,
        nhead=8,
        num_layers=8,
        ffn_dim=1536,
        id_embed_dim=40,
    ),
    "large_120m": ModelPreset(
        name="large_120m",
        d_model=768,
        nhead=12,
        num_layers=12,
        ffn_dim=2048,
        id_embed_dim=48,
    ),
    "xl_600m": ModelPreset(
        name="xl_600m",
        d_model=1536,
        nhead=16,
        num_layers=18,
        ffn_dim=4096,
        id_embed_dim=64,
    ),
    "moe_4b": ModelPreset(
        name="moe_4b",
        d_model=1280,
        nhead=16,
        num_layers=21,
        ffn_dim=3072,
        id_embed_dim=64,
        num_experts=16,
        top_k=2,
        moe_ffn_dim=3072,
    ),
    "dense_4b": ModelPreset(
        name="dense_4b",
        d_model=3072,
        nhead=24,
        num_layers=36,
        ffn_dim=8192,
        id_embed_dim=64,
    ),
}


def _linear(in_dim: int, out_dim: int, bias: bool = True, std: float = 1.0) -> nn.Linear:
    layer = nn.Linear(in_dim, out_dim, bias=bias)
    nn.init.normal_(layer.weight, mean=0.0, std=std / (in_dim**0.5))
    if layer.bias is not None:
        nn.init.zeros_(layer.bias)
    return layer


class RMSNorm(nn.Module):
    """Root-Mean-Square Layer Normalization (fused CUDA kernel when available, BF16-safe)."""

    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.dim = dim
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if hasattr(fn, "rms_norm"):
            weight = self.weight if self.weight.dtype == x.dtype else self.weight.to(x.dtype)
            out: torch.Tensor = fn.rms_norm(x, (self.dim,), weight, self.eps)
            return out
        x_f = x.float()
        normed = x_f * torch.rsqrt(x_f.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        out = normed.to(x.dtype) * self.weight
        return out


class SwiGLUFeedForward(nn.Module):
    """Modern SwiGLU FFN block (``down(silu(gate(x)) * up(x))``)."""

    def __init__(self, d_model: int, ffn_dim: int) -> None:
        super().__init__()
        self.gate_proj = _linear(d_model, ffn_dim, bias=False)
        self.up_proj = _linear(d_model, ffn_dim, bias=False)
        self.down_proj = _linear(ffn_dim, d_model, bias=False, std=0.5)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out: torch.Tensor = self.down_proj(fn.silu(self.gate_proj(x)) * self.up_proj(x))
        return out


class SparseMoEFeedForward(nn.Module):
    """Sparse Top-K SwiGLU Mixture-of-Experts with Switch-style load-balancing aux loss."""

    def __init__(self, d_model: int, expert_ffn_dim: int, num_experts: int, top_k: int = 2) -> None:
        super().__init__()
        self.num_experts = num_experts
        self.top_k = min(top_k, num_experts)
        self.router = _linear(d_model, num_experts, bias=False, std=0.2)
        self.experts = nn.ModuleList(
            [SwiGLUFeedForward(d_model, expert_ffn_dim) for _ in range(num_experts)]
        )

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        bsz, seq_len, dim = x.shape
        flat = x.reshape(-1, dim)  # (N, D)
        router_logits = self.router(flat).float()
        router_probs = fn.softmax(router_logits, dim=-1)
        topk_vals, topk_idx = torch.topk(router_probs, k=self.top_k, dim=-1)
        topk_weights = topk_vals / topk_vals.sum(dim=-1, keepdim=True).clamp(min=1e-6)

        # Switch-Transformer differentiable load balancing loss
        top1_mask = fn.one_hot(topk_idx[:, 0], num_classes=self.num_experts).float()
        tokens_per_expert = top1_mask.mean(dim=0)
        mean_prob_per_expert = router_probs.mean(dim=0)
        aux_loss = self.num_experts * (tokens_per_expert * mean_prob_per_expert).sum()

        out = torch.zeros_like(flat)
        for expert_idx, expert in enumerate(self.experts):
            # Gather all token positions routed to this expert across top-k slots
            matched = topk_idx == expert_idx  # (N, K)
            if not bool(matched.any().item()):
                continue
            token_indices, slot_indices = torch.nonzero(matched, as_tuple=True)
            expert_in = flat.index_select(0, token_indices)
            expert_out = expert(expert_in)
            w = topk_weights[token_indices, slot_indices].to(expert_out.dtype).unsqueeze(-1)
            out.index_add_(0, token_indices, expert_out * w)

        return out.reshape(bsz, seq_len, dim), aux_loss


class FlashEntityBlock(nn.Module):
    """Pre-LN RMSNorm Transformer block with SDPA FlashAttention + SwiGLU / Sparse MoE."""

    def __init__(
        self,
        d_model: int,
        nhead: int,
        ffn_dim: int,
        num_experts: int = 0,
        top_k: int = 2,
        moe_ffn_dim: int = 0,
    ) -> None:
        super().__init__()
        self.d_model = d_model
        self.nhead = nhead
        self.head_dim = d_model // nhead
        if self.head_dim * nhead != d_model:
            msg = f"d_model ({d_model}) must be divisible by nhead ({nhead})"
            raise ValueError(msg)

        self.norm1 = RMSNorm(d_model)
        self.qkv = _linear(d_model, 3 * d_model, bias=False)
        self.out_proj = _linear(d_model, d_model, bias=False, std=0.5)

        self.norm2 = RMSNorm(d_model)
        self.use_moe = num_experts > 1
        self.moe: SparseMoEFeedForward | None = (
            SparseMoEFeedForward(
                d_model=d_model,
                expert_ffn_dim=moe_ffn_dim or ffn_dim,
                num_experts=num_experts,
                top_k=top_k,
            )
            if self.use_moe
            else None
        )
        self.ffn: SwiGLUFeedForward | None = (
            None if self.use_moe else SwiGLUFeedForward(d_model, ffn_dim)
        )

    def attend(self, h: torch.Tensor, attn_mask: torch.Tensor | None) -> torch.Tensor:
        """Apply the same QKV projection and attention to normalized inputs."""
        bsz, seq_len, dim = h.shape
        qkv = self.qkv(h).reshape(bsz, seq_len, 3, self.nhead, self.head_dim)
        # Unbind once so backward writes one packed QKV gradient.
        q, k, v = qkv.unbind(dim=2)
        q, k, v = q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)
        attn_out = fn.scaled_dot_product_attention(q, k, v, attn_mask=attn_mask, dropout_p=0.0)
        attn_out = attn_out.transpose(1, 2).reshape(bsz, seq_len, dim)
        projected: torch.Tensor = self.out_proj(attn_out)
        return projected

    def forward(
        self, x: torch.Tensor, attn_mask: torch.Tensor | None
    ) -> tuple[torch.Tensor, torch.Tensor]:
        x = x + self.attend(self.norm1(x), attn_mask)

        h2 = self.norm2(x)
        if self.moe is not None:
            ffn_out, aux = self.moe(h2)
        else:
            assert self.ffn is not None
            ffn_out = self.ffn(h2)
            aux = x.new_zeros((), dtype=torch.float32)
        return x + ffn_out, aux


class _PointerHead(nn.Module):
    """Scores each entity token conditioned on the global context vector."""

    def __init__(self, d_model: int) -> None:
        super().__init__()
        self.ctx_proj = _linear(d_model * 2, d_model)
        self.tok_proj = _linear(d_model, d_model)
        self.out = _linear(d_model, 1, std=0.02)

    def forward(self, ctx: torch.Tensor, tokens: torch.Tensor) -> torch.Tensor:
        # ctx: (B, 2D), tokens: (B, K, D) -> (B, K)
        h = fn.silu(self.ctx_proj(ctx).unsqueeze(1) + self.tok_proj(tokens))
        scores: torch.Tensor = self.out(h).squeeze(-1)
        return scores


class StrongholdEntityPolicy(nn.Module):
    """Scaling Pointer-Aware Entity Transformer with Dual-Head Critic (1M -> 4B params)."""

    def __init__(
        self,
        preset: str | None = None,
        d_model: int = 128,
        nhead: int = 4,
        num_layers: int = 2,
        dim_feedforward: int = 384,
        id_embed_dim: int = 24,
        num_experts: int = 0,
        top_k: int = 2,
        moe_ffn_dim: int = 0,
        grad_checkpointing: bool = False,
    ) -> None:
        super().__init__()
        if preset is not None:
            if preset not in MODEL_PRESETS:
                msg = f"Unknown model preset '{preset}'. Choose from {sorted(MODEL_PRESETS)}."
                raise ValueError(msg)
            p = MODEL_PRESETS[preset]
            d_model = p.d_model
            nhead = p.nhead
            num_layers = p.num_layers
            dim_feedforward = p.ffn_dim
            id_embed_dim = p.id_embed_dim
            num_experts = p.num_experts
            top_k = p.top_k
            moe_ffn_dim = p.moe_ffn_dim

        self.preset_name = preset or "custom"
        self.d_model = d_model
        self.nhead = nhead
        self.num_layers = num_layers
        self.dim_feedforward = dim_feedforward
        self.id_embed_dim = id_embed_dim
        self.num_experts = num_experts
        self.top_k = top_k
        self.moe_ffn_dim = moe_ffn_dim
        self.grad_checkpointing = grad_checkpointing

        self.entity_embed = nn.Embedding(ENTITY_VOCAB_SIZE, id_embed_dim, padding_idx=0)
        nn.init.normal_(self.entity_embed.weight, mean=0.0, std=0.02)
        with torch.no_grad():
            self.entity_embed.weight[0].zero_()

        self.global_proj = nn.Sequential(
            _linear(GLOBAL_DIM + NUM_GLOBAL_IDS * id_embed_dim, d_model),
            RMSNorm(d_model),
            nn.SiLU(),
        )
        self.bond_proj = nn.Sequential(
            _linear(BOND_FEAT_DIM + id_embed_dim, d_model),
            RMSNorm(d_model),
            nn.SiLU(),
        )
        self.shop_proj = nn.Sequential(
            _linear(SHOP_FEAT_DIM + id_embed_dim, d_model),
            RMSNorm(d_model),
            nn.SiLU(),
        )
        self.unit_proj = nn.Sequential(
            _linear(UNIT_FEAT_DIM + id_embed_dim, d_model),
            RMSNorm(d_model),
            nn.SiLU(),
        )
        self.choice_proj = nn.Sequential(
            _linear(CHOICE_FEAT_DIM + id_embed_dim, d_model),
            RMSNorm(d_model),
            nn.SiLU(),
        )
        self.teammate_proj = nn.Sequential(
            _linear(TEAMMATE_FEAT_DIM + id_embed_dim, d_model),
            RMSNorm(d_model),
            nn.SiLU(),
        )

        # Learned token type + slot positional embedding (6 token types)
        self.type_embed = nn.Parameter(torch.randn(6, d_model) * 0.02)
        self.slot_embed = nn.Parameter(torch.randn(1, _TOTAL_TOKENS, d_model) * 0.02)

        self.blocks = nn.ModuleList(
            [
                FlashEntityBlock(
                    d_model=d_model,
                    nhead=nhead,
                    ffn_dim=dim_feedforward,
                    num_experts=num_experts,
                    top_k=top_k,
                    moe_ffn_dim=moe_ffn_dim,
                )
                for _ in range(num_layers)
            ]
        )
        self.final_norm = RMSNorm(d_model)
        self.ctx_norm = RMSNorm(d_model * 2)

        # Pointer Actor Heads (permutation-equivariant per entity family)
        self.global_action_head = nn.Sequential(
            _linear(d_model * 2, d_model),
            nn.SiLU(),
            _linear(d_model, len(_GLOBAL_ACTION_INDICES), std=0.02),
        )
        self.buy_pointer = _PointerHead(d_model)
        self.sell_bench_pointer = _PointerHead(d_model)
        self.sell_board_pointer = _PointerHead(d_model)
        self.destroy_equip_pointer = _PointerHead(d_model)
        self.deploy_pointer = _PointerHead(d_model)
        self.choice_pointer = _PointerHead(d_model)

        # Decoupled Dual-Head Critic: V_coop (clear/survival) + V_comp (Boss DPS share MVP)
        self.critic_coop = nn.Sequential(
            _linear(d_model * 2, d_model),
            nn.SiLU(),
            _linear(d_model, 1, std=1.0),
        )
        self.critic_comp = nn.Sequential(
            _linear(d_model * 2, d_model),
            nn.SiLU(),
            _linear(d_model, 1, std=0.5),
        )
        self.register_buffer(
            "_global_action_idx",
            torch.tensor(_GLOBAL_ACTION_INDICES, dtype=torch.long),
            persistent=False,
        )

    def arch_config(self) -> dict[str, Any]:
        """Serializable architecture hyperparameters saved into checkpoints."""
        return {
            "preset": None if self.preset_name == "custom" else self.preset_name,
            "d_model": self.d_model,
            "nhead": self.nhead,
            "num_layers": self.num_layers,
            "dim_feedforward": self.dim_feedforward,
            "id_embed_dim": self.id_embed_dim,
            "num_experts": self.num_experts,
            "top_k": self.top_k,
            "moe_ffn_dim": self.moe_ffn_dim,
        }

    def encode_tokens(
        self, obs: dict[str, torch.Tensor]
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Encode full entity observation into ``(encoded_tokens [B, L, D], ctx [B, 2D], aux)``."""
        bsz = obs["global_vec"].shape[0]
        g_id_emb = self.entity_embed(obs["global_ids"].long()).reshape(bsz, -1)
        g = self.global_proj(torch.cat([obs["global_vec"], g_id_emb], dim=-1)).unsqueeze(1)
        g = g + self.type_embed[0]

        b_emb = self.entity_embed(obs["bond_ids"].long())
        bonds = self.bond_proj(torch.cat([obs["bond_tokens"], b_emb], dim=-1)) + self.type_embed[1]

        s_emb = self.entity_embed(obs["shop_ids"].long())
        shop = self.shop_proj(torch.cat([obs["shop_tokens"], s_emb], dim=-1)) + self.type_embed[2]

        u_emb = self.entity_embed(obs["unit_ids"].long())
        units = self.unit_proj(torch.cat([obs["unit_tokens"], u_emb], dim=-1)) + self.type_embed[3]

        c_emb = self.entity_embed(obs["choice_ids"].long())
        choices = (
            self.choice_proj(torch.cat([obs["choice_tokens"], c_emb], dim=-1)) + self.type_embed[4]
        )

        t_emb = self.entity_embed(obs["teammate_ids"].long())
        team = (
            self.teammate_proj(torch.cat([obs["teammate_tokens"], t_emb], dim=-1))
            + self.type_embed[5]
        )

        x = torch.cat([g, bonds, shop, units, choices, team], dim=1) + self.slot_embed

        g_valid = torch.ones((bsz, 1), device=x.device, dtype=torch.bool)
        valid_mask = torch.cat(
            [
                g_valid,
                obs["bond_mask"] > 0,
                obs["shop_mask"] > 0,
                obs["unit_mask"] > 0,
                obs["choice_mask"] > 0,
                obs["teammate_mask"] > 0,
            ],
            dim=1,
        )
        # SDPA boolean mask (True = attend); broadcasts (B, 1, 1, L) across heads & queries.
        attn_mask = valid_mask[:, None, None, :]

        aux_total = x.new_zeros((), dtype=torch.float32)
        for blk in self.blocks:
            if self.grad_checkpointing and self.training:
                x, aux = grad_checkpoint(blk, x, attn_mask, use_reentrant=False)
            else:
                x, aux = blk(x, attn_mask)
            aux_total = aux_total + aux

        encoded = self.final_norm(x)
        cls_out = encoded[:, 0, :]
        weights = valid_mask.unsqueeze(-1).to(encoded.dtype)
        mean_pool = (encoded * weights).sum(dim=1) / weights.sum(dim=1).clamp(min=1.0)
        ctx = self.ctx_norm(torch.cat([cls_out, mean_pool], dim=-1))
        return encoded, ctx, aux_total / max(1, len(self.blocks))

    def forward_detailed(
        self, obs: dict[str, torch.Tensor]
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return ``(masked_logits [B, 107], v_coop [B], v_comp [B], moe_aux_loss)``."""
        encoded, ctx, aux_loss = self.encode_tokens(obs)
        bsz = encoded.shape[0]

        # Slice encoded entity families cleanly
        o_shop = 1 + NUM_BOND_SLOTS
        o_unit = o_shop + NUM_SHOP_SLOTS
        o_choice = o_unit + NUM_UNIT_SLOTS

        h_shop = encoded[:, o_shop : o_shop + NUM_SHOP_SLOTS, :]
        h_unit = encoded[:, o_unit : o_unit + NUM_UNIT_SLOTS, :]
        h_choice = encoded[:, o_choice : o_choice + NUM_CHOICE_SLOTS, :]

        logits = encoded.new_full((bsz, NUM_RICH_ACTIONS), MASK_FILL_VALUE, dtype=torch.float32)
        logits[:, 0:5] = self.buy_pointer(ctx, h_shop).float()
        logits[:, 8:18] = self.sell_bench_pointer(ctx, h_unit[:, 0:10, :]).float()
        logits[:, 18:26] = self.sell_board_pointer(ctx, h_unit[:, 10:18, :]).float()
        logits[:, 26:31] = self.destroy_equip_pointer(ctx, h_unit[:, 18:23, :]).float()
        logits[:, 37:42] = self.deploy_pointer(ctx, h_unit[:, 0:5, :]).float()
        logits[:, 43:107] = self.choice_pointer(ctx, h_choice).float()

        global_scores = self.global_action_head(ctx).float()
        global_idx = self.get_buffer("_global_action_idx")
        logits[:, global_idx] = global_scores

        action_mask = obs["action_mask"] > 0
        has_any = action_mask.any(dim=-1)
        safe_mask = action_mask.clone()
        safe_mask[:, ACTION_END_PREP_READY] = safe_mask[:, ACTION_END_PREP_READY] | (~has_any)
        masked_logits = logits.masked_fill(~safe_mask, MASK_FILL_VALUE)

        v_coop = self.critic_coop(ctx).float().squeeze(-1)
        v_comp = self.critic_comp(ctx).float().squeeze(-1)
        return masked_logits, v_coop, v_comp, aux_loss

    def forward(
        self,
        obs: dict[str, torch.Tensor],
        *,
        detailed: bool = False,
    ) -> Any:
        """Return ``(masked_logits, total_value)`` or detailed tuple for DDP training."""
        masked_logits, v_coop, v_comp, aux_loss = self.forward_detailed(obs)
        if detailed:
            return masked_logits, v_coop, v_comp, aux_loss
        return masked_logits, v_coop + v_comp

    def get_action_and_value(
        self,
        obs: dict[str, torch.Tensor],
        action: torch.Tensor | None = None,
        deterministic: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Sample or evaluate actions under the masked categorical distribution."""
        masked_logits, v_coop, v_comp, _ = self.forward_detailed(obs)
        dist = Categorical(logits=masked_logits, validate_args=False)
        if action is None:
            action = (
                masked_logits.argmax(dim=-1) if deterministic else dist.sample()  # type: ignore[no-untyped-call]
            )
        log_prob: torch.Tensor = dist.log_prob(action)  # type: ignore[no-untyped-call]
        entropy: torch.Tensor = dist.entropy()  # type: ignore[no-untyped-call]
        return action, log_prob, entropy, v_coop + v_comp

    def get_action_and_detailed_values(
        self,
        obs: dict[str, torch.Tensor],
        action: torch.Tensor | None = None,
        deterministic: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Full PPO rollout/update interface returning decoupled ``(v_coop, v_comp, aux_loss)``."""
        masked_logits, v_coop, v_comp, aux_loss = self.forward_detailed(obs)
        dist = Categorical(logits=masked_logits, validate_args=False)
        if action is None:
            action = (
                masked_logits.argmax(dim=-1) if deterministic else dist.sample()  # type: ignore[no-untyped-call]
            )
        log_prob: torch.Tensor = dist.log_prob(action)  # type: ignore[no-untyped-call]
        entropy: torch.Tensor = dist.entropy()  # type: ignore[no-untyped-call]
        return action, log_prob, entropy, v_coop, v_comp, aux_loss

    def param_count(self) -> int:
        """Return total trainable parameter count."""
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def active_param_count(self) -> int:
        """Return active parameters per forward pass (equals total for dense, smaller for MoE)."""
        total = self.param_count()
        if self.num_experts <= 1:
            return total
        inactive_experts_per_layer = self.num_experts - self.top_k
        expert_params = 3 * self.d_model * (self.moe_ffn_dim or self.dim_feedforward)
        return max(0, total - self.num_layers * inactive_experts_per_layer * expert_params)


def portable_cfg_dict(cfg: Any) -> dict[str, Any]:
    """Serialize dataclass/object config with OS-independent string paths."""
    raw = vars(cfg) if hasattr(cfg, "__dict__") else dict(cfg)
    return {k: (str(v) if isinstance(v, pathlib.PurePath) else v) for k, v in raw.items()}


def _cross_platform_pickle_module() -> types.ModuleType:
    """Return a pickle-compatible module that maps foreign Path classes safely."""

    class _CompatUnpickler(pickle.Unpickler):
        def find_class(self, module: str, name: str) -> Any:
            if module == "pathlib":
                if sys.platform == "win32" and name == "PosixPath":
                    return pathlib.PurePosixPath
                if sys.platform != "win32" and name == "WindowsPath":
                    return pathlib.PureWindowsPath
            return super().find_class(module, name)

    mod = types.ModuleType("_ash_compat_pickle")
    for attr in dir(pickle):
        setattr(mod, attr, getattr(pickle, attr))
    mod.Unpickler = _CompatUnpickler  # type: ignore[attr-defined]
    return mod


def load_checkpoint_payload(
    checkpoint_path: Any,
    device: torch.device,
) -> dict[str, Any]:
    """Load a PyTorch checkpoint safely across Linux/Windows Path encodings."""
    payload: dict[str, Any] = torch.load(
        checkpoint_path,
        map_location=device,
        weights_only=False,
        pickle_module=_cross_platform_pickle_module(),
    )
    return payload


def load_policy_from_checkpoint(
    checkpoint_path: Any,
    device: torch.device,
) -> StrongholdEntityPolicy:
    """Reconstruct ``StrongholdEntityPolicy`` from a saved checkpoint dict."""
    payload = load_checkpoint_payload(checkpoint_path, device)
    arch = payload.get("arch_cfg") or {}
    if arch:
        model = StrongholdEntityPolicy(**arch).to(device)
    else:
        ppo_cfg = payload.get("ppo_cfg", {})
        model = StrongholdEntityPolicy(
            preset=ppo_cfg.get("model_preset"),
            d_model=int(ppo_cfg.get("d_model", 128)),
            nhead=int(ppo_cfg.get("nhead", 4)),
            num_layers=int(ppo_cfg.get("num_layers", 2)),
        ).to(device)
    model.load_state_dict(payload["model_state_dict"])
    return model


def obs_numpy_to_torch(
    obs: dict[str, Any],
    device: torch.device,
) -> dict[str, torch.Tensor]:
    """Convert batched numpy observation dict to torch tensors (pinned async H2D on CUDA)."""
    use_cuda = device.type == "cuda"
    out: dict[str, torch.Tensor] = {}
    for key, val in obs.items():
        tensor = torch.as_tensor(val)
        if tensor.dtype == torch.float64:
            tensor = tensor.float()
        if use_cuda and tensor.device.type == "cpu":
            out[key] = tensor.pin_memory().to(device, non_blocking=True)
        else:
            out[key] = tensor.to(device)
    return out
