"""v4 End-to-End Factorized Autoregressive Pointer Transformer Policy.

Processes the full 174-token tactical state (global + 36 battlefield tiles + 26 bonds +
5 shop + 23 units with 4-item embeddings + 64 choices + 3 teammates + 16 wave groups)
and emits exact factorized atomic actions ``(primary[128], arg_slot[36/18], arg_dir[4])``
with zero data-dependent Python branches (100% ``torch.compile`` & BF16 compatible).
"""

from __future__ import annotations

from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as fn
from torch.distributions import Categorical
from torch.utils.checkpoint import checkpoint as grad_checkpoint

from ash_core.actions import ENTITY_VOCAB_SIZE
from ash_core.tactical_schema import (
    TACTICAL_BOND_FEAT_DIM,
    TACTICAL_BUY_BASE,
    TACTICAL_CHOICE_FEAT_DIM,
    TACTICAL_DESTROY_EQUIP_BASE,
    TACTICAL_EQUIP_BASE,
    TACTICAL_FREEZE,
    TACTICAL_GLOBAL_DIM,
    TACTICAL_NUM_BENCH,
    TACTICAL_NUM_BOARD,
    TACTICAL_NUM_BONDS,
    TACTICAL_NUM_CHOICES,
    TACTICAL_NUM_DIRS,
    TACTICAL_NUM_EQUIP,
    TACTICAL_NUM_GLOBAL_IDS,
    TACTICAL_NUM_PLACE_UNITS,
    TACTICAL_NUM_PRIMARY,
    TACTICAL_NUM_SHOP,
    TACTICAL_NUM_TILES,
    TACTICAL_NUM_UNITS,
    TACTICAL_PICK_OPTION_BASE,
    TACTICAL_PLACE_BASE,
    TACTICAL_READY,
    TACTICAL_REFRESH,
    TACTICAL_RETREAT_BASE,
    TACTICAL_SELL_BENCH_BASE,
    TACTICAL_SELL_BOARD_BASE,
    TACTICAL_SHOP_FEAT_DIM,
    TACTICAL_TEAMMATE_FEAT_DIM,
    TACTICAL_TILE_FEAT_DIM,
    TACTICAL_UNIT_FEAT_DIM,
    TACTICAL_UPGRADE,
    TACTICAL_USE_COMMAND,
    TACTICAL_WAVE_FEAT_DIM,
)
from ash_rl.models import (
    MASK_FILL_VALUE,
    MODEL_PRESETS,
    FlashEntityBlock,
    RMSNorm,
    _linear,
    _PointerHead,
    load_checkpoint_payload,
)


class _ConditionedPointerHead(nn.Module):
    """Scores candidate entity tokens conditioned on ``[ctx, selected_entity_emb]``."""

    def __init__(self, d_model: int) -> None:
        super().__init__()
        self.query_proj = _linear(d_model * 3, d_model)
        self.key_proj = _linear(d_model, d_model)
        self.out = _linear(d_model, 1, std=0.02)

    def forward(
        self,
        ctx: torch.Tensor,
        sel: torch.Tensor,
        candidates: torch.Tensor,
    ) -> torch.Tensor:
        q = self.query_proj(torch.cat([ctx, sel], dim=-1)).unsqueeze(1)
        k = self.key_proj(candidates)
        logits: torch.Tensor = self.out(fn.silu(q + k)).squeeze(-1)
        return logits


class StrongholdTacticalPolicy(nn.Module):
    """v4 Factorized Autoregressive Pointer Policy + Dual-Head Critic over 174 tokens."""

    _global_action_idx: torch.Tensor

    def __init__(
        self,
        preset: str | None = "base_15m",
        *,
        d_model: int = 384,
        nhead: int = 8,
        num_layers: int = 8,
        dim_feedforward: int | None = None,
        num_experts: int = 0,
        top_k: int = 2,
        moe_ffn_dim: int = 0,
        id_emb_dim: int = 32,
        grad_checkpointing: bool = False,
    ) -> None:
        super().__init__()
        if preset is not None and preset in MODEL_PRESETS:
            spec = MODEL_PRESETS[preset]
            d_model = spec.d_model
            nhead = spec.nhead
            num_layers = spec.num_layers
            dim_feedforward = spec.ffn_dim
            num_experts = spec.num_experts
            top_k = spec.top_k
            moe_ffn_dim = spec.moe_ffn_dim
            id_emb_dim = spec.id_embed_dim
            self.preset_name = spec.name
        else:
            self.preset_name = preset or "custom"
            if dim_feedforward is None:
                dim_feedforward = int(round((8 * d_model / 3) / 64) * 64)

        self.d_model = d_model
        self.nhead = nhead
        self.num_layers = num_layers
        self.dim_feedforward = dim_feedforward
        self.num_experts = num_experts
        self.top_k = top_k
        self.moe_ffn_dim = moe_ffn_dim
        self.id_emb_dim = id_emb_dim
        self.grad_checkpointing = grad_checkpointing

        self.entity_emb = nn.Embedding(ENTITY_VOCAB_SIZE, id_emb_dim, padding_idx=0)
        self.type_emb = nn.Embedding(8, d_model)
        self.tile_pos_emb = nn.Parameter(torch.randn(1, TACTICAL_NUM_TILES, d_model) * 0.02)

        self.global_proj = nn.Sequential(
            _linear(TACTICAL_GLOBAL_DIM + TACTICAL_NUM_GLOBAL_IDS * id_emb_dim, d_model),
            nn.SiLU(),
            _linear(d_model, d_model),
        )
        self.tile_proj = _linear(TACTICAL_TILE_FEAT_DIM + id_emb_dim, d_model)
        self.bond_proj = _linear(TACTICAL_BOND_FEAT_DIM + id_emb_dim, d_model)
        self.shop_proj = _linear(TACTICAL_SHOP_FEAT_DIM + id_emb_dim, d_model)
        self.unit_proj = _linear(TACTICAL_UNIT_FEAT_DIM + 2 * id_emb_dim, d_model)
        self.choice_proj = _linear(TACTICAL_CHOICE_FEAT_DIM + id_emb_dim, d_model)
        self.mate_proj = _linear(TACTICAL_TEAMMATE_FEAT_DIM + id_emb_dim, d_model)
        self.wave_proj = _linear(TACTICAL_WAVE_FEAT_DIM + id_emb_dim, d_model)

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

        # Stage 1: Primary 128-action heads
        # 5 global actions: refresh(5), upgrade(6), freeze(7), use_command(31), ready(63)
        self.global_act_head = _linear(d_model * 2, 5, std=0.02)
        self.buy_head = _PointerHead(d_model)
        self.sell_bench_head = _PointerHead(d_model)
        self.sell_board_head = _PointerHead(d_model)
        self.destroy_equip_head = _PointerHead(d_model)
        self.equip_select_head = _PointerHead(d_model)
        self.place_select_head = _PointerHead(d_model)
        self.retreat_head = _PointerHead(d_model)
        self.choice_head = _PointerHead(d_model)

        # Stage 2: Conditioned target heads (36 tiles for placement, 18 units for equip)
        self.tile_target_head = _ConditionedPointerHead(d_model)
        self.equip_target_head = _ConditionedPointerHead(d_model)

        # Stage 3: Conditioned 4-way facing direction head given [ctx, h_unit, h_tile]
        self.dir_head = nn.Sequential(
            _linear(d_model * 4, d_model),
            nn.SiLU(),
            _linear(d_model, TACTICAL_NUM_DIRS, std=0.02),
        )

        # Decoupled Dual-Head Critic
        self.critic_trunk = nn.Sequential(
            _linear(d_model * 2, d_model),
            nn.SiLU(),
            RMSNorm(d_model),
        )
        self.value_coop_head = _linear(d_model, 1, std=1.0)
        self.value_comp_head = _linear(d_model, 1, std=0.5)

        self.register_buffer(
            "_global_action_idx",
            torch.tensor(
                [
                    TACTICAL_REFRESH,
                    TACTICAL_UPGRADE,
                    TACTICAL_FREEZE,
                    TACTICAL_USE_COMMAND,
                    TACTICAL_READY,
                ],
                dtype=torch.long,
            ),
            persistent=False,
        )

    def arch_config(self) -> dict[str, Any]:
        return {
            "preset": self.preset_name,
            "d_model": self.d_model,
            "nhead": self.nhead,
            "num_layers": self.num_layers,
            "dim_feedforward": self.dim_feedforward,
            "num_experts": self.num_experts,
            "top_k": self.top_k,
            "moe_ffn_dim": self.moe_ffn_dim,
            "id_emb_dim": self.id_emb_dim,
        }

    def param_count(self) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def encode_tokens(
        self, obs: dict[str, torch.Tensor]
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        bsz = obs["global_vec"].shape[0]
        device = obs["global_vec"].device

        g_id_emb = self.entity_emb(obs["global_ids"]).reshape(bsz, -1)
        g_tok = self.global_proj(torch.cat([obs["global_vec"], g_id_emb], dim=-1)).unsqueeze(1)
        g_tok = g_tok + self.type_emb(torch.zeros((1, 1), dtype=torch.long, device=device))

        t_tok = self.tile_proj(
            torch.cat([obs["tile_tokens"], self.entity_emb(obs["tile_ids"])], dim=-1)
        )
        t_tok = (
            t_tok
            + self.tile_pos_emb
            + self.type_emb(torch.ones((1, 1), dtype=torch.long, device=device))
        )

        b_tok = self.bond_proj(
            torch.cat([obs["bond_tokens"], self.entity_emb(obs["bond_ids"])], dim=-1)
        ) + self.type_emb(torch.full((1, 1), 2, dtype=torch.long, device=device))

        s_tok = self.shop_proj(
            torch.cat([obs["shop_tokens"], self.entity_emb(obs["shop_ids"])], dim=-1)
        ) + self.type_emb(torch.full((1, 1), 3, dtype=torch.long, device=device))

        u_item_emb = self.entity_emb(obs["unit_item_ids"]).sum(dim=2)
        u_tok = self.unit_proj(
            torch.cat([obs["unit_tokens"], self.entity_emb(obs["unit_ids"]), u_item_emb], dim=-1)
        ) + self.type_emb(torch.full((1, 1), 4, dtype=torch.long, device=device))

        c_tok = self.choice_proj(
            torch.cat([obs["choice_tokens"], self.entity_emb(obs["choice_ids"])], dim=-1)
        ) + self.type_emb(torch.full((1, 1), 5, dtype=torch.long, device=device))

        m_tok = self.mate_proj(
            torch.cat([obs["teammate_tokens"], self.entity_emb(obs["teammate_ids"])], dim=-1)
        ) + self.type_emb(torch.full((1, 1), 6, dtype=torch.long, device=device))

        w_tok = self.wave_proj(
            torch.cat([obs["wave_tokens"], self.entity_emb(obs["wave_ids"])], dim=-1)
        ) + self.type_emb(torch.full((1, 1), 7, dtype=torch.long, device=device))

        seq = torch.cat([g_tok, t_tok, b_tok, s_tok, u_tok, c_tok, m_tok, w_tok], dim=1)
        ones_gt = torch.ones((bsz, 1 + TACTICAL_NUM_TILES), dtype=torch.bool, device=device)
        valid_mask = torch.cat(
            [
                ones_gt,
                obs["bond_mask"] > 0,
                obs["shop_mask"] > 0,
                obs["unit_mask"] > 0,
                obs["choice_mask"] > 0,
                obs["teammate_mask"] > 0,
                obs["wave_mask"] > 0,
            ],
            dim=1,
        )
        attn_mask = valid_mask[:, None, None, :]

        x = seq
        aux_total = seq.new_zeros((), dtype=torch.float32)
        for blk in self.blocks:
            if self.grad_checkpointing and self.training:
                x, aux = grad_checkpoint(blk, x, attn_mask, use_reentrant=False)
            else:
                x, aux = blk(x, attn_mask)
            aux_total = aux_total + aux
        encoded = self.final_norm(x)

        w = valid_mask.to(dtype=encoded.dtype).unsqueeze(-1)
        pooled = (encoded * w).sum(dim=1) / w.sum(dim=1).clamp_min(1.0)
        ctx = torch.cat([encoded[:, 0], pooled], dim=-1)  # (B, 2*D)
        return encoded, ctx, aux_total

    def _primary_and_values(
        self,
        obs: dict[str, torch.Tensor],
    ) -> tuple[
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
    ]:
        encoded, ctx, aux = self.encode_tokens(obs)
        bsz = ctx.shape[0]
        device = ctx.device

        o_tile = 1
        o_bond = o_tile + TACTICAL_NUM_TILES
        o_shop = o_bond + TACTICAL_NUM_BONDS
        o_unit = o_shop + TACTICAL_NUM_SHOP
        o_choice = o_unit + TACTICAL_NUM_UNITS

        tile_enc = encoded[:, o_tile:o_bond]
        shop_enc = encoded[:, o_shop:o_unit]
        unit_enc = encoded[:, o_unit:o_choice]
        choice_enc = encoded[:, o_choice : o_choice + TACTICAL_NUM_CHOICES]

        raw_logits = torch.full(
            (bsz, TACTICAL_NUM_PRIMARY), MASK_FILL_VALUE, device=device, dtype=torch.float32
        )
        g_logits = self.global_act_head(ctx).float()
        raw_logits.scatter_(1, self._global_action_idx.unsqueeze(0).expand(bsz, -1), g_logits)
        raw_logits[:, TACTICAL_BUY_BASE : TACTICAL_BUY_BASE + TACTICAL_NUM_SHOP] = self.buy_head(
            ctx, shop_enc
        ).float()
        raw_logits[:, TACTICAL_SELL_BENCH_BASE : TACTICAL_SELL_BENCH_BASE + TACTICAL_NUM_BENCH] = (
            self.sell_bench_head(ctx, unit_enc[:, :TACTICAL_NUM_BENCH]).float()
        )
        board_enc = unit_enc[:, TACTICAL_NUM_BENCH:TACTICAL_NUM_PLACE_UNITS]
        raw_logits[:, TACTICAL_SELL_BOARD_BASE : TACTICAL_SELL_BOARD_BASE + TACTICAL_NUM_BOARD] = (
            self.sell_board_head(ctx, board_enc).float()
        )
        raw_logits[
            :, TACTICAL_DESTROY_EQUIP_BASE : TACTICAL_DESTROY_EQUIP_BASE + TACTICAL_NUM_EQUIP
        ] = self.destroy_equip_head(ctx, unit_enc[:, TACTICAL_NUM_PLACE_UNITS:]).float()
        raw_logits[:, TACTICAL_EQUIP_BASE : TACTICAL_EQUIP_BASE + TACTICAL_NUM_EQUIP] = (
            self.equip_select_head(ctx, unit_enc[:, TACTICAL_NUM_PLACE_UNITS:]).float()
        )
        raw_logits[:, TACTICAL_PLACE_BASE : TACTICAL_PLACE_BASE + TACTICAL_NUM_PLACE_UNITS] = (
            self.place_select_head(ctx, unit_enc[:, :TACTICAL_NUM_PLACE_UNITS]).float()
        )
        raw_logits[:, TACTICAL_RETREAT_BASE : TACTICAL_RETREAT_BASE + TACTICAL_NUM_BOARD] = (
            self.retreat_head(ctx, unit_enc[:, TACTICAL_NUM_BENCH:TACTICAL_NUM_PLACE_UNITS]).float()
        )
        raw_logits[
            :, TACTICAL_PICK_OPTION_BASE : TACTICAL_PICK_OPTION_BASE + TACTICAL_NUM_CHOICES
        ] = self.choice_head(ctx, choice_enc).float()

        p_mask = obs["primary_mask"] > 0
        has_any = p_mask.any(dim=-1, keepdim=True)
        safe_p_mask = torch.where(has_any, p_mask, torch.ones_like(p_mask))
        masked_primary = raw_logits.masked_fill(~safe_p_mask, MASK_FILL_VALUE)

        v_feat = self.critic_trunk(ctx)
        v_coop = self.value_coop_head(v_feat).squeeze(-1).float()
        v_comp = self.value_comp_head(v_feat).squeeze(-1).float()
        return masked_primary, v_coop, v_comp, aux, ctx, tile_enc, unit_enc

    def _secondary_logits(
        self,
        obs: dict[str, torch.Tensor],
        ctx: torch.Tensor,
        tile_enc: torch.Tensor,
        unit_enc: torch.Tensor,
        primary: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Compute conditioned Stage-2 tile(36) & equip(18) logits without Python branches."""
        bsz = primary.shape[0]
        b_idx = torch.arange(bsz, device=primary.device)

        is_place = (primary >= TACTICAL_PLACE_BASE) & (primary < TACTICAL_RETREAT_BASE)
        is_equip = (primary >= TACTICAL_EQUIP_BASE) & (primary < TACTICAL_PLACE_BASE)

        u_idx = (primary - TACTICAL_PLACE_BASE).clamp(0, TACTICAL_NUM_PLACE_UNITS - 1)
        e_idx = (primary - TACTICAL_EQUIP_BASE).clamp(0, TACTICAL_NUM_EQUIP - 1)

        h_u = unit_enc[b_idx, u_idx]
        raw_tile = self.tile_target_head(ctx, h_u, tile_enc).float()
        t_mask = obs["place_tile_mask"][b_idx, u_idx] > 0
        safe_t_mask = torch.where(t_mask.any(dim=-1, keepdim=True), t_mask, torch.ones_like(t_mask))
        tile_logits = raw_tile.masked_fill(~safe_t_mask, MASK_FILL_VALUE)

        h_e = unit_enc[b_idx, TACTICAL_NUM_PLACE_UNITS + e_idx]
        raw_eq = self.equip_target_head(ctx, h_e, unit_enc[:, :TACTICAL_NUM_PLACE_UNITS]).float()
        eq_mask = obs["equip_target_mask"][b_idx, e_idx] > 0
        safe_eq_mask = torch.where(
            eq_mask.any(dim=-1, keepdim=True), eq_mask, torch.ones_like(eq_mask)
        )
        equip_logits = raw_eq.masked_fill(~safe_eq_mask, MASK_FILL_VALUE)

        return tile_logits, equip_logits, h_u, is_place, is_equip

    def _dir_logits(
        self,
        ctx: torch.Tensor,
        tile_enc: torch.Tensor,
        h_u: torch.Tensor,
        tile_slot: torch.Tensor,
    ) -> torch.Tensor:
        bsz = tile_slot.shape[0]
        b_idx = torch.arange(bsz, device=tile_slot.device)
        t_clamped = tile_slot.clamp(0, TACTICAL_NUM_TILES - 1)
        h_t = tile_enc[b_idx, t_clamped]
        out: torch.Tensor = self.dir_head(torch.cat([ctx, h_u, h_t], dim=-1)).float()
        return out

    def forward(
        self,
        obs: dict[str, torch.Tensor],
        actions: torch.Tensor | None = None,
        *,
        deterministic: bool = False,
        label_smoothing: float = 0.0,
        anchor_logits: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor] | None = None,
    ) -> tuple[
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
    ]:
        """Factorized act / evaluate interface (DDP & ``torch.compile`` compatible).

        Returns ``(actions_3, joint_log_prob, joint_entropy, v_coop, v_comp, moe_aux, kl_anchor)``.
        When ``actions`` is provided and ``label_smoothing > 0``, ``joint_log_prob`` holds the
        negated legal-masked label-smoothed cross-entropy so BC and DDP share one forward pass.
        When ``anchor_logits`` is provided, exact factorized Anchor KL is computed inside this
        single DDP forward pass without duplicate encoder computation.
        """
        prim_logits, v_coop, v_comp, aux, ctx, tile_enc, unit_enc = self._primary_and_values(obs)
        dist_p = Categorical(logits=prim_logits, validate_args=False)

        if actions is None:
            a_p = prim_logits.argmax(dim=-1) if deterministic else dist_p.sample()  # type: ignore[no-untyped-call]
        else:
            a_p = actions[:, 0]

        tile_logits, equip_logits, h_u, is_place, is_equip = self._secondary_logits(
            obs, ctx, tile_enc, unit_enc, a_p
        )
        dist_t = Categorical(logits=tile_logits, validate_args=False)
        dist_e = Categorical(logits=equip_logits, validate_args=False)

        if actions is None:
            a_t_tile = tile_logits.argmax(dim=-1) if deterministic else dist_t.sample()  # type: ignore[no-untyped-call]
            a_t_equip = equip_logits.argmax(dim=-1) if deterministic else dist_e.sample()  # type: ignore[no-untyped-call]
            a_slot = torch.where(
                is_place, a_t_tile, torch.where(is_equip, a_t_equip, torch.zeros_like(a_p))
            )
        else:
            a_slot = actions[:, 1]

        dir_logits = self._dir_logits(ctx, tile_enc, h_u, a_slot)
        dist_d = Categorical(logits=dir_logits, validate_args=False)
        if actions is None:
            a_d_raw = dir_logits.argmax(dim=-1) if deterministic else dist_d.sample()  # type: ignore[no-untyped-call]
            a_dir = torch.where(is_place, a_d_raw, torch.zeros_like(a_p))
            out_actions = torch.stack([a_p, a_slot, a_dir], dim=-1)
        else:
            a_dir = actions[:, 2]
            out_actions = actions

        f_place = is_place.float()
        f_equip = is_equip.float()

        if actions is not None and label_smoothing > 0.0:
            b_idx = torch.arange(a_p.shape[0], device=a_p.device)
            u_idx = (a_p - TACTICAL_PLACE_BASE).clamp(0, TACTICAL_NUM_PLACE_UNITS - 1)
            e_idx = (a_p - TACTICAL_EQUIP_BASE).clamp(0, TACTICAL_NUM_EQUIP - 1)
            lp_p = -masked_label_smooth_ce(
                prim_logits, a_p, obs["primary_mask"] > 0, label_smoothing
            )
            lp_t = -masked_label_smooth_ce(
                tile_logits,
                a_slot.clamp(0, TACTICAL_NUM_TILES - 1),
                obs["place_tile_mask"][b_idx, u_idx] > 0,
                label_smoothing,
            )
            lp_e = -masked_label_smooth_ce(
                equip_logits,
                a_slot.clamp(0, TACTICAL_NUM_PLACE_UNITS - 1),
                obs["equip_target_mask"][b_idx, e_idx] > 0,
                label_smoothing,
            )
            lp_d = -masked_label_smooth_ce(
                dir_logits,
                a_dir.clamp(0, TACTICAL_NUM_DIRS - 1),
                torch.ones_like(dir_logits, dtype=torch.bool),
                label_smoothing,
            )
        else:
            lp_p = dist_p.log_prob(a_p)  # type: ignore[no-untyped-call]
            lp_t = dist_t.log_prob(a_slot.clamp(0, TACTICAL_NUM_TILES - 1))  # type: ignore[no-untyped-call]
            lp_e = dist_e.log_prob(a_slot.clamp(0, TACTICAL_NUM_PLACE_UNITS - 1))  # type: ignore[no-untyped-call]
            lp_d = dist_d.log_prob(a_dir.clamp(0, TACTICAL_NUM_DIRS - 1))  # type: ignore[no-untyped-call]

        ent_p: torch.Tensor = dist_p.entropy()  # type: ignore[no-untyped-call]
        ent_t: torch.Tensor = dist_t.entropy()  # type: ignore[no-untyped-call]
        ent_e: torch.Tensor = dist_e.entropy()  # type: ignore[no-untyped-call]
        ent_d: torch.Tensor = dist_d.entropy()  # type: ignore[no-untyped-call]

        joint_lp = lp_p + f_place * (lp_t + lp_d) + f_equip * lp_e
        joint_ent = ent_p + f_place * (ent_t + ent_d) + f_equip * ent_e

        if anchor_logits is not None:
            ap, at, ae, ad = anchor_logits

            def _kl_term(a_l: torch.Tensor, c_l: torch.Tensor) -> torch.Tensor:
                pa = fn.softmax(a_l.float(), dim=-1)
                lpa = fn.log_softmax(a_l.float(), dim=-1)
                lpc = fn.log_softmax(c_l.float(), dim=-1)
                return (pa * (lpa - lpc)).sum(dim=-1)

            kl_anchor = (
                _kl_term(ap, prim_logits)
                + f_place * (_kl_term(at, tile_logits) + _kl_term(ad, dir_logits))
                + f_equip * _kl_term(ae, equip_logits)
            ).mean()
        else:
            kl_anchor = joint_lp.new_zeros((), dtype=torch.float32)

        return out_actions, joint_lp, joint_ent, v_coop, v_comp, aux, kl_anchor

    def primary_logits_for_kl(
        self,
        obs: dict[str, torch.Tensor],
        actions: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return all 3 factorized logit tables conditioned on ``actions`` for exact Anchor KL."""
        prim_logits, _, _, _, ctx, tile_enc, unit_enc = self._primary_and_values(obs)
        a_p = actions[:, 0]
        tile_logits, equip_logits, h_u, is_place, is_equip = self._secondary_logits(
            obs, ctx, tile_enc, unit_enc, a_p
        )
        dir_logits = self._dir_logits(ctx, tile_enc, h_u, actions[:, 1])
        return prim_logits, tile_logits, equip_logits, dir_logits, is_place, is_equip


def masked_label_smooth_ce(
    logits: torch.Tensor,
    targets: torch.Tensor,
    valid_mask: torch.Tensor,
    smoothing: float = 0.02,
) -> torch.Tensor:
    """Exact masked cross-entropy smoothing probability mass ONLY over legal actions."""
    log_p = fn.log_softmax(logits.float(), dim=-1)
    nll = -log_p.gather(1, targets.unsqueeze(1)).squeeze(1)
    if smoothing <= 0.0:
        return nll
    vm = valid_mask.float()
    legal_cnt = vm.sum(dim=-1).clamp_min(1.0)
    smooth_nll = -(log_p * vm).sum(dim=-1) / legal_cnt
    return (1.0 - smoothing) * nll + smoothing * smooth_nll


def load_tactical_policy(
    checkpoint_path: Any,
    device: torch.device,
    *,
    expected_encoding: str | None = None,
) -> StrongholdTacticalPolicy:
    """Reconstruct ``StrongholdTacticalPolicy`` safely across Linux/Windows."""
    payload = load_checkpoint_payload(checkpoint_path, torch.device("cpu"))
    if expected_encoding is not None:
        spec = payload.get("spec") or {}
        manifest = payload.get("run_manifest") or {}
        recorded = spec.get("encoding", manifest.get("encoding_fingerprint"))
        if recorded != expected_encoding:
            raise ValueError(f"Tactical action/observation fingerprint mismatch: {recorded!r}")
    arch = payload.get("arch_cfg") or {}
    model = StrongholdTacticalPolicy(
        preset=arch.get("preset"),
        d_model=int(arch.get("d_model", 384)),
        nhead=int(arch.get("nhead", 8)),
        num_layers=int(arch.get("num_layers", 8)),
        dim_feedforward=arch.get("dim_feedforward"),
        num_experts=int(arch.get("num_experts", 0)),
        top_k=int(arch.get("top_k", 2)),
        moe_ffn_dim=int(arch.get("moe_ffn_dim", 0)),
        id_emb_dim=int(arch.get("id_emb_dim", 32)),
    ).to(device)
    model.load_state_dict(payload["model_state_dict"])
    return model
