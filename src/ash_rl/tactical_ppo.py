"""v4 End-to-End Zero-Crutch Tactical PPO / 4-Seat Self-Play with 80/20 Dyna Surrogate.

Trains ``StrongholdTacticalPolicy`` end-to-end across all strategic and atomic tactical
decisions (tile placement, facing direction, board swaps, retreat, item targeting) with:
  - Coalesced GPU ``SurrogateInferenceServer`` (``fast_8m`` @ ~98k battles/s) accelerating
    80% of normal rounds (R1-R13) to 0-tick settlement.
  - 20% real ``Battle.js`` audit rounds + 100% real ``Battle.js`` Boss R14 + periodic
    online Surrogate fine-tuning from the ``OnlineAuditBuffer`` to prevent reward hacking.
  - v4 reward calibration (``gamma=1.0``, ``round_clear_bonus=0.05``, ``elimination_penalty=0.0``,
    ``defeat_boss_progress_weight=3.5``, ``victory_base_bonus=8.0``), 85% Ultimate Alliance focus,
    and 25% randomized band exploration to break out of single-band local optima.
"""

from __future__ import annotations

import argparse
import contextlib
import copy
import time
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.distributed as dist
import torch.nn as nn
from numpy.typing import NDArray
from torch.nn.parallel import DistributedDataParallel

from ash_core.config import (
    DEFAULT_GAME_VERSION,
    DifficultyMode,
    MatchFormat,
    ModeConfig,
    RewardConfig,
    TeammateVisibility,
    TickRateConfig,
)
from ash_core.loadouts import DIY_PRESETS, LOADOUT_PRESETS
from ash_core.surrogate_schema import unpack_surrogate_binary_batch
from ash_core.tactical_schema import (
    TACTICAL_EQUIP_BASE,
    TACTICAL_PLACE_BASE,
    TACTICAL_RETREAT_BASE,
    unpack_tactical_binary_batch,
)
from ash_rl.models import MODEL_PRESETS, portable_cfg_dict
from ash_rl.ppo import _compute_gae_1d_np, _resolve_device_and_ddp
from ash_rl.run_manifest import build_manifest, file_hash, register
from ash_rl.surrogate import (
    SurrogateInferenceServer,
    compute_surrogate_loss,
    load_surrogate_from_checkpoint,
)
from ash_rl.tactical_eval import evaluation_mode, rule_fingerprint
from ash_rl.tactical_model import StrongholdTacticalPolicy, load_tactical_policy
from ash_sim.tactical_env import (
    AsyncTacticalVecEnv,
    OnlineAuditBuffer,
    StrongholdTacticalEnv,
    TacticalMatchSpec,
)


@dataclass(frozen=True)
class TacticalPPOConfig:
    """Hyperparameters for v4 Zero-Crutch Tactical Dyna PPO / 4-Seat Self-Play."""

    total_timesteps: int = 12_000_000
    num_envs: int = 32
    num_steps: int = 256
    learning_rate: float = 3e-5
    min_lr_ratio: float = 0.20
    gamma: float = 1.0
    gae_lambda: float = 0.97
    clip_coef: float = 0.2
    target_kl: float = 0.03
    vf_coef: float = 0.5
    ent_coef: float = 0.008
    ent_coef_final: float = 0.002
    moe_aux_coef: float = 0.01
    kl_anchor_coef: float = 0.06
    kl_anchor_final: float = 0.02
    critic_warmup_updates: int = 15
    max_grad_norm: float = 0.5
    update_epochs: int = 4
    minibatch_size: int = 1024
    surrogate_ckpt: Path | None = None
    surrogate_prob: float = 0.60
    surrogate_prob_final: float = 0.20
    pessimism_beta: float = 0.12
    online_surrogate_every: int = 10
    online_surrogate_steps: int = 32
    online_surrogate_batch: int = 256
    online_surrogate_lr: float = 5e-5
    survival_scale_start: float = 1.0
    survival_scale_final: float = 0.20
    endgame_prob: float = 0.25
    endgame_min_round: int = 11
    endgame_max_round: int = 12
    band_explore_prob: float = 0.25
    bot_rehearsal: int = 1
    enable_multi_env: bool = True
    model_preset: str = "large_120m"
    use_bf16: bool = True
    grad_checkpointing: bool = False
    compile_model: bool = False
    save_every_updates: int = 100
    deadline_hours: float = 0.0
    seed: int = 2042
    checkpoint_dir: Path = Path("runs/v4_tactical")
    tb_log_dir: Path | None = None
    resume_from: Path | None = None
    device: str = "auto"


@dataclass(frozen=True)
class TacticalPPOSummary:
    """Summary returned after v4 Tactical Dyna PPO finishes."""

    total_steps: int
    updates: int
    episodes_completed: int
    ultimate_win_rate: float
    ultimate_mean_rounds: float
    steps_per_second: float
    surrogate_battles_served: int
    audit_samples_collected: int
    checkpoint_path: Path | None


def _save_v4_checkpoint(
    path: Path,
    policy: StrongholdTacticalPolicy,
    cfg: TacticalPPOConfig,
    mode: ModeConfig,
    global_step: int,
    provenance: dict[str, Any],
    selection_scores: list[float],
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model_state_dict": policy.state_dict(),
            "arch_cfg": policy.arch_config(),
            "tactical_ppo_cfg": portable_cfg_dict(cfg),
            "run_manifest": register(
                provenance,
                {
                    "kind": "training_integrity",
                    "global_step": global_step,
                    "exact_selection_scores": selection_scores[-80:],
                    "passed": global_step > 0
                    and all(
                        bool(torch.isfinite(parameter).all()) for parameter in policy.parameters()
                    ),
                },
            ),
            "mode_cfg": mode.model_dump(),
            "global_step": global_step,
        },
        path,
    )


def _record_match_stats(
    stats: dict[str, dict[str, list[float]]],
    selection_scores: list[float],
    spec: TacticalMatchSpec,
    final: dict[str, Any],
) -> None:
    if not final.get("has_full_summary"):
        return
    endgame = spec.start_round > 1
    ultimate = spec.mode.difficulty == DifficultyMode.ULTIMATE and not endgame
    buckets = ["all"]
    if endgame or ultimate:
        buckets.append("endgame" if endgame else "ultimate")
    win = float(final["victory"])
    rounds = float(final["rounds_passed"])
    progress = float(final["boss_pool_progress"])
    for bucket in buckets:
        group = stats[bucket]
        group["wins"].append(win)
        group["rounds"].append(rounds)
        group["boss_prog"].append(progress)
        for seat in spec.controlled_seats:
            key = f"seat_{seat}"
            if key not in final.get("seat_boss_shares", {}):
                continue
            share = float(final["seat_boss_shares"][key])
            group["shares"].append(share)
            group[f"{key}_shares"].append(share)
            group[f"{key}_mvps"].append(float(final["seat_is_mvp"][key]))
    clock = spec.mode.tick_rate
    if (
        ultimate
        and final["surrogate_battles"] == 0
        and clock.normal_fps == clock.boss_fps == 30
        and not clock.enable_boss_frame_drop_jitter
        and not (final["sim_errors"] or final["match_errors"] or final["handler_errors"])
        and final["terminal_reason"] in ("victory", "defeat", "eliminated")
    ):
        selection_scores.append(200 * win + 100 * progress + 0.5 * rounds)


def train_tactical_dyna_ppo(
    ppo_cfg: TacticalPPOConfig | None = None,
    mode_cfg: ModeConfig | None = None,
) -> TacticalPPOSummary:
    """Run v4 End-to-End Zero-Crutch Tactical PPO / 4-Seat Self-Play with Dyna Surrogate."""
    cfg = ppo_cfg or TacticalPPOConfig()
    base_mode = mode_cfg or ModeConfig(
        difficulty=DifficultyMode.ULTIMATE,
        match_format=MatchFormat.ALLIANCE,
        num_seats=4,
        teammate_strategies=("mixed",),
        teammate_visibility=TeammateVisibility.VISIBLE,
        loadout_preset="meta_v3_1_1",
        diy_preset="none",
        tick_rate=TickRateConfig(boss_fps=30),
        reward=RewardConfig(
            round_clear_bonus=0.12,
            round_clear_convex=True,
            perfect_round_bonus=0.0,
            lp_loss_penalty=0.0,
            elimination_penalty=0.0,
            victory_base_bonus=8.0,
            defeat_boss_progress_weight=3.5,
            adversarial_boss_share_weight=4.0,
            shaping_scale=0.0,
            kill_ratio_bonus=0.03,
            low_hp_danger_scale=1.0,
            prep_waste_penalty=0.002,
        ),
    )

    device, rank, world_size, use_ddp = _resolve_device_and_ddp(cfg.device)
    provenance = (
        build_manifest(
            cfg.resume_from,
            (),
            mode=base_mode,
            inputs={
                "seed_start": cfg.seed,
                "rank_stride": 10_000,
                "world_size": world_size,
                "num_envs": cfg.num_envs,
                "curriculum": portable_cfg_dict(cfg),
                "surrogate_sha256": file_hash(cfg.surrogate_ckpt) if cfg.surrogate_ckpt else None,
            },
        )
        if rank == 0
        else {}
    )
    seed = cfg.seed + rank * 10_000
    np.random.seed(seed)
    torch.manual_seed(seed)
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.set_float32_matmul_precision("high")
    bf16_active = bool(cfg.use_bf16 and device.type == "cuda" and torch.cuda.is_bf16_supported())

    if cfg.resume_from is not None and cfg.resume_from.exists():
        base_model = load_tactical_policy(cfg.resume_from, device)
        base_model.grad_checkpointing = cfg.grad_checkpointing
    else:
        base_model = StrongholdTacticalPolicy(
            preset=cfg.model_preset,
            grad_checkpointing=cfg.grad_checkpointing,
        ).to(device)

    anchor_model: StrongholdTacticalPolicy | None = None
    if (
        (cfg.kl_anchor_coef > 0.0 or cfg.critic_warmup_updates > 0)
        and cfg.resume_from is not None
        and cfg.resume_from.exists()
    ):
        anchor_model = copy.deepcopy(base_model).to(device)
        anchor_model.eval()
        for p in anchor_model.parameters():
            p.requires_grad_(False)

    train_module: nn.Module = base_model
    if cfg.compile_model and device.type == "cuda" and hasattr(torch, "compile"):
        train_module = torch.compile(base_model, dynamic=True)  # type: ignore[assignment]
    model: nn.Module = (
        DistributedDataParallel(
            train_module,
            device_ids=[device.index] if device.type == "cuda" else None,
            find_unused_parameters=base_model.num_experts > 1,
        )
        if use_ddp
        else train_module
    )
    policy = base_model
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=cfg.learning_rate,
        eps=1e-5,
        weight_decay=0.01,
        fused=device.type == "cuda",
    )

    # Optional Dyna Battle Surrogate server + online audit buffer & fine-tuner
    surrogate_server: SurrogateInferenceServer | None = None
    audit_buffer: OnlineAuditBuffer | None = None
    sur_train_net = None
    sur_opt = None
    if cfg.surrogate_ckpt is not None and cfg.surrogate_ckpt.exists() and cfg.surrogate_prob > 0.0:
        surrogate_server = SurrogateInferenceServer(
            cfg.surrogate_ckpt,
            device=device,
            use_bf16=bf16_active,
            stochastic_lp=True,
            pessimism_beta=cfg.pessimism_beta,
            seed=seed + 7,
        )
        if cfg.online_surrogate_every > 0:
            audit_buffer = OnlineAuditBuffer(max_samples=32_768)
            sur_train_net = load_surrogate_from_checkpoint(cfg.surrogate_ckpt, device)
            sur_opt = torch.optim.AdamW(
                sur_train_net.parameters(),
                lr=cfg.online_surrogate_lr,
                weight_decay=0.01,
                fused=device.type == "cuda",
            )

    cur_sur_prob = [cfg.surrogate_prob]
    cur_progress = [0.0]
    cur_surv_scale = [cfg.survival_scale_start]

    def _annealed_mode(m_in: ModeConfig) -> ModeConfig:
        sc = max(0.0, float(cur_surv_scale[0]))
        rw = m_in.reward.model_copy(
            update={
                "round_clear_bonus": m_in.reward.round_clear_bonus * sc,
                "kill_ratio_bonus": m_in.reward.kill_ratio_bonus * sc,
                "low_hp_danger_scale": m_in.reward.low_hp_danger_scale * sc,
            }
        )
        return m_in.model_copy(update={"reward": rw})

    def _spec_factory(env_idx: int, ep_seed: int) -> TacticalMatchSpec:
        ep_rng = np.random.default_rng(seed + env_idx * 997 + ep_seed * 31)
        s_prob = float(cur_sur_prob[0])
        prog = float(cur_progress[0])
        m_live = _annealed_mode(base_mode)

        if not cfg.enable_multi_env:
            return TacticalMatchSpec(
                mode_label="alliance:ultimate_4seat",
                mode=m_live,
                controlled_seats=(0, 1, 2, 3),
                surrogate_prob=s_prob,
                bot_rehearsal=cfg.bot_rehearsal,
                band_explore_prob=cfg.band_explore_prob,
                start_round=1,
            )

        # v4.3 R11-R14 Endgame Boss Sandbox (default 25% of episodes): 5x-10x denser R14 Boss reps!
        if cfg.endgame_prob > 0.0 and float(ep_rng.random()) < cfg.endgame_prob:
            lo_r = max(2, min(14, cfg.endgame_min_round))
            hi_r = max(lo_r, min(14, cfg.endgame_max_round))
            s_r = int(ep_rng.integers(lo_r, hi_r + 1))
            eg_seats = (0, 1, 2, 3) if float(ep_rng.random()) < 0.70 else (0, 1)
            return TacticalMatchSpec(
                mode_label="endgame:ultimate_boss",
                mode=m_live,
                controlled_seats=eg_seats,
                surrogate_prob=s_prob,
                bot_rehearsal=cfg.bot_rehearsal,
                band_explore_prob=0.0,
                start_round=s_r,
            )

        u = float(ep_rng.random())
        # v4.2/v4.3 Progressive Bot-Scaffolded League Curriculum (full R1-R14 episodes):
        # Early: 35% 1-seat (1 RL + 3 Bot) + 35% 2-seat (2 RL + 2 Bot) + 20% 4-seat + 10% Extreme
        # Late : 15% 1-seat + 25% 2-seat + 50% 4-seat + 10% Extreme
        w_1seat = 0.35 - 0.20 * prog
        w_2seat = 0.35 - 0.10 * prog
        w_4seat = 0.20 + 0.30 * prog
        if u < w_1seat:
            return TacticalMatchSpec(
                mode_label="alliance:ultimate_bot",
                mode=m_live,
                controlled_seats=(0,),
                surrogate_prob=s_prob,
                bot_rehearsal=cfg.bot_rehearsal,
                band_explore_prob=cfg.band_explore_prob,
                start_round=1,
            )
        if u < w_1seat + w_2seat:
            return TacticalMatchSpec(
                mode_label="alliance:ultimate_2seat",
                mode=m_live,
                controlled_seats=(0, 1),
                surrogate_prob=s_prob,
                bot_rehearsal=cfg.bot_rehearsal,
                band_explore_prob=cfg.band_explore_prob,
                start_round=1,
            )
        if u < w_1seat + w_2seat + w_4seat:
            return TacticalMatchSpec(
                mode_label="alliance:ultimate_4seat",
                mode=m_live,
                controlled_seats=(0, 1, 2, 3),
                surrogate_prob=s_prob,
                bot_rehearsal=cfg.bot_rehearsal,
                band_explore_prob=cfg.band_explore_prob,
                start_round=1,
            )
        m_ext = m_live.model_copy(update={"difficulty": DifficultyMode.EXTREME})
        return TacticalMatchSpec(
            mode_label="alliance:extreme_4seat",
            mode=m_ext,
            controlled_seats=(0, 1, 2, 3),
            surrogate_prob=s_prob,
            bot_rehearsal=cfg.bot_rehearsal,
            band_explore_prob=cfg.band_explore_prob,
            start_round=1,
        )

    async_env = AsyncTacticalVecEnv(
        num_envs=cfg.num_envs,
        spec_factory=_spec_factory,
        game_version=base_mode.game_version,
        base_seed=seed,
        surrogate_server=surrogate_server,
        audit_buffer=audit_buffer,
    )

    writer: Any = None
    if rank == 0 and cfg.tb_log_dir is not None:
        with contextlib.suppress(ImportError):
            from torch.utils.tensorboard import SummaryWriter

            cfg.tb_log_dir.mkdir(parents=True, exist_ok=True)
            writer = SummaryWriter(log_dir=str(cfg.tb_log_dir))

    target_steps = cfg.num_envs * cfg.num_steps
    num_updates = max(1, cfg.total_timesteps // (target_steps * world_size))

    init_items = async_env.reset_all()
    worker_obs: list[NDArray[np.uint8]] = [it[2] for it in init_items]
    worker_seat: list[int] = [it[1] for it in init_items]
    seat_last_obs: dict[tuple[int, int], NDArray[np.uint8]] = {}
    seat_done: dict[tuple[int, int], float] = {}
    for w_idx, s_idx, obs_u8, _, _ in init_items:
        for s in range(4):
            seat_done[(w_idx, s)] = 0.0
        seat_last_obs[(w_idx, s_idx)] = obs_u8

    stats: dict[str, dict[str, list[float]]] = {
        k: defaultdict(list) for k in ("all", "ultimate", "endgame")
    }
    selection_scores: list[float] = []
    episodes_completed = 0
    best_ult_score = -1e9
    started = time.perf_counter()
    global_step = 0
    updates_done = 0
    ckpt_path: Path | None = None
    audit_rng = np.random.default_rng(seed + 99)

    def _autocast() -> Any:
        if bf16_active:
            return torch.autocast(device_type="cuda", dtype=torch.bfloat16)
        return contextlib.nullcontext()

    try:
        for update in range(1, num_updates + 1):
            previous_eligible = len(selection_scores)
            if cfg.deadline_hours > 0.0:
                stop_flag = (
                    1
                    if (rank == 0 and (time.perf_counter() - started) >= cfg.deadline_hours * 3600)
                    else 0
                )
                if use_ddp and dist.is_initialized():
                    ft = torch.tensor([stop_flag], device=device, dtype=torch.int64)
                    dist.broadcast(ft, src=0)
                    stop_flag = int(ft.item())
                if stop_flag == 1:
                    if rank == 0:
                        print(f"[v4-ppo] Reached deadline ({cfg.deadline_hours:.2f}h); stopping.")
                    break

            progress = (update - 1.0) / max(1, num_updates)
            lr_floor = max(1e-6, cfg.learning_rate * cfg.min_lr_ratio)
            lr_now = max(lr_floor, (1.0 - progress) * cfg.learning_rate)
            optimizer.param_groups[0]["lr"] = lr_now
            ent_now = cfg.ent_coef + (cfg.ent_coef_final - cfg.ent_coef) * progress
            kl_now = (
                cfg.kl_anchor_coef + (cfg.kl_anchor_final - cfg.kl_anchor_coef) * progress
                if cfg.kl_anchor_coef > 0.0
                else 0.0
            )
            cur_progress[0] = progress
            cur_surv_scale[0] = (
                cfg.survival_scale_start
                + (cfg.survival_scale_final - cfg.survival_scale_start) * progress
            )
            cur_sur_prob[0] = (
                cfg.surrogate_prob + (cfg.surrogate_prob_final - cfg.surrogate_prob) * progress
            )
            in_warmup = update <= cfg.critic_warmup_updates

            t_roll = time.perf_counter()
            traj_obs: dict[tuple[int, int], list[NDArray[np.uint8]]] = defaultdict(list)
            traj_act: dict[tuple[int, int], list[NDArray[np.int64]]] = defaultdict(list)
            traj_lp: dict[tuple[int, int], list[float]] = defaultdict(list)
            traj_vc: dict[tuple[int, int], list[float]] = defaultdict(list)
            traj_vk: dict[tuple[int, int], list[float]] = defaultdict(list)
            traj_rc: dict[tuple[int, int], list[float]] = defaultdict(list)
            traj_rk: dict[tuple[int, int], list[float]] = defaultdict(list)
            traj_done: dict[tuple[int, int], list[float]] = defaultdict(list)
            pending_map: dict[
                int, tuple[int, NDArray[np.uint8], NDArray[np.int64], float, float, float, float]
            ] = {}

            policy.eval()

            def _dispatch(
                w_list: list[int],
                sub: int,
                pend_map: dict[
                    int,
                    tuple[int, NDArray[np.uint8], NDArray[np.int64], float, float, float, float],
                ],
            ) -> int:
                rem = target_steps - sub
                if rem <= 0 or not w_list:
                    return sub
                chosen = w_list[:rem]
                raw_batch = np.stack([worker_obs[w] for w in chosen], axis=0)
                obs_t = unpack_tactical_binary_batch(raw_batch, device)
                with torch.no_grad(), _autocast():
                    act_t, lp_t, _, vc_t, vk_t, _, _ = policy(obs_t, deterministic=False)
                act_np = act_t.cpu().numpy().astype(np.int64, copy=False)
                lp_np = lp_t.float().cpu().numpy()
                vc_np = vc_t.float().cpu().numpy()
                vk_np = vk_t.float().cpu().numpy()
                for pos, w in enumerate(chosen):
                    s = worker_seat[w]
                    d0 = seat_done[(w, s)]
                    seat_done[(w, s)] = 0.0
                    pend_map[w] = (
                        s,
                        worker_obs[w],
                        act_np[pos],
                        float(lp_np[pos]),
                        float(vc_np[pos]),
                        float(vk_np[pos]),
                        d0,
                    )
                async_env.submit_actions(chosen, act_np)
                return sub + len(chosen)

            submitted = _dispatch(list(range(cfg.num_envs)), 0, pending_map)
            target_coalesce = max(1, cfg.num_envs // 3)
            while async_env.pending_count > 0:
                drain = submitted >= target_steps
                results = async_env.recv_ready(target_batch=target_coalesce, wait_all=drain)
                ready_next: list[int] = []
                for res in results:
                    w = res.env_idx
                    ready_next.append(w)
                    pend = pending_map.pop(w, None)
                    if pend is not None:
                        p_s, p_obs, p_act, p_lp, p_vc, p_vk, p_d = pend
                        key = (w, p_s)
                        traj_obs[key].append(p_obs)
                        traj_act[key].append(p_act)
                        traj_lp[key].append(p_lp)
                        traj_vc[key].append(p_vc)
                        traj_vk[key].append(p_vk)
                        traj_rc[key].append(res.coop_reward)
                        traj_rk[key].append(res.comp_reward)
                        traj_done[key].append(p_d)
                        global_step += world_size

                    if res.terminated:
                        episodes_completed += 1
                        finfo = res.info.get("final_info", res.info)
                        seat_coop_t = finfo.get("seat_coop_terminal_rewards") or {}
                        seat_comp_t = finfo.get("seat_comp_terminal_rewards") or {}
                        _record_match_stats(stats, selection_scores, res.prev_spec, finfo)
                        for s in res.prev_spec.controlled_seats:
                            skey = (w, s)
                            if s != res.acting_seat and traj_rc[skey]:
                                traj_rc[skey][-1] += float(seat_coop_t.get(f"seat_{s}", 0.0))
                                traj_rk[skey][-1] += float(seat_comp_t.get(f"seat_{s}", 0.0))
                        for s in range(4):
                            seat_done[(w, s)] = 1.0

                    worker_obs[w] = res.next_obs_u8
                    worker_seat[w] = res.next_seat
                    seat_last_obs[(w, res.next_seat)] = res.next_obs_u8

                if not drain and ready_next:
                    submitted = _dispatch(ready_next, submitted, pending_map)

            # Bootstrap every active (worker, seat) trajectory independently
            active_keys = [k for k, rl in traj_rc.items() if rl]
            boot_raw = np.stack(
                [seat_last_obs.get(k, traj_obs[k][-1]) for k in active_keys], axis=0
            )
            with torch.no_grad(), _autocast():
                _, _, _, boot_vc_t, boot_vk_t, _, _ = policy(
                    unpack_tactical_binary_batch(boot_raw, device), deterministic=True
                )
            boot_vc = boot_vc_t.float().cpu().numpy()
            boot_vk = boot_vk_t.float().cpu().numpy()

            flat_obs: list[NDArray[np.uint8]] = []
            flat_act: list[NDArray[np.int64]] = []
            flat_lp: list[float] = []
            flat_adv: list[NDArray[np.float32]] = []
            flat_ret_c: list[NDArray[np.float32]] = []
            flat_ret_k: list[NDArray[np.float32]] = []
            flat_vc: list[float] = []
            flat_vk: list[float] = []
            for pos, k in enumerate(active_keys):
                ac, rc = _compute_gae_1d_np(
                    traj_rc[k],
                    traj_vc[k],
                    traj_done[k],
                    float(boot_vc[pos]),
                    seat_done[k],
                    cfg.gamma,
                    cfg.gae_lambda,
                )
                ak, rk = _compute_gae_1d_np(
                    traj_rk[k],
                    traj_vk[k],
                    traj_done[k],
                    float(boot_vk[pos]),
                    seat_done[k],
                    cfg.gamma,
                    cfg.gae_lambda,
                )
                flat_obs.extend(traj_obs[k])
                flat_act.extend(traj_act[k])
                flat_lp.extend(traj_lp[k])
                flat_adv.append(ac + ak)
                flat_ret_c.append(rc)
                flat_ret_k.append(rk)
                flat_vc.extend(traj_vc[k])
                flat_vk.extend(traj_vk[k])

            t_upd = time.perf_counter()
            rollout_s = t_upd - t_roll
            b_obs_raw = np.stack(flat_obs, axis=0)
            b_actions = torch.as_tensor(np.stack(flat_act, axis=0), dtype=torch.long, device=device)
            b_old_lp = torch.as_tensor(flat_lp, dtype=torch.float32, device=device)
            b_adv = torch.as_tensor(np.concatenate(flat_adv), dtype=torch.float32, device=device)
            b_ret_c = torch.as_tensor(
                np.concatenate(flat_ret_c), dtype=torch.float32, device=device
            )
            b_ret_k = torch.as_tensor(
                np.concatenate(flat_ret_k), dtype=torch.float32, device=device
            )
            b_vc_old = torch.as_tensor(flat_vc, dtype=torch.float32, device=device)
            b_vk_old = torch.as_tensor(flat_vk, dtype=torch.float32, device=device)

            n_samples = int(b_actions.shape[0])
            mb_size = min(cfg.minibatch_size, n_samples)
            last_pg = torch.zeros((), device=device)
            last_vf = torch.zeros((), device=device)
            last_ent = torch.zeros((), device=device)
            last_akl = torch.zeros((), device=device)
            last_cf = torch.zeros((), device=device)
            last_kla = torch.zeros((), device=device)
            epochs_ran = 0

            model.train()
            for _ in range(cfg.update_epochs):
                epochs_ran += 1
                ep_kl_sum = torch.zeros((), device=device)
                ep_cf_sum = torch.zeros((), device=device)
                ep_mbs = 0
                perm = np.random.permutation(n_samples)
                for start in range(0, n_samples, mb_size):
                    mb_np = perm[start : start + mb_size]
                    mb_idx = torch.as_tensor(mb_np, dtype=torch.long, device=device)
                    mb_obs = unpack_tactical_binary_batch(b_obs_raw[mb_np], device)
                    mb_act = b_actions.index_select(0, mb_idx)
                    mb_olp = b_old_lp.index_select(0, mb_idx)
                    mb_adv = b_adv.index_select(0, mb_idx)
                    mb_rc = b_ret_c.index_select(0, mb_idx)
                    mb_rk = b_ret_k.index_select(0, mb_idx)
                    mb_vc = b_vc_old.index_select(0, mb_idx)
                    mb_vk = b_vk_old.index_select(0, mb_idx)

                    anc_w = 0.50 if in_warmup else kl_now
                    anc_logits: (
                        tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor] | None
                    ) = None
                    if anchor_model is not None and anc_w > 0.0:
                        with torch.no_grad(), _autocast():
                            ap, at, ae, ad, _, _ = anchor_model.primary_logits_for_kl(
                                mb_obs, mb_act
                            )
                            anc_logits = (ap, at, ae, ad)

                    with _autocast():
                        _, new_lp, ent, new_vc, new_vk, moe_aux, kl_anc = model(
                            mb_obs,
                            mb_act,
                            anchor_logits=anc_logits,
                        )
                        log_r = new_lp - mb_olp
                        ratio = log_r.exp()
                        with torch.no_grad():
                            akl = ((ratio - 1.0) - log_r).mean()
                            cf = ((ratio - 1.0).abs() > cfg.clip_coef).float().mean()
                            ep_kl_sum = ep_kl_sum + akl.float()
                            ep_cf_sum = ep_cf_sum + cf.float()
                            ep_mbs += 1

                        mb_adv_n = (mb_adv - mb_adv.mean()) / (mb_adv.std() + 1e-8)
                        pg_loss = torch.max(
                            -mb_adv_n * ratio,
                            -mb_adv_n
                            * torch.clamp(ratio, 1.0 - cfg.clip_coef, 1.0 + cfg.clip_coef),
                        ).mean()

                        vc_clip = mb_vc + torch.clamp(new_vc - mb_vc, -cfg.clip_coef, cfg.clip_coef)
                        v_loss_c = (
                            0.5 * torch.max((new_vc - mb_rc) ** 2, (vc_clip - mb_rc) ** 2).mean()
                        )
                        vk_clip = mb_vk + torch.clamp(new_vk - mb_vk, -cfg.clip_coef, cfg.clip_coef)
                        v_loss_k = (
                            0.5 * torch.max((new_vk - mb_rk) ** 2, (vk_clip - mb_rk) ** 2).mean()
                        )
                        v_loss = v_loss_c + v_loss_k
                        ent_loss = ent.mean()

                        if in_warmup:
                            # Touch actor outputs with 0 weight so DDP never reports unused heads
                            loss = (
                                cfg.vf_coef * v_loss
                                + cfg.moe_aux_coef * moe_aux
                                + anc_w * kl_anc
                                + 0.0 * (new_lp.sum() + ent_loss)
                            )
                        else:
                            loss = (
                                pg_loss
                                - ent_now * ent_loss
                                + cfg.vf_coef * v_loss
                                + cfg.moe_aux_coef * moe_aux
                                + anc_w * kl_anc
                            )

                    optimizer.zero_grad(set_to_none=True)
                    loss.backward()
                    nn.utils.clip_grad_norm_(model.parameters(), cfg.max_grad_norm)
                    optimizer.step()

                    last_pg = pg_loss.detach()
                    last_vf = v_loss.detach()
                    last_ent = ent_loss.detach()
                    last_kla = kl_anc.detach()

                ep_kl = ep_kl_sum / max(1, ep_mbs)
                last_akl = ep_kl
                last_cf = ep_cf_sum / max(1, ep_mbs)
                if not in_warmup and cfg.target_kl > 0.0:
                    kc = ep_kl.detach().clone()
                    if use_ddp and dist.is_initialized():
                        dist.all_reduce(kc, op=dist.ReduceOp.MAX)
                    if float(kc.item()) > cfg.target_kl:
                        break

            # Online Dyna Surrogate fine-tuning on real Battle.js audit buffer
            if (
                surrogate_server is not None
                and audit_buffer is not None
                and sur_train_net is not None
                and sur_opt is not None
                and cfg.online_surrogate_every > 0
                and update % cfg.online_surrogate_every == 0
                and len(audit_buffer) >= cfg.online_surrogate_batch
            ):
                sur_train_net.train()
                for _ in range(cfg.online_surrogate_steps):
                    samp = audit_buffer.sample(cfg.online_surrogate_batch, audit_rng)
                    if samp is None:
                        break
                    s_obs_raw, s_tgt_np, s_meta_np = samp
                    s_obs = unpack_surrogate_binary_batch(s_obs_raw, device)
                    s_tgt = torch.from_numpy(s_tgt_np).to(device)
                    s_boss = torch.from_numpy((s_meta_np[:, 2] > 0).astype(np.float32)).to(device)
                    with _autocast():
                        s_out = sur_train_net(s_obs)
                        s_loss, _ = compute_surrogate_loss(s_out, s_tgt, s_boss)
                    sur_opt.zero_grad(set_to_none=True)
                    s_loss.backward()  # type: ignore[no-untyped-call]
                    nn.utils.clip_grad_norm_(sur_train_net.parameters(), 1.0)
                    sur_opt.step()
                surrogate_server.reload_state_dict(sur_train_net.state_dict())

            update_s = time.perf_counter() - t_upd
            updates_done = update
            host = (
                torch.stack([last_pg, last_vf, last_ent, last_akl, last_cf, last_kla])
                .float()
                .cpu()
                .tolist()
            )
            pg_v, vf_v, ent_v, akl_v, cf_v, kla_v = (float(x) for x in host)

            if rank == 0:
                elapsed = max(1e-6, time.perf_counter() - started)
                sps = global_step / elapsed

                def _rec(bkt: str, k: str, sc: float = 100.0) -> float:
                    vs = stats[bkt][k]
                    return float(np.mean(vs[-80:])) * sc if vs else 0.0

                ult_w = _rec("ultimate", "wins")
                ult_r = _rec("ultimate", "rounds", sc=1.0)
                ult_sh = _rec("ultimate", "shares")
                ult_bp = _rec("ultimate", "boss_prog")
                eg_w = _rec("endgame", "wins")
                eg_bp = _rec("endgame", "boss_prog")
                all_w = _rec("all", "wins")
                sur_n = surrogate_server.total_battles_served if surrogate_server else 0
                aud_n = audit_buffer.total_added if audit_buffer else 0

                print(
                    f"[v4-ppo {update}/{num_updates}] step={global_step} sps={sps:.1f} "
                    f"r_s={rollout_s:.1f} u_s={update_s:.1f} eps={episodes_completed} | "
                    f"all_win={all_w:.1f}% ult_r={ult_r:.2f} "
                    f"ult_win={ult_w:.1f}% ult_bp={ult_bp:.1f}% "
                    f"eg_win={eg_w:.1f}% eg_bp={eg_bp:.1f}% | "
                    f"sur={sur_n} aud={aud_n} lr={lr_now:.2e} akl={akl_v:.4f} "
                    f"clip={cf_v * 100:.1f}% ep={epochs_ran}/{cfg.update_epochs} "
                    f"pg={pg_v:.4f} vf={vf_v:.4f} ent={ent_v:.3f} kl_anc={kla_v:.4f}",
                    flush=True,
                )
                if writer is not None:
                    writer.add_scalar("perf/sps", sps, global_step)
                    writer.add_scalar("perf/rollout_s", rollout_s, global_step)
                    writer.add_scalar("perf/update_s", update_s, global_step)
                    writer.add_scalar("dyna/surrogate_battles", sur_n, global_step)
                    writer.add_scalar("dyna/audit_samples", aud_n, global_step)
                    writer.add_scalar("loss/policy", pg_v, global_step)
                    writer.add_scalar("loss/value_dual", vf_v, global_step)
                    writer.add_scalar("loss/entropy", ent_v, global_step)
                    writer.add_scalar("loss/approx_kl", akl_v, global_step)
                    writer.add_scalar("loss/kl_anchor", kla_v, global_step)
                    writer.add_scalar("game_ultimate/win_rate_pct", ult_w, global_step)
                    writer.add_scalar("game_ultimate/mean_rounds", ult_r, global_step)
                    writer.add_scalar("game_ultimate/boss_share_pct", ult_sh, global_step)
                    writer.add_scalar("game_ultimate/boss_progress_pct", ult_bp, global_step)
                    writer.add_scalar("game_endgame/win_rate_pct", eg_w, global_step)
                    writer.add_scalar("game_endgame/boss_progress_pct", eg_bp, global_step)

                    for seat in range(4):
                        for metric in ("shares", "mvps"):
                            metric_key = f"seat_{seat}_{metric}"
                            if stats["ultimate"].get(metric_key):
                                writer.add_scalar(
                                    f"game_ultimate/{metric_key}_pct",
                                    _rec("ultimate", metric_key),
                                    global_step,
                                )

                if len(selection_scores) >= 80 and len(selection_scores) > previous_eligible:
                    sc_now = float(np.mean(selection_scores[-80:]))
                    if sc_now > best_ult_score:
                        best_ult_score = sc_now
                        _save_v4_checkpoint(
                            cfg.checkpoint_dir / "best_ultimate.pt",
                            policy,
                            cfg,
                            base_mode,
                            global_step,
                            provenance,
                            selection_scores,
                        )
                if cfg.save_every_updates > 0 and update % cfg.save_every_updates == 0:
                    _save_v4_checkpoint(
                        cfg.checkpoint_dir / "snapshots" / f"step_{global_step}.pt",
                        policy,
                        cfg,
                        base_mode,
                        global_step,
                        provenance,
                        selection_scores,
                    )

        if rank == 0:
            ckpt_path = cfg.checkpoint_dir / "latest.pt"
            _save_v4_checkpoint(
                ckpt_path, policy, cfg, base_mode, global_step, provenance, selection_scores
            )
            if (
                sur_train_net is not None
                and audit_buffer is not None
                and audit_buffer.total_added > 0
            ):
                torch.save(
                    {
                        "model_state_dict": sur_train_net.state_dict(),
                        "arch_cfg": sur_train_net.arch_config(),
                        "global_step": global_step,
                        "audit_samples": audit_buffer.total_added,
                    },
                    cfg.checkpoint_dir / "surrogate_online_latest.pt",
                )
    finally:
        if writer is not None:
            writer.close()
        async_env.close()
        if surrogate_server is not None:
            surrogate_server.close()
        if use_ddp and dist.is_initialized():
            dist.destroy_process_group()

    elapsed = max(1e-6, time.perf_counter() - started)
    u_wins = stats["ultimate"]["wins"]
    u_rds = stats["ultimate"]["rounds"]
    return TacticalPPOSummary(
        total_steps=global_step,
        updates=updates_done,
        episodes_completed=episodes_completed,
        ultimate_win_rate=float(np.mean(u_wins)) if u_wins else 0.0,
        ultimate_mean_rounds=float(np.mean(u_rds)) if u_rds else 0.0,
        steps_per_second=global_step / elapsed,
        surrogate_battles_served=surrogate_server.total_battles_served if surrogate_server else 0,
        audit_samples_collected=audit_buffer.total_added if audit_buffer else 0,
        checkpoint_path=ckpt_path,
    )


def evaluate_tactical_policy_real(
    checkpoint_path: Path,
    *,
    seeds: list[int],
    game_version: str = DEFAULT_GAME_VERSION,
    four_seat: bool = False,
    start_round: int = 1,
    visibility: TeammateVisibility = TeammateVisibility.VISIBLE,
    lineup: str = "mixed",
    device_str: str = "auto",
) -> dict[str, Any]:
    """100% real Battle.js, zero-bot.js-crutch deterministic evaluation for v4 checkpoints."""
    device = (
        torch.device("cuda")
        if device_str == "auto" and torch.cuda.is_available()
        else torch.device("cpu" if device_str == "auto" else device_str)
    )
    policy = load_tactical_policy(checkpoint_path, device)
    policy.eval()
    mode = evaluation_mode(game_version, visibility, lineup)
    seats = (0, 1, 2, 3) if four_seat else (0,)
    env = StrongholdTacticalEnv(
        mode=mode,
        controlled_seats=seats,
        surrogate_server=None,
        surrogate_prob=0.0,
        bot_rehearsal=0,
        band_explore_prob=0.0,
        wait_full_match=True,
        exact_engine=True,
        runtime="fast" if game_version == DEFAULT_GAME_VERSION else None,
        parallel_fields=2 if game_version == DEFAULT_GAME_VERSION else 0,
        start_round=start_round,
    )
    fingerprint = rule_fingerprint(mode)
    records: list[dict[str, Any]] = []
    wins = 0
    full_summaries = 0
    rounds_list: list[int] = []
    boss_dmgs: list[float] = []
    team_boss_dmgs: list[float] = []
    place_acts = 0
    equip_acts = 0
    bands: Counter[str] = Counter()
    try:
        for s in seeds:
            obs_u8, _, reset = env.reset(seed=s)
            done = False
            info: dict[str, Any] = {}
            while not done:
                obs_t = unpack_tactical_binary_batch(obs_u8[None], device)
                with torch.no_grad():
                    act_t, _, _, _, _, _, _ = policy(obs_t, deterministic=True)
                p, sl, dr = (int(x) for x in act_t[0].cpu().tolist())
                if TACTICAL_PLACE_BASE <= p < TACTICAL_RETREAT_BASE:
                    place_acts += 1
                elif TACTICAL_EQUIP_BASE <= p < TACTICAL_PLACE_BASE:
                    equip_acts += 1
                obs_u8, _, _, done, info = env.step(p, sl, dr)
            faults = (
                int(info["sim_errors"]) + int(info["match_errors"]) + int(info["handler_errors"])
            )
            if reset["start_round"] != start_round or info["terminal_reason"] not in (
                "victory",
                "defeat",
                "eliminated",
            ):
                faults += 1
            records.append(
                {
                    "version": reset["game_version"],
                    "rule_fingerprint": fingerprint,
                    "seed": reset["seed"],
                    "seats": list(seats),
                    "start_round": reset["start_round"],
                    "terminal": info["has_full_summary"],
                    "exact_engine": info["exact_engine"],
                    "surrogate_battles": info["surrogate_battles"],
                    "reached_r14": info["round"] >= 14,
                    "rounds": info["rounds_passed"],
                    "boss_progress": info["boss_pool_progress"],
                    "damage": info["team_boss_damage"],
                    "win": info["victory"],
                    "faults": faults,
                }
            )
            if info.get("victory"):
                wins += 1
            if info.get("has_full_summary"):
                full_summaries += 1
            rounds_list.append(int(info.get("rounds_passed", 0)))
            boss_dmgs.append(float(info.get("boss_damage", 0.0)))
            team_boss_dmgs.append(float(info.get("team_boss_damage", 0.0)))
            seat_bands = info.get("seat_bands") or {}
            for seat_idx in seats:
                b = seat_bands.get(f"seat_{seat_idx}")
                if b:
                    bands[str(b)] += 1
    finally:
        env.close()

    n = max(1, len(seeds))
    return {
        "games": len(seeds),
        "records": records,
        "four_seat": four_seat,
        "full_summary_games": full_summaries,
        "wins": wins,
        "win_rate": wins / n,
        "mean_rounds": float(np.mean(rounds_list)) if rounds_list else 0.0,
        "mean_boss_damage": float(np.mean(boss_dmgs)) if boss_dmgs else 0.0,
        "mean_team_boss_damage": float(np.mean(team_boss_dmgs)) if team_boss_dmgs else 0.0,
        "mean_place_actions": place_acts / n,
        "mean_equip_actions": equip_acts / n,
        "top_bands": bands.most_common(6),
    }


def main_v4_train(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        prog="ash-v4-train",
        description="v4 Zero-Crutch End-to-End Tactical Dyna PPO / 4-Seat Self-Play Trainer.",
    )
    parser.add_argument("--game-version", default=DEFAULT_GAME_VERSION)
    parser.add_argument(
        "--teammate-visibility",
        default="visible",
        choices=[v.value for v in TeammateVisibility],
    )
    parser.add_argument(
        "--loadout-preset", default="meta_v3_1_1", choices=sorted(LOADOUT_PRESETS.keys())
    )
    parser.add_argument("--diy-preset", default="none", choices=sorted(DIY_PRESETS.keys()))
    parser.add_argument(
        "--model-preset", default="large_120m", choices=sorted(MODEL_PRESETS.keys())
    )
    parser.add_argument("--resume", type=Path, default=None)
    parser.add_argument("--surrogate-ckpt", type=Path, default=None)
    parser.add_argument("--surrogate-prob", type=float, default=0.60)
    parser.add_argument("--surrogate-prob-final", type=float, default=0.20)
    parser.add_argument("--pessimism-beta", type=float, default=0.12)
    parser.add_argument("--online-surrogate-every", type=int, default=10)
    parser.add_argument("--online-surrogate-steps", type=int, default=32)
    parser.add_argument("--survival-scale-start", type=float, default=1.0)
    parser.add_argument("--survival-scale-final", type=float, default=0.20)
    parser.add_argument("--endgame-prob", type=float, default=0.25)
    parser.add_argument("--endgame-min-round", type=int, default=11)
    parser.add_argument("--endgame-max-round", type=int, default=12)
    parser.add_argument("--band-explore-prob", type=float, default=0.25)
    parser.add_argument("--bot-rehearsal", type=int, default=1)
    parser.add_argument("--total-timesteps", type=int, default=12_000_000)
    parser.add_argument("--num-envs", type=int, default=32)
    parser.add_argument("--num-steps", type=int, default=256)
    parser.add_argument("--minibatch-size", type=int, default=1024)
    parser.add_argument("--update-epochs", type=int, default=4)
    parser.add_argument("--lr", type=float, default=3e-5)
    parser.add_argument("--gamma", type=float, default=1.0)
    parser.add_argument("--gae-lambda", type=float, default=0.97)
    parser.add_argument("--target-kl", type=float, default=0.03)
    parser.add_argument("--ent-coef", type=float, default=0.008)
    parser.add_argument("--ent-coef-final", type=float, default=0.002)
    parser.add_argument("--kl-anchor-coef", type=float, default=0.06)
    parser.add_argument("--kl-anchor-final", type=float, default=0.02)
    parser.add_argument("--critic-warmup-updates", type=int, default=15)
    parser.add_argument("--round-clear-bonus", type=float, default=0.12)
    parser.add_argument("--kill-ratio-bonus", type=float, default=0.03)
    parser.add_argument("--low-hp-danger-scale", type=float, default=1.0)
    parser.add_argument("--prep-waste-penalty", type=float, default=0.002)
    parser.add_argument("--no-multi-env", action="store_true")
    parser.add_argument("--no-bf16", action="store_true")
    parser.add_argument("--grad-checkpoint", action="store_true")
    parser.add_argument("--compile", action="store_true")
    parser.add_argument("--boss-jitter", action="store_true")
    parser.add_argument("--save-every-updates", type=int, default=100)
    parser.add_argument("--deadline-hours", type=float, default=0.0)
    parser.add_argument("--seed", type=int, default=2042)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--tb-dir", type=Path, default=None)
    parser.add_argument("--checkpoint-dir", type=Path, default=Path("runs/v4_tactical"))
    args = parser.parse_args(argv)

    mode = ModeConfig(
        game_version=args.game_version,
        difficulty=DifficultyMode.ULTIMATE,
        match_format=MatchFormat.ALLIANCE,
        num_seats=4,
        teammate_strategies=("mixed",),
        teammate_visibility=TeammateVisibility(args.teammate_visibility),
        loadout_preset=args.loadout_preset,
        diy_preset=args.diy_preset,
        tick_rate=TickRateConfig(
            normal_fps=30,
            boss_fps=20 if args.boss_jitter else 30,
            enable_boss_frame_drop_jitter=args.boss_jitter,
        ),
        reward=RewardConfig(
            round_clear_bonus=args.round_clear_bonus,
            round_clear_convex=True,
            perfect_round_bonus=0.0,
            lp_loss_penalty=0.0,
            elimination_penalty=0.0,
            victory_base_bonus=8.0,
            defeat_boss_progress_weight=3.5,
            adversarial_boss_share_weight=4.0,
            shaping_scale=0.0,
            kill_ratio_bonus=args.kill_ratio_bonus,
            low_hp_danger_scale=args.low_hp_danger_scale,
            prep_waste_penalty=args.prep_waste_penalty,
        ),
    )

    summary = train_tactical_dyna_ppo(
        ppo_cfg=TacticalPPOConfig(
            total_timesteps=args.total_timesteps,
            num_envs=args.num_envs,
            num_steps=args.num_steps,
            learning_rate=args.lr,
            gamma=args.gamma,
            gae_lambda=args.gae_lambda,
            target_kl=args.target_kl,
            ent_coef=args.ent_coef,
            ent_coef_final=args.ent_coef_final,
            kl_anchor_coef=args.kl_anchor_coef,
            kl_anchor_final=args.kl_anchor_final,
            critic_warmup_updates=args.critic_warmup_updates,
            update_epochs=args.update_epochs,
            minibatch_size=args.minibatch_size,
            surrogate_ckpt=args.surrogate_ckpt,
            surrogate_prob=args.surrogate_prob,
            surrogate_prob_final=args.surrogate_prob_final,
            pessimism_beta=args.pessimism_beta,
            online_surrogate_every=args.online_surrogate_every,
            online_surrogate_steps=args.online_surrogate_steps,
            survival_scale_start=args.survival_scale_start,
            survival_scale_final=args.survival_scale_final,
            endgame_prob=args.endgame_prob,
            endgame_min_round=args.endgame_min_round,
            endgame_max_round=args.endgame_max_round,
            band_explore_prob=args.band_explore_prob,
            bot_rehearsal=args.bot_rehearsal,
            enable_multi_env=not args.no_multi_env,
            model_preset=args.model_preset,
            use_bf16=not args.no_bf16,
            grad_checkpointing=args.grad_checkpoint,
            compile_model=args.compile,
            save_every_updates=args.save_every_updates,
            deadline_hours=args.deadline_hours,
            seed=args.seed,
            checkpoint_dir=args.checkpoint_dir,
            tb_log_dir=args.tb_dir,
            resume_from=args.resume,
            device=args.device,
        ),
        mode_cfg=mode,
    )
    print(f"v4 Tactical Dyna PPO complete: {summary}")


def main_v4_eval(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        prog="ash-v4-eval",
        description="100% real Battle.js, zero-bot.js-crutch eval for v4 Tactical checkpoints.",
    )
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--seed-start", type=int, default=101)
    parser.add_argument("--num-games", type=int, default=10)
    parser.add_argument("--game-version", default=DEFAULT_GAME_VERSION)
    parser.add_argument("--four-seat", action="store_true")
    parser.add_argument("--lineup", default="mixed")
    parser.add_argument(
        "--teammate-visibility",
        default="visible",
        choices=[v.value for v in TeammateVisibility],
    )
    parser.add_argument("--device", default="auto")
    args = parser.parse_args(argv)
    seeds = list(range(args.seed_start, args.seed_start + args.num_games))
    res = evaluate_tactical_policy_real(
        args.checkpoint,
        seeds=seeds,
        game_version=args.game_version,
        four_seat=args.four_seat,
        visibility=TeammateVisibility(args.teammate_visibility),
        lineup=args.lineup,
        device_str=args.device,
    )
    print(res)


if __name__ == "__main__":
    main_v4_train()
