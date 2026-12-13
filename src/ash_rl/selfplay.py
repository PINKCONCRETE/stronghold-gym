"""Phase 2: 4-Seat Async League Self-Play DDP PPO Trainer with Historical Snapshot Pool & Anchor KL.

Trains all 4 Alliance seats with our own neural policies (70% 4-seat self-play + 20% frozen
historical League snapshots + 10% mixed built-in bot compatibility anchor), with exact per-seat
victory-gated zero-sum Boss DPS share credit assignment and bounded snapshot disk storage.
"""

from __future__ import annotations

import argparse
import contextlib
import copy
import time
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as fn
from numpy.typing import NDArray
from torch.distributions import Categorical
from torch.nn.parallel import DistributedDataParallel

from ash_core.config import (
    DEFAULT_GAME_VERSION,
    DifficultyMode,
    MatchFormat,
    ModeConfig,
    MultiEnvSlice,
    RewardConfig,
    TeammateVisibility,
    TickRateConfig,
)
from ash_core.loadouts import DIY_PRESETS, LOADOUT_PRESETS
from ash_rl.models import (
    MODEL_PRESETS,
    StrongholdEntityPolicy,
    load_policy_from_checkpoint,
    obs_numpy_to_torch,
    portable_cfg_dict,
)
from ash_rl.ppo import _compute_gae_1d_np, _resolve_device_and_ddp
from ash_sim.marl_env import AsyncSelfPlayVecEnv, SelfPlayMatchSpec
from ash_sim.rich_env import AsyncNodeVecEnv

SELFPLAY_MULTI_ENV_SLICES: tuple[MultiEnvSlice, ...] = (
    MultiEnvSlice(
        label="alliance:ultimate",
        weight=0.60,
        match_format=MatchFormat.ALLIANCE,
        difficulty=DifficultyMode.ULTIMATE,
        num_seats=4,
    ),
    MultiEnvSlice(
        label="alliance:extreme",
        weight=0.15,
        match_format=MatchFormat.ALLIANCE,
        difficulty=DifficultyMode.EXTREME,
        num_seats=4,
    ),
    MultiEnvSlice(
        label="alliance:hazard",
        weight=0.10,
        match_format=MatchFormat.ALLIANCE,
        difficulty=DifficultyMode.HAZARD,
        num_seats=4,
    ),
    MultiEnvSlice(
        label="alliance:standard",
        weight=0.10,
        match_format=MatchFormat.ALLIANCE,
        difficulty=DifficultyMode.STANDARD,
        num_seats=4,
    ),
    MultiEnvSlice(
        label="solo_rapid",
        weight=0.05,
        match_format=MatchFormat.SOLO_RAPID,
        difficulty=DifficultyMode.FAST,
        mode_id="mode_single_funny",
        num_seats=1,
    ),
)


@dataclass(frozen=True)
class SelfPlayConfig:
    """Hyperparameters and League schedule for Phase 2 4-seat neural self-play."""

    total_timesteps: int = 50_000
    num_envs: int = 4
    num_steps: int = 128
    learning_rate: float = 3e-5
    min_lr_ratio: float = 0.20
    gamma: float = 0.995
    gae_lambda: float = 0.95
    clip_coef: float = 0.2
    target_kl: float = 0.03
    vf_coef: float = 0.5
    ent_coef: float = 0.008
    ent_coef_final: float = 0.003
    moe_aux_coef: float = 0.01
    kl_anchor_coef: float = 0.01
    kl_anchor_coef_final: float = 0.002
    max_grad_norm: float = 0.5
    update_epochs: int = 4
    minibatch_size: int = 512
    selfplay_prob: float = 0.70
    league_prob: float = 0.20
    bot_prob: float = 0.10
    enable_multi_env: bool = True
    model_preset: str = "large_120m"
    d_model: int = 128
    nhead: int = 4
    num_layers: int = 2
    use_bf16: bool = True
    grad_checkpointing: bool = False
    compile_model: bool = False
    save_every_updates: int = 100
    max_snapshots_on_disk: int = 16
    max_league_pool: int = 6
    refresh_pool_every_updates: int = 50
    deadline_hours: float = 0.0
    seed: int = 1042
    checkpoint_dir: Path = Path("runs/selfplay_v3_1")
    snapshot_dir: Path | None = None
    tb_log_dir: Path | None = None
    resume_from: Path | None = None
    device: str = "auto"


@dataclass(frozen=True)
class SelfPlaySummary:
    """Summary metrics returned after Phase 2 League Self-Play training."""

    total_steps: int
    updates: int
    episodes_completed: int
    selfplay_win_rate: float
    league_win_rate: float
    league_boss_share: float
    bot_win_rate: float
    bot_boss_share: float
    ultimate_win_rate: float
    ultimate_boss_share: float
    steps_per_second: float
    league_pool_size: int
    checkpoint_path: Path | None


def prune_snapshots_on_disk(snap_dir: Path, max_keep: int) -> None:
    """Keep disk usage bounded by preserving the earliest anchor + latest milestones."""
    if max_keep <= 0 or not snap_dir.exists():
        return
    files = sorted(snap_dir.glob("*.pt"), key=lambda p: (p.stat().st_mtime, p.name))
    if len(files) <= max_keep:
        return
    # Always keep the first snapshot as historical anchor + the newest (max_keep - 1)
    keep = {files[0], *files[-(max_keep - 1) :]} if max_keep > 1 else {files[-1]}
    for path in files:
        if path not in keep:
            with contextlib.suppress(OSError):
                path.unlink()


def _select_evenly_spaced(paths: list[Path], limit: int) -> list[Path]:
    if limit <= 0 or not paths:
        return []
    if len(paths) <= limit:
        return list(paths)
    if limit == 1:
        return [paths[-1]]
    indices = [round(i * (len(paths) - 1) / (limit - 1)) for i in range(limit)]
    seen: set[int] = set()
    chosen: list[Path] = []
    for idx in indices:
        if idx not in seen:
            seen.add(idx)
            chosen.append(paths[idx])
    return chosen


class LeagueSnapshotPool:
    """Manages up to ``max_pool`` frozen historical policies on device in BF16 eval mode."""

    def __init__(
        self,
        seed_dirs: list[Path],
        device: torch.device,
        *,
        seed_files: list[Path] | None = None,
        max_pool: int = 6,
        use_bf16: bool = True,
    ) -> None:
        self._seed_dirs = [d for d in seed_dirs if d is not None]
        self._seed_files = [f for f in (seed_files or []) if f is not None]
        self._device = device
        self._max_pool = max(0, int(max_pool))
        self._use_bf16 = bool(use_bf16 and device.type == "cuda" and torch.cuda.is_bf16_supported())
        self._paths: list[Path] = []
        self._models: list[StrongholdEntityPolicy] = []

    @property
    def size(self) -> int:
        return len(self._models)

    def refresh(self) -> int:
        """Scan snapshot directories and load up to ``max_pool`` evenly spaced checkpoints."""
        if self._max_pool <= 0:
            return 0
        candidates: list[Path] = []
        seen_resolved: set[Path] = set()
        for fpath in self._seed_files:
            if not fpath.exists():
                continue
            rp = fpath.resolve()
            if rp not in seen_resolved:
                seen_resolved.add(rp)
                candidates.append(fpath)
        for directory in self._seed_dirs:
            if not directory.exists():
                continue
            for p in sorted(directory.glob("*.pt"), key=lambda x: (x.stat().st_mtime, x.name)):
                rp = p.resolve()
                if rp not in seen_resolved:
                    seen_resolved.add(rp)
                    candidates.append(p)

        selected = _select_evenly_spaced(candidates, self._max_pool)
        if selected == self._paths:
            return len(self._models)

        existing = dict(zip(self._paths, self._models, strict=True))
        new_models: list[StrongholdEntityPolicy] = []
        for path in selected:
            if path in existing:
                new_models.append(existing[path])
                continue
            model = load_policy_from_checkpoint(path, self._device)
            model.eval()
            for param in model.parameters():
                param.requires_grad_(False)
            if self._use_bf16:
                model = model.to(dtype=torch.bfloat16)
            new_models.append(model)
        self._paths = selected
        self._models = new_models
        return len(self._models)

    def act_batch(
        self,
        snap_idx: int,
        obs_list: list[dict[str, NDArray[Any]]],
    ) -> NDArray[np.int64]:
        """Run batched ``torch.no_grad()`` inference for a frozen League snapshot."""
        model = self._models[snap_idx]
        stacked = AsyncNodeVecEnv.stack_obs(obs_list)
        t_obs = obs_numpy_to_torch(stacked, self._device)
        ctx = (
            torch.autocast(device_type="cuda", dtype=torch.bfloat16)
            if self._use_bf16
            else contextlib.nullcontext()
        )
        with torch.no_grad(), ctx:
            action, _, _, _ = model.get_action_and_value(t_obs, deterministic=False)
        out: NDArray[np.int64] = action.cpu().numpy().astype(np.int64, copy=False)
        return out


def _save_selfplay_checkpoint(
    path: Path,
    policy: StrongholdEntityPolicy,
    cfg: SelfPlayConfig,
    mode: ModeConfig,
    global_step: int,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model_state_dict": policy.state_dict(),
            "arch_cfg": policy.arch_config(),
            "selfplay_cfg": portable_cfg_dict(cfg),
            "mode_cfg": mode.model_dump(),
            "global_step": global_step,
        },
        path,
    )


def _sample_slice(rng: np.random.Generator, slices: tuple[MultiEnvSlice, ...]) -> MultiEnvSlice:
    weights = np.asarray([s.weight for s in slices], dtype=np.float64)
    probs = weights / weights.sum()
    idx = int(rng.choice(len(slices), p=probs))
    return slices[idx]


def train_league_selfplay(
    sp_cfg: SelfPlayConfig | None = None,
    mode_cfg: ModeConfig | None = None,
) -> SelfPlaySummary:
    """Run Phase 2 4-Seat Async League Self-Play DDP PPO training."""
    cfg = sp_cfg or SelfPlayConfig()
    base_mode = (mode_cfg or ModeConfig()).model_copy(
        update={
            "reward": (mode_cfg or ModeConfig()).reward.model_copy(update={"shaping_scale": 0.0})
        }
    )

    device, rank, world_size, use_ddp = _resolve_device_and_ddp(cfg.device)
    seed = cfg.seed + rank * 10_000
    np.random.seed(seed)
    torch.manual_seed(seed)
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.set_float32_matmul_precision("high")

    bf16_active = bool(cfg.use_bf16 and device.type == "cuda" and torch.cuda.is_bf16_supported())

    if cfg.resume_from is not None and cfg.resume_from.exists():
        base_model = load_policy_from_checkpoint(cfg.resume_from, device)
        base_model.grad_checkpointing = cfg.grad_checkpointing
    elif cfg.model_preset and cfg.model_preset != "custom":
        base_model = StrongholdEntityPolicy(
            preset=cfg.model_preset,
            grad_checkpointing=cfg.grad_checkpointing,
        ).to(device)
    else:
        base_model = StrongholdEntityPolicy(
            d_model=cfg.d_model,
            nhead=cfg.nhead,
            num_layers=cfg.num_layers,
            grad_checkpointing=cfg.grad_checkpointing,
        ).to(device)

    anchor_model: StrongholdEntityPolicy | None = None
    if cfg.kl_anchor_coef > 0.0 and cfg.resume_from is not None and cfg.resume_from.exists():
        anchor_model = copy.deepcopy(base_model).to(device)
        anchor_model.eval()
        for param in anchor_model.parameters():
            param.requires_grad_(False)
        if bf16_active:
            anchor_model = anchor_model.to(dtype=torch.bfloat16)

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

    own_snap_dir = cfg.checkpoint_dir / "snapshots"
    seed_dirs = [own_snap_dir]
    if cfg.snapshot_dir is not None:
        seed_dirs.insert(0, cfg.snapshot_dir)
    seed_files: list[Path] = []
    if cfg.resume_from is not None and cfg.resume_from.exists():
        seed_files.append(cfg.resume_from)
    pool = LeagueSnapshotPool(
        seed_dirs,
        device,
        seed_files=seed_files,
        max_pool=cfg.max_league_pool,
        use_bf16=bf16_active,
    )
    pool.refresh()

    p_sum = max(1e-6, cfg.selfplay_prob + cfg.league_prob + cfg.bot_prob)
    p_selfplay = cfg.selfplay_prob / p_sum
    p_league = cfg.league_prob / p_sum

    def _spec_factory(env_idx: int, ep_seed: int) -> SelfPlayMatchSpec:
        ep_rng = np.random.default_rng(seed + env_idx * 997 + ep_seed * 31)
        if cfg.enable_multi_env:
            sl = _sample_slice(ep_rng, SELFPLAY_MULTI_ENV_SLICES)
            m = base_mode.model_copy(
                update={
                    "match_format": sl.match_format,
                    "difficulty": sl.difficulty,
                    "mode_id": sl.mode_id,
                    "num_seats": sl.num_seats,
                }
            )
            mode_label = sl.label
        else:
            m = base_mode
            mode_label = f"{m.match_format.value}:{m.difficulty.value}"

        if m.num_seats == 1 or m.match_format != MatchFormat.ALLIANCE:
            return SelfPlayMatchSpec(
                matchup_kind="selfplay",
                mode_label=mode_label,
                mode=m,
                controlled_seats=(0,),
                seat_roles={0: "learner"},
            )

        u = float(ep_rng.random())
        if u < p_selfplay or (u < p_selfplay + p_league and pool.size == 0):
            return SelfPlayMatchSpec(
                matchup_kind="selfplay",
                mode_label=mode_label,
                mode=m,
                controlled_seats=(0, 1, 2, 3),
                seat_roles={0: "learner", 1: "learner", 2: "learner", 3: "learner"},
            )
        if u < p_selfplay + p_league and pool.size > 0:
            n_learners = int(ep_rng.integers(1, 3))  # 1 or 2 live learner seats vs snapshots
            perm = [int(x) for x in ep_rng.permutation(4)]
            learner_seats = set(perm[:n_learners])
            roles: dict[int, str] = {}
            for s in range(4):
                if s in learner_seats:
                    roles[s] = "learner"
                else:
                    snap_idx = int(ep_rng.integers(0, pool.size))
                    roles[s] = f"snap:{snap_idx}"
            return SelfPlayMatchSpec(
                matchup_kind="league",
                mode_label=mode_label,
                mode=m,
                controlled_seats=(0, 1, 2, 3),
                seat_roles=roles,
            )
        return SelfPlayMatchSpec(
            matchup_kind="bot",
            mode_label=mode_label,
            mode=m,
            controlled_seats=(0,),
            seat_roles={0: "learner"},
        )

    async_env = AsyncSelfPlayVecEnv(
        num_envs=cfg.num_envs,
        spec_factory=_spec_factory,
        game_version=base_mode.game_version,
        base_seed=seed,
        fast_obs=True,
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
    worker_obs: list[dict[str, NDArray[Any]]] = [item[3] for item in init_items]
    worker_seat: list[int] = [item[1] for item in init_items]
    worker_role: list[str] = [item[2] for item in init_items]
    seat_last_obs: dict[tuple[int, int], dict[str, NDArray[Any]]] = {}
    seat_done: dict[tuple[int, int], float] = {}
    seat_ep_return: dict[tuple[int, int], float] = {}
    for w_idx, act_seat, role, obs, _, _ in init_items:
        for s in range(4):
            seat_done[(w_idx, s)] = 0.0
            seat_ep_return[(w_idx, s)] = 0.0
        if role == "learner":
            seat_last_obs[(w_idx, act_seat)] = obs

    obs_keys = tuple(worker_obs[0].keys())

    # Stats buckets: selfplay, league, bot, ultimate
    stats: dict[str, dict[str, list[float]]] = {
        k: {"wins": [], "shares": [], "mvps": [], "rounds": []}
        for k in ("selfplay", "league", "bot", "ultimate")
    }
    episodes_completed = 0
    best_score = -1e9
    best_ultimate_score = -1e9
    started = time.perf_counter()
    global_step = 0
    updates_done = 0
    ckpt_path: Path | None = None

    def _autocast() -> Any:
        if bf16_active:
            return torch.autocast(device_type="cuda", dtype=torch.bfloat16)
        return contextlib.nullcontext()

    def _dispatch_ready(
        ready_workers: list[int],
        submitted_learner: int,
        pending_learner: dict[
            int, tuple[int, dict[str, NDArray[Any]], int, float, float, float, float]
        ],
    ) -> int:
        if submitted_learner >= target_steps:
            return submitted_learner

        learner_workers: list[int] = []
        snap_groups: dict[int, list[int]] = defaultdict(list)
        rem = target_steps - submitted_learner
        for w in ready_workers:
            role = worker_role[w]
            if role == "learner":
                if len(learner_workers) < rem:
                    learner_workers.append(w)
            elif role.startswith("snap:"):
                snap_idx = int(role.split(":", 1)[1])
                if 0 <= snap_idx < pool.size:
                    snap_groups[snap_idx].append(w)
                elif len(learner_workers) < rem:
                    learner_workers.append(w)

        if learner_workers:
            obs_batch = AsyncNodeVecEnv.stack_obs([worker_obs[w] for w in learner_workers])
            with torch.no_grad(), _autocast():
                act_t, lp_t, _, vc_t, vk_t, _ = policy.get_action_and_detailed_values(
                    obs_numpy_to_torch(obs_batch, device)
                )
            act_np = act_t.cpu().numpy()
            lp_np = lp_t.float().cpu().numpy()
            vc_np = vc_t.float().cpu().numpy()
            vk_np = vk_t.float().cpu().numpy()
            for pos, w in enumerate(learner_workers):
                s = worker_seat[w]
                d_start = seat_done[(w, s)]
                seat_done[(w, s)] = 0.0
                pending_learner[w] = (
                    s,
                    worker_obs[w],
                    int(act_np[pos]),
                    float(lp_np[pos]),
                    float(vc_np[pos]),
                    float(vk_np[pos]),
                    d_start,
                )
            async_env.submit_actions(learner_workers, act_np)
            submitted_learner += len(learner_workers)

        for snap_idx, w_list in snap_groups.items():
            acts = pool.act_batch(snap_idx, [worker_obs[w] for w in w_list])
            async_env.submit_actions(w_list, acts)

        return submitted_learner

    try:
        for update in range(1, num_updates + 1):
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
                        print(f"[selfplay] Reached deadline ({cfg.deadline_hours:.2f}h); stopping.")
                    break

            progress = (update - 1.0) / max(1, num_updates)
            lr_floor = max(1e-6, cfg.learning_rate * cfg.min_lr_ratio)
            lr_now = max(lr_floor, (1.0 - progress) * cfg.learning_rate)
            optimizer.param_groups[0]["lr"] = lr_now
            ent_coef_now = cfg.ent_coef + (cfg.ent_coef_final - cfg.ent_coef) * progress
            kl_coef_now = (
                cfg.kl_anchor_coef + (cfg.kl_anchor_coef_final - cfg.kl_anchor_coef) * progress
                if cfg.kl_anchor_coef > 0.0
                else 0.0
            )

            if cfg.refresh_pool_every_updates > 0 and update % cfg.refresh_pool_every_updates == 0:
                pool.refresh()

            t_rollout_start = time.perf_counter()
            traj_obs: dict[tuple[int, int], list[dict[str, NDArray[Any]]]] = defaultdict(list)
            traj_act: dict[tuple[int, int], list[int]] = defaultdict(list)
            traj_lp: dict[tuple[int, int], list[float]] = defaultdict(list)
            traj_vc: dict[tuple[int, int], list[float]] = defaultdict(list)
            traj_vk: dict[tuple[int, int], list[float]] = defaultdict(list)
            traj_rcoop: dict[tuple[int, int], list[float]] = defaultdict(list)
            traj_rcomp: dict[tuple[int, int], list[float]] = defaultdict(list)
            traj_done: dict[tuple[int, int], list[float]] = defaultdict(list)
            pending_learner: dict[
                int, tuple[int, dict[str, NDArray[Any]], int, float, float, float, float]
            ] = {}

            policy.eval()
            submitted_learner = _dispatch_ready(
                list(range(cfg.num_envs)),
                0,
                pending_learner,
            )
            target_coalesce = max(1, cfg.num_envs // 3)

            while async_env.pending_count > 0:
                drain = submitted_learner >= target_steps
                results = async_env.recv_ready(target_batch=target_coalesce, wait_all=drain)
                ready_for_next: list[int] = []
                for res in results:
                    w = res.env_idx
                    ready_for_next.append(w)
                    pend = pending_learner.pop(w, None)
                    if pend is not None:
                        p_seat, p_obs, p_act, p_lp, p_vc, p_vk, p_done = pend
                        key = (w, p_seat)
                        traj_obs[key].append(p_obs)
                        traj_act[key].append(p_act)
                        traj_lp[key].append(p_lp)
                        traj_vc[key].append(p_vc)
                        traj_vk[key].append(p_vk)
                        traj_rcoop[key].append(res.coop_reward)
                        traj_rcomp[key].append(res.comp_reward)
                        traj_done[key].append(p_done)
                        seat_ep_return[key] += res.reward
                        global_step += world_size

                    if res.terminated:
                        episodes_completed += 1
                        final_info = res.info.get("final_info", res.info)
                        seat_coop_term = final_info.get("seat_coop_terminal_rewards") or {}
                        seat_comp_term = final_info.get("seat_comp_terminal_rewards") or {}
                        seat_shares = final_info.get("seat_boss_shares") or {}
                        seat_mvps = final_info.get("seat_is_mvp") or {}
                        win_f = 1.0 if final_info.get("victory") else 0.0
                        rounds_f = float(final_info.get("rounds_passed", 0))
                        mkind = res.prev_match_spec.matchup_kind
                        is_ult = "ultimate" in res.prev_match_spec.mode_label

                        learner_seats = [
                            s
                            for s, role in res.prev_match_spec.seat_roles.items()
                            if role == "learner"
                        ]
                        for s in learner_seats:
                            skey = (w, s)
                            if s != res.acting_seat and traj_rcoop[skey]:
                                c_add = float(seat_coop_term.get(f"seat_{s}", 0.0))
                                k_add = float(seat_comp_term.get(f"seat_{s}", 0.0))
                                traj_rcoop[skey][-1] += c_add
                                traj_rcomp[skey][-1] += k_add
                                seat_ep_return[skey] += c_add + k_add
                            sh = float(
                                seat_shares.get(
                                    f"seat_{s}",
                                    final_info.get("boss_damage_share", 0.0)
                                    if s == res.acting_seat
                                    else 0.0,
                                )
                            )
                            mv = 1.0 if seat_mvps.get(f"seat_{s}", False) else 0.0
                            for bucket in (mkind, "ultimate") if is_ult else (mkind,):
                                stats[bucket]["wins"].append(win_f)
                                stats[bucket]["shares"].append(sh)
                                stats[bucket]["mvps"].append(mv)
                                stats[bucket]["rounds"].append(rounds_f)
                            seat_ep_return[skey] = 0.0

                        for s in range(4):
                            seat_done[(w, s)] = 1.0

                    worker_obs[w] = res.next_obs
                    worker_seat[w] = res.next_seat
                    worker_role[w] = res.next_role
                    if res.next_role == "learner":
                        seat_last_obs[(w, res.next_seat)] = res.next_obs

                if not drain and ready_for_next:
                    submitted_learner = _dispatch_ready(
                        ready_for_next,
                        submitted_learner,
                        pending_learner,
                    )

            # Bootstrap every active (worker, seat) trajectory independently
            active_keys = [k for k, rlist in traj_rcoop.items() if rlist]
            boot_obs_list = [seat_last_obs.get(k, traj_obs[k][-1]) for k in active_keys]
            with torch.no_grad(), _autocast():
                _, boot_vc_t, boot_vk_t, _ = policy.forward_detailed(
                    obs_numpy_to_torch(AsyncNodeVecEnv.stack_obs(boot_obs_list), device)
                )
            boot_vc_np = boot_vc_t.float().cpu().numpy()
            boot_vk_np = boot_vk_t.float().cpu().numpy()

            flat_obs_list: list[dict[str, NDArray[Any]]] = []
            flat_act_list: list[int] = []
            flat_lp_list: list[float] = []
            flat_adv_list: list[NDArray[np.float32]] = []
            flat_ret_c_list: list[NDArray[np.float32]] = []
            flat_ret_k_list: list[NDArray[np.float32]] = []
            flat_vc_list: list[float] = []
            flat_vk_list: list[float] = []

            for pos, k in enumerate(active_keys):
                adv_c, ret_c = _compute_gae_1d_np(
                    traj_rcoop[k],
                    traj_vc[k],
                    traj_done[k],
                    float(boot_vc_np[pos]),
                    seat_done[k],
                    cfg.gamma,
                    cfg.gae_lambda,
                )
                adv_k, ret_k = _compute_gae_1d_np(
                    traj_rcomp[k],
                    traj_vk[k],
                    traj_done[k],
                    float(boot_vk_np[pos]),
                    seat_done[k],
                    cfg.gamma,
                    cfg.gae_lambda,
                )
                flat_obs_list.extend(traj_obs[k])
                flat_act_list.extend(traj_act[k])
                flat_lp_list.extend(traj_lp[k])
                flat_adv_list.append(adv_c + adv_k)
                flat_ret_c_list.append(ret_c)
                flat_ret_k_list.append(ret_k)
                flat_vc_list.extend(traj_vc[k])
                flat_vk_list.extend(traj_vk[k])

            b_obs = obs_numpy_to_torch(AsyncNodeVecEnv.stack_obs(flat_obs_list), device)
            b_actions = torch.as_tensor(flat_act_list, dtype=torch.long, device=device)
            b_logprobs = torch.as_tensor(flat_lp_list, dtype=torch.float32, device=device)
            b_advantages = torch.as_tensor(
                np.concatenate(flat_adv_list), dtype=torch.float32, device=device
            )
            b_ret_coop = torch.as_tensor(
                np.concatenate(flat_ret_c_list), dtype=torch.float32, device=device
            )
            b_ret_comp = torch.as_tensor(
                np.concatenate(flat_ret_k_list), dtype=torch.float32, device=device
            )
            b_v_coop = torch.as_tensor(flat_vc_list, dtype=torch.float32, device=device)
            b_v_comp = torch.as_tensor(flat_vk_list, dtype=torch.float32, device=device)

            t_update_start = time.perf_counter()
            rollout_s = t_update_start - t_rollout_start
            n_samples = int(b_actions.shape[0])
            mb_size = min(cfg.minibatch_size, n_samples)
            last_pg_t = torch.zeros((), device=device, dtype=torch.float32)
            last_vf_t = torch.zeros((), device=device, dtype=torch.float32)
            last_ent_t = torch.zeros((), device=device, dtype=torch.float32)
            last_kl_t = torch.zeros((), device=device, dtype=torch.float32)
            last_approx_kl_t = torch.zeros((), device=device, dtype=torch.float32)
            last_clipfrac_t = torch.zeros((), device=device, dtype=torch.float32)
            epochs_ran = 0

            model.train()
            for _ in range(cfg.update_epochs):
                epochs_ran += 1
                epoch_kl_sum = torch.zeros((), device=device, dtype=torch.float32)
                epoch_cf_sum = torch.zeros((), device=device, dtype=torch.float32)
                epoch_mbs = 0
                perm = torch.randperm(n_samples, device=device)
                for start in range(0, n_samples, mb_size):
                    mb_inds = perm[start : start + mb_size]
                    mb_obs = {k: b_obs[k].index_select(0, mb_inds) for k in obs_keys}
                    mb_actions = b_actions.index_select(0, mb_inds)
                    mb_old_logp = b_logprobs.index_select(0, mb_inds)
                    mb_adv = b_advantages.index_select(0, mb_inds)
                    mb_ret_c = b_ret_coop.index_select(0, mb_inds)
                    mb_ret_k = b_ret_comp.index_select(0, mb_inds)
                    mb_vc_old = b_v_coop.index_select(0, mb_inds)
                    mb_vk_old = b_v_comp.index_select(0, mb_inds)
                    with _autocast():
                        masked_logits, new_vc, new_vk, moe_aux = model(mb_obs, detailed=True)
                        dist_cat = Categorical(logits=masked_logits, validate_args=False)
                        new_logprob = dist_cat.log_prob(mb_actions)  # type: ignore[no-untyped-call]
                        entropy = dist_cat.entropy()  # type: ignore[no-untyped-call]

                        log_ratio = new_logprob - mb_old_logp
                        ratio = log_ratio.exp()
                        with torch.no_grad():
                            mb_approx_kl = ((ratio - 1.0) - log_ratio).mean()
                            mb_clipfrac = ((ratio - 1.0).abs() > cfg.clip_coef).float().mean()
                            epoch_kl_sum = epoch_kl_sum + mb_approx_kl.float()
                            epoch_cf_sum = epoch_cf_sum + mb_clipfrac.float()
                            epoch_mbs += 1

                        mb_adv = (mb_adv - mb_adv.mean()) / (mb_adv.std() + 1e-8)
                        pg_loss = torch.max(
                            -mb_adv * ratio,
                            -mb_adv * torch.clamp(ratio, 1.0 - cfg.clip_coef, 1.0 + cfg.clip_coef),
                        ).mean()

                        vc_clipped = mb_vc_old + torch.clamp(
                            new_vc - mb_vc_old, -cfg.clip_coef, cfg.clip_coef
                        )
                        v_loss_coop = (
                            0.5
                            * torch.max(
                                (new_vc - mb_ret_c) ** 2,
                                (vc_clipped - mb_ret_c) ** 2,
                            ).mean()
                        )
                        vk_clipped = mb_vk_old + torch.clamp(
                            new_vk - mb_vk_old, -cfg.clip_coef, cfg.clip_coef
                        )
                        v_loss_comp = (
                            0.5
                            * torch.max(
                                (new_vk - mb_ret_k) ** 2,
                                (vk_clipped - mb_ret_k) ** 2,
                            ).mean()
                        )
                        v_loss = v_loss_coop + v_loss_comp
                        entropy_loss = entropy.mean()

                        kl_anchor = masked_logits.new_zeros((), dtype=torch.float32)
                        if anchor_model is not None and kl_coef_now > 0.0:
                            with torch.no_grad():
                                anc_logits, _ = anchor_model(mb_obs)
                            p_anc = fn.softmax(anc_logits.float(), dim=-1)
                            log_p_anc = fn.log_softmax(anc_logits.float(), dim=-1)
                            log_p_cur = fn.log_softmax(masked_logits.float(), dim=-1)
                            kl_anchor = (p_anc * (log_p_anc - log_p_cur)).sum(dim=-1).mean()

                        loss = (
                            pg_loss
                            - ent_coef_now * entropy_loss
                            + cfg.vf_coef * v_loss
                            + cfg.moe_aux_coef * moe_aux
                            + kl_coef_now * kl_anchor
                        )

                    optimizer.zero_grad(set_to_none=True)
                    loss.backward()
                    nn.utils.clip_grad_norm_(model.parameters(), cfg.max_grad_norm)
                    optimizer.step()

                    last_pg_t = pg_loss.detach()
                    last_vf_t = v_loss.detach()
                    last_ent_t = entropy_loss.detach()
                    last_kl_t = kl_anchor.detach()

                epoch_kl_t = epoch_kl_sum / max(1, epoch_mbs)
                last_approx_kl_t = epoch_kl_t
                last_clipfrac_t = epoch_cf_sum / max(1, epoch_mbs)
                if cfg.target_kl > 0.0:
                    kl_check = epoch_kl_t.detach().clone()
                    if use_ddp and dist.is_initialized():
                        dist.all_reduce(kl_check, op=dist.ReduceOp.MAX)
                    if float(kl_check.item()) > cfg.target_kl:
                        break

            update_s = time.perf_counter() - t_update_start
            stats_host = (
                torch.stack(
                    [
                        last_pg_t,
                        last_vf_t,
                        last_ent_t,
                        last_kl_t,
                        last_approx_kl_t,
                        last_clipfrac_t,
                    ]
                )
                .float()
                .cpu()
                .tolist()
            )
            pg_loss_val = float(stats_host[0])
            v_loss_val = float(stats_host[1])
            ent_val = float(stats_host[2])
            kl_val = float(stats_host[3])
            approx_kl_val = float(stats_host[4])
            clipfrac_val = float(stats_host[5])

            updates_done = update

            if rank == 0:
                elapsed = max(1e-6, time.perf_counter() - started)
                sps = global_step / elapsed

                def _recent(bucket: str, key: str, scale: float = 100.0) -> float:
                    vals = stats[bucket][key]
                    return float(np.mean(vals[-40:])) * scale if vals else 0.0

                sp_win = _recent("selfplay", "wins")
                lg_win = _recent("league", "wins")
                lg_sh = _recent("league", "shares")
                bt_win = _recent("bot", "wins")
                bt_sh = _recent("bot", "shares")
                ult_win = _recent("ultimate", "wins")
                ult_sh = _recent("ultimate", "shares")
                ult_rds = _recent("ultimate", "rounds", scale=1.0)

                print(
                    f"[selfplay {update}/{num_updates}] step={global_step} sps={sps:.1f} "
                    f"pool={pool.size} eps={episodes_completed} | "
                    f"sp_win={sp_win:.1f}% lg_win={lg_win:.1f}% lg_sh={lg_sh:.1f}% "
                    f"bot_win={bt_win:.1f}% bot_sh={bt_sh:.1f}% | "
                    f"ult_r={ult_rds:.2f} ult_win={ult_win:.1f}% ult_sh={ult_sh:.1f}% | "
                    f"lr={lr_now:.2e} akl={approx_kl_val:.4f} clip={clipfrac_val * 100:.1f}% "
                    f"ep={epochs_ran}/{cfg.update_epochs} pg={pg_loss_val:.4f} "
                    f"vf={v_loss_val:.4f} ent={ent_val:.3f} kl_anc={kl_val:.4f}"
                )

                if writer is not None:
                    writer.add_scalar("perf/sps", sps, global_step)
                    writer.add_scalar("perf/rollout_s", rollout_s, global_step)
                    writer.add_scalar("perf/update_s", update_s, global_step)
                    writer.add_scalar("league/pool_size", pool.size, global_step)
                    writer.add_scalar("optim/lr", lr_now, global_step)
                    writer.add_scalar("optim/ent_coef", ent_coef_now, global_step)
                    writer.add_scalar("optim/kl_anchor_coef", kl_coef_now, global_step)
                    writer.add_scalar("loss/policy", pg_loss_val, global_step)
                    writer.add_scalar("loss/value_dual", v_loss_val, global_step)
                    writer.add_scalar("loss/entropy", ent_val, global_step)
                    writer.add_scalar("loss/kl_anchor", kl_val, global_step)
                    writer.add_scalar("loss/approx_kl", approx_kl_val, global_step)
                    writer.add_scalar("loss/clipfrac", clipfrac_val, global_step)
                    for b_name in ("selfplay", "league", "bot", "ultimate"):
                        if stats[b_name]["wins"]:
                            writer.add_scalar(
                                f"selfplay_{b_name}/win_rate_pct",
                                _recent(b_name, "wins"),
                                global_step,
                            )
                            writer.add_scalar(
                                f"selfplay_{b_name}/boss_share_pct",
                                _recent(b_name, "shares"),
                                global_step,
                            )
                            writer.add_scalar(
                                f"selfplay_{b_name}/mvp_rate_pct",
                                _recent(b_name, "mvps"),
                                global_step,
                            )
                            writer.add_scalar(
                                f"selfplay_{b_name}/mean_rounds",
                                _recent(b_name, "rounds", scale=1.0),
                                global_step,
                            )

                score_now = ult_win + 0.5 * ult_sh + 0.3 * lg_sh + 0.2 * bt_win + 1.0 * ult_rds
                if episodes_completed >= 20 and score_now > best_score:
                    best_score = score_now
                    _save_selfplay_checkpoint(
                        cfg.checkpoint_dir / "best.pt", policy, cfg, base_mode, global_step
                    )
                if len(stats["ultimate"]["wins"]) >= 20:
                    ult_score = ult_win + 0.5 * ult_sh + 1.5 * ult_rds
                    if ult_score > best_ultimate_score:
                        best_ultimate_score = ult_score
                        _save_selfplay_checkpoint(
                            cfg.checkpoint_dir / "best_ultimate.pt",
                            policy,
                            cfg,
                            base_mode,
                            global_step,
                        )
                if cfg.save_every_updates > 0 and update % cfg.save_every_updates == 0:
                    snap_path = own_snap_dir / f"step_{global_step}.pt"
                    _save_selfplay_checkpoint(snap_path, policy, cfg, base_mode, global_step)
                    prune_snapshots_on_disk(own_snap_dir, cfg.max_snapshots_on_disk)

        if rank == 0:
            ckpt_path = cfg.checkpoint_dir / "latest.pt"
            _save_selfplay_checkpoint(ckpt_path, policy, cfg, base_mode, global_step)
    finally:
        if writer is not None:
            writer.close()
        async_env.close()
        if use_ddp and dist.is_initialized():
            dist.destroy_process_group()

    elapsed = max(1e-6, time.perf_counter() - started)

    def _mean(bucket: str, key: str) -> float:
        vals = stats[bucket][key]
        return float(np.mean(vals)) if vals else 0.0

    return SelfPlaySummary(
        total_steps=global_step,
        updates=updates_done,
        episodes_completed=episodes_completed,
        selfplay_win_rate=_mean("selfplay", "wins"),
        league_win_rate=_mean("league", "wins"),
        league_boss_share=_mean("league", "shares"),
        bot_win_rate=_mean("bot", "wins"),
        bot_boss_share=_mean("bot", "shares"),
        ultimate_win_rate=_mean("ultimate", "wins"),
        ultimate_boss_share=_mean("ultimate", "shares"),
        steps_per_second=global_step / elapsed,
        league_pool_size=pool.size,
        checkpoint_path=ckpt_path,
    )


def main_selfplay(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        prog="ash-selfplay",
        description="Phase 2: 4-Seat Async League Self-Play DDP PPO Trainer.",
    )
    parser.add_argument("--game-version", default=DEFAULT_GAME_VERSION)
    parser.add_argument(
        "--difficulty", default="ultimate", choices=[d.value for d in DifficultyMode]
    )
    parser.add_argument(
        "--teammate-visibility",
        default="full",
        choices=[v.value for v in TeammateVisibility],
    )
    parser.add_argument(
        "--loadout-preset",
        default="default",
        choices=sorted(LOADOUT_PRESETS.keys()),
    )
    parser.add_argument(
        "--diy-preset",
        default="none",
        choices=sorted(DIY_PRESETS.keys()),
    )
    parser.add_argument(
        "--model-preset",
        default="large_120m",
        choices=[*sorted(MODEL_PRESETS.keys()), "custom"],
    )
    parser.add_argument("--resume", type=Path, default=None, help="Phase 1 best.pt to warm-start.")
    parser.add_argument(
        "--snapshot-dir",
        type=Path,
        default=None,
        help="Optional directory of Phase 1 historical snapshots/*.pt for League pool.",
    )
    parser.add_argument("--selfplay-prob", type=float, default=0.70)
    parser.add_argument("--league-prob", type=float, default=0.20)
    parser.add_argument("--bot-prob", type=float, default=0.10)
    parser.add_argument("--kl-anchor-coef", type=float, default=0.01)
    parser.add_argument("--kl-anchor-final", type=float, default=0.002)
    parser.add_argument("--ent-coef", type=float, default=0.008)
    parser.add_argument("--ent-coef-final", type=float, default=0.003)
    parser.add_argument("--target-kl", type=float, default=0.03)
    parser.add_argument("--no-multi-env", action="store_true")
    parser.add_argument("--no-bf16", action="store_true")
    parser.add_argument("--grad-checkpoint", action="store_true")
    parser.add_argument("--compile", action="store_true")
    parser.add_argument("--normal-fps", type=int, default=30)
    parser.add_argument("--boss-fps", type=int, default=20)
    parser.add_argument("--boss-jitter", action="store_true")
    parser.add_argument("--total-timesteps", type=int, default=10_000_000)
    parser.add_argument("--num-envs", type=int, default=14)
    parser.add_argument("--num-steps", type=int, default=256)
    parser.add_argument("--update-epochs", type=int, default=4)
    parser.add_argument("--minibatch-size", type=int, default=1024)
    parser.add_argument("--lr", type=float, default=3e-5)
    parser.add_argument("--gamma", type=float, default=0.995)
    parser.add_argument("--round-clear-bonus", type=float, default=0.16)
    parser.add_argument("--elimination-penalty", type=float, default=0.0)
    parser.add_argument("--defeat-boss-progress-weight", type=float, default=1.5)
    parser.add_argument("--victory-bonus", type=float, default=6.0)
    parser.add_argument("--boss-share-weight", type=float, default=4.0)
    parser.add_argument("--save-every-updates", type=int, default=100)
    parser.add_argument("--max-snapshots-on-disk", type=int, default=16)
    parser.add_argument("--max-league-pool", type=int, default=6)
    parser.add_argument("--deadline-hours", type=float, default=0.0)
    parser.add_argument("--seed", type=int, default=1042)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--tb-dir", type=Path, default=None)
    parser.add_argument("--checkpoint-dir", type=Path, default=Path("runs/selfplay_v3_1"))
    args = parser.parse_args(argv)

    mode = ModeConfig(
        game_version=args.game_version,
        difficulty=DifficultyMode(args.difficulty),
        match_format=MatchFormat.ALLIANCE,
        num_seats=4,
        teammate_strategies=("mixed",),
        teammate_visibility=TeammateVisibility(args.teammate_visibility),
        loadout_preset=args.loadout_preset,
        diy_preset=args.diy_preset,
        tick_rate=TickRateConfig(
            normal_fps=args.normal_fps,
            boss_fps=args.boss_fps,
            enable_boss_frame_drop_jitter=args.boss_jitter,
        ),
        reward=RewardConfig(
            round_clear_bonus=float(args.round_clear_bonus),
            round_clear_convex=True,
            perfect_round_bonus=0.0,
            lp_loss_penalty=0.0,
            elimination_penalty=float(args.elimination_penalty),
            defeat_boss_progress_weight=float(args.defeat_boss_progress_weight),
            victory_base_bonus=float(args.victory_bonus),
            adversarial_boss_share_weight=float(args.boss_share_weight),
            shaping_scale=0.0,
        ),
    )

    summary = train_league_selfplay(
        sp_cfg=SelfPlayConfig(
            total_timesteps=args.total_timesteps,
            num_envs=args.num_envs,
            num_steps=args.num_steps,
            learning_rate=args.lr,
            gamma=args.gamma,
            target_kl=args.target_kl,
            ent_coef=args.ent_coef,
            ent_coef_final=args.ent_coef_final,
            update_epochs=args.update_epochs,
            minibatch_size=args.minibatch_size,
            kl_anchor_coef=args.kl_anchor_coef,
            kl_anchor_coef_final=args.kl_anchor_final,
            selfplay_prob=args.selfplay_prob,
            league_prob=args.league_prob,
            bot_prob=args.bot_prob,
            enable_multi_env=not args.no_multi_env,
            model_preset=args.model_preset,
            use_bf16=not args.no_bf16,
            grad_checkpointing=args.grad_checkpoint,
            compile_model=args.compile,
            save_every_updates=args.save_every_updates,
            max_snapshots_on_disk=args.max_snapshots_on_disk,
            max_league_pool=args.max_league_pool,
            deadline_hours=args.deadline_hours,
            seed=args.seed,
            checkpoint_dir=args.checkpoint_dir,
            snapshot_dir=args.snapshot_dir,
            tb_log_dir=args.tb_dir,
            resume_from=args.resume,
            device=args.device,
        ),
        mode_cfg=mode,
    )
    print(f"Self-play training complete: {summary}")


if __name__ == "__main__":
    main_selfplay()
