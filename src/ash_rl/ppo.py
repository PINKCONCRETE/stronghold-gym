"""Scaling Masked PPO trainer (RTX 4060 -> 4x B20Z DDP) with Async VecEnv & Multi-Env."""

from __future__ import annotations

import contextlib
import copy
import os
import time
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
    DEFAULT_CURRICULUM_STAGES,
    DEFAULT_MULTI_ENV_PHASE1,
    DEFAULT_MULTI_ENV_PHASE2,
    CurriculumStage,
    ModeConfig,
    allocate_multi_env_modes,
)
from ash_rl.gpu_pipeline import (
    OverlappedRolloutCollector,
    PinnedObsStaging,
    compute_batched_gae_gpu,
)
from ash_rl.models import (
    StrongholdEntityPolicy,
    load_checkpoint_payload,
    obs_numpy_to_torch,
    portable_cfg_dict,
)
from ash_sim.rich_env import AsyncNodeVecEnv, ParallelNodeVecEnv


@dataclass(frozen=True)
class PPOConfig:
    """Hyperparameters and distributed runtime config for Masked PPO."""

    total_timesteps: int = 50_000
    num_envs: int = 4
    num_steps: int = 64
    learning_rate: float = 1e-4
    min_lr_ratio: float = 0.20
    gamma: float = 0.995
    gae_lambda: float = 0.95
    clip_coef: float = 0.2
    target_kl: float = 0.02
    vf_coef: float = 0.5
    ent_coef: float = 0.015
    ent_coef_final: float = 0.003
    moe_aux_coef: float = 0.01
    kl_anchor_coef: float = 0.0
    kl_anchor_min_ratio: float = 0.15
    critic_warmup_updates: int = 0
    max_grad_norm: float = 0.5
    update_epochs: int = 3
    minibatch_size: int = 64
    model_preset: str = "tiny_1m"
    d_model: int = 128
    nhead: int = 4
    num_layers: int = 2
    use_bf16: bool = True
    grad_checkpointing: bool = False
    compile_model: bool = False
    overlap_rollout: bool = False
    enable_curriculum: bool = False
    enable_multi_env: bool = False
    multi_env_phase2_frac: float = 0.40
    use_async_env: bool = True
    curriculum_start_stage: int = 0
    shaping_anneal_frac: float = 0.25
    deadline_hours: float = 0.0
    target_ultimate_win_rate: float = 0.0
    save_every_updates: int = 25
    max_snapshots_on_disk: int = 16
    seed: int = 42
    checkpoint_dir: Path = Path("runs/ppo_v3_1")
    tb_log_dir: Path | None = None
    resume_from: Path | None = None
    device: str = "auto"


@dataclass(frozen=True)
class TrainSummary:
    """Metrics returned at the end of a PPO training run."""

    total_steps: int
    updates: int
    episodes_completed: int
    mean_ep_return: float
    mean_rounds_passed: float
    win_rate: float
    mean_boss_share: float
    mvp_rate: float
    final_curriculum_stage: str
    param_count: int
    active_param_count: int
    steps_per_second: float
    device_used: str
    checkpoint_path: Path | None


def _resolve_device_and_ddp(requested: str) -> tuple[torch.device, int, int, bool]:
    """Detect optional torchrun DDP context and select CUDA/CPU device."""
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    use_ddp = world_size > 1

    if use_ddp and not dist.is_initialized():
        backend = "nccl" if torch.cuda.is_available() else "gloo"
        dist.init_process_group(backend=backend)

    if requested == "auto":
        if torch.cuda.is_available():
            device = torch.device(f"cuda:{local_rank}")
            torch.cuda.set_device(device)
        else:
            device = torch.device("cpu")
    else:
        device = torch.device(requested)

    rank = dist.get_rank() if use_ddp and dist.is_initialized() else 0
    return device, rank, world_size, use_ddp


def _apply_stage(base_mode: ModeConfig, stage: CurriculumStage, shaping_scale: float) -> ModeConfig:
    return base_mode.model_copy(
        update={
            "match_format": stage.match_format,
            "difficulty": stage.difficulty,
            "mode_id": stage.mode_id,
            "num_seats": stage.num_seats,
            "reward": base_mode.reward.model_copy(update={"shaping_scale": shaping_scale}),
        }
    )


def _compute_gae(
    rewards: torch.Tensor,
    values: torch.Tensor,
    dones: torch.Tensor,
    next_value: torch.Tensor,
    next_done: torch.Tensor,
    gamma: float,
    gae_lambda: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    num_steps = rewards.shape[0]
    advantages = torch.zeros_like(rewards)
    last_gae = torch.zeros(rewards.shape[1], device=rewards.device, dtype=rewards.dtype)
    for t in reversed(range(num_steps)):
        if t == num_steps - 1:
            next_non_terminal = 1.0 - next_done
            next_vals = next_value
        else:
            next_non_terminal = 1.0 - dones[t + 1]
            next_vals = values[t + 1]
        delta = rewards[t] + gamma * next_vals * next_non_terminal - values[t]
        last_gae = delta + gamma * gae_lambda * next_non_terminal * last_gae
        advantages[t] = last_gae
    return advantages, advantages + values


def _compute_gae_1d_np(
    rewards: list[float],
    values: list[float],
    dones: list[float],
    next_value: float,
    next_done: float,
    gamma: float,
    gae_lambda: float,
) -> tuple[NDArray[np.float32], NDArray[np.float32]]:
    n = len(rewards)
    adv = np.zeros(n, dtype=np.float32)
    vals = np.asarray(values, dtype=np.float32)
    last_gae = 0.0
    for t in range(n - 1, -1, -1):
        if t == n - 1:
            next_non_terminal = 1.0 - next_done
            next_val = next_value
        else:
            next_non_terminal = 1.0 - dones[t + 1]
            next_val = values[t + 1]
        delta = rewards[t] + gamma * next_val * next_non_terminal - values[t]
        last_gae = delta + gamma * gae_lambda * next_non_terminal * last_gae
        adv[t] = last_gae
    return adv, adv + vals


def _save_checkpoint(
    path: Path,
    policy: StrongholdEntityPolicy,
    cfg: PPOConfig,
    mode: ModeConfig,
    global_step: int,
    stage_idx: int,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model_state_dict": policy.state_dict(),
            "arch_cfg": policy.arch_config(),
            "ppo_cfg": portable_cfg_dict(cfg),
            "mode_cfg": mode.model_dump(),
            "global_step": global_step,
            "curriculum_stage_idx": stage_idx,
        },
        path,
    )


def _record_episode_buckets(
    bucket_stats: dict[str, dict[str, list[float]]],
    env_label: str,
    rounds_passed: int,
    win_int: int,
    boss_share: float,
    mvp_int: int,
) -> None:
    targets: list[str] = []
    if env_label == "alliance:ultimate":
        targets.extend(["ultimate", "alliance_all"])
    elif env_label.startswith("alliance"):
        targets.append("alliance_all")
    elif env_label == "solo:ultimate":
        targets.extend(["solo_ultimate", "solo_14"])
    elif env_label.startswith("solo:"):
        targets.append("solo_14")
    elif "solo_rapid" in env_label:
        targets.append("solo_rapid")
    for bucket in targets:
        st = bucket_stats[bucket]
        st["rounds"].append(float(rounds_passed))
        st["wins"].append(float(win_int))
        st["shares"].append(float(boss_share))
        st["mvps"].append(float(mvp_int))


def train_masked_ppo(
    ppo_cfg: PPOConfig | None = None,
    mode_cfg: ModeConfig | None = None,
    curriculum_stages: tuple[CurriculumStage, ...] = DEFAULT_CURRICULUM_STAGES,
) -> TrainSummary:
    """Train StrongholdEntityPolicy with BF16 Dual-Critic Masked PPO, Async VecEnv & Multi-Env."""
    cfg = ppo_cfg or PPOConfig()
    base_mode = mode_cfg or ModeConfig()

    device, rank, world_size, use_ddp = _resolve_device_and_ddp(cfg.device)
    seed = cfg.seed + rank * 10_000
    np.random.seed(seed)
    torch.manual_seed(seed)
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        torch.set_float32_matmul_precision("high")

    bf16_active = bool(cfg.use_bf16 and device.type == "cuda" and torch.cuda.is_bf16_supported())

    if cfg.model_preset and cfg.model_preset != "custom":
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

    if cfg.resume_from is not None and cfg.resume_from.exists():
        ckpt_payload = load_checkpoint_payload(cfg.resume_from, device)
        base_model.load_state_dict(ckpt_payload["model_state_dict"])

    anchor_model: StrongholdEntityPolicy | None = None
    if (
        (cfg.kl_anchor_coef > 0.0 or cfg.critic_warmup_updates > 0)
        and cfg.resume_from is not None
        and cfg.resume_from.exists()
    ):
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

    stage_idx = max(0, min(len(curriculum_stages) - 1, cfg.curriculum_start_stage))
    active_mode = (
        _apply_stage(base_mode, curriculum_stages[stage_idx], base_mode.reward.shaping_scale)
        if (cfg.enable_curriculum and not cfg.enable_multi_env)
        else base_mode
    )

    init_shaping = 0.0 if cfg.shaping_anneal_frac <= 0.0 else base_mode.reward.shaping_scale
    initial_multi_modes = (
        allocate_multi_env_modes(
            base_mode,
            cfg.num_envs,
            slices=(
                DEFAULT_MULTI_ENV_PHASE2
                if cfg.multi_env_phase2_frac <= 0.0
                else DEFAULT_MULTI_ENV_PHASE1
            ),
            rank=rank,
            world_size=world_size,
            shaping_scale=init_shaping,
        )
        if cfg.enable_multi_env
        else None
    )

    use_async = cfg.use_async_env or cfg.enable_multi_env
    async_env: AsyncNodeVecEnv | None = None
    sync_env: ParallelNodeVecEnv | None = None
    if use_async:
        async_env = AsyncNodeVecEnv(
            num_envs=cfg.num_envs,
            mode=active_mode,
            base_seed=seed,
            env_modes=initial_multi_modes,
            fast_obs=True,
        )
    else:
        sync_env = ParallelNodeVecEnv(
            num_envs=cfg.num_envs,
            mode=active_mode,
            base_seed=seed,
        )

    writer: Any = None
    if rank == 0 and cfg.tb_log_dir is not None:
        with contextlib.suppress(ImportError):
            from torch.utils.tensorboard import SummaryWriter

            cfg.tb_log_dir.mkdir(parents=True, exist_ok=True)
            writer = SummaryWriter(log_dir=str(cfg.tb_log_dir))

    batch_size = cfg.num_envs * cfg.num_steps
    num_updates = max(1, cfg.total_timesteps // (batch_size * world_size))

    cur_obs_list: list[dict[str, NDArray[Any]]] = []
    cur_done_list: list[float] = []
    next_obs_sync: dict[str, torch.Tensor] = {}
    next_done_sync = torch.zeros(cfg.num_envs, device=device)
    infer_staging: PinnedObsStaging | None = None
    rollout_staging: PinnedObsStaging | None = None
    collector: OverlappedRolloutCollector | None = None

    if async_env is not None:
        cur_obs_list, _ = async_env.reset_all()
        cur_done_list = [0.0 for _ in range(cfg.num_envs)]
        obs_keys = tuple(cur_obs_list[0].keys())
        if cfg.overlap_rollout:
            collector = OverlappedRolloutCollector(
                async_env=async_env,
                base_model=base_model,
                initial_obs_list=cur_obs_list,
                device=device,
                batch_size=batch_size,
                gamma=cfg.gamma,
                gae_lambda=cfg.gae_lambda,
                use_bf16=bf16_active,
            )
            collector.submit_collect()
        else:
            pin_cuda = device.type == "cuda"
            infer_staging = PinnedObsStaging(cfg.num_envs, cur_obs_list[0], pin_memory=pin_cuda)
            rollout_staging = PinnedObsStaging(batch_size, cur_obs_list[0], pin_memory=pin_cuda)
    else:
        assert sync_env is not None
        obs_np, _ = sync_env.reset()
        next_obs_sync = obs_numpy_to_torch(obs_np, device)
        obs_keys = tuple(next_obs_sync.keys())

    ep_returns_running = np.zeros(cfg.num_envs, dtype=np.float64)
    completed_returns: list[float] = []
    completed_rounds: list[int] = []
    completed_wins: list[int] = []
    completed_shares: list[float] = []
    completed_mvps: list[int] = []
    stage_wins: list[int] = []
    bucket_stats: dict[str, dict[str, list[float]]] = {
        b: {"rounds": [], "wins": [], "shares": [], "mvps": []}
        for b in ("ultimate", "alliance_all", "solo_ultimate", "solo_14", "solo_rapid")
    }
    best_score = -1e9
    best_ult_score = -1e9
    updates_completed = 0

    started = time.perf_counter()
    global_step = 0
    ckpt_path: Path | None = None
    multi_phase = 1

    def _autocast() -> Any:
        if bf16_active:
            return torch.autocast(device_type="cuda", dtype=torch.bfloat16)
        return contextlib.nullcontext()

    try:
        for update in range(1, num_updates + 1):
            updates_completed = update
            progress = (update - 1.0) / max(1, num_updates)
            min_lr = max(1e-6, cfg.learning_rate * max(0.0, min(1.0, cfg.min_lr_ratio)))
            lr_now = max(min_lr, (1.0 - progress) * cfg.learning_rate)
            optimizer.param_groups[0]["lr"] = lr_now
            ent_coef_now = cfg.ent_coef + (cfg.ent_coef_final - cfg.ent_coef) * progress

            if cfg.shaping_anneal_frac > 0:
                shaping_now = max(0.0, 1.0 - progress / cfg.shaping_anneal_frac)
            else:
                shaping_now = 0.0
            shaping_now *= base_mode.reward.shaping_scale

            if cfg.enable_multi_env:
                assert async_env is not None
                multi_phase = 2 if progress >= cfg.multi_env_phase2_frac else 1
                slices = DEFAULT_MULTI_ENV_PHASE2 if multi_phase == 2 else DEFAULT_MULTI_ENV_PHASE1
                env_modes = allocate_multi_env_modes(
                    base_mode,
                    cfg.num_envs,
                    slices=slices,
                    rank=rank,
                    world_size=world_size,
                    shaping_scale=shaping_now,
                )
                if collector is None:
                    async_env.set_modes(env_modes)
                active_mode = base_mode.model_copy(
                    update={
                        "reward": base_mode.reward.model_copy(update={"shaping_scale": shaping_now})
                    }
                )
            else:
                env_modes = None
                if cfg.enable_curriculum:
                    active_mode = _apply_stage(base_mode, curriculum_stages[stage_idx], shaping_now)
                else:
                    active_mode = base_mode.model_copy(
                        update={
                            "reward": base_mode.reward.model_copy(
                                update={"shaping_scale": shaping_now}
                            )
                        }
                    )
                if async_env is not None and collector is None:
                    async_env.set_mode(active_mode)
                elif sync_env is not None:
                    sync_env.set_mode(active_mode)

            policy.eval()
            rollout_wall_s = 0.0

            if collector is not None:
                batch = collector.wait_batch()
                rollout_wall_s = batch.rollout_wall_s
                global_step += batch.steps_collected * world_size
                for ep in batch.episodes:
                    completed_returns.append(ep.ep_return)
                    completed_rounds.append(ep.rounds_passed)
                    completed_wins.append(ep.victory)
                    stage_wins.append(ep.victory)
                    completed_shares.append(ep.boss_damage_share)
                    completed_mvps.append(ep.is_boss_mvp)
                    _record_episode_buckets(
                        bucket_stats,
                        ep.env_label,
                        ep.rounds_passed,
                        ep.victory,
                        ep.boss_damage_share,
                        ep.is_boss_mvp,
                    )
                b_obs = batch.b_obs
                b_actions = batch.b_actions
                b_logprobs = batch.b_logprobs
                b_advantages = batch.b_advantages
                b_ret_coop = batch.b_ret_coop
                b_ret_comp = batch.b_ret_comp
                b_v_coop = batch.b_v_coop
                b_v_comp = batch.b_v_comp

                # Launch next rollout concurrently with GPU update (defer on update==1 when
                # torch.compile is enabled so Dynamo tracing completes without autocast lock clash).
                defer_next_collect = cfg.compile_model and update == 1
                if update < num_updates and not defer_next_collect:
                    if update > 1:
                        collector.sync_weights_from(base_model)
                    next_progress = float(update) / max(1, num_updates)
                    next_shaping = (
                        max(0.0, 1.0 - next_progress / cfg.shaping_anneal_frac)
                        if cfg.shaping_anneal_frac > 0
                        else 0.0
                    ) * base_mode.reward.shaping_scale
                    if cfg.enable_multi_env:
                        next_phase = 2 if next_progress >= cfg.multi_env_phase2_frac else 1
                        next_slices = (
                            DEFAULT_MULTI_ENV_PHASE2
                            if next_phase == 2
                            else DEFAULT_MULTI_ENV_PHASE1
                        )
                        next_env_modes = allocate_multi_env_modes(
                            base_mode,
                            cfg.num_envs,
                            slices=next_slices,
                            rank=rank,
                            world_size=world_size,
                            shaping_scale=next_shaping,
                        )
                        collector.set_env_modes(env_modes=next_env_modes)
                    else:
                        next_single = (
                            _apply_stage(base_mode, curriculum_stages[stage_idx], next_shaping)
                            if cfg.enable_curriculum
                            else base_mode.model_copy(
                                update={
                                    "reward": base_mode.reward.model_copy(
                                        update={"shaping_scale": next_shaping}
                                    )
                                }
                            )
                        )
                        collector.set_env_modes(single_mode=next_single)
                    collector.submit_collect()
            elif async_env is not None:
                assert infer_staging is not None and rollout_staging is not None
                t_roll = time.perf_counter()
                traj_obs: list[list[dict[str, NDArray[Any]]]] = [[] for _ in range(cfg.num_envs)]
                traj_act: list[list[int]] = [[] for _ in range(cfg.num_envs)]
                traj_logp: list[list[float]] = [[] for _ in range(cfg.num_envs)]
                traj_vc: list[list[float]] = [[] for _ in range(cfg.num_envs)]
                traj_vk: list[list[float]] = [[] for _ in range(cfg.num_envs)]
                traj_rcoop: list[list[float]] = [[] for _ in range(cfg.num_envs)]
                traj_rcomp: list[list[float]] = [[] for _ in range(cfg.num_envs)]
                traj_done: list[list[float]] = [[] for _ in range(cfg.num_envs)]

                submitted = 0
                init_count = min(cfg.num_envs, batch_size)
                init_ids = list(range(init_count))
                init_obs_t = infer_staging.stage_to_device(
                    [cur_obs_list[i] for i in init_ids], device
                )
                with torch.no_grad(), _autocast():
                    act_t, lp_t, _, vc_t, vk_t, _ = policy.get_action_and_detailed_values(
                        init_obs_t
                    )
                act_np = act_t.cpu().numpy()
                lp_np = lp_t.float().cpu().numpy()
                vc_np = vc_t.float().cpu().numpy()
                vk_np = vk_t.float().cpu().numpy()
                for pos, env_i in enumerate(init_ids):
                    traj_obs[env_i].append(cur_obs_list[env_i])
                    traj_act[env_i].append(int(act_np[pos]))
                    traj_logp[env_i].append(float(lp_np[pos]))
                    traj_vc[env_i].append(float(vc_np[pos]))
                    traj_vk[env_i].append(float(vk_np[pos]))
                    traj_done[env_i].append(cur_done_list[env_i])
                async_env.submit_actions(init_ids, act_np)
                submitted += init_count

                target_coalesce = max(1, cfg.num_envs // 3)
                while async_env.pending_count > 0:
                    drain = submitted >= batch_size
                    ready_ids, next_obs_items, rewards_np, dones_np, infos = async_env.recv_ready(
                        target_batch=target_coalesce,
                        wait_all=drain,
                    )
                    global_step += len(ready_ids) * world_size
                    for pos, env_i in enumerate(ready_ids):
                        done_flag = bool(dones_np[pos])
                        step_info: dict[str, Any] = (
                            infos[pos].get("final_info", infos[pos]) if done_flag else infos[pos]
                        )
                        c_r = float(step_info.get("coop_reward", rewards_np[pos]))
                        k_r = float(step_info.get("comp_reward", 0.0))
                        traj_rcoop[env_i].append(c_r)
                        traj_rcomp[env_i].append(k_r)
                        ep_returns_running[env_i] += float(rewards_np[pos])
                        if done_flag:
                            completed_returns.append(float(ep_returns_running[env_i]))
                            ep_returns_running[env_i] = 0.0
                            win_int = 1 if step_info.get("victory") else 0
                            rounds_p = int(step_info.get("rounds_passed", 0))
                            share_v = float(step_info.get("boss_damage_share", 0.0))
                            mvp_int = 1 if step_info.get("is_boss_mvp") else 0
                            completed_rounds.append(rounds_p)
                            completed_wins.append(win_int)
                            stage_wins.append(win_int)
                            completed_shares.append(share_v)
                            completed_mvps.append(mvp_int)
                            _record_episode_buckets(
                                bucket_stats,
                                str(step_info.get("env_label", "")),
                                rounds_p,
                                win_int,
                                share_v,
                                mvp_int,
                            )
                        cur_obs_list[env_i] = next_obs_items[pos]
                        cur_done_list[env_i] = 1.0 if done_flag else 0.0

                    remaining = batch_size - submitted
                    if remaining > 0 and ready_ids:
                        dispatch_ids = ready_ids[:remaining]
                        disp_obs_t = infer_staging.stage_to_device(
                            [cur_obs_list[i] for i in dispatch_ids], device
                        )
                        with torch.no_grad(), _autocast():
                            act_t, lp_t, _, vc_t, vk_t, _ = policy.get_action_and_detailed_values(
                                disp_obs_t
                            )
                        act_np = act_t.cpu().numpy()
                        lp_np = lp_t.float().cpu().numpy()
                        vc_np = vc_t.float().cpu().numpy()
                        vk_np = vk_t.float().cpu().numpy()
                        for pos, env_i in enumerate(dispatch_ids):
                            traj_obs[env_i].append(cur_obs_list[env_i])
                            traj_act[env_i].append(int(act_np[pos]))
                            traj_logp[env_i].append(float(lp_np[pos]))
                            traj_vc[env_i].append(float(vc_np[pos]))
                            traj_vk[env_i].append(float(vk_np[pos]))
                            traj_done[env_i].append(cur_done_list[env_i])
                        async_env.submit_actions(dispatch_ids, act_np)
                        submitted += len(dispatch_ids)

                # Bootstrap value per worker and compute batched decoupled GAE on GPU
                boot_obs_t = infer_staging.stage_to_device(cur_obs_list, device)
                with torch.no_grad(), _autocast():
                    _, boot_vc_t, boot_vk_t, _ = policy.forward_detailed(boot_obs_t)
                boot_vc_np = boot_vc_t.float().cpu().numpy()
                boot_vk_np = boot_vk_t.float().cpu().numpy()

                b_advantages, b_ret_coop, b_ret_comp, b_v_coop, b_v_comp = compute_batched_gae_gpu(
                    traj_rcoop,
                    traj_rcomp,
                    traj_vc,
                    traj_vk,
                    traj_done,
                    boot_vc_np,
                    boot_vk_np,
                    cur_done_list,
                    gamma=cfg.gamma,
                    gae_lambda=cfg.gae_lambda,
                    device=device,
                )

                flat_obs_list: list[dict[str, NDArray[Any]]] = []
                flat_act_list: list[int] = []
                flat_lp_list: list[float] = []
                for env_i in range(cfg.num_envs):
                    if not traj_rcoop[env_i]:
                        continue
                    flat_obs_list.extend(traj_obs[env_i])
                    flat_act_list.extend(traj_act[env_i])
                    flat_lp_list.extend(traj_logp[env_i])

                b_obs = rollout_staging.stage_to_device(flat_obs_list, device)
                b_actions = torch.as_tensor(flat_act_list, dtype=torch.long, device=device)
                b_logprobs = torch.as_tensor(flat_lp_list, dtype=torch.float32, device=device)
                rollout_wall_s = time.perf_counter() - t_roll
            else:
                assert sync_env is not None
                obs_buf: dict[str, torch.Tensor] = {
                    k: torch.zeros((cfg.num_steps, *v.shape), dtype=v.dtype, device=device)
                    for k, v in next_obs_sync.items()
                }
                actions_buf = torch.zeros(
                    (cfg.num_steps, cfg.num_envs), dtype=torch.long, device=device
                )
                logprobs_buf = torch.zeros((cfg.num_steps, cfg.num_envs), device=device)
                coop_rewards_buf = torch.zeros((cfg.num_steps, cfg.num_envs), device=device)
                comp_rewards_buf = torch.zeros((cfg.num_steps, cfg.num_envs), device=device)
                dones_buf = torch.zeros((cfg.num_steps, cfg.num_envs), device=device)
                v_coop_buf = torch.zeros((cfg.num_steps, cfg.num_envs), device=device)
                v_comp_buf = torch.zeros((cfg.num_steps, cfg.num_envs), device=device)

                for step in range(cfg.num_steps):
                    global_step += cfg.num_envs * world_size
                    for k in obs_keys:
                        obs_buf[k][step] = next_obs_sync[k]
                    dones_buf[step] = next_done_sync

                    with torch.no_grad(), _autocast():
                        action, logprob, _, v_coop, v_comp, _ = (
                            policy.get_action_and_detailed_values(next_obs_sync)
                        )
                    actions_buf[step] = action
                    logprobs_buf[step] = logprob
                    v_coop_buf[step] = v_coop
                    v_comp_buf[step] = v_comp

                    obs_np, rewards_np, terms_np, truncs_np, infos = sync_env.step(
                        action.cpu().numpy()
                    )
                    dones_np = np.logical_or(terms_np, truncs_np)
                    ep_returns_running += rewards_np

                    coop_step = np.empty(cfg.num_envs, dtype=np.float32)
                    comp_step = np.empty(cfg.num_envs, dtype=np.float32)
                    for idx, done_flag in enumerate(dones_np):
                        step_info = (
                            infos[idx].get("final_info", infos[idx]) if done_flag else infos[idx]
                        )
                        c_r = float(step_info.get("coop_reward", rewards_np[idx]))
                        k_r = float(step_info.get("comp_reward", 0.0))
                        coop_step[idx] = c_r
                        comp_step[idx] = k_r
                        if done_flag:
                            completed_returns.append(float(ep_returns_running[idx]))
                            ep_returns_running[idx] = 0.0
                            win_int = 1 if step_info.get("victory") else 0
                            rounds_p = int(step_info.get("rounds_passed", 0))
                            share_v = float(step_info.get("boss_damage_share", 0.0))
                            mvp_int = 1 if step_info.get("is_boss_mvp") else 0
                            completed_rounds.append(rounds_p)
                            completed_wins.append(win_int)
                            stage_wins.append(win_int)
                            completed_shares.append(share_v)
                            completed_mvps.append(mvp_int)

                    coop_rewards_buf[step] = torch.as_tensor(coop_step, device=device)
                    comp_rewards_buf[step] = torch.as_tensor(comp_step, device=device)
                    next_obs_sync = obs_numpy_to_torch(obs_np, device)
                    next_done_sync = torch.as_tensor(dones_np.astype(np.float32), device=device)

                with torch.no_grad(), _autocast():
                    _, next_v_coop, next_v_comp, _ = policy.forward_detailed(next_obs_sync)
                adv_coop, ret_coop = _compute_gae(
                    coop_rewards_buf,
                    v_coop_buf,
                    dones_buf,
                    next_v_coop,
                    next_done_sync,
                    cfg.gamma,
                    cfg.gae_lambda,
                )
                adv_comp, ret_comp = _compute_gae(
                    comp_rewards_buf,
                    v_comp_buf,
                    dones_buf,
                    next_v_comp,
                    next_done_sync,
                    cfg.gamma,
                    cfg.gae_lambda,
                )
                advantages = adv_coop + adv_comp

                b_obs = {k: obs_buf[k].reshape((-1, *obs_buf[k].shape[2:])) for k in obs_keys}
                b_actions = actions_buf.reshape(-1)
                b_logprobs = logprobs_buf.reshape(-1)
                b_advantages = advantages.reshape(-1)
                b_ret_coop = ret_coop.reshape(-1)
                b_ret_comp = ret_comp.reshape(-1)
                b_v_coop = v_coop_buf.reshape(-1)
                b_v_comp = v_comp_buf.reshape(-1)

            n_samples = int(b_actions.shape[0])
            mb_size = min(cfg.minibatch_size, n_samples)
            pg_loss_val = 0.0
            v_loss_val = 0.0
            ent_val = 0.0
            aux_val = 0.0
            approx_kl_val = 0.0
            clipfrac_val = 0.0
            epochs_run = 0

            in_critic_warmup = update <= cfg.critic_warmup_updates
            kl_anchor_now = cfg.kl_anchor_coef * (
                cfg.kl_anchor_min_ratio + (1.0 - cfg.kl_anchor_min_ratio) * (1.0 - progress)
            )
            kl_anchor_val = 0.0

            t_upd = time.perf_counter()
            model.train()
            for _ in range(cfg.update_epochs):
                epochs_run += 1
                epoch_kl_sum_t = torch.zeros((), device=device, dtype=torch.float32)
                epoch_clip_sum_t = torch.zeros((), device=device, dtype=torch.float32)
                last_pg_t = torch.zeros((), device=device, dtype=torch.float32)
                last_vf_t = torch.zeros((), device=device, dtype=torch.float32)
                last_ent_t = torch.zeros((), device=device, dtype=torch.float32)
                last_aux_t = torch.zeros((), device=device, dtype=torch.float32)
                last_anc_t = torch.zeros((), device=device, dtype=torch.float32)
                epoch_count = 0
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
                        # Route through DDP-wrapped `model.forward` so gradient hooks fire.
                        masked_logits, new_vc, new_vk, moe_aux = model(mb_obs, detailed=True)
                        dist_cat = Categorical(logits=masked_logits, validate_args=False)
                        new_logprob = dist_cat.log_prob(mb_actions)  # type: ignore[no-untyped-call]
                        entropy = dist_cat.entropy()  # type: ignore[no-untyped-call]

                        log_ratio = new_logprob - mb_old_logp
                        ratio = log_ratio.exp()

                        mb_adv = (mb_adv - mb_adv.mean()) / (mb_adv.std() + 1e-8)

                        pg_loss1 = -mb_adv * ratio
                        pg_loss2 = -mb_adv * torch.clamp(
                            ratio, 1.0 - cfg.clip_coef, 1.0 + cfg.clip_coef
                        )
                        pg_loss = torch.max(pg_loss1, pg_loss2).mean()

                        vc_unclipped = (new_vc - mb_ret_c) ** 2
                        vc_clipped = mb_vc_old + torch.clamp(
                            new_vc - mb_vc_old, -cfg.clip_coef, cfg.clip_coef
                        )
                        v_loss_coop = (
                            0.5 * torch.max(vc_unclipped, (vc_clipped - mb_ret_c) ** 2).mean()
                        )

                        vk_unclipped = (new_vk - mb_ret_k) ** 2
                        vk_clipped = mb_vk_old + torch.clamp(
                            new_vk - mb_vk_old, -cfg.clip_coef, cfg.clip_coef
                        )
                        v_loss_comp = (
                            0.5 * torch.max(vk_unclipped, (vk_clipped - mb_ret_k) ** 2).mean()
                        )

                        v_loss = v_loss_coop + v_loss_comp
                        entropy_loss = entropy.mean()

                        kl_anchor = masked_logits.new_zeros((), dtype=torch.float32)
                        anc_w = max(0.50, kl_anchor_now) if in_critic_warmup else kl_anchor_now
                        if anchor_model is not None and anc_w > 0.0:
                            with torch.no_grad():
                                anc_logits, _ = anchor_model(mb_obs)
                            p_anc = fn.softmax(anc_logits.float(), dim=-1)
                            log_p_anc = fn.log_softmax(anc_logits.float(), dim=-1)
                            log_p_cur = fn.log_softmax(masked_logits.float(), dim=-1)
                            kl_anchor = (p_anc * (log_p_anc - log_p_cur)).sum(dim=-1).mean()

                        if in_critic_warmup:
                            # Keep every actor/backbone parameter in DDP graph while calibrating
                            # critic heads without drifting away from the BC policy.
                            loss = (
                                0.0 * pg_loss
                                + cfg.vf_coef * v_loss
                                + anc_w * kl_anchor
                                + cfg.moe_aux_coef * moe_aux
                            )
                        else:
                            loss = (
                                pg_loss
                                - ent_coef_now * entropy_loss
                                + cfg.vf_coef * v_loss
                                + anc_w * kl_anchor
                                + cfg.moe_aux_coef * moe_aux
                            )

                    optimizer.zero_grad(set_to_none=True)
                    loss.backward()
                    nn.utils.clip_grad_norm_(model.parameters(), cfg.max_grad_norm)
                    optimizer.step()

                    with torch.no_grad():
                        mb_n = int(mb_inds.shape[0])
                        epoch_kl_sum_t += ((ratio - 1.0) - log_ratio).sum()
                        epoch_clip_sum_t += ((ratio - 1.0).abs() > cfg.clip_coef).float().sum()
                        epoch_count += mb_n
                        last_pg_t = pg_loss.detach()
                        last_vf_t = v_loss.detach()
                        last_ent_t = entropy_loss.detach()
                        last_aux_t = moe_aux.detach()
                        last_anc_t = kl_anchor.detach()

                # Single GPU->CPU sync per epoch (zero per-minibatch sync barriers)
                denom = float(max(1, epoch_count))
                kl_t = torch.stack([epoch_kl_sum_t / denom, epoch_clip_sum_t / denom])
                if use_ddp and dist.is_initialized():
                    dist.all_reduce(kl_t, op=dist.ReduceOp.AVG)
                stats_host = (
                    torch.stack(
                        [kl_t[0], kl_t[1], last_pg_t, last_vf_t, last_ent_t, last_aux_t, last_anc_t]
                    )
                    .float()
                    .cpu()
                    .tolist()
                )
                approx_kl_val = float(stats_host[0])
                clipfrac_val = float(stats_host[1])
                pg_loss_val = float(stats_host[2])
                v_loss_val = float(stats_host[3])
                ent_val = float(stats_host[4])
                aux_val = float(stats_host[5])
                kl_anchor_val = float(stats_host[6])
                if not in_critic_warmup and cfg.target_kl > 0.0 and approx_kl_val > cfg.target_kl:
                    break
            update_wall_s = time.perf_counter() - t_upd

            if collector is not None and cfg.compile_model and update == 1 and update < num_updates:
                # TorchDynamo compile completed cleanly on update 1; start overlapped rollouts now.
                collector.sync_weights_from(base_model)
                next_progress = float(update) / max(1, num_updates)
                next_shaping = (
                    max(0.0, 1.0 - next_progress / cfg.shaping_anneal_frac)
                    if cfg.shaping_anneal_frac > 0
                    else 0.0
                ) * base_mode.reward.shaping_scale
                if cfg.enable_multi_env:
                    next_phase = 2 if next_progress >= cfg.multi_env_phase2_frac else 1
                    next_slices = (
                        DEFAULT_MULTI_ENV_PHASE2
                        if next_phase == 2
                        else DEFAULT_MULTI_ENV_PHASE1
                    )
                    next_env_modes = allocate_multi_env_modes(
                        base_mode,
                        cfg.num_envs,
                        slices=next_slices,
                        rank=rank,
                        world_size=world_size,
                        shaping_scale=next_shaping,
                    )
                    collector.set_env_modes(env_modes=next_env_modes)
                else:
                    next_single = (
                        _apply_stage(base_mode, curriculum_stages[stage_idx], next_shaping)
                        if cfg.enable_curriculum
                        else base_mode.model_copy(
                            update={
                                "reward": base_mode.reward.model_copy(
                                    update={"shaping_scale": next_shaping}
                                )
                            }
                        )
                    )
                    collector.set_env_modes(single_mode=next_single)
                collector.submit_collect()

            if (
                cfg.enable_curriculum
                and not cfg.enable_multi_env
                and stage_idx < len(curriculum_stages) - 1
            ):
                cur_stage = curriculum_stages[stage_idx]
                promote_flag = 0
                if (
                    rank == 0
                    and len(stage_wins) >= cur_stage.min_episodes
                    and float(np.mean(stage_wins[-cur_stage.min_episodes :]))
                    >= cur_stage.promote_win_rate
                ):
                    promote_flag = 1
                if use_ddp and dist.is_initialized():
                    flag_t = torch.tensor([promote_flag], device=device, dtype=torch.int64)
                    dist.broadcast(flag_t, src=0)
                    promote_flag = int(flag_t.item())
                if promote_flag == 1:
                    stage_idx += 1
                    stage_wins.clear()
                    if rank == 0:
                        print(
                            f"[curriculum] Promoted to {curriculum_stages[stage_idx].name} "
                            f"at step={global_step}"
                        )

            if rank == 0:
                elapsed = max(1e-6, time.perf_counter() - started)
                sps = global_step / elapsed
                mean_r = float(np.mean(completed_rounds[-20:])) if completed_rounds else 0.0
                win_r = float(np.mean(completed_wins[-20:])) * 100.0 if completed_wins else 0.0
                share_r = (
                    float(np.mean(completed_shares[-20:])) * 100.0 if completed_shares else 0.0
                )
                mvp_r = float(np.mean(completed_mvps[-20:])) * 100.0 if completed_mvps else 0.0
                if cfg.enable_multi_env:
                    stage_label = f"multi_env_p{multi_phase}"
                elif cfg.enable_curriculum:
                    stage_label = curriculum_stages[stage_idx].name
                else:
                    stage_label = f"{active_mode.match_format.value}:{active_mode.difficulty.value}"

                ult_st = bucket_stats["ultimate"]
                ult_extra = ""
                u_win = 0.0
                u_share = 0.0
                u_r = 0.0
                if ult_st["wins"]:
                    u_win = float(np.mean(ult_st["wins"][-20:])) * 100.0
                    u_share = float(np.mean(ult_st["shares"][-20:])) * 100.0
                    u_r = float(np.mean(ult_st["rounds"][-20:]))
                    ult_extra = f" | ult_r={u_r:.2f} ult_win={u_win:.1f}% ult_share={u_share:.1f}%"

                print(
                    f"[update {update}/{num_updates}] stage={stage_label} step={global_step} "
                    f"sps={sps:.1f} eps={len(completed_returns)} rounds={mean_r:.2f} "
                    f"win={win_r:.1f}% share={share_r:.1f}% mvp={mvp_r:.1f}%"
                    f"{ult_extra} shaping={shaping_now:.2f} lr={lr_now:.2e} "
                    f"kl={approx_kl_val:.5f} clip={clipfrac_val * 100:.1f}% "
                    f"ep={epochs_run}/{cfg.update_epochs} pg={pg_loss_val:.4f} "
                    f"vf={v_loss_val:.4f} ent={ent_val:.3f} aux={aux_val:.3f}"
                )
                if writer is not None:
                    writer.add_scalar("perf/sps", sps, global_step)
                    writer.add_scalar("perf/rollout_s", rollout_wall_s, global_step)
                    writer.add_scalar("perf/update_s", update_wall_s, global_step)
                    writer.add_scalar("game/mean_rounds", mean_r, global_step)
                    writer.add_scalar("game/win_rate_pct", win_r, global_step)
                    writer.add_scalar("game/boss_share_pct", share_r, global_step)
                    writer.add_scalar("game/mvp_rate_pct", mvp_r, global_step)
                    writer.add_scalar("curriculum/stage_idx", stage_idx, global_step)
                    writer.add_scalar("curriculum/shaping_scale", shaping_now, global_step)
                    writer.add_scalar("loss/lr", lr_now, global_step)
                    writer.add_scalar("loss/approx_kl", approx_kl_val, global_step)
                    writer.add_scalar("loss/kl_anchor", kl_anchor_val, global_step)
                    writer.add_scalar("loss/clipfrac", clipfrac_val, global_step)
                    writer.add_scalar("loss/epochs_run", float(epochs_run), global_step)
                    writer.add_scalar("loss/policy", pg_loss_val, global_step)
                    writer.add_scalar("loss/value_dual", v_loss_val, global_step)
                    writer.add_scalar("loss/entropy", ent_val, global_step)
                    writer.add_scalar("loss/moe_aux", aux_val, global_step)
                    for b_name, st in bucket_stats.items():
                        if st["wins"]:
                            writer.add_scalar(
                                f"game_{b_name}/mean_rounds",
                                float(np.mean(st["rounds"][-20:])),
                                global_step,
                            )
                            writer.add_scalar(
                                f"game_{b_name}/win_rate_pct",
                                float(np.mean(st["wins"][-20:])) * 100.0,
                                global_step,
                            )
                            writer.add_scalar(
                                f"game_{b_name}/boss_share_pct",
                                float(np.mean(st["shares"][-20:])) * 100.0,
                                global_step,
                            )
                            writer.add_scalar(
                                f"game_{b_name}/mvp_rate_pct",
                                float(np.mean(st["mvps"][-20:])) * 100.0,
                                global_step,
                            )

                if len(ult_st["wins"]) >= 20:
                    ult_score_now = u_win + 0.5 * u_share + 0.5 * u_r
                    if ult_score_now > best_ult_score:
                        best_ult_score = ult_score_now
                        _save_checkpoint(
                            cfg.checkpoint_dir / "best_ultimate.pt",
                            policy,
                            cfg,
                            active_mode,
                            global_step,
                            stage_idx,
                        )

                if cfg.enable_multi_env and len(ult_st["wins"]) >= 20:
                    # Prioritize Alliance Ultimate once sufficient Ultimate samples exist so early
                    # solo_rapid scores cannot freeze best.pt across Phase 2.
                    score_now = 1000.0 + u_win + 0.5 * u_share + 0.5 * u_r
                else:
                    score_now = stage_idx * 100.0 + win_r + 0.5 * share_r + 0.5 * mean_r
                if completed_returns and score_now > best_score:
                    best_score = score_now
                    _save_checkpoint(
                        cfg.checkpoint_dir / "best.pt",
                        policy,
                        cfg,
                        active_mode,
                        global_step,
                        stage_idx,
                    )
                if cfg.save_every_updates > 0 and update % cfg.save_every_updates == 0:
                    snap_dir = cfg.checkpoint_dir / "snapshots"
                    _save_checkpoint(
                        snap_dir / f"step_{global_step}.pt",
                        policy,
                        cfg,
                        active_mode,
                        global_step,
                        stage_idx,
                    )
                    if cfg.max_snapshots_on_disk > 0 and snap_dir.exists():
                        snaps = sorted(
                            snap_dir.glob("*.pt"),
                            key=lambda p: (p.stat().st_mtime, p.name),
                        )
                        if len(snaps) > cfg.max_snapshots_on_disk:
                            keep = (
                                {snaps[0], *snaps[-(cfg.max_snapshots_on_disk - 1) :]}
                                if cfg.max_snapshots_on_disk > 1
                                else {snaps[-1]}
                            )
                            for p in snaps:
                                if p not in keep:
                                    with contextlib.suppress(OSError):
                                        p.unlink()

            stop_flag = 0
            if rank == 0:
                elapsed_h = (time.perf_counter() - started) / 3600.0
                if cfg.deadline_hours > 0.0 and elapsed_h >= cfg.deadline_hours:
                    stop_flag = 1
                    print(
                        f"[deadline] Reached {elapsed_h:.2f}h >= {cfg.deadline_hours:.2f}h "
                        f"at step={global_step}; stopping cleanly."
                    )
                elif (
                    cfg.target_ultimate_win_rate > 0.0
                    and len(bucket_stats["ultimate"]["wins"]) >= 20
                    and float(np.mean(bucket_stats["ultimate"]["wins"][-20:]))
                    >= cfg.target_ultimate_win_rate
                ):
                    stop_flag = 1
                    print(
                        f"[early-stop] Reached target ultimate win rate "
                        f"{float(np.mean(bucket_stats['ultimate']['wins'][-20:])) * 100:.1f}% "
                        f">= {cfg.target_ultimate_win_rate * 100:.1f}% at step={global_step}."
                    )
            if use_ddp and dist.is_initialized():
                stop_t = torch.tensor([stop_flag], device=device, dtype=torch.int64)
                dist.broadcast(stop_t, src=0)
                stop_flag = int(stop_t.item())
            if stop_flag == 1:
                break

        if rank == 0:
            ckpt_path = cfg.checkpoint_dir / "latest.pt"
            _save_checkpoint(ckpt_path, policy, cfg, active_mode, global_step, stage_idx)
    finally:
        if collector is not None:
            collector.close()
        if writer is not None:
            writer.close()
        if async_env is not None:
            async_env.close()
        if sync_env is not None:
            sync_env.close()
        if use_ddp and dist.is_initialized():
            dist.destroy_process_group()

    elapsed = max(1e-6, time.perf_counter() - started)
    if cfg.enable_multi_env:
        final_stage_name = f"multi_env_p{multi_phase}"
    elif cfg.enable_curriculum:
        final_stage_name = curriculum_stages[stage_idx].name
    else:
        final_stage_name = f"{active_mode.match_format.value}:{active_mode.difficulty.value}"
    return TrainSummary(
        total_steps=global_step,
        updates=updates_completed,
        episodes_completed=len(completed_returns),
        mean_ep_return=float(np.mean(completed_returns)) if completed_returns else 0.0,
        mean_rounds_passed=float(np.mean(completed_rounds)) if completed_rounds else 0.0,
        win_rate=float(np.mean(completed_wins)) if completed_wins else 0.0,
        mean_boss_share=float(np.mean(completed_shares)) if completed_shares else 0.0,
        mvp_rate=float(np.mean(completed_mvps)) if completed_mvps else 0.0,
        final_curriculum_stage=final_stage_name,
        param_count=policy.param_count(),
        active_param_count=policy.active_param_count(),
        steps_per_second=global_step / elapsed,
        device_used=str(device),
        checkpoint_path=ckpt_path,
    )
