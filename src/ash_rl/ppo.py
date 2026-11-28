"""Scaling Masked PPO trainer (RTX 4060 -> 4x B20Z DDP) with BF16, Auto-Curriculum & Dual Critic."""

from __future__ import annotations

import contextlib
import os
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.distributed as dist
import torch.nn as nn
from torch.nn.parallel import DistributedDataParallel

from ash_core.config import (
    DEFAULT_CURRICULUM_STAGES,
    CurriculumStage,
    ModeConfig,
)
from ash_rl.models import StrongholdEntityPolicy, obs_numpy_to_torch
from ash_sim.rich_env import ParallelNodeVecEnv


@dataclass(frozen=True)
class PPOConfig:
    """Hyperparameters and distributed runtime config for Masked PPO."""

    total_timesteps: int = 50_000
    num_envs: int = 4
    num_steps: int = 64
    learning_rate: float = 3e-4
    gamma: float = 0.995
    gae_lambda: float = 0.95
    clip_coef: float = 0.2
    vf_coef: float = 0.5
    ent_coef: float = 0.015
    ent_coef_final: float = 0.003
    moe_aux_coef: float = 0.01
    max_grad_norm: float = 0.5
    update_epochs: int = 4
    minibatch_size: int = 64
    model_preset: str = "tiny_1m"
    d_model: int = 128
    nhead: int = 4
    num_layers: int = 2
    use_bf16: bool = True
    grad_checkpointing: bool = False
    enable_curriculum: bool = False
    curriculum_start_stage: int = 0
    shaping_anneal_frac: float = 0.35
    save_every_updates: int = 25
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
            "ppo_cfg": cfg.__dict__,
            "mode_cfg": mode.model_dump(),
            "global_step": global_step,
            "curriculum_stage_idx": stage_idx,
        },
        path,
    )


def train_masked_ppo(
    ppo_cfg: PPOConfig | None = None,
    mode_cfg: ModeConfig | None = None,
    curriculum_stages: tuple[CurriculumStage, ...] = DEFAULT_CURRICULUM_STAGES,
) -> TrainSummary:
    """Train StrongholdEntityPolicy with BF16 Dual-Critic Masked PPO & Auto-Curriculum."""
    cfg = ppo_cfg or PPOConfig()
    base_mode = mode_cfg or ModeConfig()

    device, rank, world_size, use_ddp = _resolve_device_and_ddp(cfg.device)
    seed = cfg.seed + rank * 10_000
    np.random.seed(seed)
    torch.manual_seed(seed)
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True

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
        ckpt_payload = torch.load(cfg.resume_from, map_location=device, weights_only=False)
        base_model.load_state_dict(ckpt_payload["model_state_dict"])

    model: nn.Module = (
        DistributedDataParallel(
            base_model,
            device_ids=[device.index] if device.type == "cuda" else None,
            find_unused_parameters=base_model.num_experts > 1,
        )
        if use_ddp
        else base_model
    )
    policy = base_model
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=cfg.learning_rate, eps=1e-5, weight_decay=0.01
    )

    stage_idx = max(0, min(len(curriculum_stages) - 1, cfg.curriculum_start_stage))
    active_mode = (
        _apply_stage(base_mode, curriculum_stages[stage_idx], base_mode.reward.shaping_scale)
        if cfg.enable_curriculum
        else base_mode
    )

    vec_env = ParallelNodeVecEnv(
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

    obs_np, _ = vec_env.reset()
    next_obs = obs_numpy_to_torch(obs_np, device)
    next_done = torch.zeros(cfg.num_envs, device=device)

    ep_returns_running = np.zeros(cfg.num_envs, dtype=np.float64)
    completed_returns: list[float] = []
    completed_rounds: list[int] = []
    completed_wins: list[int] = []
    completed_shares: list[float] = []
    completed_mvps: list[int] = []
    stage_wins: list[int] = []
    best_score = -1e9

    obs_keys = tuple(next_obs.keys())
    started = time.perf_counter()
    global_step = 0
    ckpt_path: Path | None = None

    def _autocast() -> Any:
        if bf16_active:
            return torch.autocast(device_type="cuda", dtype=torch.bfloat16)
        return contextlib.nullcontext()

    try:
        for update in range(1, num_updates + 1):
            progress = (update - 1.0) / max(1, num_updates)
            optimizer.param_groups[0]["lr"] = max(1e-6, (1.0 - progress) * cfg.learning_rate)
            ent_coef_now = cfg.ent_coef + (cfg.ent_coef_final - cfg.ent_coef) * progress

            # Anneal early shaping linearly to 0.0 so late RL is pure Victory + Boss Share MVP
            if cfg.shaping_anneal_frac > 0:
                shaping_now = max(0.0, 1.0 - progress / cfg.shaping_anneal_frac)
            else:
                shaping_now = 0.0
            shaping_now *= base_mode.reward.shaping_scale
            if cfg.enable_curriculum:
                active_mode = _apply_stage(base_mode, curriculum_stages[stage_idx], shaping_now)
            else:
                active_mode = base_mode.model_copy(
                    update={
                        "reward": base_mode.reward.model_copy(update={"shaping_scale": shaping_now})
                    }
                )
            vec_env.set_mode(active_mode)

            obs_buf: dict[str, torch.Tensor] = {
                k: torch.zeros((cfg.num_steps, *v.shape), dtype=v.dtype, device=device)
                for k, v in next_obs.items()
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

            policy.eval()
            for step in range(cfg.num_steps):
                global_step += cfg.num_envs * world_size
                for k in obs_keys:
                    obs_buf[k][step] = next_obs[k]
                dones_buf[step] = next_done

                with torch.no_grad(), _autocast():
                    action, logprob, _, v_coop, v_comp, _ = policy.get_action_and_detailed_values(
                        next_obs
                    )
                actions_buf[step] = action
                logprobs_buf[step] = logprob
                v_coop_buf[step] = v_coop
                v_comp_buf[step] = v_comp

                obs_np, rewards_np, terms_np, truncs_np, infos = vec_env.step(action.cpu().numpy())
                dones_np = np.logical_or(terms_np, truncs_np)
                ep_returns_running += rewards_np

                coop_step = np.empty(cfg.num_envs, dtype=np.float32)
                comp_step = np.empty(cfg.num_envs, dtype=np.float32)
                for idx, done_flag in enumerate(dones_np):
                    step_info: dict[str, Any] = (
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
                        completed_rounds.append(int(step_info.get("rounds_passed", 0)))
                        completed_wins.append(win_int)
                        stage_wins.append(win_int)
                        completed_shares.append(float(step_info.get("boss_damage_share", 0.0)))
                        completed_mvps.append(1 if step_info.get("is_boss_mvp") else 0)

                coop_rewards_buf[step] = torch.as_tensor(coop_step, device=device)
                comp_rewards_buf[step] = torch.as_tensor(comp_step, device=device)
                next_obs = obs_numpy_to_torch(obs_np, device)
                next_done = torch.as_tensor(dones_np.astype(np.float32), device=device)

            # Decoupled Dual-Head GAE
            with torch.no_grad(), _autocast():
                _, next_v_coop, next_v_comp, _ = policy.forward_detailed(next_obs)
            adv_coop, ret_coop = _compute_gae(
                coop_rewards_buf,
                v_coop_buf,
                dones_buf,
                next_v_coop,
                next_done,
                cfg.gamma,
                cfg.gae_lambda,
            )
            adv_comp, ret_comp = _compute_gae(
                comp_rewards_buf,
                v_comp_buf,
                dones_buf,
                next_v_comp,
                next_done,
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

            mb_size = min(cfg.minibatch_size, batch_size)
            inds = np.arange(batch_size)
            pg_loss_val = 0.0
            v_loss_val = 0.0
            ent_val = 0.0
            aux_val = 0.0

            policy.train()
            for _ in range(cfg.update_epochs):
                np.random.shuffle(inds)
                for start in range(0, batch_size, mb_size):
                    mb_inds = inds[start : start + mb_size]
                    mb_obs = {k: b_obs[k][mb_inds] for k in obs_keys}
                    with _autocast():
                        _, new_logprob, entropy, new_vc, new_vk, moe_aux = (
                            policy.get_action_and_detailed_values(mb_obs, b_actions[mb_inds])
                        )
                        log_ratio = new_logprob - b_logprobs[mb_inds]
                        ratio = log_ratio.exp()

                        mb_adv = b_advantages[mb_inds]
                        mb_adv = (mb_adv - mb_adv.mean()) / (mb_adv.std() + 1e-8)

                        pg_loss1 = -mb_adv * ratio
                        pg_loss2 = -mb_adv * torch.clamp(
                            ratio, 1.0 - cfg.clip_coef, 1.0 + cfg.clip_coef
                        )
                        pg_loss = torch.max(pg_loss1, pg_loss2).mean()

                        vc_unclipped = (new_vc - b_ret_coop[mb_inds]) ** 2
                        vc_clipped = b_v_coop[mb_inds] + torch.clamp(
                            new_vc - b_v_coop[mb_inds], -cfg.clip_coef, cfg.clip_coef
                        )
                        v_loss_coop = (
                            0.5
                            * torch.max(
                                vc_unclipped, (vc_clipped - b_ret_coop[mb_inds]) ** 2
                            ).mean()
                        )

                        vk_unclipped = (new_vk - b_ret_comp[mb_inds]) ** 2
                        vk_clipped = b_v_comp[mb_inds] + torch.clamp(
                            new_vk - b_v_comp[mb_inds], -cfg.clip_coef, cfg.clip_coef
                        )
                        v_loss_comp = (
                            0.5
                            * torch.max(
                                vk_unclipped, (vk_clipped - b_ret_comp[mb_inds]) ** 2
                            ).mean()
                        )

                        v_loss = v_loss_coop + v_loss_comp
                        entropy_loss = entropy.mean()
                        loss = (
                            pg_loss
                            - ent_coef_now * entropy_loss
                            + cfg.vf_coef * v_loss
                            + cfg.moe_aux_coef * moe_aux
                        )

                    optimizer.zero_grad()
                    loss.backward()  # type: ignore[no-untyped-call]
                    nn.utils.clip_grad_norm_(model.parameters(), cfg.max_grad_norm)
                    optimizer.step()

                    pg_loss_val = float(pg_loss.item())
                    v_loss_val = float(v_loss.item())
                    ent_val = float(entropy_loss.item())
                    aux_val = float(moe_aux.item())

            # Auto-Curriculum promotion synchronized across DDP ranks
            if cfg.enable_curriculum and stage_idx < len(curriculum_stages) - 1:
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
                stage_label = (
                    curriculum_stages[stage_idx].name
                    if cfg.enable_curriculum
                    else f"{active_mode.match_format.value}:{active_mode.difficulty.value}"
                )
                print(
                    f"[update {update}/{num_updates}] stage={stage_label} step={global_step} "
                    f"sps={sps:.1f} eps={len(completed_returns)} rounds={mean_r:.2f} "
                    f"win={win_r:.1f}% share={share_r:.1f}% mvp={mvp_r:.1f}% "
                    f"shaping={shaping_now:.2f} pg={pg_loss_val:.4f} vf={v_loss_val:.4f} "
                    f"ent={ent_val:.3f} aux={aux_val:.3f}"
                )
                if writer is not None:
                    writer.add_scalar("perf/sps", sps, global_step)
                    writer.add_scalar("game/mean_rounds", mean_r, global_step)
                    writer.add_scalar("game/win_rate_pct", win_r, global_step)
                    writer.add_scalar("game/boss_share_pct", share_r, global_step)
                    writer.add_scalar("game/mvp_rate_pct", mvp_r, global_step)
                    writer.add_scalar("curriculum/stage_idx", stage_idx, global_step)
                    writer.add_scalar("curriculum/shaping_scale", shaping_now, global_step)
                    writer.add_scalar("loss/policy", pg_loss_val, global_step)
                    writer.add_scalar("loss/value_dual", v_loss_val, global_step)
                    writer.add_scalar("loss/entropy", ent_val, global_step)
                    writer.add_scalar("loss/moe_aux", aux_val, global_step)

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
                    _save_checkpoint(
                        cfg.checkpoint_dir / "snapshots" / f"step_{global_step}.pt",
                        policy,
                        cfg,
                        active_mode,
                        global_step,
                        stage_idx,
                    )

        if rank == 0:
            ckpt_path = cfg.checkpoint_dir / "latest.pt"
            _save_checkpoint(ckpt_path, policy, cfg, active_mode, global_step, stage_idx)
    finally:
        if writer is not None:
            writer.close()
        vec_env.close()
        if use_ddp and dist.is_initialized():
            dist.destroy_process_group()

    elapsed = max(1e-6, time.perf_counter() - started)
    final_stage_name = (
        curriculum_stages[stage_idx].name
        if cfg.enable_curriculum
        else f"{active_mode.match_format.value}:{active_mode.difficulty.value}"
    )
    return TrainSummary(
        total_steps=global_step,
        updates=num_updates,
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
