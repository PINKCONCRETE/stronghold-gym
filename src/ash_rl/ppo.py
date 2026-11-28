"""CleanRL-inspired Masked PPO trainer with PyTorch DDP multi-GPU support (4060 & 4x B20Z)."""

from __future__ import annotations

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

from ash_core.config import ModeConfig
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
    ent_coef: float = 0.01
    max_grad_norm: float = 0.5
    update_epochs: int = 4
    minibatch_size: int = 64
    d_model: int = 128
    nhead: int = 4
    num_layers: int = 2
    seed: int = 42
    checkpoint_dir: Path = Path("runs/ppo_v3_1")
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


def train_masked_ppo(
    ppo_cfg: PPOConfig | None = None,
    mode_cfg: ModeConfig | None = None,
) -> TrainSummary:
    """Train StrongholdEntityPolicy with Masked PPO on ParallelNodeVecEnv."""
    cfg = ppo_cfg or PPOConfig()
    mode = mode_cfg or ModeConfig()

    device, rank, world_size, use_ddp = _resolve_device_and_ddp(cfg.device)
    seed = cfg.seed + rank * 10_000
    np.random.seed(seed)
    torch.manual_seed(seed)

    base_model = StrongholdEntityPolicy(
        d_model=cfg.d_model,
        nhead=cfg.nhead,
        num_layers=cfg.num_layers,
    ).to(device)
    if cfg.resume_from is not None and cfg.resume_from.exists():
        ckpt_payload = torch.load(cfg.resume_from, map_location=device, weights_only=False)
        base_model.load_state_dict(ckpt_payload["model_state_dict"])
    model: nn.Module = (
        DistributedDataParallel(
            base_model,
            device_ids=[device.index] if device.type == "cuda" else None,
        )
        if use_ddp
        else base_model
    )
    policy = base_model
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.learning_rate, eps=1e-5)

    vec_env = ParallelNodeVecEnv(
        num_envs=cfg.num_envs,
        mode=mode,
        base_seed=seed,
    )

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

    obs_keys = tuple(next_obs.keys())
    started = time.perf_counter()
    global_step = 0

    try:
        for update in range(1, num_updates + 1):
            frac = 1.0 - (update - 1.0) / max(1, num_updates)
            optimizer.param_groups[0]["lr"] = max(1e-6, frac * cfg.learning_rate)

            obs_buf: dict[str, torch.Tensor] = {
                k: torch.zeros((cfg.num_steps, *v.shape), dtype=v.dtype, device=device)
                for k, v in next_obs.items()
            }
            actions_buf = torch.zeros(
                (cfg.num_steps, cfg.num_envs), dtype=torch.long, device=device
            )
            logprobs_buf = torch.zeros((cfg.num_steps, cfg.num_envs), device=device)
            rewards_buf = torch.zeros((cfg.num_steps, cfg.num_envs), device=device)
            dones_buf = torch.zeros((cfg.num_steps, cfg.num_envs), device=device)
            values_buf = torch.zeros((cfg.num_steps, cfg.num_envs), device=device)

            for step in range(cfg.num_steps):
                global_step += cfg.num_envs * world_size
                for k in obs_keys:
                    obs_buf[k][step] = next_obs[k]
                dones_buf[step] = next_done

                with torch.no_grad():
                    action, logprob, _, value = policy.get_action_and_value(next_obs)
                actions_buf[step] = action
                logprobs_buf[step] = logprob
                values_buf[step] = value

                obs_np, rewards_np, terms_np, truncs_np, infos = vec_env.step(action.cpu().numpy())
                dones_np = np.logical_or(terms_np, truncs_np)
                ep_returns_running += rewards_np

                for idx, done_flag in enumerate(dones_np):
                    if done_flag:
                        completed_returns.append(float(ep_returns_running[idx]))
                        ep_returns_running[idx] = 0.0
                        fin: dict[str, Any] = infos[idx].get("final_info", infos[idx])
                        completed_rounds.append(int(fin.get("rounds_passed", 0)))
                        completed_wins.append(1 if fin.get("victory") else 0)
                        completed_shares.append(float(fin.get("boss_damage_share", 0.0)))
                        completed_mvps.append(1 if fin.get("is_boss_mvp") else 0)

                rewards_buf[step] = torch.as_tensor(rewards_np, device=device)
                next_obs = obs_numpy_to_torch(obs_np, device)
                next_done = torch.as_tensor(dones_np.astype(np.float32), device=device)

            # Compute GAE
            with torch.no_grad():
                _, next_value = policy.forward(next_obs)
                advantages = torch.zeros_like(rewards_buf)
                last_gae = torch.zeros(cfg.num_envs, device=device)
                for t in reversed(range(cfg.num_steps)):
                    if t == cfg.num_steps - 1:
                        next_non_terminal = 1.0 - next_done
                        next_vals = next_value
                    else:
                        next_non_terminal = 1.0 - dones_buf[t + 1]
                        next_vals = values_buf[t + 1]
                    delta = (
                        rewards_buf[t] + cfg.gamma * next_vals * next_non_terminal - values_buf[t]
                    )
                    last_gae = delta + cfg.gamma * cfg.gae_lambda * next_non_terminal * last_gae
                    advantages[t] = last_gae
                returns = advantages + values_buf

            b_obs = {k: obs_buf[k].reshape((-1, *obs_buf[k].shape[2:])) for k in obs_keys}
            b_actions = actions_buf.reshape(-1)
            b_logprobs = logprobs_buf.reshape(-1)
            b_advantages = advantages.reshape(-1)
            b_returns = returns.reshape(-1)
            b_values = values_buf.reshape(-1)

            mb_size = min(cfg.minibatch_size, batch_size)
            inds = np.arange(batch_size)
            pg_loss_val = 0.0
            v_loss_val = 0.0
            ent_val = 0.0

            for _ in range(cfg.update_epochs):
                np.random.shuffle(inds)
                for start in range(0, batch_size, mb_size):
                    mb_inds = inds[start : start + mb_size]
                    mb_obs = {k: b_obs[k][mb_inds] for k in obs_keys}
                    _, new_logprob, entropy, new_value = policy.get_action_and_value(
                        mb_obs, b_actions[mb_inds]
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

                    v_loss_unclipped = (new_value - b_returns[mb_inds]) ** 2
                    v_clipped = b_values[mb_inds] + torch.clamp(
                        new_value - b_values[mb_inds], -cfg.clip_coef, cfg.clip_coef
                    )
                    v_loss = (
                        0.5
                        * torch.max(v_loss_unclipped, (v_clipped - b_returns[mb_inds]) ** 2).mean()
                    )

                    entropy_loss = entropy.mean()
                    loss = pg_loss - cfg.ent_coef * entropy_loss + cfg.vf_coef * v_loss

                    optimizer.zero_grad()
                    loss.backward()  # type: ignore[no-untyped-call]
                    nn.utils.clip_grad_norm_(model.parameters(), cfg.max_grad_norm)
                    optimizer.step()

                    pg_loss_val = float(pg_loss.item())
                    v_loss_val = float(v_loss.item())
                    ent_val = float(entropy_loss.item())

            if rank == 0:
                elapsed = max(1e-6, time.perf_counter() - started)
                sps = global_step / elapsed
                mean_r = float(np.mean(completed_rounds[-20:])) if completed_rounds else 0.0
                win_r = float(np.mean(completed_wins[-20:])) * 100.0 if completed_wins else 0.0
                share_r = (
                    float(np.mean(completed_shares[-20:])) * 100.0 if completed_shares else 0.0
                )
                mvp_r = float(np.mean(completed_mvps[-20:])) * 100.0 if completed_mvps else 0.0
                print(
                    f"[update {update}/{num_updates}] step={global_step} sps={sps:.1f} "
                    f"eps={len(completed_returns)} mean_rounds={mean_r:.2f} "
                    f"win={win_r:.1f}% boss_share={share_r:.1f}% mvp={mvp_r:.1f}% "
                    f"pg={pg_loss_val:.4f} vf={v_loss_val:.4f} ent={ent_val:.3f}"
                )

        ckpt_path: Path | None = None
        if rank == 0:
            cfg.checkpoint_dir.mkdir(parents=True, exist_ok=True)
            ckpt_path = cfg.checkpoint_dir / "latest.pt"
            torch.save(
                {
                    "model_state_dict": policy.state_dict(),
                    "ppo_cfg": cfg.__dict__,
                    "mode_cfg": mode.model_dump(),
                    "global_step": global_step,
                },
                ckpt_path,
            )
    finally:
        vec_env.close()
        if use_ddp and dist.is_initialized():
            dist.destroy_process_group()

    elapsed = max(1e-6, time.perf_counter() - started)
    return TrainSummary(
        total_steps=global_step,
        updates=num_updates,
        episodes_completed=len(completed_returns),
        mean_ep_return=float(np.mean(completed_returns)) if completed_returns else 0.0,
        mean_rounds_passed=float(np.mean(completed_rounds)) if completed_rounds else 0.0,
        win_rate=float(np.mean(completed_wins)) if completed_wins else 0.0,
        mean_boss_share=float(np.mean(completed_shares)) if completed_shares else 0.0,
        mvp_rate=float(np.mean(completed_mvps)) if completed_mvps else 0.0,
        steps_per_second=global_step / elapsed,
        device_used=str(device),
        checkpoint_path=ckpt_path,
    )
