"""High-throughput GPU rollout pipeline: pinned staging, batched GPU GAE, and overlapped actor.

Eliminates CPU/GPU serial bubbles during AsyncNodeVecEnv PPO training:
  1. ``PinnedObsStaging`` / ``PinnedRolloutBuffer`` reuse fixed pinned host tensors so per-step
     inference and full-batch H2D uploads never thrash ``cudaHostAlloc`` or ``np.stack``.
  2. ``compute_batched_gae_gpu`` computes decoupled ``(coop, comp)`` GAE across all variable-length
     async worker trajectories simultaneously on GPU in a single vectorized backward scan.
  3. ``OverlappedRolloutCollector`` runs Node.js env stepping + dedicated BF16 ``actor_stream``
     inference on a persistent background thread while the main thread executes DDP PPO updates,
     strictly bounding policy lag to <= 1 update with CUDA event synchronization.
"""

from __future__ import annotations

import contextlib
import copy
import queue
import threading
import time
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import torch
from numpy.typing import NDArray

from ash_core.config import ModeConfig
from ash_rl.models import StrongholdEntityPolicy
from ash_sim.rich_env import AsyncNodeVecEnv

_NP_TO_TORCH_DTYPE: dict[np.dtype[Any], torch.dtype] = {
    np.dtype(np.float32): torch.float32,
    np.dtype(np.float64): torch.float32,
    np.dtype(np.int64): torch.int64,
    np.dtype(np.int32): torch.int32,
    np.dtype(np.int8): torch.int8,
    np.dtype(np.uint8): torch.uint8,
    np.dtype(np.bool_): torch.bool,
}


def _obs_torch_dtype(arr: NDArray[Any]) -> torch.dtype:
    return _NP_TO_TORCH_DTYPE.get(arr.dtype, torch.float32)


class PinnedObsStaging:
    """Reusable pinned CPU staging buffer for zero-allocation obs batching and async H2D."""

    def __init__(
        self,
        capacity: int,
        sample_obs: dict[str, NDArray[Any]],
        *,
        pin_memory: bool = True,
    ) -> None:
        self.capacity = max(1, int(capacity))
        self.keys: tuple[str, ...] = tuple(sample_obs.keys())
        self._pin = bool(pin_memory and torch.cuda.is_available())
        self._tensors: dict[str, torch.Tensor] = {}
        self._np_views: dict[str, NDArray[Any]] = {}
        self._allocate(self.capacity, sample_obs)

    def _allocate(self, capacity: int, sample_obs: dict[str, NDArray[Any]]) -> None:
        self.capacity = capacity
        self._tensors.clear()
        self._np_views.clear()
        for k in self.keys:
            arr = sample_obs[k]
            dtype = _obs_torch_dtype(arr)
            t = torch.empty((capacity, *arr.shape), dtype=dtype, pin_memory=self._pin)
            self._tensors[k] = t
            self._np_views[k] = t.numpy()

    def ensure_capacity(self, needed: int, sample_obs: dict[str, NDArray[Any]]) -> None:
        if needed > self.capacity:
            self._allocate(max(needed, self.capacity * 2), sample_obs)

    def stage_to_device(
        self,
        obs_list: Sequence[dict[str, NDArray[Any]]],
        device: torch.device,
    ) -> dict[str, torch.Tensor]:
        """Copy ``obs_list`` into pre-allocated pinned slots and issue async H2D transfer."""
        n = len(obs_list)
        if n == 0:
            msg = "obs_list must be non-empty"
            raise ValueError(msg)
        self.ensure_capacity(n, obs_list[0])
        non_blocking = self._pin and device.type == "cuda"
        out: dict[str, torch.Tensor] = {}
        for k in self.keys:
            dst = self._np_views[k]
            for i in range(n):
                dst[i] = obs_list[i][k]
            out[k] = self._tensors[k][:n].to(device, non_blocking=non_blocking)
        return out


def compute_batched_gae_gpu(
    traj_rcoop: Sequence[Sequence[float]],
    traj_rcomp: Sequence[Sequence[float]],
    traj_vc: Sequence[Sequence[float]],
    traj_vk: Sequence[Sequence[float]],
    traj_done: Sequence[Sequence[float]],
    boot_vc: NDArray[np.floating[Any]],
    boot_vk: NDArray[np.floating[Any]],
    cur_done: Sequence[float],
    *,
    gamma: float,
    gae_lambda: float,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Vectorized decoupled ``(coop, comp)`` GAE on GPU across variable-length env trajectories.

    Returns flattened env-major tensors ``(advantages, ret_coop, ret_comp, v_coop, v_comp)`` on
    ``device`` matching the exact order of ``env 0 (0..L_0-1), env 1 (0..L_1-1), ...``.
    """
    n_envs = len(traj_rcoop)
    lengths = [len(r) for r in traj_rcoop]
    t_max = max(lengths, default=0)
    if t_max == 0:
        empty = torch.empty(0, dtype=torch.float32, device=device)
        return empty, empty, empty, empty, empty

    r_host = np.zeros((2, t_max, n_envs), dtype=np.float32)
    v_host = np.zeros((2, t_max, n_envs), dtype=np.float32)
    nv_host = np.zeros((2, t_max, n_envs), dtype=np.float32)
    nnt_host = np.zeros((t_max, n_envs), dtype=np.float32)
    valid_host = np.zeros((n_envs, t_max), dtype=np.bool_)

    for e in range(n_envs):
        length = lengths[e]
        if length <= 0:
            continue
        rc = np.asarray(traj_rcoop[e], dtype=np.float32)
        rk = np.asarray(traj_rcomp[e], dtype=np.float32)
        vc = np.asarray(traj_vc[e], dtype=np.float32)
        vk = np.asarray(traj_vk[e], dtype=np.float32)
        dn = np.asarray(traj_done[e], dtype=np.float32)

        r_host[0, :length, e] = rc
        r_host[1, :length, e] = rk
        v_host[0, :length, e] = vc
        v_host[1, :length, e] = vk
        if length > 1:
            nv_host[0, : length - 1, e] = vc[1:]
            nv_host[1, : length - 1, e] = vk[1:]
            nnt_host[: length - 1, e] = 1.0 - dn[1:]
        nv_host[0, length - 1, e] = float(boot_vc[e])
        nv_host[1, length - 1, e] = float(boot_vk[e])
        nnt_host[length - 1, e] = 1.0 - float(cur_done[e])
        valid_host[e, :length] = True

    pin = device.type == "cuda"
    if pin:
        r_t = torch.from_numpy(r_host).pin_memory().to(device, non_blocking=True)
        v_t = torch.from_numpy(v_host).pin_memory().to(device, non_blocking=True)
        nv_t = torch.from_numpy(nv_host).pin_memory().to(device, non_blocking=True)
        nnt_t = torch.from_numpy(nnt_host).pin_memory().to(device, non_blocking=True)
        valid_t = torch.from_numpy(valid_host).pin_memory().to(device, non_blocking=True)
    else:
        r_t = torch.from_numpy(r_host).to(device)
        v_t = torch.from_numpy(v_host).to(device)
        nv_t = torch.from_numpy(nv_host).to(device)
        nnt_t = torch.from_numpy(nnt_host).to(device)
        valid_t = torch.from_numpy(valid_host).to(device)

    deltas = r_t + gamma * nv_t * nnt_t.unsqueeze(0) - v_t
    decay = (gamma * gae_lambda) * nnt_t
    adv_t = torch.empty_like(deltas)
    last_gae = torch.zeros((2, n_envs), device=device, dtype=torch.float32)
    for t in range(t_max - 1, -1, -1):
        last_gae = deltas[:, t] + decay[t].unsqueeze(0) * last_gae
        adv_t[:, t] = last_gae
    ret_t = adv_t + v_t

    adv_c = adv_t[0].transpose(0, 1)[valid_t]
    adv_k = adv_t[1].transpose(0, 1)[valid_t]
    ret_c = ret_t[0].transpose(0, 1)[valid_t]
    ret_k = ret_t[1].transpose(0, 1)[valid_t]
    vc_flat = v_t[0].transpose(0, 1)[valid_t]
    vk_flat = v_t[1].transpose(0, 1)[valid_t]
    return adv_c + adv_k, ret_c, ret_k, vc_flat, vk_flat


@dataclass(frozen=True)
class CompletedEpisodeStats:
    """Per-episode metrics recorded on the rollout thread and aggregated on the main thread."""

    ep_return: float
    rounds_passed: int
    victory: int
    boss_damage_share: float
    is_boss_mvp: int
    env_label: str


@dataclass(frozen=True)
class RolloutBatch:
    """Completed GPU-resident rollout batch produced by ``OverlappedRolloutCollector``."""

    b_obs: dict[str, torch.Tensor]
    b_actions: torch.Tensor
    b_logprobs: torch.Tensor
    b_advantages: torch.Tensor
    b_ret_coop: torch.Tensor
    b_ret_comp: torch.Tensor
    b_v_coop: torch.Tensor
    b_v_comp: torch.Tensor
    steps_collected: int
    episodes: list[CompletedEpisodeStats]
    rollout_wall_s: float
    ready_event: Any = None


class OverlappedRolloutCollector:
    """Double-buffered background actor overlapping Node.js rollouts with GPU PPO updates.

    Concurrency contract (zero races, zero NCCL calls off main thread):
      - The background thread owns ``async_env``, ``actor_policy``, and ``actor_stream``.
      - ``sync_weights_from`` and ``async_env.set_mode(s)`` are called ONLY by the main thread
        between ``wait_batch()`` and the next ``submit_collect()`` when the worker is parked.
      - CUDA events fence weight D2D copies (default stream -> actor_stream) and completed batch
        uploads (actor_stream -> default stream) with zero CPU blocking stalls.
    """

    def __init__(
        self,
        *,
        async_env: AsyncNodeVecEnv,
        base_model: StrongholdEntityPolicy,
        initial_obs_list: list[dict[str, NDArray[Any]]],
        device: torch.device,
        batch_size: int,
        gamma: float,
        gae_lambda: float,
        use_bf16: bool,
    ) -> None:
        self._async_env = async_env
        self._num_envs = async_env.num_envs
        self._device = device
        self._batch_size = int(batch_size)
        self._gamma = float(gamma)
        self._gae_lambda = float(gae_lambda)
        self._use_bf16 = bool(use_bf16 and device.type == "cuda" and torch.cuda.is_bf16_supported())
        self._cur_obs_list = list(initial_obs_list)
        self._cur_done_list: list[float] = [0.0 for _ in range(self._num_envs)]
        self._ep_returns = np.zeros(self._num_envs, dtype=np.float64)

        self._actor_policy = copy.deepcopy(base_model).to(device)
        self._actor_policy.eval()
        for param in self._actor_policy.parameters():
            param.requires_grad_(False)
        if self._use_bf16:
            self._actor_policy = self._actor_policy.to(dtype=torch.bfloat16)

        self._use_cuda = device.type == "cuda"
        self._actor_stream: Any = (
            torch.cuda.Stream(device=device) if self._use_cuda else None  # type: ignore[no-untyped-call]
        )
        self._weights_ready_event: Any = (
            torch.cuda.Event() if self._use_cuda else None  # type: ignore[no-untyped-call]
        )
        self._has_pending_weight_event = False

        sample_obs = initial_obs_list[0]
        self._infer_staging = PinnedObsStaging(
            self._num_envs, sample_obs, pin_memory=self._use_cuda
        )
        # Double-buffered rollout staging so async H2D never collides across adjacent rollouts
        self._rollout_staging = (
            PinnedObsStaging(self._batch_size, sample_obs, pin_memory=self._use_cuda),
            PinnedObsStaging(self._batch_size, sample_obs, pin_memory=self._use_cuda),
        )
        self._slot = 0
        self._in_flight = False
        self._closed = False
        self._cancel_event = threading.Event()
        self._cmd_q: queue.Queue[int | None] = queue.Queue(maxsize=1)
        self._res_q: queue.Queue[RolloutBatch | BaseException] = queue.Queue(maxsize=1)
        self._thread = threading.Thread(
            target=self._worker_loop,
            name="ash-overlapped-actor",
            daemon=True,
        )
        self._thread.start()

    def sync_weights_from(self, base_model: StrongholdEntityPolicy) -> None:
        """Copy trained weights into the dedicated BF16 actor copy (call only while parked)."""
        if self._in_flight:
            msg = "Cannot sync actor weights while a rollout is in flight."
            raise RuntimeError(msg)
        with torch.no_grad():
            for p_dst, p_src in zip(
                self._actor_policy.parameters(), base_model.parameters(), strict=True
            ):
                p_dst.copy_(p_src, non_blocking=self._use_cuda)
        if self._use_cuda and self._weights_ready_event is not None:
            self._weights_ready_event.record(torch.cuda.current_stream(self._device))
            self._has_pending_weight_event = True

    def set_env_modes(
        self,
        *,
        env_modes: Sequence[tuple[str, ModeConfig]] | None = None,
        single_mode: ModeConfig | None = None,
    ) -> None:
        """Safely update worker modes/shaping while the actor thread is parked."""
        if self._in_flight:
            msg = "Cannot mutate env modes while a rollout is in flight."
            raise RuntimeError(msg)
        if env_modes is not None:
            self._async_env.set_modes(env_modes)
        elif single_mode is not None:
            self._async_env.set_mode(single_mode)

    def submit_collect(self) -> None:
        """Wake the background actor to collect the next rollout concurrently with GPU updates."""
        if self._closed:
            msg = "OverlappedRolloutCollector is closed."
            raise RuntimeError(msg)
        if self._in_flight:
            msg = "A rollout collection is already in flight."
            raise RuntimeError(msg)
        slot = self._slot
        self._slot = 1 - self._slot
        self._in_flight = True
        self._cmd_q.put(slot)

    def wait_batch(self) -> RolloutBatch:
        """Block until the in-flight rollout completes and fence GPU streams cleanly."""
        if not self._in_flight:
            msg = "No rollout collection in flight."
            raise RuntimeError(msg)
        result = self._res_q.get()
        self._in_flight = False
        if isinstance(result, BaseException):
            raise result
        if self._use_cuda:
            main_stream = torch.cuda.current_stream(self._device)
            if result.ready_event is not None:
                main_stream.wait_event(result.ready_event)
            # Mark cross-stream ownership so CUDA caching allocator never reuses actor-allocated
            # tensors on actor_stream while main_stream PPO kernels are still reading them.
            for t in result.b_obs.values():
                t.record_stream(main_stream)
            for t in (
                result.b_actions,
                result.b_logprobs,
                result.b_advantages,
                result.b_ret_coop,
                result.b_ret_comp,
                result.b_v_coop,
                result.b_v_comp,
            ):
                t.record_stream(main_stream)
        return result

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        self._cancel_event.set()
        if self._in_flight:
            with contextlib.suppress(BaseException):
                _ = self._res_q.get()
            self._in_flight = False
        with contextlib.suppress(queue.Full):
            self._cmd_q.put(None, timeout=1.0)
        self._thread.join(timeout=15.0)

    def _autocast(self) -> Any:
        if self._use_bf16:
            return torch.autocast(device_type="cuda", dtype=torch.bfloat16)
        return contextlib.nullcontext()

    def _worker_loop(self) -> None:
        while True:
            slot = self._cmd_q.get()
            if slot is None:
                return
            try:
                batch = self._collect_one(slot)
                self._res_q.put(batch)
            except BaseException as exc:
                self._res_q.put(exc)

    def _collect_one(self, slot: int) -> RolloutBatch:
        t0 = time.perf_counter()
        stream_ctx = (
            torch.cuda.stream(self._actor_stream)
            if (self._use_cuda and self._actor_stream is not None)
            else contextlib.nullcontext()
        )
        with stream_ctx, torch.inference_mode():
            if self._use_cuda and self._has_pending_weight_event:
                self._actor_stream.wait_event(self._weights_ready_event)
                self._has_pending_weight_event = False

            traj_obs: list[list[dict[str, NDArray[Any]]]] = [[] for _ in range(self._num_envs)]
            traj_act: list[list[int]] = [[] for _ in range(self._num_envs)]
            traj_logp: list[list[float]] = [[] for _ in range(self._num_envs)]
            traj_vc: list[list[float]] = [[] for _ in range(self._num_envs)]
            traj_vk: list[list[float]] = [[] for _ in range(self._num_envs)]
            traj_rcoop: list[list[float]] = [[] for _ in range(self._num_envs)]
            traj_rcomp: list[list[float]] = [[] for _ in range(self._num_envs)]
            traj_done: list[list[float]] = [[] for _ in range(self._num_envs)]
            episodes: list[CompletedEpisodeStats] = []

            submitted = 0
            steps_collected = 0
            init_count = min(self._num_envs, self._batch_size)
            init_ids = list(range(init_count))
            init_obs_t = self._infer_staging.stage_to_device(
                [self._cur_obs_list[i] for i in init_ids], self._device
            )
            with self._autocast():
                act_t, lp_t, _, vc_t, vk_t, _ = self._actor_policy.get_action_and_detailed_values(
                    init_obs_t
                )
            act_np = act_t.cpu().numpy()
            lp_np = lp_t.float().cpu().numpy()
            vc_np = vc_t.float().cpu().numpy()
            vk_np = vk_t.float().cpu().numpy()
            for pos, env_i in enumerate(init_ids):
                traj_obs[env_i].append(self._cur_obs_list[env_i])
                traj_act[env_i].append(int(act_np[pos]))
                traj_logp[env_i].append(float(lp_np[pos]))
                traj_vc[env_i].append(float(vc_np[pos]))
                traj_vk[env_i].append(float(vk_np[pos]))
                traj_done[env_i].append(self._cur_done_list[env_i])
            self._async_env.submit_actions(init_ids, act_np)
            submitted += init_count

            target_coalesce = max(1, self._num_envs // 3)
            while self._async_env.pending_count > 0:
                drain = submitted >= self._batch_size or self._cancel_event.is_set()
                ready_ids, next_obs_items, rewards_np, dones_np, infos = self._async_env.recv_ready(
                    target_batch=target_coalesce,
                    wait_all=drain,
                )
                steps_collected += len(ready_ids)
                for pos, env_i in enumerate(ready_ids):
                    done_flag = bool(dones_np[pos])
                    step_info: dict[str, Any] = (
                        infos[pos].get("final_info", infos[pos]) if done_flag else infos[pos]
                    )
                    c_r = float(step_info.get("coop_reward", rewards_np[pos]))
                    k_r = float(step_info.get("comp_reward", 0.0))
                    traj_rcoop[env_i].append(c_r)
                    traj_rcomp[env_i].append(k_r)
                    self._ep_returns[env_i] += float(rewards_np[pos])
                    if done_flag:
                        episodes.append(
                            CompletedEpisodeStats(
                                ep_return=float(self._ep_returns[env_i]),
                                rounds_passed=int(step_info.get("rounds_passed", 0)),
                                victory=1 if step_info.get("victory") else 0,
                                boss_damage_share=float(step_info.get("boss_damage_share", 0.0)),
                                is_boss_mvp=1 if step_info.get("is_boss_mvp") else 0,
                                env_label=str(step_info.get("env_label", "")),
                            )
                        )
                        self._ep_returns[env_i] = 0.0
                    self._cur_obs_list[env_i] = next_obs_items[pos]
                    self._cur_done_list[env_i] = 1.0 if done_flag else 0.0

                remaining = self._batch_size - submitted
                if remaining > 0 and ready_ids and not self._cancel_event.is_set():
                    dispatch_ids = ready_ids[:remaining]
                    disp_obs_t = self._infer_staging.stage_to_device(
                        [self._cur_obs_list[i] for i in dispatch_ids], self._device
                    )
                    with self._autocast():
                        act_t, lp_t, _, vc_t, vk_t, _ = (
                            self._actor_policy.get_action_and_detailed_values(disp_obs_t)
                        )
                    act_np = act_t.cpu().numpy()
                    lp_np = lp_t.float().cpu().numpy()
                    vc_np = vc_t.float().cpu().numpy()
                    vk_np = vk_t.float().cpu().numpy()
                    for pos, env_i in enumerate(dispatch_ids):
                        traj_obs[env_i].append(self._cur_obs_list[env_i])
                        traj_act[env_i].append(int(act_np[pos]))
                        traj_logp[env_i].append(float(lp_np[pos]))
                        traj_vc[env_i].append(float(vc_np[pos]))
                        traj_vk[env_i].append(float(vk_np[pos]))
                        traj_done[env_i].append(self._cur_done_list[env_i])
                    self._async_env.submit_actions(dispatch_ids, act_np)
                    submitted += len(dispatch_ids)

            boot_obs_t = self._infer_staging.stage_to_device(self._cur_obs_list, self._device)
            with self._autocast():
                _, boot_vc_t, boot_vk_t, _ = self._actor_policy.forward_detailed(boot_obs_t)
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
                self._cur_done_list,
                gamma=self._gamma,
                gae_lambda=self._gae_lambda,
                device=self._device,
            )

            flat_obs_list: list[dict[str, NDArray[Any]]] = []
            flat_act_list: list[int] = []
            flat_lp_list: list[float] = []
            for env_i in range(self._num_envs):
                if not traj_rcoop[env_i]:
                    continue
                flat_obs_list.extend(traj_obs[env_i])
                flat_act_list.extend(traj_act[env_i])
                flat_lp_list.extend(traj_logp[env_i])

            if not flat_obs_list:
                empty_f = torch.empty(0, dtype=torch.float32, device=self._device)
                empty_i = torch.empty(0, dtype=torch.long, device=self._device)
                return RolloutBatch(
                    b_obs={},
                    b_actions=empty_i,
                    b_logprobs=empty_f,
                    b_advantages=empty_f,
                    b_ret_coop=empty_f,
                    b_ret_comp=empty_f,
                    b_v_coop=empty_f,
                    b_v_comp=empty_f,
                    steps_collected=0,
                    episodes=episodes,
                    rollout_wall_s=time.perf_counter() - t0,
                    ready_event=None,
                )

            b_obs = self._rollout_staging[slot].stage_to_device(flat_obs_list, self._device)
            act_arr = np.asarray(flat_act_list, dtype=np.int64)
            lp_arr = np.asarray(flat_lp_list, dtype=np.float32)
            if self._use_cuda:
                b_actions = (
                    torch.from_numpy(act_arr).pin_memory().to(self._device, non_blocking=True)
                )
                b_logprobs = (
                    torch.from_numpy(lp_arr).pin_memory().to(self._device, non_blocking=True)
                )
            else:
                b_actions = torch.from_numpy(act_arr).to(self._device)
                b_logprobs = torch.from_numpy(lp_arr).to(self._device)

            ready_event: Any = None
            if self._use_cuda and self._actor_stream is not None:
                ready_event = torch.cuda.Event()  # type: ignore[no-untyped-call]
                ready_event.record(self._actor_stream)

        return RolloutBatch(
            b_obs=b_obs,
            b_actions=b_actions,
            b_logprobs=b_logprobs,
            b_advantages=b_advantages,
            b_ret_coop=b_ret_coop,
            b_ret_comp=b_ret_comp,
            b_v_coop=b_v_coop,
            b_v_comp=b_v_comp,
            steps_collected=steps_collected,
            episodes=episodes,
            rollout_wall_s=time.perf_counter() - t0,
            ready_event=ready_event,
        )
