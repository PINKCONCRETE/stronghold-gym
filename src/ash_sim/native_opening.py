"""In-process backend for the all-controlled native match opening and normal-round handoff."""

from __future__ import annotations

import json
from importlib import import_module
from typing import Any, Protocol

from ash_core.config import DEFAULT_GAME_VERSION

BENCH_SEEDS = frozenset({2_100_000_101, 2_100_000_102, 2_100_000_103, 2_100_000_104})

# Committed non-terminal observations and the next active seat, in request order.
NativeFrames = tuple[tuple[bytes, int], ...]


class OpeningFieldPool(Protocol):
    def resolve_opening(self, opening: Any) -> bytes: ...


class PreparationPool(Protocol):
    def step_preparations(
        self, openings: list[Any], actions: list[tuple[int, int, int]]
    ) -> list[bytes | str]: ...


class NativeOpeningBackend:
    def __init__(self, field_pool: OpeningFieldPool | None = None) -> None:
        try:
            constructor = import_module("ash_battle_batch").NativeMatchOpening
            if hasattr(constructor, "ruleset") and constructor.ruleset()[0] != "season01":
                raise ValueError("The season Gym cannot run with a preview Rust extension.")
            if not hasattr(constructor, "inventory_action"):
                raise AttributeError("missing inventory_action")
            if field_pool is not None and not hasattr(field_pool, "resolve_opening"):
                raise AttributeError("missing resolve_opening")
        except (ImportError, AttributeError) as exc:
            raise ImportError(
                "Native Gym needs the current ash-batch extension. "
                "Run python scripts/v7/install_native.py in the active environment."
            ) from exc
        self._constructor = constructor
        self._field_pool = field_pool
        self._match: Any = None
        self._active: int | None = None
        self._bands: tuple[str | None, ...] = ()
        self._has_diy = False
        self._phase = "draft"
        self._round = 1
        self._reward_config: dict[str, Any] = {}
        self._round_start_lp: list[int] = []
        self._count_kills = True
        self._pending_rewards: dict[int, float] = {}
        self._pending_ready: tuple[int, int] | None = None

    def _advance_after_draft(self) -> bytes:
        if self._has_diy:
            raise NotImplementedError("native CUSTOM_CHECK for a nonempty DIY roster")
        self._match.start_round_one()
        return bytes(self._match.first_prep_wire())

    def _resolve_round(self) -> tuple[bytes, int, list[tuple[bool, int, float]]]:
        if self._field_pool is None and hasattr(self._match, "finish_round"):
            wire, settled, seats = self._match.finish_round()
            return wire, settled, seats
        if self._field_pool is not None and hasattr(self._field_pool, "finish_round"):
            wire, settled, seats = self._field_pool.finish_round(self._match)
            return wire, settled, seats
        # Compatibility for older extensions and user-provided field pools.
        normal = json.loads(
            self._match.resolve_normal_fields()
            if self._field_pool is None
            else self._field_pool.resolve_opening(self._match)
        )
        post = json.loads(self._match.resolve_post_combat())
        settlement = json.loads(self._match.settle_round_one())
        if hasattr(self._match, "advance_prep_wire"):
            wire = bytes(self._match.advance_prep_wire())
        else:
            self._match.start_after_settlement()
            wire = bytes(self._match.next_prep_wire())
        kill_ratios = {}
        if self._count_kills:
            for receipt in [*normal, post.get("uniteReceipt")]:
                if receipt is not None:
                    for pid, stats in receipt["result"]["perPlayer"].items():
                        kill_ratios[pid] = min(
                            1.0, max(0, stats["killed"]) / max(1, stats["total"])
                        )
        return (
            wire,
            settlement["round"],
            [
                (seat["alive"], seat["lp"], kill_ratios.get(f"p_{i}", 0.0))
                for i, seat in enumerate(settlement["seats"])
            ],
        )

    def _begin_next_prep(self) -> bytes:
        wire, settled, seats = self._resolve_round()
        cfg = self._reward_config
        self._round = settled + 1
        boss_round = max(1, self._match.boss_round())
        weight = (
            (min(self._round, boss_round) / boss_round) ** 2
            if cfg.get("round_clear_convex", True)
            else 1.0
        )
        previous = self._round_start_lp or [
            p["lp"] for p in json.loads(self._match.observation())["seats"]
        ]
        for i, (alive, lp, ratio) in enumerate(seats):
            bonus = 0.0
            if alive:
                bonus += cfg.get("round_clear_bonus", 0.12) * weight
                if self._count_kills:
                    bonus += cfg.get("kill_ratio_bonus", 0.03) * ratio
            loss = sum(
                0.04 if hp <= 8 else 0.015 for hp in range(min(20, previous[i]), max(0, lp), -1)
            )
            self._pending_rewards[i] = bonus - max(0.0, cfg.get("low_hp_danger_scale", 1.0)) * loss
        self._round_start_lp = [lp for _, lp, _ in seats]
        self._phase = "prep"
        self._pending_ready = None
        return wire

    def _draft_reply(
        self, acting: int, primary: int, outcome: tuple[bytes, int, bool, str]
    ) -> dict[str, Any]:
        wire = self._accept_draft(acting, outcome)
        return self._reply(wire, acting, primary, 0)

    def _accept_draft(self, acting: int, outcome: tuple[bytes, int, bool, str]) -> bytes:
        wire, self._active, prep, band = outcome
        self._bands = (*self._bands[:acting], band, *self._bands[acting + 1 :])
        if prep:
            self._phase = "prep"
        return wire

    def _frame(self, acting: int, wire: bytes) -> tuple[bytes, int]:
        # _reply consumes each pending reward once, even if this caller only
        # retains the observation. A later full step must not see it again.
        self._pending_rewards.pop(acting, None)
        assert self._active is not None
        return wire, self._active

    @staticmethod
    def try_prep_batch(
        pool: PreparationPool,
        backends: list[NativeOpeningBackend],
        actions: list[tuple[int, int, int]],
        *,
        frames_only: bool = False,
    ) -> list[dict[str, Any] | ValueError] | NativeFrames | None:
        if not backends:
            return None
        if hasattr(pool, "step_drafts") and all(
            backend._phase == "draft"
            and backend._active is not None
            and not backend._has_diy
            and 0 <= action[0] < 128
            for backend, action in zip(backends, actions, strict=True)
        ):
            picks = [
                (backend._active, action[0])
                for backend, action in zip(backends, actions, strict=True)
            ]
            draft = pool.step_drafts([backend._match for backend in backends], picks)
            if frames_only and not any(isinstance(row, str) for row in draft):
                frames = []
                for backend, (acting, _), result in zip(backends, picks, draft, strict=True):
                    assert acting is not None
                    frames.append(backend._frame(acting, backend._accept_draft(acting, result)))
                return tuple(frames)
            replies: list[dict[str, Any] | ValueError] = []
            for backend, (acting, primary), result in zip(backends, picks, draft, strict=True):
                assert acting is not None
                replies.append(
                    ValueError(result)
                    if isinstance(result, str)
                    else backend._draft_reply(acting, primary, result)
                )
            return replies
        if any(
            backend._phase != "prep"
            or backend._active is None
            or not 0 <= primary <= 63
            or primary == 31
            or (32 <= primary < 37 and slot < 0)
            or (
                primary == 63
                and (
                    not hasattr(backend._match, "ready_continues_prep")
                    or not backend._match.ready_continues_prep()
                )
            )
            for backend, (primary, slot, _) in zip(backends, actions, strict=True)
        ):
            return None
        # A non-final Ready encodes the next seat, but reports the old seat's step count.
        ready_steps = {
            i: backend._match.prep_steps() + 1
            for i, (backend, action) in enumerate(zip(backends, actions, strict=True))
            if action[0] == 63
        }
        outcomes = pool.step_preparations([backend._match for backend in backends], actions)
        # A failed batch always builds full replies for the successful peers,
        # so the caller can recover their transitions with recv_ready().
        if frames_only and not any(isinstance(row, str) for row in outcomes):
            frames = []
            for backend, action, outcome in zip(backends, actions, outcomes, strict=True):
                seat = backend._active
                assert seat is not None and isinstance(outcome, bytes)
                if action[0] == 63:
                    backend._active = backend._match.prep_seat()
                frames.append(backend._frame(seat, outcome))
            return tuple(frames)
        results: list[dict[str, Any] | ValueError] = []
        for i, (backend, action, outcome) in enumerate(
            zip(backends, actions, outcomes, strict=True)
        ):
            if isinstance(outcome, str):
                results.append(ValueError(outcome))
            else:
                assert backend._active is not None
                seat = backend._active
                if action[0] == 63:
                    backend._active = backend._match.prep_seat()
                    steps = ready_steps[i]
                else:
                    steps = backend._match.prep_steps()
                results.append(backend._reply(outcome, seat, action[0], steps))
        return results

    def rpc_raw(self, payload: dict[str, Any]) -> dict[str, Any]:
        cmd = payload["cmd"]
        if cmd == "reset":
            return self._reset(payload)
        if cmd != "step":
            raise NotImplementedError(f"native draft does not implement {cmd}")
        if self._match is None:
            raise RuntimeError("reset the native draft before stepping")
        primary = int(payload["primary"])
        prep_steps = 0
        acting = self._active
        if self._pending_ready is not None:
            if primary != 63:
                raise RuntimeError("waiting for the preceding Ready to finish combat")
            acting, prep_steps = self._pending_ready
            wire = self._begin_next_prep()
        elif acting is None:
            raise RuntimeError(f"native match has no active decision in {self._phase}")
        elif self._phase == "prep":
            prep_steps = self._match.prep_steps() + 1
            if primary in range(5):
                wire = self._match.buy(acting, primary)
            elif primary == 7:
                wire = self._match.freeze(acting)
            elif primary == 5:
                wire = self._match.refresh(acting)
            elif primary == 6 or 8 <= primary < 31 or 32 <= primary < 37 or 55 <= primary < 63:
                target = int(payload["arg_slot"]) if 32 <= primary < 37 else 0
                wire = self._match.inventory_action(acting, primary, target)
            elif 37 <= primary < 55:
                wire = self._match.place(
                    acting,
                    primary - 37,
                    min(35, max(0, int(payload["arg_slot"]))),
                    min(3, max(0, int(payload["arg_dir"]))),
                )
            elif primary == 63:
                wire = self._match.ready(acting)
                if wire is None:
                    self._active = None
                    self._phase = "normal-combat"
                    self._pending_ready = (acting, prep_steps)
                    wire = self._begin_next_prep()
            else:
                raise NotImplementedError(
                    f"native R{self._round} prep action {primary} is unimplemented"
                )
        elif not self._has_diy and hasattr(self._match, "draft_step"):
            return self._draft_reply(acting, primary, self._match.draft_step(acting, primary))
        else:
            self._match.step_primary(acting, primary)
            state = json.loads(self._match.observation())
            self._bands = tuple(seat["band"] for seat in state["seats"])
            if state["active"] is None:
                wire = self._advance_after_draft()
                self._phase = "prep"
            else:
                wire = self._match.visible_wire()
                self._active = state["active"]
        if self._phase == "prep":
            self._active = self._match.prep_seat()
        return self._reply(wire, acting, primary, prep_steps)

    def _reply(self, wire: bytes, acting: int, primary: int, prep_steps: int) -> dict[str, Any]:
        bands = {f"seat_{index}": band or "" for index, band in enumerate(self._bands)}
        rounds_passed = self._round - 1
        reward = self._pending_rewards.pop(acting, 0.0)
        if (primary == 5 or 37 <= primary < 63) and prep_steps > 20:
            reward -= self._reward_config.get("prep_waste_penalty", 0.002)
        info = dict(
            exec_ok=True,
            exec_error=None,
            acting_seat=acting,
            decision_kind="prep" if self._phase == "prep" else "band",
            round=self._round,
            prep_steps=prep_steps,
            coop_reward=reward,
            comp_reward=0.0,
            victory=None,
            has_full_summary=False,
            rounds_passed=rounds_passed,
            boss_damage=0,
            team_boss_damage=0,
            boss_pool_progress=0.0,
            boss_damage_share=0.0,
            is_boss_mvp=False,
            match_errors=0,
            sim_errors=0,
            band_id=self._bands[acting],
            seat_bands=bands,
        )
        return dict(
            obs_bin=wire,
            active_seat=self._active,
            reward=reward,
            terminated=False,
            info=info,
        )

    def _reset_args(self, payload: dict[str, Any]) -> tuple[str, int, bytes]:
        mode = payload["mode"]
        if mode["game_version"] != DEFAULT_GAME_VERSION or mode["teammate_visibility"] != "visible":
            raise ValueError(
                "native opening requires the pinned regulation and visible tactical observations"
            )
        if (
            payload.get("start_round", 1) != 1
            or payload.get("surrogate_prob")
            or payload.get("collect_audit")
            or mode.get("band_explore_prob")
        ):
            raise ValueError(
                "native opening requires an R1 reset without draft exploration or surrogate"
            )
        if (
            not payload.get("exact_engine")
            and mode.get("tick_rate", {}).get("normal_fps", 30) != 30
        ):
            raise NotImplementedError("native normal battle requires the regulation 30 Hz clock")
        fmt = mode["match_format"]
        seats = mode["num_seats"] if fmt == "alliance" else 1
        if set(payload["controlled_seats"]) != set(range(seats)):
            raise NotImplementedError("native opening bot strategy selection is unimplemented")
        mode_id = mode.get("mode_id") or self._constructor.resolve_mode(fmt, mode["difficulty"])
        return mode_id, seats, json.dumps(payload.get("loadout") or {}).encode()

    @staticmethod
    def _seed(seed: int, payload: dict[str, Any]) -> int:
        seed = int(seed) & 0xFFFF_FFFF
        if not payload.get("exact_engine") and seed in BENCH_SEEDS:
            raise ValueError("Reserved stronghold_bench seed")
        return seed

    @staticmethod
    def reset_batch(
        pool: PreparationPool,
        backends: list[NativeOpeningBackend],
        payload: dict[str, Any],
        seeds: list[int],
    ) -> list[dict[str, Any]]:
        """Reset environments sharing one configuration after checking all seeds."""
        assert hasattr(pool, "reset_openings")
        mode_id, seats, loadout = backends[0]._reset_args(payload)
        rows = pool.reset_openings(
            mode_id,
            [NativeOpeningBackend._seed(s, payload) for s in seeds],
            seats,
            loadout,
            [backend._match for backend in backends],
        )
        return [
            backend._accept_reset(payload, mode_id, row)
            for backend, row in zip(backends, rows, strict=True)
        ]

    def _reset(self, payload: dict[str, Any]) -> dict[str, Any]:
        mode_id, seats, loadout = self._reset_args(payload)
        seed = self._seed(payload["seed"], payload)
        if hasattr(self._constructor, "reset_wire"):
            result = self._constructor.reset_wire(mode_id, seed, seats, loadout, self._match)
        else:
            new = self._constructor(mode_id, seed, seats)
            new.validate_r1_loadout(loadout)
            setup, state = json.loads(new.setup()), json.loads(new.observation())
            seed, stage, boss = (
                setup["seed"],
                setup["schedule"]["stageId"],
                setup["schedule"]["bossId"],
            )
            active = state["active"]
            bands = [seat["band"] for seat in state["seats"]]
            result = new, new.visible_wire(), seed, stage, boss, active, bands
        return self._accept_reset(payload, mode_id, result)

    def _accept_reset(
        self,
        payload: dict[str, Any],
        mode_id: str,
        result: tuple[Any, bytes, int, str, str | None, int, list[str | None]],
    ) -> dict[str, Any]:
        new, wire, seed, stage, boss, active, bands = result
        info = dict(
            game_version=DEFAULT_GAME_VERSION,
            mode_id=mode_id,
            seed=seed,
            stage_id=stage,
            boss_id=boss,
            start_round=1,
            round=1,
            decision_kind="band",
            teammate_visibility="visible",
        )
        self._match, self._active = new, active
        self._bands = tuple(bands)
        self._round = 1
        self._reward_config = dict(payload["mode"].get("reward") or {})
        self._round_start_lp = []
        self._count_kills = not payload.get("exact_engine", False)
        self._pending_rewards = {}
        self._pending_ready = None
        self._has_diy = bool(payload.get("diy"))
        self._phase = "draft"
        return dict(obs_bin=wire, active_seat=self._active, info=info)

    def close(self) -> None:
        self._match = None
        self._active = None

    def save_state(self) -> bytes:
        if self._match is None:
            raise RuntimeError("reset the native match before saving a checkpoint")
        return json.dumps(
            {
                "hasDiy": self._has_diy,
                "match": json.loads(self._match.save_state()),
                "rewardConfig": self._reward_config,
                "countKills": self._count_kills,
                "pendingRewards": self._pending_rewards,
                "roundStartLp": self._round_start_lp,
                "pendingReady": self._pending_ready,
            },
            separators=(",", ":"),
            allow_nan=False,
        ).encode()

    def restore_state(self, snapshot: bytes) -> None:
        saved = json.loads(snapshot)
        if not isinstance(saved, dict) or type(saved.get("hasDiy")) is not bool:
            raise ValueError("invalid native Gym checkpoint")
        state = saved["match"]
        restored = self._constructor.from_snapshot(json.dumps(state, allow_nan=False).encode())
        prep = state["prepLive"]
        draft = json.loads(restored.observation())
        active = draft["active"] if prep is None else restored.prep_seat()
        phase = "draft" if prep is None else "prep" if active is not None else "normal-combat"
        pending = saved.get("pendingReady")
        if phase == "normal-combat" and pending is None:
            # Legacy checkpoints ended immediately after the last seat's Ready.
            last = len(prep["seats"]) - 1
            pending = [last, prep["seats"][last]["prepSteps"]]
        rewards = {int(k): float(v) for k, v in saved.get("pendingRewards", {}).items()}
        self._match, self._active, self._phase = restored, active, phase
        self._bands = tuple(seat["band"] for seat in draft["seats"])
        self._has_diy = saved["hasDiy"]
        self._round = prep["round"] if prep is not None else 1
        self._reward_config = saved.get("rewardConfig", self._reward_config)
        self._count_kills = saved.get("countKills", self._count_kills)
        self._round_start_lp = saved.get("roundStartLp", [])
        self._pending_ready = tuple(pending) if pending is not None else None
        self._pending_rewards = rewards
