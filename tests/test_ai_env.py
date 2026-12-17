"""Public Gymnasium surface and exact-trajectory release gates."""

from __future__ import annotations

import shutil
from contextlib import closing
from pathlib import Path
from typing import Any

import gymnasium as gym
import numpy as np
import pytest
from gymnasium.utils.env_checker import check_env

from ash_core import tactical_schema as tac
from ash_core.config import DEFAULT_GAME_VERSION
from ash_rl.tactical_eval import evaluation_mode
from ash_sim import StrongholdEnv, decode_action, encode_action
from ash_sim.ai_check import _compare, _work_summary, baseline, verify
from ash_sim.ai_env import NUM_ACTIONS, _action_mask, ai_mode
from ash_sim.backend import NodeIpcBackend
from ash_sim.referees import protocol_directory
from ash_sim.tactical_env import StrongholdTacticalEnv, TacticalWorkerDisconnectedError

requires_referee = pytest.mark.skipif(
    not shutil.which("node") or not (protocol_directory() / "server/match/Match.js").is_file(),
    reason="Exact Node referee is unavailable",
)


def test_bijective_actions_and_conditional_masks() -> None:
    assert NUM_ACTIONS == 2787
    rng = np.random.default_rng(77)
    obs = {
        name: rng.integers(0, 2, size=tac.TACTICAL_DTYPE[name].shape, dtype=np.int8)
        for name in ("primary_mask", "equip_target_mask", "place_tile_mask")
    }
    mask = _action_mask(obs)
    assert mask.dtype == np.int8
    for action in range(NUM_ACTIONS):
        p, t, d = decode_action(action)
        assert encode_action(p, t, d) == action
        allowed = obs["primary_mask"][p]
        if tac.is_equip_primary(p):
            allowed = allowed and obs["equip_target_mask"][p - tac.TACTICAL_EQUIP_BASE, t]
            assert d == 0
        elif tac.is_place_primary(p):
            allowed = allowed and obs["place_tile_mask"][p - tac.TACTICAL_PLACE_BASE, t]
            assert d in range(4)
        else:
            assert t == d == 0
        assert mask[action] == allowed
    for invalid in (-1, NUM_ACTIONS):
        with pytest.raises(ValueError):
            decode_action(invalid)
    for triple in ((-1, 0, 0), (128, 0, 0), (0, 1, 0), (32, 18, 0), (37, 36, 0), (37, 0, 4)):
        with pytest.raises(ValueError):
            encode_action(*triple)


def test_mode_and_constructor_guards() -> None:
    assert ai_mode() == evaluation_mode(DEFAULT_GAME_VERSION)
    assert ai_mode("solo").mode_id == "mode_single_20"
    assert StrongholdEnv().field_threads == 2
    assert StrongholdEnv("solo").field_threads == 0
    assert StrongholdEnv(runtime="reference").field_threads == 0
    cases: list[dict[str, Any]] = [
        {"controlled_seats": seats} for seats in ((), (2, 2), (-1,), (4,))
    ]
    cases.extend({"field_threads": count} for count in (1, 2.0, 3, True, False))
    cases.extend(
        [
            {"scenario": "solo", "field_threads": 2},
            {"scenario": "solo", "controlled_seats": (1,)},
            {"runtime": "reference", "field_threads": 4},
            {"runtime": "approx"},
            {"scenario": "unknown"},
        ]
    )
    for kwargs in cases:
        with pytest.raises(ValueError):
            StrongholdEnv(**kwargs)
    with StrongholdEnv() as env:
        with pytest.raises(gym.error.ResetNeeded):
            env.action_masks()
        with pytest.raises(gym.error.ResetNeeded):
            env.step(0)
        with pytest.raises(ValueError):
            env.reset(seed=2**32)
        with pytest.raises(ValueError):
            env.reset(options={"arbitrary": 1})


def test_unpack_requires_one_contiguous_record() -> None:
    assert tac.TACTICAL_DTYPE.itemsize == tac.TACTICAL_BIN_BYTES
    with pytest.raises(ValueError):
        tac.unpack_tactical_observation(np.zeros(tac.TACTICAL_BIN_BYTES - 1, np.uint8))
    with pytest.raises(ValueError):
        tac.unpack_tactical_observation(np.zeros(tac.TACTICAL_BIN_BYTES * 2, np.uint8)[::2])


def test_audit_fails_closed() -> None:
    with pytest.raises(ValueError, match="legal actions"):
        _compare(123, [("a", "b")], [("a", "c")])
    with pytest.raises(ValueError, match="terminal"):
        _compare(123, [("a",)], [])
    with pytest.raises(ValueError, match="battle_steps"):
        _work_summary({"battle_steps": 100}, {"battle_steps": 90})
    with pytest.raises(ValueError, match="audit fields"):
        _compare(123, [("a",)], [("a", "b")])
    for repeats, threads in ((1, 0), (0, 2)):
        with pytest.raises(ValueError, match="separately"):
            verify(
                "alliance", (0,), range(1), count_work=True, repeats=repeats, field_threads=threads
            )


def test_missing_rules_are_rejected(tmp_path: Path) -> None:
    with (
        StrongholdEnv("solo", protocol_root=tmp_path) as env,
        pytest.raises(FileNotFoundError, match="submodule"),
    ):
        env.reset(seed=60)


@pytest.mark.skipif(not shutil.which("node"), reason="Requires Node")
def test_unrecognized_rules_are_rejected(tmp_path: Path) -> None:
    for name in ("server/match", "data", "shared"):
        (tmp_path / name).mkdir(parents=True)
    (tmp_path / "server/match/Match.js").write_text("throw Error('never load')", encoding="utf8")
    with (
        StrongholdEnv("solo", protocol_root=tmp_path) as env,
        pytest.raises(TacticalWorkerDisconnectedError, match="Unknown Stronghold-Protocol"),
    ):
        env.reset(seed=60)


@requires_referee
def test_gym_registration_mask_rejection_and_terminal() -> None:
    with gym.make("ash_sim:Stronghold-v0", scenario="solo") as registered:
        env = registered.unwrapped
        assert isinstance(env, StrongholdEnv)
        check_env(env, skip_render_check=True)
        obs, info = registered.reset(seed=57)
        assert info["seed"] == 57
        assert env.runtime_info["profile"] == "fast"
        assert env.runtime_info["revision"].startswith("ca1fe23d")
        assert env.runtime_info["command_actions"]
        assert "seed" not in obs
        original = {k: v.copy() for k, v in obs.items()}
        invalid = int(np.flatnonzero(~env.action_masks())[0])
        before = env._game.decision_state()
        for value in obs.values():
            value.fill(0)
        obs, reward, done, truncated, info = registered.step(invalid)
        assert not (reward or done or truncated or info["exec_ok"])
        assert info["exec_error"] == "MASKED_ACTION"
        assert env._game.decision_state() == before
        for name, field in original.items():
            np.testing.assert_array_equal(obs[name], field)
        np.testing.assert_array_equal(env.action_masks(), obs["action_mask"])
        assert obs["action_mask"][env.action_space.sample(mask=obs["action_mask"])]
        with pytest.raises(ValueError):
            env.step(NUM_ACTIONS)
        for _ in range(512):
            obs, _, done, truncated, info = registered.step(baseline(obs))
            assert env.observation_space.contains(obs)
            assert info["exec_ok"] and not truncated
            if done:
                break
        assert done and info["exact_engine"] and info["has_full_summary"]
        assert isinstance(info["victory"], bool)
        assert not info["surrogate_battles"]
        for name in ("action_mask", "primary_mask", "place_tile_mask", "equip_target_mask"):
            assert not obs[name].any()
        with pytest.raises(gym.error.ResetNeeded):
            env.step(0)
        assert registered.reset(seed=57)[1]["seed"] == 57


@requires_referee
def test_turn_order_and_tensor_compatibility() -> None:
    torch = pytest.importorskip("torch")
    with StrongholdEnv(controlled_seats=range(4), command_actions=False) as env:
        obs, _ = env.reset(seed=60)
        assert not env.runtime_info["command_actions"]
        seen = set()
        for _ in range(48):
            active = int(obs["active_seat"][0])
            seen.add(active)
            decoded = tac.unpack_tactical_binary_batch(env._frame[None], torch.device("cpu"))
            assert set(decoded) == set(obs) - {"active_seat", "action_mask"}
            for name, batch in decoded.items():
                np.testing.assert_array_equal(obs[name], batch[0].numpy())
            assert tac.pack_tactical_binary_obs(decoded) == env._frame.tobytes()
            obs, _, done, _, info = env.step(baseline(obs))
            assert info["acting_seat"] == active and not done
            assert info["active_seat"] == int(obs["active_seat"][0])
            if len(seen) == 4:
                break
        assert seen == set(range(4))


@requires_referee
def test_counted_and_uncounted_serial_games_match() -> None:
    counted = verify("solo", (0,), range(57, 58), count_work=True)
    normal = verify("solo", (0,), range(57, 58), repeats=1)
    assert counted["paired_games"] == normal["paired_games"]
    assert "speedup" not in counted and normal["speedup"] > 0
    before, after = counted["work"]["reference"], counted["work"]["fast"]
    assert before["battle_steps"] == after["battle_steps"] > 0
    assert before["snapshot_entries"] > after["snapshot_entries"] > 0
    assert before["phase_dispatch_calls"] > after["phase_dispatch_calls"] == 0


@requires_referee
def test_parallel_game_matches_serial_referee() -> None:
    report = verify("alliance", (0, 1, 2, 3), range(60, 61), field_threads=4)
    assert report["nonforced"] > 0
    assert report["runtime"]["field_threads"] == 4
    assert report["runtime"]["revision"].startswith("f25db976")


# HP applied to enemies eligible for the round scale, read from live GameData.
# Separate tables are essential, even though both use the ABYSS difficulty ID.
SOLO_HP = [
    1.2,
    1.44,
    1.44,
    1.728,
    2.0736,
    2.48832,
    2.985984,
    2.985984,
    3.73248,
    4.6656,
    5.59872,
    6.718464,
    7.726234,
    8.885169,
    9.595982,
]
ALLIANCE_HP = [
    1.2,
    1.44,
    1.5552,
    1.86624,
    2.239488,
    2.687386,
    3.224863,
    3.482852,
    4.353565,
    5.441956,
    6.530347,
    7.836416,
    9.011879,
    10.363661,
    11.192754,
]


@requires_referee
def test_separate_enemy_hp_and_explicit_historical_replay() -> None:
    for profile in ("reference", "fast"):
        with StrongholdEnv("solo", runtime=profile) as env:
            env.reset(seed=57)
            state = env._game.decision_state()
            assert state["mode_id"] == "mode_single_20"
            assert [n["hpMul"] for n in state["enemy_scales"]] == SOLO_HP
        with StrongholdEnv(controlled_seats=range(4), runtime=profile) as env:
            env.reset(seed=57)
            state = env._game.decision_state()
            assert state["mode_id"] == "mode_multi_abyss"
            assert [n["hpMul"] for n in state["enemy_scales"]] == ALLIANCE_HP
    with StrongholdEnv("solo", protocol_root=protocol_directory()) as env:
        env.reset(seed=57)
        assert env.runtime_info["revision"].startswith("f25db976")
        assert [n["hpMul"] for n in env._game.decision_state()["enemy_scales"]] == ALLIANCE_HP


@requires_referee
def test_tactical_and_mixed_workers_choose_the_right_rules() -> None:
    with closing(StrongholdTacticalEnv(ai_mode("solo"), exact_engine=True)) as tactical:
        tactical.reset(57)
        assert [n["hpMul"] for n in tactical.decision_state()["enemy_scales"]] == SOLO_HP
    with closing(NodeIpcBackend()) as backend:
        for kind in ("solo", "alliance", "solo"):
            mode = ai_mode(kind)
            reply = backend.rpc_raw(
                {
                    "cmd": "reset",
                    "seed": 57,
                    "mode": mode.model_dump(mode="json"),
                    "controlled_seats": [0],
                }
            )
            assert backend._solo_twenty == (kind == "solo")
            assert reply["info"]["mode_id"] == (mode.mode_id or "mode_multi_abyss")


@requires_referee
def test_solo_never_silently_falls_back_to_alliance(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("ASH_SOLO_PROTOCOL_ROOT", str(protocol_directory()))
    with (
        StrongholdEnv("solo") as env,
        pytest.raises(
            TacticalWorkerDisconnectedError, match="Expected Stronghold-Protocol ca1fe23d"
        ),
    ):
        env.reset(seed=57)


@requires_referee
def test_installed_wheel_uses_the_same_canonical_rule_paths(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from ash_rl import tactical_eval

    mode = ai_mode()
    expected = tactical_eval.rule_fingerprint(mode)
    source = Path(tactical_eval.__file__).resolve().parents[1]
    installed = tmp_path / "Lib/site-packages"
    files = [
        source / "ash_core/tactical_visibility.json",
        *source.joinpath("ash_sim/node_worker").glob("tactical_*.mjs"),
    ]
    for path in files:
        dst = installed / path.relative_to(source)
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(path, dst)
    monkeypatch.setattr(tactical_eval, "__file__", str(installed / "ash_rl/tactical_eval.py"))
    assert tactical_eval.rule_fingerprint(mode) == expected
    (installed / "ash_sim/node_worker/tactical_ready.mjs").write_bytes(b"changed")
    assert tactical_eval.rule_fingerprint(mode) != expected
