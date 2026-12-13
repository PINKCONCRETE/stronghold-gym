"""Match denominators, paired gate decisions and a CPU checkpoint-to-JSONL smoke test."""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path
from typing import Any

import pytest
import torch

from ash_core.config import DEFAULT_GAME_VERSION, ModeConfig, TickRateConfig
from ash_rl.run_manifest import build_manifest, receipt, register
from ash_rl.tactical_eval import COHORTS, compare_records, evaluation_mode, main, rule_fingerprint
from ash_rl.tactical_model import StrongholdTacticalPolicy
from ash_rl.tactical_ppo import _record_match_stats
from ash_sim.tactical_env import TacticalMatchSpec


def _records(cohort: str = "four-seat") -> list[dict[str, Any]]:
    return [
        {
            "version": "v3.1.1",
            "rule_fingerprint": "engine-and-rules",
            "seed": seed,
            "seats": [0] if cohort == "single-seat" else [0, 1, 2, 3],
            "start_round": 11 if cohort == "endgame" else 1,
            "terminal": True,
            "exact_engine": True,
            "surrogate_battles": 0,
            "faults": 0,
            "reached_r14": True,
            "rounds": 14 if seed == 1 else 13,
            "boss_progress": 1.0 if seed == 1 else 0.25,
            "damage": 1000.0 if seed == 1 else 250.0,
            "win": seed == 1,
        }
        for seed in range(1, 21)
    ]


def test_three_paired_denominators_and_drift() -> None:
    rows = [r for c in COHORTS for r in _records(c)]
    seeds = range(1, 21)
    report = compare_records(rows[::-1], rows, seeds=seeds)
    assert report["decision"] == "INCONCLUSIVE"
    for cohort in COHORTS:
        group = report["cohorts"][cohort]
        assert group["pairs"] == 20
        assert group["candidate"]["wins"] == 1
        assert group["candidate"]["win_ci95"] == pytest.approx((0.00888, 0.23613), abs=1e-4)
        assert group["progress_delta_ci95"] == (0, 0)

    # Baseline reaches R14 less often but deals much more damage when it does.
    baseline = _records()
    for r in baseline[-4:]:
        r.update(reached_r14=False, rounds=9, boss_progress=0, damage=0)
    drift = [r | {"boss_progress": 0.01, "damage": 10} if not r["win"] else r for r in _records()]
    report = compare_records(drift, baseline, seeds=seeds, cohorts=["four-seat"])
    assert report["decision"] == "REJECT"
    group = report["cohorts"]["four-seat"]
    assert group["rounds_delta"] > 0 and group["progress_delta_ci95"][1] < 0
    early = compare_records(drift[:10], baseline[:10], seeds=range(1, 11), cohorts=["four-seat"])
    assert early["decision"] == "REJECT"
    report = compare_records(baseline, drift, seeds=seeds, cohorts=["four-seat"])
    assert report["decision"] == "PROMOTE"


@pytest.mark.parametrize(
    "change",
    [
        {"rule_fingerprint": "other"},
        {"terminal": False},
        {"surrogate_battles": 1},
        {"exact_engine": False},
        {"faults": 1},
        {"seed": 2},
        {"version": "other"},
        {"seats": [1]},
        {"boss_progress": float("nan")},
    ],
)
def test_gate_rejects_invalid_evidence(change: dict[str, Any]) -> None:
    rows = _records()
    altered = [rows[0] | change, *rows[1:]]
    assert (
        compare_records(altered, rows, seeds=range(1, 21), cohorts=["four-seat"])["decision"]
        == "REJECT"
    )


def test_missing_terminal_on_both_sides_rejected() -> None:
    rows = _records()[:-1]
    result = compare_records(rows, rows, seeds=range(1, 21), cohorts=["four-seat"])
    assert result["decision"] == "REJECT" and "missing terminal" in result["reason"]


def test_training_team_score_and_seat_contributions() -> None:
    spec = TacticalMatchSpec(
        "alliance:ultimate_4seat",
        ModeConfig(tick_rate=TickRateConfig(boss_fps=30)),
        (0, 1, 2, 3),
        0.5,
        0,
        0,
    )
    final = {
        "has_full_summary": True,
        "victory": True,
        "rounds_passed": 14,
        "boss_pool_progress": 1,
        "surrogate_battles": 0,
        "match_errors": 0,
        "sim_errors": 0,
        "handler_errors": 0,
        "terminal_reason": "victory",
        "seat_boss_shares": {f"seat_{s}": s / 6 for s in range(4)},
        "seat_is_mvp": {f"seat_{s}": s == 3 for s in range(4)},
    }
    stats: dict[str, dict[str, list[float]]] = {
        c: defaultdict(list) for c in ("all", "ultimate", "endgame")
    }
    scores: list[float] = []
    _record_match_stats(stats, scores, spec, final)
    _record_match_stats(stats, scores, spec, final | {"surrogate_battles": 1})
    _record_match_stats(stats, scores, spec, final | {"has_full_summary": False})
    assert stats["ultimate"]["wins"] == [1, 1] and len(scores) == 1
    assert stats["ultimate"]["seat_3_mvps"] == [1, 1]
    assert stats["all"]["shares"] == [s / 6 for s in range(4)] * 2


def test_cli_cpu_paired_checkpoint_and_record_replay(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    policy = StrongholdTacticalPolicy(
        d_model=32, nhead=2, num_layers=1, dim_feedforward=64, id_emb_dim=8
    )
    with torch.no_grad():
        policy.global_act_head.bias[-1] = 100  # prefer READY during prep
    checkpoint = tmp_path / "tiny.pt"
    torch.save(
        {"model_state_dict": policy.state_dict(), "arch_cfg": policy.arch_config()}, checkpoint
    )
    args = ["--cohorts", "four-seat", "--num-games", "1"]
    assert (
        main(
            [
                "--candidate",
                str(checkpoint),
                "--incumbent",
                str(checkpoint),
                "--records-dir",
                str(tmp_path),
                *args,
            ]
        )
        == 2
    )
    first = json.loads(capsys.readouterr().out)
    assert first["decision"] == "INCONCLUSIVE" and first["cohorts"]["four-seat"]["pairs"] == 1
    candidate, incumbent = (tmp_path / f"{side}.jsonl" for side in ("candidate", "incumbent"))
    assert candidate.read_bytes() == incumbent.read_bytes()
    assert (
        main(["--candidate-records", str(candidate), "--incumbent-records", str(incumbent), *args])
        == 2
    )
    assert json.loads(capsys.readouterr().out) == first
    # A registered candidate can retain its gate outcome alongside its training evaluation.
    payload = torch.load(checkpoint, weights_only=True)
    base = build_manifest(None, (), mode=evaluation_mode(DEFAULT_GAME_VERSION), inputs={})
    payload["run_manifest"] = register(base, {"passed": True, "kind": "fixture"})
    torch.save(payload, checkpoint)
    registered = tmp_path / "registered.pt"
    assert (
        main(
            [
                "--candidate",
                str(checkpoint),
                "--incumbent-records",
                str(incumbent),
                "--registered-out",
                str(registered),
                *args,
            ]
        )
        == 2
    )
    gate = torch.load(registered, weights_only=True)["run_manifest"]["gate"]
    assert gate["decision"] == "INCONCLUSIVE" and not gate["passed"]
    assert gate["plan"]["seeds"] == [101]


def test_gate_requires_bound_manifest_before_promotion(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    mode = evaluation_mode(DEFAULT_GAME_VERSION)
    fp = rule_fingerprint(mode)
    plan = {
        "seeds": list(range(1, 21)),
        "cohorts": ["four-seat"],
        "endgame_round": 11,
        "game_version": DEFAULT_GAME_VERSION,
        "rule_fingerprint": fp,
    }
    paths = [tmp_path / "a.jsonl", tmp_path / "b.jsonl"]
    args = [
        "--candidate-records",
        str(paths[0]),
        "--incumbent-records",
        str(paths[1]),
        "--num-games",
        "20",
        "--seed-start",
        "1",
        "--cohorts",
        "four-seat",
    ]
    manifests = []
    base = build_manifest(None, (), mode=mode, inputs={"seed_start": 500})
    for i, path in enumerate(paths):
        rows = [
            r
            | {
                "rule_fingerprint": fp,
                "version": DEFAULT_GAME_VERSION,
                "win": not i,
                "boss_progress": 1.0 - i,
            }
            for r in _records()
        ]
        path.write_text("".join(json.dumps(r) + "\n" for r in rows))
        manifest = register(base, {"passed": True})
        manifests.append(receipt(manifest, str(i) * 64, rows, plan))
    assert main(args) == 1
    assert json.loads(capsys.readouterr().out)["manifest_errors"].keys() == {
        "candidate",
        "incumbent",
    }
    for path, registration in zip(paths, manifests, strict=True):
        path.with_suffix(".manifest.json").write_text(json.dumps(registration))
    assert main(args) == 0 and json.loads(capsys.readouterr().out)["passed"]
    changed = manifests[0] | {"records_sha256": "stale"}
    paths[0].with_suffix(".manifest.json").write_text(json.dumps(changed))
    assert main(args) == 1
    assert "fingerprint" in json.loads(capsys.readouterr().out)["manifest_errors"]["candidate"]


def test_previous_release_checkpoint_rejected_before_rollout(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    mode = evaluation_mode(DEFAULT_GAME_VERSION)
    base = build_manifest(None, (), mode=mode, inputs={})
    old_sha = "2e572d7ec1f37e70cfa862904da7c595a17ddbf5"
    base["submodule_sha"] = old_sha
    checkpoint = tmp_path / "old.pt"
    torch.save({"run_manifest": register(base, {"passed": True})}, checkpoint)
    assert main(["--candidate", str(checkpoint), "--incumbent", str(checkpoint)]) == 1
    reason = json.loads(capsys.readouterr().out)["reason"]
    assert "Submodule fingerprint mismatch" in reason and old_sha in reason
