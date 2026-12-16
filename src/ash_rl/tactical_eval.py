"""Paired exact-engine promotion gate for tactical checkpoints and saved JSONL records."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from collections.abc import Iterable, Sequence
from pathlib import Path
from statistics import NormalDist, mean
from tempfile import TemporaryDirectory
from typing import Any

import numpy as np
from pydantic import BaseModel, ConfigDict, Field

from ash_core.config import (
    DEFAULT_GAME_VERSION,
    DifficultyMode,
    MatchFormat,
    ModeConfig,
    TeammateVisibility,
    TickRateConfig,
)
from ash_sim.referees import protocol_directory, solo_twenty

COHORTS = ("single-seat", "four-seat", "endgame")
MIN_PAIRS = 20


def rule_fingerprint(mode: ModeConfig) -> str:
    """Hash actual vendored rules, data, worker observation/action logic and resolved settings."""
    src = Path(__file__).resolve().parents[1]
    engine = protocol_directory(solo_twenty(mode.model_dump()))
    local = [
        src / "ash_core/tactical_visibility.json",
        *src.joinpath("ash_sim/node_worker").glob("tactical_*.mjs"),
    ]
    rules = [
        *engine.joinpath("server").rglob("*.js"),
        *engine.joinpath("shared").rglob("*.js"),
        *engine.joinpath("data").rglob("*.json"),
    ]
    if not (engine / "server/match/Match.js").is_file():
        raise FileNotFoundError(f"Missing Stronghold-Protocol at {engine}")
    # A wheel keeps its referee outside site-packages. Preserve canonical
    # relative names so a change of installation directory never changes a pin.
    files = [("src/" + path.relative_to(src).as_posix(), path) for path in local]
    files.extend(
        ("third_party/stronghold-protocol/" + path.relative_to(engine).as_posix(), path)
        for path in rules
    )
    config = [mode.model_dump(mode="json"), mode.resolved_loadout(), mode.resolved_diy()]
    digest = hashlib.sha256(json.dumps(config, sort_keys=True).encode())
    for relative, path in sorted(files):
        digest.update(relative.encode() + b"\0")
        digest.update(hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).digest())
    return digest.hexdigest()


def evaluation_mode(
    game_version: str,
    visibility: TeammateVisibility = TeammateVisibility.VISIBLE,
    lineup: str = "mixed",
) -> ModeConfig:
    return ModeConfig(
        game_version=game_version,
        difficulty=DifficultyMode.ULTIMATE,
        match_format=MatchFormat.ALLIANCE,
        num_seats=4,
        teammate_strategies=(lineup,),
        teammate_visibility=visibility,
        loadout_preset="meta_v3_1_1",
        diy_preset="none",
        tick_rate=TickRateConfig(boss_fps=30),
    )


class MatchRecord(BaseModel):
    model_config = ConfigDict(strict=True, allow_inf_nan=False)

    version: str = Field(min_length=1)
    rule_fingerprint: str = Field(min_length=1)
    seed: int = Field(ge=1, le=0xFFFFFFFF)
    seats: list[int]
    start_round: int = Field(ge=1, le=14)
    terminal: bool
    exact_engine: bool
    surrogate_battles: int = Field(ge=0)
    reached_r14: bool
    rounds: int = Field(ge=0, le=15)
    boss_progress: float = Field(ge=0, le=1)
    damage: float = Field(ge=0)
    win: bool
    faults: int = Field(ge=0)

    def cohort(self, endgame_round: int) -> str:
        if self.seats == [0] and self.start_round == 1:
            return "single-seat"
        if self.seats == [0, 1, 2, 3]:
            if self.start_round == 1:
                return "four-seat"
            if self.start_round == endgame_round:
                return "endgame"
        raise ValueError(f"seed {self.seed}: unexpected seats or starting round")


def wilson95(wins: int, n: int) -> tuple[float, float]:
    z = NormalDist().inv_cdf(0.975)
    rate = wins / n
    denom = 1 + z**2 / n
    center = (rate + z**2 / (2 * n)) / denom
    half = z * math.sqrt(rate * (1 - rate) / n + z**2 / (4 * n**2)) / denom
    return max(0.0, center - half), min(1.0, center + half)


def _progress_interval(deltas: list[float]) -> tuple[float, float]:
    # Resample paired seeds as a unit. Bound peak memory independently of the draw count.
    values = np.array(deltas)
    rng = np.random.default_rng(2042)
    draws = np.empty(10000)
    batch = max(1, min(256, 1_000_000 // len(values)))
    for start in range(0, len(draws), batch):
        length = min(batch, len(draws) - start)
        draws[start : start + length] = rng.choice(values, (length, len(values))).mean(axis=1)
    lo, hi = np.quantile(draws, [0.025, 0.975])
    return float(lo), float(hi)


def _summary(matches: list[MatchRecord]) -> dict[str, Any]:
    wins = sum(m.win for m in matches)
    return {
        "games": len(matches),
        "wins": wins,
        "win_rate": wins / len(matches),
        "win_ci95": wilson95(wins, len(matches)),
        "reached_r14": sum(m.reached_r14 for m in matches),
        "mean_rounds": mean(m.rounds for m in matches),
        "mean_boss_progress": mean(m.boss_progress for m in matches),
        "mean_damage": mean(m.damage for m in matches),
    }


def _index(
    records: Iterable[dict[str, Any]], planned: set[tuple[str, int]], endgame_round: int
) -> dict[tuple[str, int], MatchRecord]:
    indexed = {}
    for raw in records:
        m = MatchRecord.model_validate(raw)
        key = (m.cohort(endgame_round), m.seed)
        if key in indexed or key not in planned:
            raise ValueError(f"{key}: duplicate or unplanned match")
        if not m.terminal or not m.exact_engine or m.surrogate_battles or m.faults:
            raise ValueError(f"{key}: incomplete terminal, non-exact settlement or engine fault")
        if not m.reached_r14 and (m.boss_progress or m.damage or m.win or m.rounds >= 14):
            raise ValueError(f"{key}: boss outcome before R14")
        indexed[key] = m
    missing = planned - indexed.keys()
    if missing:
        raise ValueError(f"{len(missing)} missing terminal records, first {min(missing)}")
    return indexed


def compare_records(
    candidate: Iterable[dict[str, Any]],
    incumbent: Iterable[dict[str, Any]],
    *,
    seeds: Sequence[int],
    cohorts: Sequence[str] = COHORTS,
    endgame_round: int = 11,
) -> dict[str, Any]:
    """Reject invalid evidence or significant regression in any planned cohort.

    Promotion requires 20 pairs per cohort, a positive paired progress interval or
    disjoint Wilson intervals favoring the candidate, and no negative win/progress
    point estimate in any cohort. Overlapping evidence remains inconclusive.
    """
    if (
        not seeds
        or len(set(seeds)) != len(seeds)
        or not cohorts
        or len(set(cohorts)) != len(cohorts)
        or set(cohorts) - set(COHORTS)
        or not 2 <= endgame_round <= 14
    ):
        raise ValueError("Invalid seed or cohort plan")
    planned = {(c, seed) for c in cohorts for seed in seeds}
    try:
        a = _index(candidate, planned, endgame_round)
        b = _index(incumbent, planned, endgame_round)
        identities = {(m.version, m.rule_fingerprint) for side in (a, b) for m in side.values()}
        if len(identities) != 1:
            raise ValueError("Version or rule fingerprint mismatch")
    except ValueError as exc:
        return {"decision": "REJECT", "reason": str(exc), "cohorts": {}}

    report: dict[str, Any] = {}
    regressions = []
    improved = False
    any_decline = False
    for cohort in cohorts:
        pairs = [(a[cohort, s], b[cohort, s]) for s in sorted(seeds)]
        left = _summary([x for x, _ in pairs])
        right = _summary([y for _, y in pairs])
        deltas = [x.boss_progress - y.boss_progress for x, y in pairs]
        low, high = _progress_interval(deltas)
        report[cohort] = {
            "pairs": len(pairs),
            "candidate": left,
            "incumbent": right,
            "progress_delta": mean(deltas),
            "progress_delta_ci95": (low, high),
            "rounds_delta": left["mean_rounds"] - right["mean_rounds"],
        }
        # With few pairs the percentile bootstrap can be degenerate. Require a
        # corroborating exact two-sided sign test for an early progress rejection.
        enough = len(pairs) >= MIN_PAIRS
        if high < 0 and (enough or _small_sample_decline(deltas)):
            regressions.append(f"{cohort}: boss progress decreased")
        if left["win_ci95"][1] < right["win_ci95"][0]:
            regressions.append(f"{cohort}: win rate decreased")
        improved |= enough and (low > 0 or left["win_ci95"][0] > right["win_ci95"][1])
        any_decline |= mean(deltas) < 0 or left["wins"] < right["wins"]
    if regressions:
        decision, reason = "REJECT", ", ".join(regressions)
    elif improved and not any_decline:
        decision, reason = "PROMOTE", "Improvement with no observed cohort regression"
    else:
        decision, reason = "INCONCLUSIVE", "Insufficient pairs or no decisive improvement"
    version, fingerprint = identities.pop()
    return {
        "decision": decision,
        "reason": reason,
        "cohorts": report,
        "version": version,
        "rule_fingerprint": fingerprint,
    }


def _small_sample_decline(deltas: list[float]) -> bool:
    losses = sum(d < 0 for d in deltas)
    n = sum(d != 0 for d in deltas)
    tail = sum(math.comb(n, k) for k in range(losses, n + 1)) / (1 << n)
    return 2 * tail < 0.05


def _records(
    args: argparse.Namespace, side: str, seeds: list[int], plan: dict[str, Any]
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    import torch

    from ash_rl.models import load_checkpoint_payload
    from ash_rl.run_manifest import file_hash, receipt, validate

    path = getattr(args, f"{side}_records")
    if path is not None:
        with Path(path).open(encoding="utf-8") as stream:
            rows = [json.loads(line) for line in stream if line.strip()]
        sidecar = path.with_suffix(".manifest.json")
        return rows, json.loads(sidecar.read_bytes()) if sidecar.is_file() else {}
    from ash_rl.tactical_ppo import evaluate_tactical_policy_real

    checkpoint = getattr(args, side)
    checkpoint_hash = file_hash(checkpoint)
    payload = load_checkpoint_payload(checkpoint, torch.device("cpu"))
    if payload.get("run_manifest") is not None:
        validate(payload["run_manifest"])
    records: list[dict[str, Any]] = []
    for cohort in args.cohorts:
        result = evaluate_tactical_policy_real(
            getattr(args, side),
            seeds=seeds,
            game_version=args.game_version,
            four_seat=cohort != "single-seat",
            start_round=args.endgame_round if cohort == "endgame" else 1,
            device_str=args.device,
        )
        records.extend(result["records"])
    if file_hash(checkpoint) != checkpoint_hash:
        raise ValueError("Checkpoint changed during evaluation")
    evidence = receipt(payload.get("run_manifest"), checkpoint_hash, records, plan)
    if args.records_dir:
        args.records_dir.mkdir(parents=True, exist_ok=True)
        (args.records_dir / f"{side}.jsonl").write_text(
            "".join(json.dumps(r, allow_nan=False) + "\n" for r in records), encoding="utf-8"
        )
        (args.records_dir / f"{side}.manifest.json").write_text(
            json.dumps(evidence, allow_nan=False), encoding="utf-8"
        )
    return records, evidence


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    for side in ("candidate", "incumbent"):
        group = parser.add_mutually_exclusive_group(required=True)
        group.add_argument(f"--{side}", type=Path, metavar="CHECKPOINT")
        group.add_argument(f"--{side}-records", type=Path, metavar="JSONL")
    parser.add_argument("--num-games", type=int, default=80, help="Paired seeds per cohort")
    parser.add_argument("--seed-start", type=int, default=101)
    parser.add_argument("--cohorts", nargs="+", choices=COHORTS, default=COHORTS)
    parser.add_argument("--endgame-round", type=int, choices=range(2, 15), default=11)
    parser.add_argument("--records-dir", type=Path, help="Save newly run per-match JSONL")
    parser.add_argument("--game-version", default=DEFAULT_GAME_VERSION)
    parser.add_argument("--device", default="cpu")
    parser.add_argument(
        "--registered-out",
        type=Path,
        help="Write a new candidate checkpoint carrying this gate result",
    )
    args = parser.parse_args(argv)
    if args.registered_out and (args.candidate is None or args.registered_out.exists()):
        parser.error("--registered-out requires --candidate and a new output path")
    if args.num_games < 1 or not 1 <= args.seed_start <= 2**32 - args.num_games:
        parser.error("Choose a nonempty seed range within 1..4294967295")
    seeds = list(range(args.seed_start, args.seed_start + args.num_games))
    from ash_rl.run_manifest import check_receipt

    try:
        plan = {
            "seeds": seeds,
            "cohorts": list(args.cohorts),
            "endgame_round": args.endgame_round,
            "game_version": args.game_version,
            "rule_fingerprint": rule_fingerprint(evaluation_mode(args.game_version)),
        }
        left, candidate = _records(args, "candidate", seeds, plan)
        right, incumbent = _records(args, "incumbent", seeds, plan)
        result = compare_records(
            left,
            right,
            seeds=seeds,
            cohorts=args.cohorts,
            endgame_round=args.endgame_round,
        )
        errors = {}
        for side, registration, rows in (
            ("candidate", candidate, left),
            ("incumbent", incumbent, right),
        ):
            try:
                if any(
                    row.get("rule_fingerprint") != plan["rule_fingerprint"]
                    or row.get("version") != args.game_version
                    for row in rows
                ):
                    raise ValueError("Evaluation rule fingerprint mismatch")
                check_receipt(registration, rows, plan)
            except ValueError as exc:
                errors[side] = str(exc)
        invalid = {k: v for k, v in errors.items() if v != "Missing run_manifest"}
        if invalid or (errors and result["decision"] == "PROMOTE"):
            detail = "; ".join(f"{k}: {v}" for k, v in errors.items())
            result.update(decision="REJECT", reason=detail)
        result["manifest_errors"] = errors
        result["evaluation_plan"] = plan
        result["passed"] = result["decision"] == "PROMOTE"
        if args.registered_out:
            if errors.get("candidate"):
                raise ValueError(f"Cannot register candidate: {errors['candidate']}")
            import torch

            from ash_rl.models import load_checkpoint_payload
            from ash_rl.run_manifest import file_hash, register

            payload = load_checkpoint_payload(args.candidate, torch.device("cpu"))
            if file_hash(args.candidate) != candidate["checkpoint_sha256"]:
                raise ValueError("Candidate changed after evaluation")
            manifest = dict(payload["run_manifest"])
            manifest.pop("manifest_hash")
            training_evaluation = manifest.pop("evaluation")
            manifest["gate"] = {
                "plan": plan,
                "passed": result["passed"],
                "decision": result["decision"],
                "reason": result["reason"],
                "candidate_receipt": candidate["receipt_sha256"],
                "incumbent_receipt": incumbent.get("receipt_sha256"),
            }
            payload["run_manifest"] = register(manifest, training_evaluation)
            args.registered_out.parent.mkdir(parents=True, exist_ok=True)
            with TemporaryDirectory(dir=args.registered_out.parent) as scratch:
                staged = Path(scratch) / "registered.pt"
                torch.save(payload, staged)
                args.registered_out.hardlink_to(staged)
    except (OSError, ValueError, RuntimeError) as exc:
        result = {"decision": "REJECT", "reason": str(exc), "cohorts": {}}
    print(json.dumps(result, allow_nan=False))
    return {"PROMOTE": 0, "REJECT": 1, "INCONCLUSIVE": 2}[result["decision"]]
