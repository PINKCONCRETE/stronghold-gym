"""Import Stronghold live JSONL observations into v4 BC shards and audit battle predictions."""

from __future__ import annotations

import argparse
import json
import struct
from collections import Counter, defaultdict
from collections.abc import Iterable, Iterator
from itertools import chain, pairwise
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

import torch
from pydantic import BaseModel, ConfigDict, Field

from ash_core import tactical_schema as tac
from ash_core.schema import RoundOutcome
from ash_core.shard_metadata import CONTENT_IDS, TACTICAL_ENCODING
from ash_rl.live_observation import Action, LivePosition, Move, encode_tactical
from ash_rl.live_state import LiveNameCatalog, StrongholdState, Unit
from ash_rl.serve_live_bridge import LiveBridgeEngine


class ReplayFrame(BaseModel):
    model_config = ConfigDict(allow_inf_nan=False)

    step_index: int = Field(ge=0)
    state: StrongholdState
    action: Action
    action_mask: dict[str, bool] = Field(default_factory=dict)
    match_id: str | None = None
    # The recorder has no critic targets. Accept annotated replays and otherwise use zero.
    value_coop: float = 0.0
    value_comp: float = 0.0
    source_path: Path | None = Field(default=None, exclude=True)


class ParityRecord(BaseModel):
    match_id: str
    game_version: str = ""
    pre_battle_state: StrongholdState
    live_outcome: RoundOutcome


def read_jsonl(inputs: Iterable[Path]) -> Iterator[ReplayFrame | ParityRecord]:
    """Stream each distinct file in input order, expanding directories deterministically."""
    seen: set[Path] = set()
    for source in inputs:
        files = sorted(source.rglob("*.jsonl")) if source.is_dir() else [source]
        if not files:
            raise ValueError(f"No JSONL files in {source}")
        for path in files:
            path = path.resolve()
            if path in seen:
                continue
            seen.add(path)
            with path.open(encoding="utf-8-sig") as stream:
                for line_no, line in enumerate(stream, 1):
                    if not line.strip():
                        continue
                    try:
                        row = json.loads(line)
                        if (
                            isinstance(row, dict)
                            and {"step_index", "state", "action"} <= row.keys()
                        ):
                            frame = ReplayFrame.model_validate(row)
                            yield frame.model_copy(update={"source_path": path})
                        elif (
                            isinstance(row, dict)
                            and {"match_id", "pre_battle_state", "live_outcome"} <= row.keys()
                        ):
                            yield ParityRecord.model_validate(row)
                        else:
                            raise ValueError("Expected a ReplayFrame or ParityRecord")
                    except ValueError as exc:
                        raise ValueError(f"{path}:{line_no}: {exc}") from exc


def _roster(state: StrongholdState) -> dict[int, Unit]:
    return state.bench_slots() | {10 + u.tile: u for u in state.board_units if u.tile is not None}


def _match_units(before: dict[int, Unit], after: dict[int, Unit]) -> dict[int, int]:
    """Match stable IDs first, then unique unmatched operators (including anonymous occupants)."""
    pairs: dict[int, int] = {}
    unmatched = set(after)
    for src, unit in before.items():
        matches = [
            dst
            for dst in unmatched
            if after[dst].instance_id == unit.instance_id
            and after[dst].operator_id == unit.operator_id
        ]
        if len(matches) == 1:
            pairs[src] = matches[0]
            unmatched.remove(matches[0])
    missing = before.keys() - pairs.keys()
    counts = Counter(before[i].operator_id for i in missing)
    for src in sorted(missing):
        name = before[src].operator_id
        matches = [dst for dst in unmatched if after[dst].operator_id == name]
        if counts[name] == len(matches) == 1:
            pairs[src] = matches[0]
    return pairs


def _infer_roster_action(s: StrongholdState, nxt: StrongholdState) -> Action:
    before, after = _roster(s), _roster(nxt)
    pairs = _match_units(before, after)
    for src, dst in pairs.items():
        old, new = before[src], after[dst]
        if dst >= 10 and (src != dst or (new.direction and old.direction != new.direction)):
            return Action(
                "deploy_unit",
                unit_index=src,
                tile_x=new.tile_x,
                tile_y=new.tile_y,
                direction=new.direction or old.direction or "right",
            )
        if src >= 10 > dst and len(nxt.bench_units) > len(s.bench_units):
            return Action("retreat_unit", unit_index=src, slot_index=dst)
    if nxt.gold > s.gold:
        gone = before.keys() - pairs.keys()
        if len(gone) == 1:
            return Action("sell_unit", unit_index=next(iter(gone)))
    if len(nxt.item_inventory) < len(s.item_inventory):
        removed = Counter(s.item_inventory) - Counter(nxt.item_inventory)
        for src, dst in pairs.items():
            old_items, new_items = before[src].equipment_ids, after[dst].equipment_ids
            added = (Counter(new_items) - Counter(old_items)) & removed
            if len(new_items) > len(old_items) and len(added) == 1:
                index = s.item_inventory.index(next(iter(added)))
                return Action("equip_item", item_index=index, target_unit_index=src)
    return Action("noop")


def infer_human_action(
    frame: ReplayFrame | dict[str, Any], next_frame: ReplayFrame | dict[str, Any] | None = None
) -> Action:
    """Attribute a passive state transition to its source observation."""
    current = ReplayFrame.model_validate(frame)
    if current.action.kind != "noop" or next_frame is None:
        return current.action
    following = ReplayFrame.model_validate(next_frame)
    s, nxt = current.state, following.state
    if (
        following.step_index != current.step_index + 1
        or following.match_id != current.match_id
        or following.source_path != current.source_path
        or s.phase != "prep"
        or nxt.round_index < s.round_index
    ):
        return current.action
    if nxt.phase in ("combat", "round_result", "coop_defense") or nxt.round_index > s.round_index:
        return Action("start_battle")
    if nxt.phase != "prep":
        return current.action
    if nxt.shop_level > s.shop_level:
        return Action("upgrade_shop")
    offers = {slot.slot_index: slot for slot in nxt.shop_slots}
    for slot in s.shop_slots:
        if slot.is_sold or not slot.entity_id:
            continue
        new = offers.get(slot.slot_index)
        disappeared = new is None or not new.entity_id
        if (new and new.is_sold) or (disappeared and s.gold - nxt.gold == slot.cost > 0):
            return Action("buy_slot", slot_index=slot.slot_index)
    if nxt.gold < s.gold and nxt.shop_level == s.shop_level:
        old_ids = {slot.slot_index: slot.entity_id for slot in s.shop_slots}
        if old_ids != {index: slot.entity_id for index, slot in offers.items()}:
            return Action("refresh_shop")
    return _infer_roster_action(s, nxt)


def _factor_action(
    action: Action, pos: LivePosition, moves: dict[int, Move]
) -> tuple[int, int, int] | None:
    """Invert LivePosition.action against the recorded mask and the pre-action roster."""
    addr = action.unit_index
    x, y = action.tile_x, action.tile_y
    tile = y * 9 + x if x is not None and y is not None and 0 <= x < 9 and 0 <= y < 4 else None
    if addr is None and tile is not None and action.kind in ("sell_unit", "retreat_unit"):
        addr = 10 + tile
    for p, move in moves.items():
        template = move.action
        if (
            template.kind != action.kind
            or template.unit_index not in (None, addr)
            or template.item_index not in (None, action.item_index)
        ):
            continue
        if tac.is_place_primary(p):
            direction = (action.direction or "").upper()
            if tile in move.slots and tile is not None and direction in tac.TACTICAL_DIRS:
                return p, tile, tac.TACTICAL_DIRS.index(direction)
        elif tac.is_equip_primary(p):
            target = action.target_unit_index if action.target_unit_index is not None else addr
            for slot in move.slots:
                if pos.addresses[slot] == target:
                    return p, slot, 0
        elif (
            template.slot_index is None
            or template.slot_index == action.slot_index
            or action.kind == "retreat_unit"
        ):
            return p, 0, 0
    return None


def export_bc_shard(
    frames: Iterable[ReplayFrame | dict[str, Any]],
    out_dir: Path,
    *,
    keep_noop: bool = False,
    catalog: LiveNameCatalog | None = None,
) -> dict[str, Any]:
    """Write the same four row-aligned little-endian arrays consumed by ash-v4-bc."""
    catalog = catalog or LiveNameCatalog()
    counts: Counter[str] = Counter()
    out_dir.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=out_dir.parent) as tmp:
        stage = Path(tmp)
        with (
            (stage / "obs_bin.u8").open("wb") as obs,
            (stage / "actions.i64").open("wb") as acts,
            (stage / "rows.jsonl").open("w", encoding="utf-8") as rows,
            (stage / "ret_coop.f32").open("wb") as coop,
            (stage / "ret_comp.f32").open("wb") as comp,
        ):
            validated = (ReplayFrame.model_validate(f) for f in frames)
            for frame, following in pairwise(chain(validated, [None])):
                assert frame is not None
                action = infer_human_action(frame, following)
                if action.kind == "noop" and not keep_noop:
                    counts["skipped_noop"] += 1
                    continue
                pos = LivePosition(frame.state, catalog)
                if action.kind == "noop":
                    # v4 has no noop. A singleton primary mask gives exactly zero actor loss
                    # while preserving the observation and both critic targets for training.
                    moves = {tac.TACTICAL_READY: Move(Action("start_battle"))}
                    factors: tuple[int, int, int] | None = (tac.TACTICAL_READY, 0, 0)
                    counts["noop_samples"] += 1
                else:
                    moves = pos.legal_moves(frame.action_mask)
                    factors = _factor_action(action, pos, moves)
                if factors is None:
                    counts["skipped_unencodable"] += 1
                    continue
                encoded = encode_tactical(pos, moves, torch.device("cpu"))
                obs.write(tac.pack_tactical_binary_obs(encoded))
                acts.write(struct.pack("<3q", *factors))
                coop.write(struct.pack("<f", frame.value_coop))
                comp.write(struct.pack("<f", frame.value_comp))
                # Untagged legacy captures share one conservative group across shards.
                match = frame.match_id or "official_ocr:unidentified"
                rows.write(json.dumps({"match_id": match, "source": "official_ocr"}) + "\n")
                counts["total_samples"] += 1
                p = factors[0]
                counts["place_samples"] += tac.is_place_primary(p)
                counts["equip_samples"] += tac.is_equip_primary(p)
                counts["ready_samples"] += action.kind == "start_battle"
        meta = {
            "content_ids": [[catalog.ir.game_version, CONTENT_IDS[catalog.ir.game_version]]],
            "schema_version": TACTICAL_ENCODING,
            "tactical_bin_bytes": tac.TACTICAL_BIN_BYTES,
            "source": "live_replay",
            "total_samples": counts["total_samples"],
            "return_targets": "frame value_coop/value_comp when present, otherwise zero",
            "noop_encoding": "ready-only primary mask (zero actor loss)",
            **counts,
        }
        (stage / "meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
        out_dir.mkdir(exist_ok=True)
        for name in (
            "obs_bin.u8",
            "actions.i64",
            "ret_coop.f32",
            "ret_comp.f32",
            "rows.jsonl",
            "meta.json",
        ):
            (stage / name).replace(out_dir / name)
    return meta


def evaluate_parity_records(
    records: Iterable[ParityRecord | dict[str, Any]], engine: LiveBridgeEngine
) -> dict[str, Any]:
    """Score a perfect clear as a won round with zero observed LP loss."""
    total: Counter[str] = Counter()
    rounds: dict[int, Counter[str]] = defaultdict(Counter)
    for item in records:
        record = ParityRecord.model_validate(item)
        prediction = engine.predict_winrate(record.pre_battle_state)
        outcome = record.live_outcome
        loss = -outcome.hp_delta
        perfect = outcome.won and loss == 0
        prob = prediction["perfect_prob"]
        error = prediction["expected_lp_loss"] - loss
        metrics = dict(
            n_records=1,
            perfect_accuracy=(prob >= 0.5) == perfect,
            perfect_brier=(prob - perfect) ** 2,
            lp_loss_mae=abs(error),
            lp_loss_bias=error,
            p90_calibration=loss <= prediction["p90_lp_loss"],
            win_rate=outcome.won,
            mean_remaining_hp=outcome.remaining_hp,
            mean_duration_seconds=outcome.duration_seconds,
        )
        total.update(metrics)
        rounds[outcome.round_index].update(metrics)

    def summary(sums: Counter[str]) -> dict[str, float | int | None]:
        n = sums["n_records"]
        keys = (
            "perfect_accuracy",
            "perfect_brier",
            "lp_loss_mae",
            "lp_loss_bias",
            "p90_calibration",
            "win_rate",
            "mean_remaining_hp",
            "mean_duration_seconds",
        )
        return {"n_records": n, **{k: sums[k] / n if n else None for k in keys}}

    return {
        **summary(total),
        "model_tag": engine.model_tag,
        "per_round": {str(r): summary(sums) for r, sums in sorted(rounds.items())},
    }


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="ash-live-import", description=__doc__)
    parser.add_argument("--inputs", type=Path, nargs="+", required=True)
    parser.add_argument("--out-bc-dir", type=Path)
    parser.add_argument("--out-parity-json", type=Path)
    parser.add_argument("--surrogate-checkpoint", type=Path)
    parser.add_argument("--keep-noop", action="store_true")
    args = parser.parse_args(argv)
    parity: list[ParityRecord] = []
    n_frames = 0

    def frames() -> Iterator[ReplayFrame]:
        nonlocal n_frames
        for record in read_jsonl(args.inputs):
            if isinstance(record, ReplayFrame):
                n_frames += 1
                yield record
            else:
                parity.append(record)

    result: dict[str, Any] = {}
    if args.out_bc_dir:
        result["bc"] = export_bc_shard(frames(), args.out_bc_dir, keep_noop=args.keep_noop)
    else:
        for _ in frames():
            pass
    if args.out_parity_json:
        engine = LiveBridgeEngine(surrogate_checkpoint=args.surrogate_checkpoint)
        report = evaluate_parity_records(parity, engine)
        args.out_parity_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_parity_json.write_text(
            json.dumps(report, indent=2, allow_nan=False), encoding="utf-8"
        )
    print(json.dumps({"frames": n_frames, "parity_records": len(parity), **result}))


if __name__ == "__main__":
    main()
