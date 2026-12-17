"""Convert authoritative Stronghold human journals into tactical BC and battle-surrogate shards."""

from __future__ import annotations

import argparse
import base64
import json
import struct
import subprocess
from collections import Counter
from collections.abc import Iterable, Iterator
from contextlib import ExitStack
from dataclasses import dataclass, field
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any, BinaryIO

import numpy as np

from ash_core import surrogate_schema as sur
from ash_core import tactical_schema as tac
from ash_core.shard_metadata import SURROGATE_ENCODING, TACTICAL_ENCODING, check_source_rules


def _blob(value: str, width: int, floats: int) -> bytes:
    raw = base64.b64decode(value, validate=True)
    if len(raw) != width or not np.isfinite(np.frombuffer(raw, "<f4", count=floats)).all():
        raise ValueError("invalid packed observation length or non-finite feature")
    return raw


def _factors(value: list[int], raw: bytes) -> tuple[int, int, int]:
    if len(value) != 3 or any(type(x) is not int for x in value):
        raise ValueError("expected three integer action factors")
    p, slot, d = value
    places = tac.TACTICAL_NUM_PLACE_UNITS * tac.TACTICAL_NUM_TILES
    equips = tac.TACTICAL_NUM_EQUIP * tac.TACTICAL_NUM_PLACE_UNITS
    masks = raw[-(tac.TACTICAL_NUM_PRIMARY + places + equips) :]
    legal = 0 <= p < tac.TACTICAL_NUM_PRIMARY and masks[p] == 1
    if legal and tac.is_place_primary(p):
        offset = tac.TACTICAL_NUM_PRIMARY + (p - tac.TACTICAL_PLACE_BASE) * tac.TACTICAL_NUM_TILES
        legal = 0 <= slot < tac.TACTICAL_NUM_TILES and masks[offset + slot] == 1
        legal = legal and 0 <= d < tac.TACTICAL_NUM_DIRS
    elif legal and tac.is_equip_primary(p):
        offset = len(masks) - equips + (p - tac.TACTICAL_EQUIP_BASE) * tac.TACTICAL_NUM_PLACE_UNITS
        legal = 0 <= slot < tac.TACTICAL_NUM_PLACE_UNITS and masks[offset + slot] == 1 and d == 0
    else:
        legal = legal and slot == d == 0
    if not legal:
        raise ValueError(f"action {value} conflicts with the recorded v4 masks")
    return p, slot, d


def _json_line(stream: BinaryIO, value: Any) -> None:
    stream.write(json.dumps(value, allow_nan=False, ensure_ascii=False).encode("utf-8") + b"\n")


def _events(path: Path) -> Iterator[dict[str, Any]]:
    with path.open("rb") as stream:
        for seq, line in enumerate(stream):
            # A writer can still be appending this final event. Only newline commits a record.
            if not line.endswith(b"\n"):
                break
            try:
                row = json.loads(line)
                if not isinstance(row, dict) or row.get("seq") != seq:
                    raise ValueError("non-contiguous event sequence")
                yield row
            except ValueError as exc:
                raise ValueError(f"{path}:{seq + 1}: {exc}") from exc


@dataclass
class MatchSamples:
    header: dict[str, Any]
    actions: dict[int, tuple[str, bytes, tuple[int, int, int]]] = field(default_factory=dict)
    pending: dict[str, dict[str, Any]] = field(default_factory=dict)
    bond_inputs: list[dict[str, Any]] = field(default_factory=list)
    battles: list[tuple[str, str, int, bool, bytes, bytes]] = field(default_factory=list)
    raw_only: Counter[str] = field(default_factory=Counter)
    raw_reasons: Counter[str] = field(default_factory=Counter)
    recovered: Counter[str] = field(default_factory=Counter)
    returns: dict[str, list[list[Any]]] = field(default_factory=dict)
    encoder_errors: int = 0
    result: dict[str, Any] | None = None

    def accept(self, row: dict[str, Any]) -> None:
        kind = row["type"]
        if self.result is not None:
            raise ValueError("events after terminal result")
        if kind == "action":
            if row["ok"] is not True:
                raise ValueError("journal contains rejected action")
            label = row["tactical"]
            if label is None or label["action"] is None:
                self.raw_only[row["intent"]["t"]] += 1
            else:
                raw = _blob(label["obs"], tac.TACTICAL_BIN_BYTES, tac.TACTICAL_F32_COUNT)
                self.actions[row["seq"]] = (row["playerId"], raw, _factors(label["action"], raw))
        elif kind == "battle":
            spec = row["spec"]
            for key in ("version", "cs"):
                if key in spec and spec[key] != self.header.get(key):
                    raise ValueError(f"battle {key} differs from journal header")
            self.pending[spec["battleId"]] = row
        elif kind == "battleResult":
            bid = row["battleId"]
            battle = self.pending.pop(bid)
            spec = battle["spec"]
            for pid, target in row["targets"].items():
                raw = _blob(
                    battle["observations"][pid], sur.SURROGATE_BIN_BYTES, sur.SURROGATE_F32_COUNT
                )
                if len(target) != sur.SURROGATE_TARGET_DIM or not np.isfinite(target).all():
                    raise ValueError("invalid battle targets")
                player = next((p for p in spec["players"] if p["playerId"] == pid), None)
                if not player or "bonds" not in player:
                    raise ValueError("missing authoritative battle bond input")
                self.bond_inputs.append(player)
                self.battles.append(
                    (
                        bid,
                        pid,
                        spec["round"],
                        spec["kind"] in ("boss", "hidden"),
                        raw,
                        struct.pack("<8f", *target),
                    )
                )
        elif kind == "encoderError":
            self.encoder_errors += 1
        elif kind == "result":
            self.result = row
        elif kind not in {
            "frame",
            "settlement",
            "disconnect",
            "reconnect",
            "handover",
            "seatLeft",
            "fieldDone",
            "clientReport",
        }:
            raise ValueError(f"unknown event type {kind!r}")


def _restore_command(worker: str, header: dict[str, Any], protocol_root: Path | None) -> list[str]:
    scripts = Path(__file__).resolve().parents[1] / "ash_sim/node_worker"
    if protocol_root is None:
        return ["node", str(scripts / worker)]
    # Check both the tree hash and the journal's version-specific content ID
    # in the worker that actually decodes it, before it reads the samples.
    return [
        "node",
        "--import=" + (scripts / "replay_rules.mjs").as_uri(),
        str(scripts / worker),
        str(protocol_root.resolve()),
        str(header.get("version") or ""),
        str(header.get("cs") or ""),
    ]


def _restore_actions(match: MatchSamples, path: Path, protocol_root: Path | None) -> None:
    events = [
        r
        for r in _events(path)
        if r["type"] == "battleResult" or (r["type"] == "action" and r["tactical"] is not None)
    ]
    payload = {"header": match.header, "events": events, "result": match.result}
    run = subprocess.run(
        _restore_command("restore_actions.mjs", match.header, protocol_root),
        input=json.dumps(payload).encode(),
        capture_output=True,
    )
    if run.returncode:
        raise ValueError(f"{path}: action migration failed: {run.stderr.decode()}")
    restored = json.loads(run.stdout)
    for label in restored["labels"]:
        if label["action"] is None:
            match.raw_reasons[label.get("reason") or "outside_slots_or_mask"] += 1
            continue
        raw = _blob(label["obs"], tac.TACTICAL_BIN_BYTES, tac.TACTICAL_F32_COUNT)
        seq = label["seq"]
        if seq not in match.actions:
            match.raw_only[label["type"]] -= 1
            match.recovered[label["type"]] += 1
        match.actions[seq] = label["playerId"], raw, _factors(label["action"], raw)
    match.returns = restored["returns"]


def _read(path: Path, protocol_root: Path | None = None) -> MatchSamples:
    events = _events(path)
    header = next(events, {})
    if header.get("type") != "match" or header.get("schema") != "stronghold.human.v1":
        raise ValueError(f"{path}: missing stronghold.human.v1 header")
    match = MatchSamples(header)
    for row in events:
        try:
            match.accept(row)
        except (KeyError, TypeError, ValueError, IndexError) as exc:
            raise ValueError(f"{path}:{row['seq'] + 1}: {exc}") from exc
    if match.result:
        match.returns = match.result["returns"]
        for pid, entries in match.returns.items():
            for seq, *_ in entries:
                if seq not in match.actions or match.actions[seq][0] != pid:
                    raise ValueError(f"{path}: misaligned terminal returns at {seq}")
        original = [v[0] for entries in match.returns.values() for v in entries]
        if len(original) != len(match.actions) or set(original) != match.actions.keys():
            raise ValueError(f"{path}: missing or duplicate terminal returns")
    prep_types = {"g.move", "g.equip", "g.sell", "g.freeze", "g.buy"}
    restore_actions = bool(match.actions or match.raw_only.keys() & prep_types)
    if protocol_root is None and (restore_actions or match.battles or header.get("cs")):
        check_source_rules(path, header.get("version", ""), header.get("cs"))
    # Empty and abandoned journals also contribute to content_ids. Validate
    # them when neither worker would otherwise load an explicit referee.
    if restore_actions or (protocol_root is not None and not match.battles):
        _restore_actions(match, path, protocol_root)
    if match.battles:
        rows = [
            (player, base64.b64encode(battle[4]).decode("ascii"))
            for player, battle in zip(match.bond_inputs, match.battles, strict=True)
        ]
        payload = {"version": header["version"], "modeId": header["modeId"], "rows": rows}
        run = subprocess.run(
            _restore_command("restore_bonds.mjs", header, protocol_root),
            input=json.dumps(payload).encode(),
            capture_output=True,
        )
        width = sur.SURROGATE_BIN_BYTES
        if run.returncode or len(run.stdout) != len(rows) * width:
            raise ValueError(f"{path}: bond re-encoding failed: {run.stderr.decode()}")
        for i, (bid, pid, rd, boss, _, targets) in enumerate(match.battles):
            raw = run.stdout[i * width : (i + 1) * width]
            match.battles[i] = bid, pid, rd, boss, raw, targets
    return match


def _inputs(paths: Iterable[Path]) -> list[Path]:
    files: set[Path] = set()
    for path in paths:
        found = list(path.glob("*.jsonl")) if path.is_dir() else list(path.parent.glob(path.name))
        if not found:
            raise ValueError(f"No replay files in {path}")
        files.update(p.resolve() for p in found)
    return sorted(files)


def convert(
    inputs: Iterable[Path], out_dir: Path, *, protocol_root: Path | None = None
) -> dict[str, Any]:
    files = _inputs(inputs)
    if out_dir.exists():
        raise FileExistsError(f"Choose a new output directory: {out_dir}")
    out_dir.parent.mkdir(parents=True, exist_ok=True)
    counts: Counter[str] = Counter()
    raw_only: Counter[str] = Counter()
    recovered: Counter[str] = Counter()
    reasons: Counter[str] = Counter()
    seen: set[str] = set()
    content_ids: set[tuple[str, str]] = set()
    with TemporaryDirectory(dir=out_dir.parent) as tmp:
        root = Path(tmp) / "dataset"
        bc, battle = root / "bc", root / "surrogate"
        bc.mkdir(parents=True)
        battle.mkdir()
        partial = root / "actor_only"
        partial.mkdir()
        with ExitStack() as stack:

            def output(path: Path) -> BinaryIO:
                return stack.enter_context(path.open("wb"))

            bo, acts = output(bc / "obs_bin.u8"), output(bc / "actions.i64")
            coop, comp = output(bc / "ret_coop.f32"), output(bc / "ret_comp.f32")
            so, st, sm = (
                output(battle / name) for name in ("obs_bin.u8", "targets.f32", "meta.i32")
            )
            b_rows, s_rows = output(bc / "rows.jsonl"), output(battle / "rows.jsonl")
            partial_obs = output(partial / "obs_bin.u8")
            partial_acts = output(partial / "actions.i64")
            partial_rows = output(partial / "rows.jsonl")
            outcomes = output(root / "matches.jsonl")
            for path in files:
                m = _read(path, protocol_root)
                mid = str(m.header["matchId"])
                if mid in seen:
                    raise ValueError(f"Duplicate match ID {mid} in {path}")
                seen.add(mid)
                content_ids.add((m.header.get("version", ""), m.header.get("cs") or ""))
                end = m.result
                clean = (
                    not m.header.get("test")
                    and not m.encoder_errors
                    and not (end and end["simErrors"])
                )
                counts["encoder_errors"] += m.encoder_errors
                summary = end["summary"] if end else {}
                use_bc = (
                    clean
                    and end is not None
                    and summary.get("reason") not in {"abandoned", "error"}
                )
                counts["matches"] += 1
                counts["unfinished_matches"] += end is None
                raw_only.update(m.raw_only)
                recovered.update(m.recovered)
                reasons.update(m.raw_reasons)
                _json_line(
                    outcomes,
                    {
                        "source": path.name,
                        "match": m.header,
                        "result": end,
                        "bc_included": use_bc,
                        "pending_battles": list(m.pending),
                    },
                )
                if use_bc and end is not None:
                    seen_actions: set[int] = set()
                    for pid, returns in m.returns.items():
                        for seq, rc, rk in returns:
                            owner, raw, factors = m.actions[seq]
                            if (
                                owner != pid
                                or seq in seen_actions
                                or not np.isfinite([rc, rk]).all()
                            ):
                                raise ValueError(f"{path}: misaligned terminal returns at {seq}")
                            seen_actions.add(seq)
                            bo.write(raw)
                            acts.write(struct.pack("<3q", *factors))
                            coop.write(struct.pack("<f", rc))
                            comp.write(struct.pack("<f", rk))
                            _json_line(b_rows, [mid, pid, seq, "web_human"])
                    if seen_actions != m.actions.keys():
                        raise ValueError(f"{path}: missing terminal returns")
                    counts["bc_rows"] += len(m.actions)
                else:
                    counts["withheld_bc_rows"] += len(m.actions)
                    if clean and (end is None or summary.get("reason") == "abandoned"):
                        for seq, (pid, raw, factors) in sorted(m.actions.items()):
                            partial_obs.write(raw)
                            partial_acts.write(struct.pack("<3q", *factors))
                            _json_line(partial_rows, [mid, pid, seq, "web_human"])
                        counts["actor_only_rows"] += len(m.actions)
                if clean:
                    for bid, pid, rd, boss, raw, targets in m.battles:
                        group = counts["surrogate_rows"]
                        so.write(raw)
                        st.write(targets)
                        sm.write(struct.pack("<4i", 0, rd, int(boss), group))
                        _json_line(s_rows, [mid, pid, bid])
                        counts["surrogate_rows"] += 1
        meta = {
            "source": "stronghold.human.v1",
            "content_ids": sorted(content_ids),
            "bc_rows": 0,
            "surrogate_rows": 0,
            **dict(counts),
            "raw_only_actions": dict(+raw_only),
            "raw_prep_reasons": dict(reasons),
            "recovered_actions": dict(recovered),
        }
        for dest, extra in (
            (
                bc,
                {
                    "schema_version": TACTICAL_ENCODING,
                    "tactical_bin_bytes": tac.TACTICAL_BIN_BYTES,
                    "total_samples": counts["bc_rows"],
                    "gamma": 1,
                },
            ),
            (
                battle,
                {
                    "schema_version": SURROGATE_ENCODING,
                    "surrogate_bin_bytes": sur.SURROGATE_BIN_BYTES,
                    "total_samples": counts["surrogate_rows"],
                },
            ),
        ):
            (dest / "meta.json").write_text(json.dumps(meta | extra, indent=2), encoding="utf-8")
        (partial / "meta.json").write_text(
            json.dumps(
                {
                    "schema_version": TACTICAL_ENCODING,
                    "tactical_bin_bytes": tac.TACTICAL_BIN_BYTES,
                    "total_samples": counts["actor_only_rows"],
                    "terminal_targets": None,
                    "content_ids": sorted(content_ids),
                },
                indent=2,
            ),
            encoding="utf-8",
        )
        root.rename(out_dir)
    return meta


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", type=Path, nargs="+", required=True)
    parser.add_argument("--out", type=Path, required=True, help="New output directory")
    parser.add_argument(
        "--protocol-root", type=Path, help="Clean supported referee for these journals"
    )
    args = parser.parse_args(argv)
    print(json.dumps(convert(args.inputs, args.out, protocol_root=args.protocol_root), indent=2))


if __name__ == "__main__":
    main()
