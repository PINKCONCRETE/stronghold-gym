"""Audit a protocol checkout or exercise a policy with the in-process Rust Gym.

The existing season referee remains available to reproduce the public leaderboard.
This entry point never creates a JS referee, even after a rejected Rust step.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.machinery
import importlib.util
import json
import os
import re
import subprocess
import sys
import time
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
FROZEN = ROOT / "third_party/stronghold-protocol"
PINS = ROOT / "crates/ash-sim/rules"
REMOTE = "https://github.com/sganggs/Stronghold-Protocol.git"
REF = "refs/heads/dev"
VERSION = "act3autochess@V3_1_1"
SEASON = "data/versions/act3autochess-v3_1_1"
MODE = "mode_multi_abyss"
BANDS = ("band_bonus", "band_sarkazb", "band_amedic", "band_amiya")
RULE_PATHS = ("server", "shared", "data")


def git(root: Path, *args: str) -> str:
    return subprocess.check_output(
        ["git", "-C", str(root), *args], text=True, encoding="utf-8", timeout=45
    ).strip()


def pin(track: str) -> str:
    if track not in ("season01", "preview"):
        raise ValueError(f"Unknown rules track {track}")
    value = (PINS / f"{track}.rev").read_text(encoding="ascii").strip()
    if not re.fullmatch("[a-f0-9]{40}", value):
        raise ValueError(f"Invalid {track} pin")
    return value


def verify(checkout: Path, revision: str) -> None:
    if not (checkout / "server/data.js").is_file():
        raise ValueError(f"Missing protocol checkout at {checkout}")
    if Path(git(checkout, "rev-parse", "--show-toplevel")).resolve() != checkout.resolve():
        raise ValueError(f"Expected a protocol repository root at {checkout}")
    actual = git(checkout, "rev-parse", "HEAD")
    if actual != revision:
        raise ValueError(f"Expected protocol {revision}, got {actual}")
    dirty = git(checkout, "status", "--porcelain", "-uall", "--", *RULE_PATHS)
    if dirty:
        raise ValueError(f"Modified protocol rules: {dirty.splitlines()[0]}")
    cfg = json.loads((checkout / SEASON / "config.json").read_bytes())
    if cfg["version"]["id"] != VERSION:
        raise ValueError("Unexpected season")


def tree(checkout: Path) -> dict[str, str]:
    # The two refs can be in different shallow clones and on divergent branches.
    records = git(checkout, "ls-tree", "-rz", "HEAD", "--", *RULE_PATHS)
    return {name: oid for oid, name in (s.split("\t", 1) for s in records.split("\0") if s)}


def changes(a: dict[str, Any], b: dict[str, Any]) -> list[str]:
    return sorted(k for k in a.keys() | b.keys() if k not in a or k not in b or a[k] != b[k])


def diff_rules(old: Path, new: Path) -> dict[str, Any]:
    files = changes(tree(old), tree(new))
    summary: dict[str, Any] = {"files": files, "count": len(files)}
    for table in ("chess", "enemies", "tokens", "config"):
        path = f"{SEASON}/{table}.json"
        if path not in files:
            continue
        a, b = (json.loads((root / path).read_bytes()) for root in (old, new))
        if table == "config":
            summary["economy"] = {
                key: changes(a["economy"].get(key, {}), b["economy"].get(key, {}))
                for key in ("poolCopiesOverrides", "itemPoolCopiesOverrides")
            }
            summary["modes"] = changes(a["modes"], b["modes"])
        else:
            modified = changes(a, b)
            fields = Counter(
                k for name in modified for k in changes(a.get(name, {}), b.get(name, {}))
            )
            summary[table] = {"changed": len(modified), "fields": dict(fields)}
    return summary


def audit(upstream: Path | None, online: bool) -> dict[str, Any]:
    frozen, preview = pin("season01"), pin("preview")
    if git(ROOT, "rev-parse", "HEAD:third_party/stronghold-protocol") != frozen:
        raise ValueError("Season pin does not match the Gym gitlink")
    verify(FROZEN, frozen)
    result: dict[str, Any] = {
        "version": VERSION,
        "season01": frozen,
        "preview": preview,
        "remote": REMOTE,
        "ref": REF,
        "head": None,
        "freshness": "not_checked",
        "scopes": {"season01": ["prep", "r2"], "preview": ["prep"]},
        "whole_game": False,
        "checked_utc": datetime.now(UTC).isoformat(),
    }
    if upstream is not None:
        actual = git(upstream, "rev-parse", "HEAD")
        verify(upstream, actual)
        result["checkout"] = actual
        result["diff"] = diff_rules(FROZEN, upstream)
        verify(upstream, actual)
    if online:
        head, ref = git(ROOT, "ls-remote", "--exit-code", REMOTE, REF).split()
        if ref != REF or not re.fullmatch("[a-f0-9]{40}", head):
            raise ValueError("Unexpected upstream response")
        result.update(head=head, freshness="current" if head == preview else "update_required")
    return result


def sha(path: Path) -> str:
    with path.open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


def build(track: str, upstream: Path | None, offline: bool) -> tuple[Any, Path]:
    env = dict(os.environ)
    # Avoid picking up an old wheel or a preview selection from a parent shell.
    env.pop("ASH_PREVIEW_PROTOCOL", None)
    if track == "preview":
        if upstream is None:
            raise ValueError("The preview needs --upstream pointing to the reviewed checkout")
        verify(upstream, pin(track))
        env["ASH_PREVIEW_PROTOCOL"] = str(upstream.resolve())
    target = ROOT / "target"
    if track == "preview":
        target /= "preview"
    env.update(PYO3_PYTHON=sys.executable, CARGO_TARGET_DIR=str(target))
    cmd = ["cargo", "build", "--release", "--locked", "-p", "ash-batch"]
    if offline:
        cmd.append("--offline")
    subprocess.run(cmd, cwd=ROOT, env=env, check=True)
    filename = {"win32": "ash_battle_batch.dll", "darwin": "libash_battle_batch.dylib"}.get(
        sys.platform, "libash_battle_batch.so"
    )
    path = target / "release" / filename
    loader = importlib.machinery.ExtensionFileLoader("ash_battle_batch", str(path))
    spec = importlib.util.spec_from_loader(loader.name, loader)
    if spec is None:
        raise ImportError(f"Cannot load {path}")
    module = importlib.util.module_from_spec(spec)
    loader.exec_module(module)
    env_type = module.NativeMatchOpening
    if env_type.ruleset() != (track, pin(track), VERSION):
        raise ValueError("Compiled Rust extension does not match selected rules")
    return env_type, path


def load_policy(path: Path) -> Any:
    spec = importlib.util.spec_from_file_location("native_policy", path)
    if spec is None or spec.loader is None:
        raise ImportError(f"Cannot load policy at {path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module.make_policy


def require_scope(track: str, scope: str) -> None:
    if scope not in ("prep", "r2"):
        raise ValueError("Native whole matches are not verified. Choose --scope prep or r2.")
    if track not in ("season01", "preview"):
        raise ValueError(f"Unknown rules track {track}")
    if scope == "r2" and track == "preview":
        raise ValueError("Preview combat is pending frame parity. Only --scope prep is available.")


def probe(game_type: Any, make_policy: Any, seed: int, scope: str) -> dict[str, Any]:
    """A finite, declared prefix. Neither a Ready nor an unsupported action is a loss."""
    require_scope(game_type.ruleset()[0], scope)
    started = time.perf_counter()
    result: dict[str, Any] = {
        "seed": seed,
        "status": "blocked",
        "score": None,
        "phase": "draft",
        "actions": [],
        "ready": [],
        "seat": None,
    }
    policies = [make_policy(i) for i in range(len(BANDS))]
    try:
        game = game_type(MODE, seed, len(BANDS))
        while (seat := json.loads(game.observation())["active"]) is not None:
            game.pick(seat, BANDS[seat])
        result["phase"] = "round_start"
        game.start_round_one()
        game.first_prep_wire()
        result["phase"] = "prep"
        while (seat := game.prep_seat()) is not None:
            result["seat"] = seat
            if game.prep_steps() >= 128:
                raise ValueError("policy action budget exhausted")
            view = json.loads(game.prep_view(seat))
            result["phase"] = "policy"
            action = policies[seat](view)
            payload = json.dumps(action, allow_nan=False).encode()
            result["phase"] = "prep"
            result["pending"] = action
            game.prep_command(seat, payload)
            result["actions"].append([seat, result.pop("pending")])
            if game.prep_seat() != seat:
                result["ready"].append(seat)
        result["seat"] = None
        if result["ready"] != list(range(len(BANDS))):
            raise ValueError("incomplete ready sequence")
        if scope == "r2":
            result["phase"] = "field"
            game.resolve_normal_fields()
            result["phase"] = "assist"
            game.resolve_post_combat()
            result["phase"] = "settlement"
            game.settle_round_one()
            result["phase"] = "next_prep"
            game.advance_prep_wire()
            if (
                game.prep_seat() is None
                or json.loads(game.prep_view(game.prep_seat()))["round"] != 2
            ):
                raise ValueError("did not reach R2 preparation")
        result.update(status="prefix_pass", phase=scope)
    except ValueError as exc:
        if result["phase"] == "policy":
            raise
        result["reason"] = str(exc)
    result["seconds"] = time.perf_counter() - started
    return result


def write(path: Path, data: dict[str, Any]) -> None:
    with path.open("x", encoding="utf-8") as stream:
        json.dump(data, stream, indent=2, ensure_ascii=False)
        stream.write("\n")


def run(args: argparse.Namespace) -> int:
    online = args.online or (
        args.command == "probe" and args.track == "preview" and not args.offline
    )
    review = audit(args.upstream, online)
    outdated = review["freshness"] == "update_required" or (
        args.upstream is not None and review["checkout"] != review["preview"]
    )
    if args.command == "audit":
        if args.output:
            write(args.output, review)
        print(json.dumps(review, ensure_ascii=False, indent=2))
        return int(outdated)
    if args.track == "preview" and outdated:
        raise ValueError("New upstream rules require review before a preview run")
    require_scope(args.track, args.scope)
    if args.games < 1 or args.start < 1 or args.start + args.games > 2**32:
        raise ValueError("Supply a non-empty range of positive u32 seeds")
    game_type, lib = build(args.track, args.upstream, args.offline)
    digest = sha(args.policy)
    factory = load_policy(args.policy)
    if sha(args.policy) != digest:
        raise ValueError("Policy source changed during import")
    dest = args.output or ROOT / "runs/native" / datetime.now(UTC).strftime("%Y%m%dT%H%M%S%fZ")
    dest.mkdir(parents=True, exist_ok=False)
    manifest = {
        "engine": "ash-sim",
        "track": args.track,
        "revision": pin(args.track),
        "audit": review,
        "gym": git(ROOT, "rev-parse", "HEAD"),
        "dirty": bool(git(ROOT, "status", "--porcelain")),
        "library_sha256": sha(lib),
        "lock_sha256": sha(ROOT / "Cargo.lock"),
        "policy": args.policy.name,
        "policy_sha256": digest,
        "mode": MODE,
        "bands": BANDS,
        "loadout": "default",
        "scope": args.scope,
        "start": args.start,
        "planned": args.games,
        "whole_game": False,
    }
    write(dest / "manifest.json", manifest)
    reasons: Counter[str] = Counter()
    with (dest / "episodes.jsonl").open("x", encoding="utf-8") as stream:
        for seed in range(args.start, args.start + args.games):
            result = probe(game_type, factory, seed, args.scope)
            print(json.dumps(result, ensure_ascii=False), file=stream, flush=True)
            if result["status"] != "prefix_pass":
                reasons[f"{result['phase']}: {result['reason']}"] += 1
    summary = {
        "scope": args.scope,
        "prefix_pass": args.games - reasons.total(),
        "blocked": reasons.total(),
        "causes": reasons,
        "score": None,
    }
    write(dest / "summary.json", summary)
    print(dest)
    print(json.dumps(summary, ensure_ascii=False))
    return int(bool(reasons))


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("command", choices=["audit", "probe"])
    p.add_argument("--upstream", type=Path, help="Separate dev checkout, never modified")
    network = p.add_mutually_exclusive_group()
    network.add_argument(
        "--online", action="store_true", help="Check public dev HEAD without fetching"
    )
    network.add_argument("--offline", action="store_true", help="Local rules and cached Cargo only")
    p.add_argument("--track", choices=["season01", "preview"], default="season01")
    p.add_argument("--scope", choices=["prep", "r2"], default="prep")
    p.add_argument("--policy", type=Path, default=ROOT / "examples/native_prep.py")
    p.add_argument("--start", type=int, default=97330)
    p.add_argument("--games", type=int, default=4)
    p.add_argument("--output", type=Path, help="New JSON file for audit or new directory for probe")
    try:
        return run(p.parse_args())
    except (OSError, ValueError, subprocess.SubprocessError) as exc:
        p.error(str(exc))


if __name__ == "__main__":
    sys.exit(main())
