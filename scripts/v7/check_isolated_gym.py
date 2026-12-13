"""Differentially exercise the installed native Gym backend in an offline Windows AppContainer."""

import argparse
import hashlib
import json
import shutil
import sys
import sysconfig
import tempfile
from contextlib import closing
from pathlib import Path


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def project(wire, active, info, reward=None, terminated=None):
    return [digest(wire), len(wire), active, info, reward, terminated]


def child():
    from ash_sim.native_opening import NativeOpeningBackend

    payload = json.load(sys.stdin)
    requests = payload["requests"]
    backend = NativeOpeningBackend()
    decisions = []
    snapshot = None
    for index, request in enumerate(requests):
        row = backend.rpc_raw(request)
        decision = project(
            row["obs_bin"],
            row["active_seat"],
            row["info"],
            row.get("reward"),
            row.get("terminated"),
        )
        decisions.append(decision)
        if snapshot is None and row["info"]["round"] > 1:
            snapshot = backend.save_state()
            checkpoint_index = index
    recovered = 0
    if snapshot is not None:
        backend.close()
        backend = NativeOpeningBackend()
        backend.restore_state(snapshot)
        for request, expected in zip(
            requests[checkpoint_index + 1 :], decisions[checkpoint_index + 1 :], strict=True
        ):
            row = backend.rpc_raw(request)
            if (
                project(
                    row["obs_bin"],
                    row["active_seat"],
                    row["info"],
                    row["reward"],
                    row["terminated"],
                )
                != expected
            ):
                raise ValueError("restored native Gym diverged")
            recovered += 1
    try:
        backend.rpc_raw(payload["next"])
    except (ValueError, NotImplementedError) as exc:
        blocker = str(exc)
    else:
        raise AssertionError("the native backend advanced past the archived first difference")
    print(
        json.dumps({"decisions": decisions, "afterRestore": recovered, "firstUnsupported": blocker})
    )


def stage(root, extension):
    # Copy public interpreter and environment packages to a fresh disposable tree.
    # The profile never receives a grant on the checkout or the caller's Python installation.
    base = Path(sys.base_prefix)
    excluded = shutil.ignore_patterns(
        "__pycache__", "*.pyc", "site-packages", "tests", "test", "idlelib", "tkinter", "turtledemo"
    )
    for name in [
        "python.exe",
        "python3.dll",
        f"python{sys.version_info.major}{sys.version_info.minor}.dll",
        "vcruntime140.dll",
        "vcruntime140_1.dll",
    ]:
        shutil.copy2(base / name, root / name)
    for folder in ["DLLs", "Lib"]:
        shutil.copytree(base / folder, root / folder, ignore=excluded)
    site = root / "Lib/site-packages"
    site.mkdir()
    installed = Path(sysconfig.get_path("purelib"))
    for name in [
        "annotated_types",
        "pydantic",
        "pydantic_core",
        "typing_inspection",
        "gymnasium",
        "cloudpickle",
        "farama_notifications",
        "numpy",
        "numpy.libs",
        "pettingzoo",
    ]:
        shutil.copytree(installed / name, site / name, ignore=excluded)
        for metadata in installed.glob(name + "-*.dist-info"):
            shutil.copytree(metadata, site / metadata.name, ignore=excluded)
    shutil.copy2(installed / "typing_extensions.py", site)
    for pkg in ["ash_sim", "ash_core"]:
        (site / pkg).mkdir()
        for source in (Path(__file__).resolve().parents[2] / "src" / pkg).glob("*.py"):
            shutil.copy2(source, site / pkg)
    shutil.copy2(extension, site / "ash_battle_batch.pyd")
    shutil.copy2(__file__, root / "check_gym.py")


def referee(tape):
    from ash_rl.competitive_rollout import pinned_competitive_mode
    from ash_sim.tactical_env import StrongholdTacticalEnv

    mode, rules, encoding = pinned_competitive_mode()
    requests, expected = [], []
    actions = tape["picks"] + tape["prepTape"] + tape["nextPrepTape"]
    if (
        tape["firstUnsupported"].startswith("R1 ")
        and actions[-1]["action"] == tape["nextPrepAction"]
    ):
        actions = actions[:-1]  # The R1 recorder includes its last attempted Ready.
    with closing(
        StrongholdTacticalEnv(mode, controlled_seats=(0, 1, 2, 3), exact_engine=True)
    ) as oracle:
        dispatch = oracle._backend.rpc_raw

        def record(payload):
            requests.append(payload)
            return dispatch(payload)

        oracle._backend.rpc_raw = record
        wire, active, info = oracle.reset(tape["seed"])
        expected.append(project(wire.tobytes(), active, info))
        for action in actions:
            if action["seat"] != active:
                raise ValueError("policy action tape has the wrong acting seat")
            wire, active, reward, terminated, info = oracle.step(*action["action"])
            expected.append(project(wire.tobytes(), active, info, reward, terminated))
    if len(requests) != len(expected) or any(p["cmd"] not in ("reset", "step") for p in requests):
        raise ValueError("expected one Gym request per decision")
    return requests, expected, rules, encoding


def check(args):
    from check_field import runtime_env, verify_guard
    from windows_isolation import run_isolated

    tape = next(
        t
        for t in map(json.loads, args.tape.read_text(encoding="utf-8").splitlines())
        if t["seed"] == args.seed
    )
    requests, expected, rules, encoding = referee(tape)
    primary, slot, direction = tape["nextPrepAction"]
    next_step = dict(cmd="step", primary=primary, arg_slot=slot, arg_dir=direction)
    raw = json.dumps({"requests": requests, "next": next_step}, separators=(",", ":")).encode()
    guard = verify_guard(args.probe.resolve())
    with tempfile.TemporaryDirectory(dir=args.scratch) as temp:
        root = Path(temp).resolve()
        stage(root, args.extension)
        env = {
            **runtime_env(str(root)),
            "PYTHONHOME": str(root),
            "PYTHONUTF8": "1",
            "OPENBLAS_NUM_THREADS": "1",
        }
        proc = run_isolated(
            root / "python.exe",
            ["-B", "-P", "check_gym.py", "--child"],
            raw,
            str(root),
            env,
            staged_runtime=True,
        )
        if proc.returncode:
            raise RuntimeError(
                f"isolated Gym exited {proc.returncode}: {proc.stderr.decode(errors='replace')}"
            )
    native = json.loads(proc.stdout)
    if native["firstUnsupported"] != tape["firstUnsupported"]:
        raise ValueError(f"isolated native frontier changed: {native['firstUnsupported']}")
    for i, (actual, target) in enumerate(zip(native["decisions"], expected, strict=True)):
        if actual != target:
            raise ValueError(f"Gym difference at decision {i}: {actual} != {target}")
    return {
        "seed": args.seed,
        "rules": rules,
        "encoding": encoding,
        "policySha256": tape["checkpoint"],
        "extensionSha256": digest(args.extension.read_bytes()),
        "requestsSha256": digest(raw),
        "decisions": len(expected),
        "wireBytes": sorted({r[1] for r in expected}),
        "lastRound": expected[-1][3]["round"],
        "firstUnsupported": native["firstUnsupported"],
        "stepsAfterRestore": native["afterRestore"],
        "oracleAndNativeSha256": digest(json.dumps(expected, sort_keys=True).encode()),
        "isolation": guard,
    }


if __name__ == "__main__":
    if sys.argv[1:] == ["--child"]:
        child()
    else:
        parser = argparse.ArgumentParser(description=__doc__)
        parser.add_argument("--extension", type=Path, required=True)
        parser.add_argument("--probe", type=Path, required=True)
        parser.add_argument("--scratch", type=Path)
        parser.add_argument("--seed", type=int, default=97330)
        parser.add_argument(
            "--tape", type=Path, default=Path("research/v7/raw/v73/native-gym-draft.jsonl")
        )
        print(json.dumps(check(parser.parse_args())))
