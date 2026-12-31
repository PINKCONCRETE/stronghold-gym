"""Build the workspace PyO3 extension for this interpreter and verify the installed API."""

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[2]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--offline", action="store_true", help="Use only cached dependencies")
    parser.add_argument("--pgo", type=Path, help="Output folder from build_pgo.py")
    parser.add_argument(
        "--mimalloc", action="store_true", help="Enable mimalloc on a plain release build"
    )
    parser.add_argument(
        "--target-dir", type=Path, default=ROOT / "target/pgo", help="PGO build cache"
    )
    args = parser.parse_args()
    if "ASH_PREVIEW_PROTOCOL" in os.environ:
        parser.error("Use scripts/native_workflow.py for previews. Keep the installed Gym pinned.")
    if sys.prefix == sys.base_prefix:
        raise SystemExit("Run with the project's virtual environment Python, not system Python.")
    mode = ["--offline"] if args.offline else []
    env = dict(os.environ)
    target_args: list[str] = []
    mimalloc = args.mimalloc
    if args.pgo:
        from build_pgo import profile_flag, rustflags, source_hash

        metadata = json.loads((args.pgo / "build.json").read_text(encoding="utf-8"))
        mimalloc = metadata.get("mimalloc", False)
        if args.mimalloc and not mimalloc:
            parser.error("The selected profile was built without mimalloc")
        version = subprocess.check_output(["rustc", "-Vv"], cwd=ROOT, text=True)
        if version != metadata["rustc"]:
            parser.error("Rust compiler changed. Re-run build_pgo.py before installing.")
        host = next(row.split()[1] for row in version.splitlines() if row.startswith("host: "))
        target_args = ["--target", host]
        target = args.target_dir.resolve()
        flags = rustflags(env, metadata["native_cpu"])
        if "sources" in metadata and metadata["sources"] != source_hash():
            parser.error("Rust sources or embedded rules changed. Re-run build_pgo.py.")
        if "rustflags" in metadata and metadata["rustflags"] != flags:
            parser.error("Use the same Rust compiler flags as in the PGO build.")
        profile = args.pgo / "panel.profdata"
        flags.append(profile_flag(profile, target, metadata["sha256"][profile.name]))
        env.update(CARGO_TARGET_DIR=str(target), CARGO_ENCODED_RUSTFLAGS="\x1f".join(flags))
    if mimalloc:
        target_args += ["--features", "mimalloc"]
    with TemporaryDirectory() as output:
        subprocess.run(
            [
                "uvx",
                *mode,
                "maturin@1.16.0",
                "build",
                "--locked",
                "--release",
                *target_args,
                *mode,
                "--interpreter",
                sys.executable,
                "--out",
                output,
            ],
            cwd=ROOT / "crates/ash-batch",
            env=env,
            check=True,
        )
        (wheel,) = Path(output).glob("*.whl")
        subprocess.run(
            [
                "uv",
                "pip",
                "install",
                "--python",
                sys.executable,
                "--offline",
                "--reinstall",
                "--no-deps",
                str(wheel),
            ],
            check=True,
        )
    subprocess.run(
        [
            sys.executable,
            "-I",
            "-c",
            "import ash_battle_batch as native; "
            "print(native.__file__, native.NativeMatchOpening.inventory_action, "
            "native.NativeMatchOpening.reset_wire, "
            "native.NativeMatchOpening.finish_round, "
            "native.NativeFieldPool.reset_openings, native.NativeFieldPool.finish_round, "
            "native.NativeMatchOpening.draft_step, native.NativeMatchOpening.advance_prep_wire, "
            "native.NativeMatchOpening.ready_continues_prep, native.NativeFieldPool.step_drafts, "
            "native.NativeFieldPool.resolve_opening, native.NativeFieldPool.step_preparations, "
            "native.NativeFieldPool.resolve_boss)",
        ],
        check=True,
    )


if __name__ == "__main__":
    main()
