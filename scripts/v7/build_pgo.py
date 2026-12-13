"""Build the native extension and field CLI with LLVM profile-guided optimization."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[2]


def source_hash() -> str:
    """Include both Rust sources and the rules embedded by ash-sim."""
    paths = [ROOT / "Cargo.toml", ROOT / "Cargo.lock"]
    for name in ("ash-sim", "ash-batch"):
        crate = ROOT / "crates" / name
        paths.extend(crate.glob("*.rs"))
        paths.append(crate / "Cargo.toml")
        paths.extend(p for p in (crate / "src").rglob("*") if p.is_file())
    # Catalog compilers are now inputs to the native Cargo build.
    paths.extend((ROOT / "scripts/v7").glob("*.mjs"))
    # waves::embedded reads these from the protocol submodule at compile time.
    rules = ROOT / "third_party/stronghold-protocol/data/versions/act3autochess-v3_1_1"
    paths.extend(
        rules / f"{name}.json"
        for name in ("config", "bosses", "enemies", "factions", "stages", "waves")
    )
    digest = hashlib.sha256()
    for path in sorted(paths):
        digest.update(path.relative_to(ROOT).as_posix().encode() + b"\0")
        digest.update(hashlib.sha256(path.read_bytes()).digest())
    return digest.hexdigest()


def rustflags(env: dict[str, str], native_cpu: bool) -> list[str]:
    flags = (
        env["CARGO_ENCODED_RUSTFLAGS"].split("\x1f")
        if "CARGO_ENCODED_RUSTFLAGS" in env
        else env.get("RUSTFLAGS", "").split()
    )
    if native_cpu:
        flags.append("-Ctarget-cpu=native")
    return flags


def profile_flag(profile: Path, target: Path, expected: str | None = None) -> str:
    # Cargo caches based on the flag string, not changes to the profile file.
    data = profile.read_bytes()
    digest = hashlib.sha256(data).hexdigest()
    if expected is not None and digest != expected:
        raise ValueError("PGO profile digest differs from build.json")
    path = target / f"{digest}.profdata"
    target.mkdir(parents=True, exist_ok=True)
    if not path.exists() or path.read_bytes() != data:
        path.write_bytes(data)
    return f"-Cprofile-use={path}"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument(
        "--llvm-bin",
        type=Path,
        help="Directory containing llvm-profdata and optionally the local profiling runtime",
    )
    parser.add_argument("--target-dir", type=Path, default=ROOT / "target/pgo")
    parser.add_argument("--jobs", type=int)
    parser.add_argument("--offline", action="store_true")
    parser.add_argument(
        "--mimalloc", action="store_true", help="Use the optional mimalloc allocator"
    )
    parser.add_argument(
        "--native-cpu", action="store_true", help="Restrict this build to the local CPU"
    )
    args = parser.parse_args()
    if args.jobs is not None and args.jobs < 1:
        parser.error("--jobs must be positive")
    version = subprocess.check_output(["rustc", "-Vv"], cwd=ROOT, text=True)
    host = next(row.split()[1] for row in version.splitlines() if row.startswith("host: "))
    sysroot = Path(
        subprocess.check_output(["rustc", "--print", "sysroot"], cwd=ROOT, text=True).strip()
    )
    binary = ".exe" if sys.platform == "win32" else ""
    llvm = (args.llvm_bin or sysroot / "lib/rustlib" / host / "bin").resolve()
    merge = llvm / ("llvm-profdata" + binary)
    if not merge.is_file():
        parser.error("Missing llvm-profdata. Install matching llvm-tools or supply --llvm-bin")
    destination = args.output.resolve()
    destination.mkdir(parents=True, exist_ok=True)
    target = args.target_dir.resolve()
    env = dict(os.environ)
    env.update(
        PYO3_PYTHON=sys.executable,
        CARGO_TARGET_DIR=str(target),
        PATH=f"{sysroot / 'bin'}{os.pathsep}{env['PATH']}",
    )
    flags = rustflags(env, args.native_cpu)
    sources = source_hash()
    runtime = [f"-L{llvm}"] if (llvm / "libprofiler_builtins.rlib").is_file() else []
    library = {
        "linux": "libash_battle_batch.so",
        "win32": "ash_battle_batch.dll",
        "darwin": "libash_battle_batch.dylib",
    }[sys.platform]
    module = "ash_battle_batch" + (".pyd" if sys.platform == "win32" else ".so")
    cli = "ash-field" + binary
    cargo = [
        "cargo",
        "build",
        "--release",
        "--locked",
        "--target",
        host,
        "-p",
        "ash-batch",
        "-p",
        "ash-sim",
        "--lib",
        "--bin",
        "ash-field",
    ]
    if args.offline:
        cargo.append("--offline")
    if args.mimalloc:
        cargo += ["--features", "mimalloc"]
    if args.jobs:
        cargo += ["--jobs", str(args.jobs)]

    def build(dest: Path, *options: str) -> None:
        local = dict(env, CARGO_ENCODED_RUSTFLAGS="\x1f".join([*flags, *options]))
        subprocess.run(cargo, cwd=ROOT, env=local, check=True)
        release = target / host / "release"
        shutil.copy2(release / library, dest / module)
        shutil.copy2(release / cli, dest / cli)

    def exercise(folder: Path) -> None:
        subprocess.run(
            [sys.executable, ROOT / "scripts/v7/collect_pgo.py", folder / module],
            cwd=ROOT,
            env=env,
            check=True,
        )

    # The instrumented library writes its counters when the child interpreter
    # exits. A fresh directory prevents unrelated or stale traces being merged.
    profile = destination / "panel.profdata"
    with TemporaryDirectory(dir=destination) as scratch:
        temporary = Path(scratch)
        env["LLVM_PROFILE_FILE"] = str(temporary / "panel-%p.profraw")
        build(temporary, *runtime, f"-Cprofile-generate={temporary}")
        exercise(temporary)
        traces = sorted(temporary.glob("panel-*.profraw"))
        if not traces:
            raise RuntimeError("No profile data after the instrumented Python process exited")
        subprocess.run([merge, "merge", "-o", profile, *traces], env=env, check=True)
        subprocess.run([merge, "show", profile], env=env, check=True)
    env.pop("LLVM_PROFILE_FILE")
    build(destination, profile_flag(profile, target))
    exercise(destination)
    if source_hash() != sources:
        raise ValueError("Rust sources or embedded rules changed during the PGO build")
    artifacts = {}
    for path in (profile, destination / module, destination / cli):
        with path.open("rb") as f:
            artifacts[path.name] = hashlib.file_digest(f, "sha256").hexdigest()
    (destination / "build.json").write_text(
        json.dumps(
            dict(
                rustc=version,
                native_cpu=args.native_cpu,
                mimalloc=args.mimalloc,
                sha256=artifacts,
                sources=sources,
                rustflags=flags,
            ),
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    print(f"Verified PGO artifacts in {destination}")


if __name__ == "__main__":
    main()
