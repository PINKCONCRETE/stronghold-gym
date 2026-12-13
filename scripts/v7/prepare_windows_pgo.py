"""Prepare a project-local profiler for x86_64-pc-windows-gnu using Rust distribution files."""

from __future__ import annotations

import argparse
import hashlib
import os
import re
import subprocess
import tarfile
import tomllib
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.request import urlopen

HOST = "x86_64-pc-windows-gnu"
TARGET = "x86_64-pc-windows-gnullvm"


def archive(root: Path, package: str, target: str, cache: Path, download: bool) -> Path:
    manifest = root / "lib/rustlib/multirust-channel-manifest.toml"
    with manifest.open("rb") as f:
        entry = tomllib.load(f)["pkg"][package]["target"][target]
    url = str(entry["xz_url"])
    if not url.startswith("https://static.rust-lang.org/dist/"):
        raise ValueError("Expected a Rust distribution archive")
    path = cache / url.rsplit("/", 1)[1]
    if not path.exists():
        if not download:
            raise FileNotFoundError(f"{path} is missing. Use --download to fetch {url}")
        print(f"Downloading {path.name}", flush=True)
        with urlopen(url, timeout=120) as response:
            data = response.read()
        if hashlib.sha256(data).hexdigest() != entry["xz_hash"]:
            raise ValueError(f"Rust distribution digest mismatch for {path.name}")
        path.write_bytes(data)
    with path.open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != entry["xz_hash"]:
            raise ValueError(f"Rust distribution digest mismatch for {path.name}")
    return path


def member(path: Path, pattern: str) -> bytes:
    with tarfile.open(path, "r:xz") as source:
        for entry in source:
            if entry.isfile() and re.fullmatch(pattern, entry.name):
                reader = source.extractfile(entry)
                if reader is not None:
                    return reader.read()
    raise FileNotFoundError(f"{pattern} not found in {path}")


def prepare(root: Path, dest: Path, cache: Path, download: bool) -> None:
    cache.mkdir(parents=True, exist_ok=True)
    dest.mkdir(parents=True, exist_ok=True)
    tools = archive(root, "llvm-tools-preview", HOST, cache, download)
    src = archive(root, "rust-src", "*", cache, download)
    std = archive(root, "rust-std", TARGET, cache, download)
    for tool in ("llvm-profdata", "llvm-ar"):
        binary = member(tools, rf".*/rustlib/{HOST}/bin/{tool}\.exe")
        (dest / f"{tool}.exe").write_bytes(binary)
    wrapper = member(src, r".*/library/profiler_builtins/src/lib\.rs")
    runtime = member(std, rf".*/rustlib/{TARGET}/lib/libprofiler_builtins-\w+\.rlib")
    env = dict(os.environ, PATH=f"{root / 'bin'}{os.pathsep}{os.environ['PATH']}")
    with TemporaryDirectory(dir=dest) as tmp:
        work = Path(tmp)
        # Only use native COFF objects from the same LLVM version and Windows
        # ABI. Rust metadata for the gnullvm target is not compatible with GNU.
        lib = work / "source.rlib"
        lib.write_bytes(runtime)
        ar = str(dest / "llvm-ar.exe")
        members = subprocess.check_output([ar, "t", lib], text=True, env=env).splitlines()
        objs = [name for name in members if re.fullmatch(r"[0-9a-f]+-\w+\.o", name)]
        if not any(name.endswith("-InstrProfilingRuntime.o") for name in objs):
            raise ValueError("No LLVM profiling runtime in the selected Rust distribution")
        subprocess.run([ar, "x", lib, *objs], cwd=work, env=env, check=True)
        subprocess.run([ar, "rcs", "libllvmprofiler.a", *objs], cwd=work, env=env, check=True)
        # Restrict internal Rust features to the exact compiler-owned wrapper.
        # The workspace itself always builds with the ordinary stable compiler.
        subprocess.run(
            [
                "rustc",
                "--edition=2024",
                "--crate-name=profiler_builtins",
                "--crate-type=rlib",
                "-Copt-level=3",
                "-Lnative=.",
                "-lstatic=llvmprofiler",
                "-o",
                dest / "libprofiler_builtins.rlib",
                "-",
            ],
            input=wrapper,
            cwd=work,
            check=True,
            env=dict(env, RUSTC_BOOTSTRAP="profiler_builtins"),
        )
        sample = work / "smoke.exe"
        subprocess.run(
            ["rustc", "-L", dest, f"-Cprofile-generate={work}", "-o", sample, "-"],
            input=b"fn main() {}",
            cwd=work,
            env=env,
            check=True,
        )
        subprocess.run(
            [sample], cwd=work, check=True, env=dict(env, LLVM_PROFILE_FILE="probe.profraw")
        )
        subprocess.run(
            [dest / "llvm-profdata.exe", "merge", "probe.profraw", "-o", "probe.profdata"],
            cwd=work,
            env=env,
            check=True,
        )
    print(f"Verified local profiling runtime in {dest}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--cache", type=Path, default=Path("target/rust-dist"))
    parser.add_argument(
        "--download", action="store_true", help="Fetch missing official Rust archives"
    )
    args = parser.parse_args()
    version = subprocess.check_output(["rustc", "-Vv"], text=True).splitlines()
    if f"host: {HOST}" not in version:
        parser.error(f"Only needed for {HOST} without profiler_builtins")
    root = Path(subprocess.check_output(["rustc", "--print", "sysroot"], text=True).strip())
    prepare(root, args.output.resolve(), args.cache.resolve(), args.download)


if __name__ == "__main__":
    main()
