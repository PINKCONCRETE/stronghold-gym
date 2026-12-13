"""Profile an isolated Rust build and compare every settlement to the recorded Oracle."""

import argparse
import gzip
import hashlib
import io
import json
import re
import shutil
import subprocess
import tarfile
import tempfile
from pathlib import Path

CASES = ["r13-from-zero", "r13-normal", "r13-unseen", "r13-variant"]
PGO_FIELDS = ("r13-from-zero", "r13-normal")
PGO_SEED = 97330
ARCHIVE = Path("research/v7/raw/v72")
DECL = re.compile(r"(?m)^[ \t]*(?:pub(?:\([^)\n]*\))?\s+)?fn\s+(\w+)[^;{]*\{")
DRIVER = """
fn main() {
    use std::io::Read;
    let mut input = Vec::new();
    std::io::stdin().read_to_end(&mut input).unwrap();
    let mode = std::env::args().nth(1).unwrap();
    let load = || ash_sim::field::Field::load(input.as_slice(), "tick").unwrap();
    let (bytes, metrics) = ash_sim::profile_scopes::measure(&mode, load);
    let receipt: serde_json::Value = serde_json::from_slice(&bytes).unwrap();
    println!("{}", serde_json::json!({"receipt":receipt,"metrics":metrics}));
}
"""
RAW_LOADER = """
    let raw = mode.starts_with("raw-");
    let mode = mode.strip_prefix("raw-").unwrap_or(&mode);
    let catalog = raw.then(|| ash_sim::raw_field::FieldCatalog::pinned().unwrap());
    let load = || match catalog {
        Some(catalog) => catalog.construct(&input).unwrap(),
        None => load(),
    };
"""


def opening_cases() -> dict[str, tuple[bytes, dict[str, object]]]:
    archive = ARCHIVE.parent / "v73/policy-normal.json.gz"
    cases = {}
    for match in json.loads(gzip.decompress(archive.read_bytes()))["cases"]:
        if match["seed"] in (97330, 97319, 1761):
            for field, receipt in zip(match["fields"], match["receipts"], strict=True):
                name = f"{match['seed']}-{field['fieldId']}"
                cases[name] = (json.dumps(field, separators=(",", ":")).encode(), receipt)
    if len(cases) != 12:
        raise ValueError("Expected four R1 seats for each of three recorded matches")
    return cases


def build(rev, folder, target, raw):
    if rev == "working":
        folder.mkdir(parents=True, exist_ok=True)
        for name in ("Cargo.toml", "Cargo.lock"):
            shutil.copyfile(name, folder / name)
        shutil.copytree("crates", folder / "crates")
    else:
        data = subprocess.check_output(
            ["git", "archive", rev, "Cargo.toml", "Cargo.lock", "crates"]
        )
        with tarfile.open(fileobj=io.BytesIO(data)) as archive:
            archive.extractall(folder, filter="data")
    # Recent runtimes compile the frozen wave rules into the binary. Read the
    # gitlink for this revision so a different checkout of the Oracle is harmless.
    protocol = Path("third_party/stronghold-protocol")
    pinned = subprocess.check_output(
        ["git", "rev-parse", f"{'HEAD' if rev == 'working' else rev}:{protocol.as_posix()}"],
        text=True,
    ).strip()
    version = "data/versions/act3autochess-v3_1_1"
    tables = [
        f"{version}/{name}.json"
        for name in ("config", "bosses", "enemies", "factions", "stages", "waves")
    ]
    data = subprocess.check_output(["git", "-C", protocol, "archive", pinned, *tables])
    with tarfile.open(fileobj=io.BytesIO(data)) as archive:
        archive.extractall(folder / protocol, filter="data")
    src = folder / "crates/ash-sim/src"
    fingerprint = hashlib.sha256()
    for path in sorted(src.rglob("*")):
        if path.is_file() and path.name not in ("profile_scopes.rs", "v73-profile.rs"):
            fingerprint.update(path.relative_to(src).as_posix().encode())
            fingerprint.update(path.read_bytes())
    names = ["outside"]
    for file in [src / "field.rs", *(sorted((src / "field").glob("*.rs"))), src / "grid.rs"]:
        code = file.read_text(encoding="utf-8")

        def instrument(match, stem=file.stem, source=code):
            label = stem + "::" + match[1]
            if label in names:
                label += "#" + str(source.count("\n", 0, match.start()) + 1)
            names.append(label)
            return (
                match[0] + f"\nlet _v73_scope = crate::profile_scopes::enter({len(names) - 1});\n"
            )

        file.write_text(DECL.sub(instrument, code), encoding="utf-8")
    names_rs = ",\n".join(json.dumps(name) for name in names)
    profile = Path(__file__).with_name("profile_scopes.rs").read_text(encoding="utf-8")
    (src / "profile_scopes.rs").write_text(
        profile + "\nconst NAMES: &[&str] = &[" + names_rs + "];\n", encoding="utf-8"
    )
    with (src / "lib.rs").open("a", encoding="utf-8") as lib:
        lib.write("\npub mod profile_scopes;\n")
    driver = DRIVER
    if raw:
        if not (src / "raw_field.rs").exists():
            raise ValueError(f"{rev} predates the raw field constructor")
        driver = DRIVER.replace("    let (bytes, metrics)", RAW_LOADER + "    let (bytes, metrics)")
    (src / "bin/v73-profile.rs").write_text(driver, encoding="utf-8")
    subprocess.run(
        [
            "cargo",
            "build",
            "--locked",
            "--offline",
            "--release",
            "--target-dir",
            target,
            "-p",
            "ash-sim",
            "--bin",
            "v73-profile",
        ],
        cwd=folder,
        check=True,
    )
    return fingerprint.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--revision", default="e1ab747")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--cpus", nargs="+", type=int, default=[0, 2, 4, 6])
    parser.add_argument("--opening", action="store_true", help="Profile verified raw R1 fields")
    parser.add_argument("--also-opening", type=Path, help="Save R1 separately using the same build")
    args = parser.parse_args()
    if args.also_opening and (args.opening or args.also_opening.resolve() == args.output.resolve()):
        parser.error("--also-opening requires a separate output path and the default R13 panel")
    rev = (
        "working"
        if args.revision == "working"
        else subprocess.check_output(["git", "rev-parse", args.revision], text=True).strip()
    )
    folder = Path("runs/v73") / ("profile-" + rev[:8])
    folder.mkdir(parents=True, exist_ok=True)
    # Never merge an old instrumented source tree into a newer checkout.
    # Only Cargo's build cache is shared between invocations.
    with tempfile.TemporaryDirectory(dir=folder) as source:
        fingerprint = build(
            rev,
            Path(source),
            (folder / "target").resolve(),
            args.opening or args.also_opening is not None,
        )
    import psutil

    psutil.Process().cpu_affinity(args.cpus)
    info = {"revision": rev, "sourceSha256": fingerprint, "affinity": args.cpus}
    measure(folder, args.output, info, args.opening)
    if args.also_opening:
        measure(folder, args.also_opening, info, True)


def measure(folder, output, info, opening):
    out = {**info, "cases": {}}
    cases = {}
    if opening:
        cases = opening_cases()
    else:
        for case in CASES:
            raw = gzip.decompress((ARCHIVE / case / "input.json.gz").read_bytes())
            result = json.loads(gzip.decompress((ARCHIVE / case / "result.json.gz").read_bytes()))
            cases[case] = (raw, result)
    for case, (raw, result) in cases.items():
        measures = {}
        for mode in ["warmup", "sample", "alloc"]:
            row = json.loads(
                subprocess.check_output(
                    [folder / "target/release/v73-profile", "raw-" + mode if opening else mode],
                    input=raw,
                )
            )
            if row["receipt"] != result:
                raise ValueError(f"{case} {mode}: terminal receipt differs from Oracle")
            measures[mode] = row["metrics"]
        out["cases"][case] = measures
        print(case, flush=True)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_bytes(gzip.compress(json.dumps(out, separators=(",", ":")).encode(), mtime=0))


if __name__ == "__main__":
    main()
