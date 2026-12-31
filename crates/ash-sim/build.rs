//! Derive the two native lookup tables from the pinned, unmodified checkout.
//! Keep generated game data in Cargo's output directory, outside the source tree.
use std::{
    env,
    path::{Path, PathBuf},
    process::Command,
};

// Merely moving to another commit with identical data must invalidate the
// build too. Resolve git paths via git so worktrees and submodules both work.
fn watch_revision(protocol: &Path) {
    let git = |args: &[&str]| {
        let output = Command::new("git")
            .current_dir(protocol)
            .args(args)
            .output()
            .expect("Git is needed to check the selected rules");
        output
            .status
            .success()
            .then(|| String::from_utf8(output.stdout).unwrap().trim().to_owned())
    };
    let mut names = vec!["HEAD".to_string(), "packed-refs".to_string()];
    if let Some(reference) = git(&["symbolic-ref", "-q", "HEAD"]) {
        names.push(reference);
    }
    for name in names {
        let path = git(&["rev-parse", "--path-format=absolute", "--git-path", &name])
            .expect("Expected the rules checkout to be a Git repository");
        let path = Path::new(&path);
        if let Some(existing) = path.ancestors().find(|p| p.exists()) {
            if existing.is_file() || name.starts_with("refs/") {
                println!("cargo:rerun-if-changed={}", existing.display());
            }
        }
    }
}

fn main() {
    let root = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..");
    let out = PathBuf::from(env::var_os("OUT_DIR").expect("missing Cargo output directory"));
    println!("cargo:rerun-if-env-changed=ASH_PREVIEW_PROTOCOL");
    let (protocol, track) = match env::var_os("ASH_PREVIEW_PROTOCOL") {
        Some(path) => (PathBuf::from(path), "preview"),
        None => (root.join("third_party/stronghold-protocol"), "season01"),
    };
    assert!(protocol.is_absolute(), "use an absolute protocol path");
    watch_revision(&protocol);
    let pin = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("rules")
        .join(format!("{track}.rev"));
    println!("cargo:rerun-if-changed={}", pin.display());
    let rev = std::fs::read_to_string(pin).expect("missing protocol pin");
    let rev = rev.trim();
    assert!(rev.len() == 40 && rev.bytes().all(|b| b.is_ascii_hexdigit()));
    println!(
        "cargo:rustc-env=ASH_COMPILED_PROTOCOL={}",
        protocol.display()
    );
    println!("cargo:rustc-env=ASH_COMPILED_TRACK={track}");
    println!("cargo:rustc-env=ASH_COMPILED_REVISION={rev}");
    println!("cargo:rustc-check-cfg=cfg(ash_preview)");
    if track == "preview" {
        println!("cargo:rustc-cfg=ash_preview");
    }
    assert!(
        protocol.join("server/data.js").is_file(),
        "Run git submodule update --init and install the pinned Node dependencies first"
    );
    for input in ["server", "shared", "data"] {
        println!("cargo:rerun-if-changed={}", protocol.join(input).display());
    }
    let scripts = root.join("scripts/v7");
    for entry in scripts.read_dir().expect("missing compiler scripts") {
        let path = entry.unwrap().path();
        if path.extension().is_some_and(|ext| ext == "mjs") {
            println!("cargo:rerun-if-changed={}", path.display());
        }
    }
    for name in ["field", "opening"] {
        if track == "preview" && name == "field" {
            // The new cast and attack clock has not passed frame parity.
            // There is deliberately no field catalog in an opening-only build.
            continue;
        }
        let status = Command::new("node")
            .current_dir(&root)
            .args(["--import", "./scripts/v7/catalog_source.mjs"])
            .arg(format!("scripts/v7/compile_{name}_catalog.mjs"))
            .arg(out.join(format!("{name}_catalog.json")))
            .status()
            .expect("Node.js 22+ is required to compile the native catalogs");
        assert!(
            status.success(),
            "Cannot compile the {name} catalog. Verify the submodule and run npm ci --prefix third_party/stronghold-protocol --omit=dev --ignore-scripts."
        );
    }
}
