//! Derive the two native lookup tables from the pinned, unmodified checkout.
//! Keep generated game data in Cargo's output directory, outside the source tree.
use std::{env, path::PathBuf, process::Command};

fn main() {
    let root = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..");
    let out = PathBuf::from(env::var_os("OUT_DIR").expect("missing Cargo output directory"));
    let protocol = root.join("third_party/stronghold-protocol");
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
        let status = Command::new("node")
            .current_dir(&root)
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
