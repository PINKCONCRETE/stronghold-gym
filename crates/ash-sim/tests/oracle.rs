use std::process::Command;

#[test]
fn release_oracle_matches_every_tick() {
    let status = Command::new("node")
        .arg(concat!(env!("CARGO_MANIFEST_DIR"), "/oracle.mjs"))
        .args(["check", env!("CARGO_BIN_EXE_ash-sim")])
        .status()
        .expect("start the Node reference engine");
    assert!(status.success());
}
