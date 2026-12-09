use ash_sim::{battle::Battle, data::Case};
use std::path::Path;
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

#[test]
fn mid_flight_branch_keeps_rng_timers_and_route_progress() {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../third_party/stronghold-protocol");
    let case = Case::load(&root, 1, Some(603)).unwrap();
    let mut parent = Battle::new(&case);
    for _ in 0..727 {
        parent.step();
    }
    let before = parent.trace();
    let mut branch = parent.clone();
    branch.run();
    assert_eq!(parent.trace(), before);
    parent.run();
    assert_eq!(branch.trace(), parent.trace());
}
