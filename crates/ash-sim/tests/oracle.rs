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

#[test]
fn event_boundaries_match_the_fixed_clock() {
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../third_party/stronghold-protocol");
    for (round, seed) in [(1, 67), (2, 43), (3, 362), (1, 603)] {
        let case = Case::load(&root, round, Some(seed)).unwrap();
        let mut fixed = Battle::new(&case);
        let mut events = fixed.clone();
        let mut batched_ticks = 0;
        while events.reason.is_none() {
            let before = fixed.ticks;
            events.advance_to_event();
            while fixed.ticks < events.ticks {
                assert!(
                    fixed.reason.is_none(),
                    "event interval crossed the terminal tick"
                );
                fixed.step();
            }
            if fixed.ticks > before + 1 {
                batched_ticks += fixed.ticks - before;
            }
            assert_eq!(fixed.trace(), events.trace());
        }
        eprintln!(
            "round={round} seed={seed} grouped={batched_ticks} ticks={}",
            fixed.ticks
        );
    }
}
