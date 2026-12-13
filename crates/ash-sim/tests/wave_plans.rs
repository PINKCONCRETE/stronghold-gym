use std::process::Command;

#[test]
fn wave_plans_match_the_frozen_release() {
    assert!(
        Command::new("node")
            .arg(concat!(env!("CARGO_MANIFEST_DIR"), "/tests/wave_plans.mjs"))
            .arg(env!("CARGO_BIN_EXE_ash-sim"))
            .status()
            .expect("start frozen wave oracle")
            .success()
    );
}

#[test]
fn bounty_hosts_match_the_frozen_release() {
    assert!(
        Command::new("node")
            .arg(concat!(
                env!("CARGO_MANIFEST_DIR"),
                "/tests/bounty_plans.mjs"
            ))
            .arg(env!("CARGO_BIN_EXE_ash-sim"))
            .status()
            .expect("start bounty oracle")
            .success()
    );
}
