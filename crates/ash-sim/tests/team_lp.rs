use ash_sim::team_lp::split_team_lp;
use serde::Deserialize;
use std::process::Command;

#[derive(Deserialize)]
struct Case {
    remaining: f64,
    entry: [Option<u32>; 4],
    shares: [Option<u32>; 4],
}

#[test]
fn public_shares_match_frozen_node() {
    let output = Command::new("node")
        .arg(concat!(env!("CARGO_MANIFEST_DIR"), "/tests/team_lp.mjs"))
        .output()
        .expect("run frozen team LP oracle");
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let lines = String::from_utf8(output.stdout).unwrap();
    assert_eq!(lines.lines().count(), 512);
    for (i, line) in lines.lines().enumerate() {
        let case: Case = serde_json::from_str(line).unwrap();
        assert_eq!(
            split_team_lp(case.remaining, case.entry).unwrap(),
            case.shares,
            "case {i}"
        );
    }
}
