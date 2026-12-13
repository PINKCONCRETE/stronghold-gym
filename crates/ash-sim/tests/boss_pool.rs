use ash_sim::boss_pool::{BossPool, CreditCursor, Seat};
use serde::Deserialize;
use std::process::Command;

#[derive(Deserialize)]
struct Hit {
    seat: Option<u8>,
    amount: f64,
    replay: bool,
    dealt: f64,
    hp: f64,
    credits: [f64; 4],
}

#[derive(Deserialize)]
struct Scenario {
    seed: u32,
    hp: f64,
    ack: f64,
    ops: Vec<Hit>,
}

#[test]
fn shared_pool_matches_node_per_hit() {
    let oracle = Command::new("node")
        .arg(concat!(env!("CARGO_MANIFEST_DIR"), "/tests/boss_pool.mjs"))
        .output()
        .expect("run pinned Node shared pool");
    assert!(
        oracle.status.success(),
        "{}",
        String::from_utf8_lossy(&oracle.stderr)
    );
    let rows = String::from_utf8(oracle.stdout).unwrap();
    assert_eq!(rows.lines().count(), 64);
    for row in rows.lines() {
        let case: Scenario = serde_json::from_str(row).unwrap();
        let mut pool = BossPool::new(case.hp);
        let mut replay = CreditCursor::new(case.ack);
        for (i, hit) in case.ops.into_iter().enumerate() {
            let seat = hit.seat.map(|s| Seat::try_from(s).unwrap());
            let dealt = if hit.replay {
                replay.damage(&mut pool, seat, hit.amount)
            } else {
                pool.damage(seat, hit.amount)
            };
            assert_eq!(
                (dealt, pool.hp(), pool.by_seat()),
                (hit.dealt, hit.hp, &hit.credits),
                "seed {} field operation {i}",
                case.seed
            );
        }
    }
}
