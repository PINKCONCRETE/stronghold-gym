use ash_sim::{rng::Rng, shop_pool::ShopPool};
use serde::Deserialize;
use std::{collections::HashSet, path::Path, process::Command};

#[derive(Deserialize)]
struct Trace {
    mode: String,
    seed: u32,
    banned: HashSet<String>,
    ids: Vec<String>,
    initial: Vec<i64>,
    ops: Vec<Operation>,
}
#[derive(Deserialize)]
struct Operation {
    kind: String,
    id: usize,
    count: u32,
    changed: u32,
    raw: i64,
    level: u8,
    tier: Option<u8>,
    rolled: Option<usize>,
    state: u32,
    available: HashSet<String>,
    bias: HashSet<String>,
    item: Option<String>,
    item_state: u32,
}

#[test]
fn stock_rolls_and_rng_match_real_mode_tables() {
    let root = Path::new(env!("CARGO_MANIFEST_DIR"));
    let oracle = Command::new("node")
        .arg(root.join("tests/shop_pool.mjs"))
        .output()
        .unwrap();
    assert!(
        oracle.status.success(),
        "{}",
        String::from_utf8_lossy(&oracle.stderr)
    );
    let rows = String::from_utf8(oracle.stdout).unwrap();
    assert_eq!(rows.lines().count(), 8);
    for row in rows.lines() {
        let trace: Trace = serde_json::from_str(row).unwrap();
        let mut pool = ShopPool::load(
            &root.join("../../third_party/stronghold-protocol"),
            &trace.mode,
            &trace.banned,
        )
        .unwrap();
        assert_eq!(pool.ids().collect::<Vec<_>>(), trace.ids);
        let saved = pool.clone();
        let mut rng = Rng::new(trace.seed);
        let mut item_rng = Rng::new(trace.seed + 11);
        for (i, op) in trace.ops.into_iter().enumerate() {
            let n = match op.kind.as_str() {
                "show" => pool.take(op.id, op.count, true),
                "grant" => pool.take(op.id, op.count, false),
                "give" => pool.give(op.id, op.count),
                _ => unreachable!(),
            };
            assert_eq!(
                (
                    n,
                    pool.raw_stock()[op.id],
                    pool.roll(&mut rng, op.level, op.tier),
                    rng.state()
                ),
                (op.changed, op.raw, op.rolled, op.state),
                "{} seed {} op {i}",
                trace.mode,
                trace.seed
            );
            assert_eq!(
                (
                    pool.roll_item(
                        &mut item_rng,
                        op.level,
                        |id| op.available.contains(id),
                        Some(&op.bias)
                    ),
                    item_rng.state()
                ),
                (op.item.as_deref(), op.item_state),
                "{} seed {} item op {i}",
                trace.mode,
                trace.seed
            );
        }
        assert_eq!(saved.raw_stock(), trace.initial);
    }
}
