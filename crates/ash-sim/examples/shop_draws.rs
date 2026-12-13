//! Fixed ordinary-shop workload; run the same example before and after a pool change.
use ash_sim::{rng::Rng, shop_pool::ShopPool};
use std::{collections::HashSet, env, hint::black_box, path::Path, time::Instant};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let root = env::args().nth(1).ok_or("supply the protocol directory")?;
    let base = ShopPool::load(Path::new(&root), "mode_multi_abyss", &HashSet::new())?;
    let n = base.raw_stock().len();
    let mut times = Vec::new();
    let mut checksum = 0_u64;
    let mut state = 0;
    for trial in 0..8 {
        let mut pool = base.clone();
        let mut rng = Rng::new(2042);
        let mut digest = 0_u64;
        let t = Instant::now();
        for i in 0..500_000_usize {
            let id = (i / 4) % n;
            match i % 8 {
                0 => {
                    pool.take(id, 3, true);
                }
                4 => {
                    pool.give(id, 3);
                }
                _ => {}
            }
            let level = 1 + (i % 6) as u8;
            let pick = pool.roll(&mut rng, level, (i % 5 == 0).then_some(level));
            digest = digest
                .wrapping_mul(31)
                .wrapping_add(pick.unwrap_or(n) as u64);
        }
        let elapsed = t.elapsed().as_secs_f64();
        black_box(&pool);
        if trial != 0 {
            times.push(elapsed);
        }
        checksum = digest;
        state = rng.state();
    }
    println!(
        "{}",
        serde_json::json!({"draws":500_000,"seconds":times,"seed":2042,"checksum":checksum.to_string(),"rng":state})
    );
    Ok(())
}
