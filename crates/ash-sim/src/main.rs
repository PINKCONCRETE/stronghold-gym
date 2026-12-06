use ash_sim::{
    battle::Battle,
    data::{Case, Error},
    rng::{Rng, derive_seed},
};
use rayon::prelude::*;
use serde_json::json;
use std::{
    env,
    hint::black_box,
    io::{self, BufWriter, Write},
    path::Path,
    time::Instant,
};

fn main() -> Result<(), Error> {
    let mut args = env::args().skip(1);
    let command = args
        .next()
        .ok_or("usage: ash-sim trace ROUND [SEED] | bench ROUND N THREADS [SEED] | rng")?;
    if command == "rng" {
        let mut out = BufWriter::new(io::stdout().lock());
        for seed in [0, 1, 0xffff_ffff, 0x92d4_860b] {
            let mut rng = Rng::new(seed);
            writeln!(out, "{}", derive_seed(seed, "波🌙"))?;
            for _ in 0..1024 {
                let f = rng.next_f64();
                writeln!(out, "{} {:016x}", rng.state(), f.to_bits())?;
            }
            let mut helper = Rng::new(seed);
            helper.next_u32();
            let mut copy = helper;
            let clone_draw = copy.next_u32();
            let n = helper.int(0);
            let empty = helper.pick::<i32>(&[]);
            let no_weights = helper.weighted(&[-1, 0], |v| f64::from(*v));
            let range = helper.range(-3.0, 4.0);
            let chance = helper.chance(0.37);
            let mut order = [1, 2, 3, 4, 5];
            helper.shuffle(&mut order);
            let pick = helper.weighted(&[-1, 0, 1, 3], |v| f64::from(*v));
            writeln!(
                out,
                "{}",
                json!([
                    clone_draw,
                    n,
                    empty,
                    no_weights,
                    format!("{:016x}", range.to_bits()),
                    chance,
                    order,
                    pick,
                    helper.state()
                ])
            )?;
        }
        return Ok(());
    }
    let round = args.next().ok_or("missing round")?.parse()?;
    let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../../third_party/stronghold-protocol");
    let load_case = |arg: Option<String>| -> Result<Case, Error> {
        Case::load(&root, round, arg.map(|s| s.parse()).transpose()?)
    };
    match command.as_str() {
        "trace" => {
            let case = load_case(args.next())?;
            let mut out = BufWriter::new(io::stdout().lock());
            let mut battle = Battle::new(&case);
            while battle.reason.is_none() {
                battle.step();
                serde_json::to_writer(&mut out, &battle.trace())?;
                writeln!(out)?;
            }
        }
        "bench" => {
            let count: usize = args.next().ok_or("missing battle count")?.parse()?;
            let threads: usize = args.next().ok_or("missing thread count")?.parse()?;
            if count == 0 || threads == 0 {
                return Err("count and threads must be positive".into());
            }
            let case = load_case(args.next())?;
            let pool = rayon::ThreadPoolBuilder::new()
                .num_threads(threads)
                .build()?;
            let run = || {
                let mut b = Battle::new(black_box(&case));
                b.run();
                black_box(u64::from(b.ticks))
            };
            pool.install(|| {
                (0..threads * 2).into_par_iter().for_each(|_| {
                    run();
                })
            });
            let start = Instant::now();
            let ticks: u64 = pool.install(|| (0..count).into_par_iter().map(|_| run()).sum());
            let seconds = start.elapsed().as_secs_f64();
            println!(
                "{}",
                json!({"round":round,"threads":threads,"battles":count,"seconds":seconds,
                "battles_per_second":count as f64/seconds,"ticks":ticks})
            );
        }
        _ => return Err("unknown command".into()),
    }
    Ok(())
}
