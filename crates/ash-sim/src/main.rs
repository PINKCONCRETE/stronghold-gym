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
    io::{self, BufRead, BufWriter, Write},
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
    if command == "bounty-plans" {
        use ash_sim::waves::{BountySeat, WaveBook};
        let protocol = args.next().ok_or("missing protocol directory")?;
        let book = WaveBook::load(Path::new(&protocol))?;
        let mut out = BufWriter::new(io::stdout().lock());
        for line in io::stdin().lock().lines() {
            let (mode_id, seed, round, solo, boss, seats): (
                String,
                u32,
                usize,
                bool,
                bool,
                Vec<BountySeat>,
            ) = serde_json::from_str(&line?)?;
            let mode = book.for_mode(&mode_id)?;
            let setup = mode.setup(&mut Rng::new(seed))?;
            let wave = mode.field(&setup, round, solo)?;
            serde_json::to_writer(&mut out, &mode.field_spawns(round, &wave, &seats, boss)?)?;
            writeln!(out)?;
            out.flush()?;
        }
        return Ok(());
    }
    if command == "unite-plans" {
        let protocol = args.next().ok_or("missing protocol directory")?;
        let book = ash_sim::waves::WaveBook::load(Path::new(&protocol))?;
        let mut out = BufWriter::new(io::stdout().lock());
        for line in io::stdin().lock().lines() {
            let (helpers, leaks): (usize, Vec<serde_json::Value>) = serde_json::from_str(&line?)?;
            serde_json::to_writer(&mut out, &book.unite(helpers, &leaks)?)?;
            writeln!(out)?;
            out.flush()?;
        }
        return Ok(());
    }
    if command == "wave-plans" {
        let protocol = args.next().ok_or("missing protocol directory")?;
        let book = ash_sim::waves::WaveBook::load(Path::new(&protocol))?;
        let mut out = BufWriter::new(io::stdout().lock());
        for line in io::stdin().lock().lines() {
            let (mode_id, seed): (String, u32) = serde_json::from_str(&line?)?;
            let mode = book.for_mode(&mode_id)?;
            let mut rng = Rng::new(seed);
            let setup = mode.setup(&mut rng)?;
            let mut waves = Vec::new();
            for round in 1..=mode.hidden_round().unwrap_or(mode.boss_round()) {
                waves.push(mode.field(&setup, round, false)?);
                if round == mode.boss_round() || Some(round) == mode.hidden_round() {
                    waves.push(mode.field(&setup, round, true)?);
                }
            }
            serde_json::to_writer(
                &mut out,
                &json!({"setup": setup, "rng": rng.state(), "waves": waves}),
            )?;
            writeln!(out)?;
            out.flush()?;
        }
        return Ok(());
    }
    let round = args.next().ok_or("missing round")?.parse()?;
    let root = env::var_os("ASH_PROTOCOL_ROOT")
        .map(std::path::PathBuf::from)
        .unwrap_or_else(|| {
            Path::new(env!("CARGO_MANIFEST_DIR")).join("../../third_party/stronghold-protocol")
        });
    let load_case = |arg: Option<String>| -> Result<Case, Error> {
        Case::load(&root, round, arg.map(|s| s.parse()).transpose()?)
    };
    match command.as_str() {
        "case" => {
            serde_json::to_writer(io::stdout().lock(), &load_case(args.next())?)?;
        }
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
        "bench" | "bench-events" => {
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
                if command == "bench-events" {
                    while b.reason.is_none() {
                        b.advance_to_event();
                    }
                } else {
                    b.run();
                }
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
