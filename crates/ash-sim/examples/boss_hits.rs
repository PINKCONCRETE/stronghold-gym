//! Reference for the batched shared-Boss damage experiment (binary stdin/stdout).
use ash_sim::boss_pool::{BossPool, Seat};
use std::{
    env,
    hint::black_box,
    io::{self, Read, Write},
    time::Instant,
};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<usize> = env::args()
        .skip(1)
        .map(|s| s.parse())
        .collect::<Result<_, _>>()?;
    let [rows, hits, repeats] = args[..] else {
        return Err("expected rows hits repeats".into());
    };
    let mut bytes = Vec::new();
    io::stdin().read_to_end(&mut bytes)?;
    let stride = 8 + 9 * hits;
    if rows == 0 || repeats == 0 || bytes.len() != rows * stride {
        return Err("invalid workload".into());
    }
    let mut states = Vec::with_capacity(rows);
    for record in bytes.chunks_exact(stride) {
        let hp = f64::from_le_bytes(record[..8].try_into()?);
        let tape = record[8..]
            .as_chunks::<9>()
            .0
            .iter()
            .map(|h| {
                Ok::<_, Box<dyn std::error::Error>>((
                    if h[8] == 4 {
                        None
                    } else {
                        Some(Seat::try_from(h[8])?)
                    },
                    f64::from_le_bytes(h[..8].try_into()?),
                ))
            })
            .collect::<Result<Vec<_>, _>>()?;
        states.push((hp, tape));
    }
    let mut output = vec![[0.; 5]; rows];
    let mut run = || {
        for ((hp, tape), row) in states.iter().zip(&mut output) {
            let mut pool = BossPool::new(*hp);
            for &(seat, damage) in tape {
                pool.damage(seat, damage);
            }
            row[0] = pool.hp();
            row[1..].copy_from_slice(pool.by_seat());
        }
        black_box(&output);
    };
    run();
    let mut times = Vec::new();
    for _ in 0..repeats {
        let start = Instant::now();
        run();
        times.push(start.elapsed().as_secs_f64());
    }
    eprintln!("{}", serde_json::to_string(&times)?);
    let mut stdout = io::BufWriter::new(io::stdout().lock());
    for row in output {
        for v in row {
            stdout.write_all(&v.to_le_bytes())?;
        }
    }
    Ok(())
}
