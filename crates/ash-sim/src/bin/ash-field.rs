//! One diagnostic import per process. The oracle and its expected states are not inputs.
#![forbid(unsafe_code)]
use ash_sim::field::Field;
use serde_json::json;
use std::io::{self, BufWriter, Read, Write};
use std::process::ExitCode;

#[cfg(feature = "mimalloc")]
#[global_allocator]
static ALLOCATOR: mimalloc::MiMalloc = mimalloc::MiMalloc;

fn run() -> Result<bool, Box<dyn std::error::Error>> {
    let mut args = std::env::args().skip(1);
    let mode = args
        .next()
        .ok_or("usage: ash-field tick|buffs|redeploy|callback SEQ|battle|profile|run N|advance N < checkpoint.json (N may be terminal)")?;
    if matches!(
        mode.as_str(),
        "boss-run" | "boss-battle" | "boss-snapshot" | "boss-audit-pool"
    ) {
        use ash_sim::field::boss_group::BossGroup;
        let limit = if mode != "boss-battle" {
            match args
                .next()
                .as_deref()
                .ok_or("expected a sweep count or terminal")?
            {
                "terminal" => None,
                text if mode == "boss-snapshot" || mode == "boss-audit-pool" => {
                    Some(text.parse::<u32>()?)
                }
                text => Some(text.parse::<std::num::NonZeroU32>()?.get()),
            }
        } else {
            None
        };
        if args.next().is_some() {
            return Err("unexpected boss runner argument".into());
        }
        let mut group = BossGroup::load(io::stdin().lock())?;
        let mut out = BufWriter::new(io::stdout().lock());
        let result = if mode == "boss-run" {
            group.run(limit, |g| {
                serde_json::to_writer(&mut out, &g.frame()).map_err(|e| e.to_string())?;
                writeln!(out).map_err(|e| e.to_string())
            })
        } else if mode == "boss-audit-pool" {
            let n = limit.ok_or("pool audit requires a finite prefix")?;
            group.run(Some(n), |_| Ok(())).and_then(|()| {
                group.audit_pool_sweep(|field, at, seq, state| {
                    let mut row = json!({"at":at,"state":state});
                    if let Some(id) = seq {
                        row["seq"] = json!(id);
                    }
                    serde_json::to_writer(&mut out, &json!({"field":field,"boundary":row}))
                        .map_err(|e| e.to_string())?;
                    writeln!(out).map_err(|e| e.to_string())
                })
            })
        } else if mode == "boss-snapshot" {
            group.run(limit, |_| Ok(())).and_then(|()| {
                serde_json::to_writer(&mut out, &group.snapshot()).map_err(|e| e.to_string())
            })
        } else {
            group
                .resolve()
                .and_then(|value| out.write_all(&value).map_err(|e| e.to_string()))
        };
        if let Err(reason) = result {
            writeln!(out, "{}", json!({"at":"blocked","reason":reason}))?;
            out.flush()?;
            return Ok(false);
        }
        out.flush()?;
        return Ok(true);
    }
    if mode == "raw-bonds" {
        if args.next().is_some() {
            return Err("unexpected raw bond argument".into());
        }
        let mut bytes = Vec::new();
        io::stdin().read_to_end(&mut bytes)?;
        let state = ash_sim::raw_field::FieldCatalog::pinned()?.inspect_bonds(&bytes)?;
        serde_json::to_writer(io::stdout().lock(), &state)?;
        return Ok(true);
    }
    if mode == "death-phase" {
        let victim = args.next().ok_or("missing victim")?.parse::<u32>()?;
        let killer = args.next().map(|s| s.parse::<u32>()).transpose()?;
        if args.next().is_some() {
            return Err("unexpected death phase argument".into());
        }
        let mut field = Field::load(io::stdin().lock(), "death-phase")?;
        field.run_death_phase(victim, killer)?;
        serde_json::to_writer(io::stdout().lock(), &field)?;
        return Ok(true);
    }
    if mode == "skill-tick" {
        let id = args.next().ok_or("missing skill owner")?.parse::<u32>()?;
        if args.next().is_some() {
            return Err("unexpected skill argument".into());
        }
        let mut field = Field::load(io::stdin().lock(), "skill-tick")?;
        field.skill_step(id)?;
        serde_json::to_writer(io::stdout().lock(), &field)?;
        return Ok(true);
    }
    if mode == "raw-register" {
        let count = args.next().ok_or("expected kit count")?.parse::<usize>()?;
        if args.next().is_some() {
            return Err("unexpected kit argument".into());
        }
        let spec = serde_json::from_reader(io::stdin().lock())?;
        let state = ash_sim::raw_field::FieldCatalog::pinned()?.register_prefix(&spec, count)?;
        serde_json::to_writer(io::stdout().lock(), &state)?;
        return Ok(true);
    }
    if mode == "raw-roster" {
        if args.next().is_some() {
            return Err("unexpected raw roster argument".into());
        }
        let input: serde_json::Value = serde_json::from_reader(io::stdin().lock())?;
        let catalog = ash_sim::raw_field::FieldCatalog::pinned()?;
        if let Some(batch) = input.as_array() {
            let rows = batch
                .iter()
                .map(|spec| catalog.allocate_rosters(spec))
                .collect::<Result<Vec<_>, _>>()?;
            serde_json::to_writer(io::stdout().lock(), &rows)?;
        } else {
            serde_json::to_writer(io::stdout().lock(), &catalog.allocate_rosters(&input)?)?;
        }
        return Ok(true);
    }
    let raw = matches!(mode.as_str(), "construct" | "raw-battle" | "raw-run");
    let mode = match mode.as_str() {
        "raw-run" => "run",
        "raw-battle" => "battle",
        other => other,
    };
    if !matches!(
        mode,
        "callback"
            | "tick"
            | "audit-pool-tick"
            | "buffs"
            | "bossSync"
            | "run"
            | "advance"
            | "redeploy"
            | "battle"
            | "profile"
            | "construct"
    ) {
        return Err("unknown entry point".into());
    }
    let continuous = matches!(mode, "run" | "advance");
    let limit = if continuous {
        let n = args.next().ok_or("run requires a tick count or terminal")?;
        if n == "terminal" {
            None
        } else {
            Some(n.parse::<std::num::NonZeroU32>()?.get())
        }
    } else {
        None
    };
    let callback = if mode == "callback" {
        Some(
            args.next()
                .ok_or("missing callback sequence")?
                .parse::<u64>()?,
        )
    } else {
        None
    };
    if args.next().is_some() {
        return Err("unexpected argument".into());
    }
    let state = if raw {
        let mut input = Vec::new();
        io::stdin().read_to_end(&mut input)?;
        ash_sim::raw_field::FieldCatalog::pinned()?.construct(&input)?
    } else {
        Field::load(
            io::stdin().lock(),
            if continuous || matches!(mode, "battle" | "profile" | "audit-pool-tick") {
                "tick"
            } else {
                mode
            },
        )?
    };
    let mut out = BufWriter::new(io::stdout().lock());
    if mode == "construct" {
        serde_json::to_writer(&mut out, &state)?;
        out.flush()?;
        return Ok(true);
    }
    let mut print = |at: &str, seq: Option<u64>, state: &Field| -> Result<(), String> {
        let mut row = if matches!(
            at,
            "enemyBegin" | "enemyCooldown" | "enemyAttack" | "enemyEnd"
        ) {
            json!({"at":at,"state":state.enemy_trace(seq.ok_or("missing entity ID")?)?})
        } else if at == "allyTarget" {
            json!({"at":at,"state":state.target_trace(seq.ok_or("missing attacker")?)?})
        } else if matches!(at, "allySkill" | "allyEnd") {
            json!({"at":at,"state":state.ally_trace(seq.ok_or("missing entity ID")?)?})
        } else {
            json!({"at":at,"state":state})
        };
        if let Some(seq) = seq {
            row["seq"] = json!(seq);
        }
        serde_json::to_writer(&mut out, &row).map_err(|e| e.to_string())?;
        writeln!(out).map_err(|e| e.to_string())
    };
    let result = if let Some(seq) = callback {
        let mut state = state;
        state
            .callback_boundary(seq)
            .and_then(|_| print("return", Some(seq), &state))
    } else if mode == "profile" {
        state
            .profile_battle()
            .and_then(|row| serde_json::to_writer(&mut out, &row).map_err(|e| e.to_string()))
    } else if mode == "battle" {
        state
            .run_battle()
            .and_then(|bytes| out.write_all(&bytes).map_err(|e| e.to_string()))
    } else if mode == "advance" {
        let mut last = None;
        state
            .rollout(limit, |s| {
                last = Some(s.progress());
                Ok(())
            })
            .and_then(|_| serde_json::to_writer(&mut out, &last).map_err(|e| e.to_string()))
    } else if mode == "run" {
        state.rollout(limit, |s| print("frame", None, s))
    } else if mode == "redeploy" {
        let mut state = state;
        state
            .check_redeploys()
            .and_then(|_| print("redeploy", None, &state))
    } else if mode == "bossSync" {
        let mut state = state;
        state
            .boss_sync()
            .and_then(|_| print("bossSync", None, &state))
    } else if mode == "audit-pool-tick" {
        state.audit_pool_tick(&mut print)
    } else if mode == "tick" {
        state.advance(&mut print)
    } else {
        state
            .buff_phase()
            .and_then(|state| print("buffs", None, &state))
    };
    if let Err(blocker) = result {
        writeln!(out, "{}", json!({"at":"blocked","reason":blocker}))?;
        out.flush()?;
        return Ok(false);
    }
    out.flush()?;
    Ok(true)
}
fn main() -> ExitCode {
    match run() {
        Ok(true) => ExitCode::SUCCESS,
        Ok(false) => ExitCode::from(2),
        Err(error) => {
            eprintln!("{error}");
            ExitCode::FAILURE
        }
    }
}
