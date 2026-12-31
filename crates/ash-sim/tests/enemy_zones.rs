//! A first-round purchase supplies the attacker. Changing only the wave creates
//! isolated and overlapping clouds and an independent silence-aware resistance case.
#![cfg(not(ash_preview))]

#[allow(dead_code)]
mod field_parity;
use ash_sim::opening::MatchOpening;
use field_parity::{run, verify};
use serde_json::{Value, json};

const SEED: u32 = 97330;
fn field() -> Value {
    let bands = ["band_bonus", "band_sarkazb", "band_amedic", "band_amiya"];
    let mut m = MatchOpening::reset("mode_multi_abyss", SEED, 4).unwrap();
    while let Some(i) = m.active() {
        m.pick(i, bands[i]).unwrap();
    }
    m.start_round_one().unwrap();
    m.first_prep_wire().unwrap();
    m.prep_command(0, &json!({"t":"g.buy","slot":0})).unwrap();
    m.prep_command(
        0,
        &json!({"t":"g.move","uid":1,"to":{"area":"board","row":9,"col":3},"dir":"RIGHT"}),
    )
    .unwrap();
    for i in 0..4 {
        m.ready(i).unwrap();
    }
    m.normal_fields().unwrap()[0].take()
}

#[test]
fn clouds_and_refraction_follow_the_pinned_battle() {
    let spec = field();
    let mut rows = Vec::new();
    for key in [
        "enemy_1267_nhpbr",
        "enemy_1267_nhpbr_2",
        "enemy_1165_duhond",
    ] {
        for n in [1, 2, 3] {
            let mut s = spec.clone();
            let waves = s["spawns"].as_array_mut().unwrap();
            waves.truncate(1);
            let mut tail = waves[0].clone();
            tail["time"] = json!(16);
            tail["count"] = json!(1);
            let w = &mut waves[0];
            w["enemyKey"] = json!(key);
            w["time"] = json!(0);
            w["count"] = json!(n);
            w["interval"] = json!(0.2);
            w["mods"]["hpMul"] = json!(0.15);
            w["mods"]["atkMul"] = json!(0.2);
            if n > 1 {
                waves.push(tail);
            }
            let row = run(SEED, &s, true).unwrap();
            let samples = row["samples"].as_array().unwrap();
            let mut units = samples.iter().flat_map(|v| v[2].as_array().unwrap());
            if key == "enemy_1165_duhond" {
                assert!(units.any(|u| u[18] == true));
            } else if n > 1 {
                assert!(
                    units.any(|u| u[17].is_number()),
                    "no damage pulse on {key} x {n}"
                );
            }
            rows.push(row);
        }
    }
    verify(&rows);
}
