//! Rebuild a public field and vary one loadout, command or damage source.
#![cfg(not(ash_preview))]

mod field_parity;
use field_parity::{prepared, run, run_at, tapes, verify};
use serde_json::{Value, json};

const SEED: u32 = 200352;

fn base_field() -> Value {
    let cases = tapes(991337);
    let case = cases.iter().find(|c| c.seed == SEED).unwrap();
    assert!(case.first_unsupported.is_some());
    let mut spec = prepared(case).unwrap().normal_fields().unwrap()[0].take();
    for u in spec["players"][0]["units"].as_array_mut().unwrap() {
        u.as_object_mut().unwrap().remove("garrisonTags");
        u["skillIndex"] = Value::Null;
    }
    spec
}

fn healing_field() -> Value {
    let mut spec = base_field();
    let units = spec["players"][0]["units"].as_array_mut().unwrap();
    units[0]["chessId"] = json!("chess_char_1_15_a");
    let mut tank = units[1].clone();
    tank["uid"] = json!(3);
    tank["col"] = json!(5);
    units[1]["chessId"] = json!("chess_char_1_01_a");
    units.push(tank);
    // Keep both injured. Direct casts pick the lowest HP fraction, including
    // the unyielding operator. Only elemental recovery can bypass noHeal.
    for wave in spec["spawns"].as_array_mut().unwrap() {
        wave["interval"] = json!(1.0);
        wave["count"] = json!(5);
        wave["mods"]["atkMul"] = json!(0.5);
    }
    spec
}

#[test]
fn chestnut_direct_heal_obeys_no_heal() {
    let row = run_at(SEED, &healing_field(), Some(&[883, 884, 1483, 1484])).unwrap();
    assert_eq!(row["receipt"]["ticks"], 2700);
    assert_eq!(row["receipt"]["rng"], 3733537534_u32);
    assert_eq!(
        row["receipt"]["result"]["perPlayer"]["p_0"]["healingDone"],
        719.5
    );
    verify(&[row]);
}

fn equip(spec: &mut Value, slot: usize, id: &str, module: Option<&str>) {
    let piece = &mut spec["players"][0]["units"][slot];
    piece["chessId"] = json!(format!("chess_char_{id}"));
    piece["moduleId"] = json!(module.map(|name| format!("uniequip_002_{name}")));
}

#[test]
fn elite_modules_from_the_pinned_loadout() {
    let base = base_field();
    let mut rows = Vec::new();
    for (slot, id, module, ticks, rng) in [
        (1, "1_06_b", "yak", 2219, 2909878273_u32),
        (1, "1_04_b", "wildmn", 1467, 3605655140),
        (0, "1_09_b", "cammou", 1557, 1014371263),
        (0, "1_08_b", "indigo", 1689, 3037760667),
        (0, "1_15_b", "chnut", 2700, 3733537534),
        (0, "1_17_b", "meteo", 1853, 4173549613),
        (1, "1_01_b", "branch", 1302, 4237490810),
        (1, "1_03_b", "ghost", 1271, 4237490810),
        (0, "1_07_b", "swllow", 1276, 2845937076),
        (1, "1_02_b", "estell", 1434, 3605655140),
        (1, "1_05_b", "frncat", 1433, 1582265736),
        (1, "1_20_b", "caledo", 1104, 574359184),
    ] {
        let mut spec = if module == "chnut" {
            healing_field()
        } else {
            base.clone()
        };
        equip(&mut spec, slot, id, Some(module));
        let row = run(SEED, &spec, true).unwrap_or_else(|e| panic!("{module}: {e}"));
        assert_eq!(row["receipt"]["ticks"], ticks, "{module}");
        assert_eq!(row["receipt"]["rng"], rng, "{module}");
        rows.push(row);
    }
    verify(&rows);
}

#[test]
fn hunter_reload_and_spore_pulses() {
    let mut rows = Vec::new();
    for (id, ticks, extra) in [
        ("2_05_a", 1298, &[503, 504, 505, 1103, 1104, 1105][..]),
        (
            "2_13_a",
            2408,
            &[680, 681, 682, 710, 711, 712, 800, 801, 802, 831][..],
        ),
    ] {
        let mut spec = base_field();
        equip(&mut spec, 0, id, None);
        let row = run_at(SEED, &spec, Some(extra)).unwrap();
        assert_eq!(row["receipt"]["ticks"], ticks);
        assert_eq!(row["receipt"]["rng"], 3733537534_u32);
        rows.push(row);
    }
    verify(&rows);
}

fn crowded(field: &mut Value, hp: f64, attack: f64) {
    for wave in field["spawns"].as_array_mut().unwrap() {
        wave["mods"]["hpMul"] = json!(hp);
        wave["mods"]["atkMul"] = json!(attack);
        wave["count"] = json!(4);
        wave["interval"] = json!(1.);
    }
}

fn third(field: &mut Value, id: &str, col: u32) {
    let units = field["players"][0]["units"].as_array_mut().unwrap();
    let mut other = units[0].clone();
    other["uid"] = json!(3);
    other["col"] = json!(col);
    other["chessId"] = json!(format!("chess_char_{id}"));
    units.push(other);
}

#[test]
fn aftershocks_and_ball_pulses_use_distinct_hit_rules() {
    let mut field = base_field();
    equip(&mut field, 0, "2_14_a", None);
    let mut rows = Vec::new();
    for (start, ticks, rng) in [(945, 1984, 3413831549_u32), (927, 2700, 1326500948)] {
        let mut samples = vec![start - 1];
        // The sixth pulse at 7.5 s still lands within the 8 s lifetime.
        for k in 0..=6 {
            let tick = start + 45 * k;
            samples.extend([tick, tick + 1]);
        }
        let row = run_at(SEED, &field, Some(&samples)).unwrap();
        assert_eq!(row["receipt"]["ticks"], ticks);
        assert_eq!(row["receipt"]["rng"], rng);
        rows.push(row);
        crowded(&mut field, 7., 0.6);
    }
    verify(&rows);
}

#[test]
fn overlapping_harold_guards_use_pre_hit_gauge_and_strongest_cut() {
    let mut field = base_field();
    equip(&mut field, 0, "2_10_a", None);
    crowded(&mut field, 6., 1.6);
    for wave in field["spawns"].as_array_mut().unwrap() {
        wave["enemyKey"] = json!("enemy_1305_mhslim");
    }
    let one = run_at(SEED, &field, Some(&[553, 554, 555])).unwrap();
    third(&mut field, "2_10_a", 5);
    let two = run_at(SEED, &field, Some(&[646, 647, 648])).unwrap();
    assert_eq!(one["receipt"]["ticks"], 1319);
    assert_eq!(two["receipt"]["ticks"], 2700);
    verify(&[one, two]);
}

#[test]
fn papyrs_chain_shields_and_forward_skill_grant() {
    let mut field = base_field();
    equip(&mut field, 0, "2_04_a", None);
    crowded(&mut field, 4., 1.4);
    third(&mut field, "1_09_a", 5);
    let mut rows = Vec::new();
    for (col, killed) in [(5, 5), (3, 4)] {
        field["players"][0]["units"][2]["col"] = json!(col);
        let row = run_at(SEED, &field, Some(&[417, 418, 419, 447, 448, 449])).unwrap();
        assert_eq!(
            row["receipt"]["result"]["perPlayer"]["p_0"]["killed"],
            killed
        );
        assert_eq!(row["receipt"]["rng"], 2150160209_u32);
        rows.push(row);
    }
    verify(&rows);
}

#[test]
fn caster_windows_and_chain_projectile_losing_its_target() {
    let base = base_field();
    let mut rows = Vec::new();
    for (id, ticks) in [("2_09_a", 2274), ("2_20_a", 2589), ("2_22_a", 2700)] {
        let mut field = base.clone();
        equip(&mut field, 0, id, None);
        if id == "2_22_a" {
            crowded(&mut field, 6., 0.4);
        }
        let row = run_at(SEED, &field, Some(&[572, 573, 574, 1139, 1140, 1141, 1199])).unwrap();
        assert_eq!(row["receipt"]["ticks"], ticks);
        rows.push(row);
    }
    let mut field = base;
    equip(&mut field, 0, "3_22_a", None);
    field["players"][0]["bandId"] = json!("band_pith");
    field["players"][0]["commandEffectId"] = json!("aceffect_band_14");
    third(&mut field, "2_09_a", 3);
    for wave in field["spawns"].as_array_mut().unwrap() {
        wave["mods"]["hpMul"] = json!(4.);
        wave["mods"]["atkMul"] = json!(0.02);
    }
    let row = run_at(SEED, &field, Some(&[1080, 1081, 1082])).unwrap();
    assert_eq!(row["receipt"]["ticks"], 1697);
    rows.push(row);
    verify(&rows);
}
