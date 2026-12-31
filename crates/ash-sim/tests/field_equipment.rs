//! Public single-field mutations checked against the pinned offline referee.
#![cfg(not(ash_preview))]

mod field_parity;
use field_parity::{prepared, run, run_at, tapes, verify};
use serde_json::{Value, json};

const SEED: u32 = 200352;

fn field() -> Value {
    let list = tapes(991337);
    let case = list.iter().find(|c| c.seed == SEED).unwrap();
    assert!(case.first_unsupported.is_some());
    let mut spec = prepared(case).unwrap().normal_fields().unwrap()[0].take();
    for unit in spec["players"][0]["units"].as_array_mut().unwrap() {
        unit.as_object_mut().unwrap().remove("garrisonTags");
        unit["skillIndex"] = Value::Null;
    }
    spec
}

fn add(spec: &mut Value, id: &str, col: u32) {
    let units = spec["players"][0]["units"].as_array_mut().unwrap();
    let mut unit = units[0].clone();
    unit["uid"] = json!(units.len() + 1);
    unit["chessId"] = json!(format!("chess_char_{id}"));
    unit["col"] = json!(col);
    unit["items"] = json!([]);
    units.push(unit);
}

fn waves(spec: &mut Value, hp: f64, attack: f64, count: Option<u32>) {
    for wave in spec["spawns"].as_array_mut().unwrap() {
        wave["mods"]["hpMul"] = json!(hp);
        wave["mods"]["atkMul"] = json!(attack);
        if let Some(count) = count {
            wave["count"] = json!(count);
            wave["interval"] = json!(1.);
        }
    }
}

fn bond(spec: &mut Value, name: &str, count: u32, layers: u32) {
    spec["players"][0]["bonds"][name] =
        json!({"count":count,"tier":count-1,"active":true,"layers":layers});
}

#[test]
fn elite_lords_resolve_module_damage_before_the_main_hit() {
    let base = field();
    let mut rows = vec![];
    for (id, module, plain_ticks, plain_rng, skill_rng, cast) in [
        (
            "1_18_b",
            "whitew",
            1402,
            2405924997_u32,
            2845937076_u32,
            1026_u32,
        ),
        ("1_13_b", "frostl", 1540, 1774089327, 1390442145, 1631),
    ] {
        let mut spec = base.clone();
        let u = &mut spec["players"][0]["units"][1];
        u["chessId"] = json!(format!("chess_char_{id}"));
        u["moduleId"] = json!(format!("uniequip_002_{module}"));
        let row = run(SEED, &spec, true).unwrap();
        assert_eq!(row["receipt"]["ticks"], plain_ticks);
        assert_eq!(row["receipt"]["rng"], plain_rng);
        rows.push(row);
        // Null selects the same pinned module. A non-default module must fail closed.
        spec["players"][0]["units"][1]["moduleId"] = Value::Null;
        waves(&mut spec, 7., 0.6, Some(4));
        let row = run_at(SEED, &spec, Some(&[cast - 1, cast, cast + 1])).unwrap();
        assert_eq!(row["receipt"]["ticks"], 2700);
        assert_eq!(row["receipt"]["rng"], skill_rng);
        rows.push(row);
        spec["players"][0]["units"][1]["moduleId"] = json!("none");
        assert!(
            run(SEED, &spec, false)
                .unwrap_err()
                .contains("unsupported loadout -/none/6")
        );
    }
    verify(&rows);
}

#[test]
fn doc_auras_stack_and_regenerate_through_no_heal() {
    let mut base = field();
    let u = &mut base["players"][0]["units"];
    u[0]["chessId"] = json!("chess_char_1_15_a");
    u[1]["chessId"] = json!("chess_char_1_01_a");
    add(&mut base, "2_04_a", 5);
    waves(&mut base, 6., 2.5, Some(5));
    let mut rows = vec![];
    for (layers, ticks) in [(None, 1404), (Some(0), 1644), (Some(40), 1704)] {
        let mut spec = base.clone();
        if let Some(n) = layers {
            bond(&mut spec, "docShip", 2, n);
        }
        let row = run_at(SEED, &spec, Some(&[7, 8, 14, 15, 29, 30, 31, 1403, 1404])).unwrap();
        assert_eq!(row["receipt"]["ticks"], ticks);
        assert_eq!(row["receipt"]["rng"], 3733537534_u32);
        rows.push(row);
    }
    verify(&rows);
    bond(&mut base, "docShip", 3, 40);
    assert_eq!(
        run(SEED, &base, false).unwrap_err(),
        "unsupported powered docShip shelter"
    );
}

#[test]
fn tinman_zones_keep_their_own_expiry_and_damage_credit() {
    let mut base = field();
    base["players"][0]["units"][0]["chessId"] = json!("chess_char_2_15_a");
    let mut rows = vec![];
    for (variant, ticks) in [(0, 2514), (1, 1081), (2, 984), (3, 2681)] {
        let mut spec = base.clone();
        match variant {
            1 => waves(&mut spec, 10., 15., Some(5)),
            2 => {
                waves(&mut spec, 6., 0.5, Some(4));
                for w in spec["spawns"].as_array_mut().unwrap() {
                    w["enemyKey"] = json!("enemy_1005_yokai");
                    w["preview"]["fly"] = json!(true);
                }
            }
            3 => {
                spec["players"][0]["units"][1]["chessId"] = json!("chess_char_2_15_a");
                waves(&mut spec, 5., 0.6, Some(4));
            }
            _ => {}
        }
        let row = run_at(
            SEED,
            &spec,
            Some(&[548, 549, 550, 564, 579, 580, 878, 879, 880, 894, 909, 910]),
        )
        .unwrap();
        assert_eq!(row["receipt"]["ticks"], ticks, "{variant}");
        assert_eq!(row["receipt"]["rng"], 3733537534_u32);
        rows.push(row);
    }
    verify(&rows);
}

#[test]
fn utage_deployment_cost_and_self_heal_have_distinct_hooks() {
    let mut base = field();
    base["players"][0]["units"][1]["chessId"] = json!("chess_char_2_16_a");
    let mut rows = vec![];
    for (scale, ticks, rng) in [
        (None, 1560, 1142253657_u32),
        (Some((8., 0.8)), 2700, 2845937076),
        (Some((5., 4.)), 1061, 3037760667),
    ] {
        let mut spec = base.clone();
        if let Some((hp, atk)) = scale {
            waves(&mut spec, hp, atk, Some(4));
        }
        let row = run_at(SEED, &spec, Some(&[1, 2, 3, 418, 419, 420, 421, 422])).unwrap();
        assert_eq!(row["receipt"]["ticks"], ticks);
        assert_eq!(row["receipt"]["rng"], rng);
        rows.push(row);
    }
    verify(&rows);
}

#[test]
fn blue_poison_keeps_per_caster_pulses_between_skill_shots() {
    let mut base = field();
    base["players"][0]["units"][0]["chessId"] = json!("chess_char_2_02_a");
    let mut rows = vec![];
    let mut pair = base.clone();
    add(&mut pair, "2_02_a", 5);
    waves(&mut pair, 5., 0.8, Some(4));
    let mut flyers = base.clone();
    waves(&mut flyers, 6., 0.7, Some(5));
    flyers["spawns"][1]["enemyKey"] = json!("enemy_1005_yokai");
    flyers["spawns"][1]["preview"]["fly"] = json!(true);
    flyers["spawns"][1]["time"] = json!(4);
    for (spec, ticks) in [(base, 1961), (pair, 2700), (flyers, 975)] {
        let row = run_at(
            SEED,
            &spec,
            Some(&[324, 354, 370, 384, 414, 473, 474, 475, 504]),
        )
        .unwrap();
        assert_eq!(row["receipt"]["ticks"], ticks);
        assert_eq!(row["receipt"]["rng"], 3733537534_u32);
        rows.push(row);
    }
    verify(&rows);
}

#[test]
fn forward_cone_and_two_target_caster_follow_their_live_windows() {
    let base = field();
    let mut rows = vec![];
    for (id, cast, plain, mixed) in [("2_08_a", 1314_u32, 2612, 714), ("2_01_a", 900, 1950, 948)] {
        let mut spec = base.clone();
        spec["players"][0]["units"][0]["chessId"] = json!(format!("chess_char_{id}"));
        let row = run_at(
            SEED,
            &spec,
            Some(&[cast - 1, cast, cast + 1, cast + 30, cast + 60]),
        )
        .unwrap();
        assert_eq!(row["receipt"]["ticks"], plain);
        assert_eq!(row["receipt"]["rng"], 3733537534_u32);
        rows.push(row);
        waves(&mut spec, 5., 0.7, Some(4));
        spec["spawns"][1]["enemyKey"] = json!("enemy_1005_yokai");
        spec["spawns"][1]["preview"]["fly"] = json!(true);
        spec["spawns"][1]["time"] = json!(3);
        let row = run(SEED, &spec, true).unwrap();
        assert_eq!(row["receipt"]["ticks"], mixed);
        assert_eq!(row["receipt"]["rng"], 3733537534_u32);
        rows.push(row);
    }
    verify(&rows);
}

#[test]
fn bubble_observers_match_before_during_and_after_counter() {
    let mut base = field();
    base["players"][0]["units"][1]["chessId"] = json!("chess_char_2_03_a");
    let mut rows = vec![];
    for (scale, ticks, rng) in [
        (None, 2498, 4109608416_u32),
        (Some(0.45), 2700, 2845937076),
        (Some(2.15), 1721, 510417987),
    ] {
        let mut spec = base.clone();
        if let Some(atk) = scale {
            waves(&mut spec, 4., atk, Some(4));
        }
        let row = run_at(
            SEED,
            &spec,
            Some(&[1500, 1501, 1502, 1531, 1532, 1533, 2281, 2282, 2283]),
        )
        .unwrap();
        assert_eq!(row["receipt"]["ticks"], ticks);
        assert_eq!(row["receipt"]["rng"], rng);
        rows.push(row);
    }
    verify(&rows);
}

#[test]
fn rosesa_group_healing_and_overlapping_wards_have_independent_debts() {
    let mut base = field();
    base["players"][0]["units"][0]["chessId"] = json!("chess_char_2_19_a");
    let mut pair = base.clone();
    add(&mut pair, "2_19_a", 5);
    let mut squad = base.clone();
    for col in [5, 7] {
        add(&mut squad, "1_06_a", col);
        squad["players"][0]["units"]
            .as_array_mut()
            .unwrap()
            .last_mut()
            .unwrap()["row"] = json!(9);
    }
    let mut mixed = base.clone();
    add(&mut mixed, "2_03_a", 5);
    mixed["players"][0]["units"][2]["row"] = json!(9);
    let mut rows = vec![];
    for (mut spec, ticks) in [(base, 1356), (pair, 1948), (squad, 1422), (mixed, 1481)] {
        waves(&mut spec, 7., 4.5, Some(5));
        let row = run_at(
            SEED,
            &spec,
            Some(&[5, 6, 7, 761, 762, 763, 791, 792, 793, 911, 912, 913]),
        )
        .unwrap();
        assert_eq!(row["receipt"]["ticks"], ticks);
        assert_eq!(row["receipt"]["rng"], 3733537534_u32);
        rows.push(row);
    }
    verify(&rows);
}

#[test]
fn scoped_damage_and_independent_gloves() {
    let base = field();
    let mut rows = vec![];
    let glove = "chess_item_2_10_e_a";
    let scope = "chess_item_3_02_e_a";
    for (slot, items, ticks, rng) in [
        (0, vec![], 2357, 2278042603_u32),
        (0, vec![glove], 1955, 1646206933),
        (0, vec![glove, glove], 1783, 1014371263),
        (0, vec![scope, scope], 2273, 446476790),
        (0, vec![scope, glove], 1938, 4109608416),
        (1, vec![glove], 2357, 2278042603),
    ] {
        let mut spec = base.clone();
        spec["players"][0]["units"][slot]["items"] = json!(items);
        let row = run_at(SEED, &spec, Some(&[29, 30, 31, 690, 691, 692])).unwrap();
        assert_eq!(row["receipt"]["ticks"], ticks, "{items:?}");
        assert_eq!(row["receipt"]["rng"], rng, "{items:?}");
        rows.push(row);
    }
    verify(&rows);
}

#[test]
fn arcane_applies_to_detached_drone_and_caster_skill() {
    let mut base = field();
    base["players"][0]["units"][0]["chessId"] = json!("chess_char_1_09_a");
    let mut rows = vec![];
    for (id, rng) in [("2_20_a", 3413831549_u32), ("2_09_a", 1582265736)] {
        let mut spec = base.clone();
        add(&mut spec, id, 5);
        waves(&mut spec, 6., 0.6, None);
        bond(&mut spec, "arcaneShip", 2, 4);
        let row = run_at(SEED, &spec, Some(&[1198, 1199, 1200, 1201])).unwrap();
        assert_eq!(row["receipt"]["rng"], rng);
        rows.push(row);
    }
    verify(&rows);
}

#[test]
fn precision_widens_to_nonmember_ranged_operators() {
    let mut spec = field();
    add(&mut spec, "2_14_a", 5);
    add(&mut spec, "2_05_a", 3);
    waves(&mut spec, 7., 0.5, Some(4));
    let mut rows = vec![];
    for (count, rng) in [(2, 3406255249_u32), (3, 1574689436)] {
        bond(&mut spec, "preciShip", count, 5);
        let row = run_at(SEED, &spec, Some(&[294, 295, 296])).unwrap();
        assert_eq!(row["receipt"]["rng"], rng);
        rows.push(row);
    }
    verify(&rows);
}

#[test]
fn cloud_trail_releases_blocks_and_limits_ground_targets() {
    let mut base = field();
    base["players"][0]["units"][1]["chessId"] = json!("chess_char_2_11_a");
    let mut rows = vec![run(SEED, &base, true).unwrap()];
    assert_eq!(rows[0]["receipt"]["ticks"], 990);
    assert_eq!(rows[0]["receipt"]["rng"], 3669596337_u32);
    for (both_air, ticks, rng) in [(false, 589, 6464711_u32), (true, 707, 1838030524)] {
        let mut spec = base.clone();
        waves(&mut spec, 5., 0.5, Some(5));
        for (i, w) in spec["spawns"]
            .as_array_mut()
            .unwrap()
            .iter_mut()
            .enumerate()
        {
            if both_air || i == 1 {
                w["enemyKey"] = json!("enemy_1005_yokai");
                w["preview"]["fly"] = json!(true);
                w["time"] = json!(if both_air { 1 } else { 6 });
            }
            if !both_air {
                w["interval"] = json!(0.5);
            }
        }
        let row = run_at(SEED, &spec, Some(&[418, 419, 420, 452, 453, 454])).unwrap();
        assert_eq!(row["receipt"]["ticks"], ticks);
        assert_eq!(row["receipt"]["rng"], rng);
        rows.push(row);
    }
    // The late second wave survives the first landing and triggers another cast.
    waves(&mut base, 4., 0.5, None);
    base["spawns"][1]["time"] = json!(34);
    let row = run_at(
        SEED,
        &base,
        Some(&[418, 419, 420, 1318, 1319, 1320, 1887, 1888, 1889]),
    )
    .unwrap();
    assert_eq!(row["receipt"]["ticks"], 2199);
    assert_eq!(row["receipt"]["rng"], 2973819470_u32);
    rows.push(row);
    verify(&rows);
}

#[test]
fn ground_death_cloud_still_hits_cloud_trail_in_flight() {
    let mut base = field();
    base["players"][0]["units"][1]["chessId"] = json!("chess_char_2_11_a");
    let mut rows = vec![];
    // The early wave dies before takeoff. Shifting it six seconds puts all
    // eight damage pulses inside S2. The later cloud misses the tile.
    for (start, damage, rng) in [
        (0, 400., 2469866194_u32),
        (6, 400., 2469866194),
        (12, 0., 3101701864),
    ] {
        let mut spec = base.clone();
        waves(&mut spec, 0.15, 0.6, Some(3));
        let first = &mut spec["spawns"][0];
        first["enemyKey"] = json!("enemy_1267_nhpbr");
        first["time"] = json!(start);
        first["interval"] = json!(0.2);
        spec["spawns"][1]["time"] = json!(32);
        let row = run_at(
            SEED,
            &spec,
            Some(&[418, 419, 420, 480, 481, 482, 511, 691, 692]),
        )
        .unwrap();
        assert_eq!(row["receipt"]["ticks"], 1269);
        assert_eq!(row["receipt"]["rng"], rng);
        assert_eq!(
            row["receipt"]["result"]["perPlayer"]["p_0"]["unitStats"][1]["taken"],
            damage
        );
        if start == 6 {
            assert!(row["samples"].as_array().unwrap().iter().any(|s| {
                let u = &s[2][1];
                u[19][3] == true && u[17].is_number() && u[3].as_f64() == Some(50.)
            }));
        }
        rows.push(row);
    }
    verify(&rows);
}

#[test]
fn first_deployment_guard_and_elite_healing_windows() {
    let mut rows = vec![];
    for (slot, id, module, expected, frames) in [
        (
            0_usize,
            "2_24_a",
            None,
            [(2175, 3733537534_u32), (2700, 3733537534)],
            [756, 822],
        ),
        (
            1,
            "2_12_a",
            None,
            [(2700, 1014371263), (2700, 2845937076)],
            [1231, 1201],
        ),
        (
            0,
            "1_11_b",
            Some("uniequip_002_quercu"),
            [(2700, 3733537534), (2700, 3733537534)],
            [504, 450],
        ),
    ] {
        for (i, (ticks, rng)) in expected.into_iter().enumerate() {
            let mut spec = field();
            let u = &mut spec["players"][0]["units"][slot];
            u["chessId"] = json!(format!("chess_char_{id}"));
            u["moduleId"] = json!(module);
            if i == 1 {
                waves(&mut spec, 5., 0.5, Some(4));
            }
            let c = frames[i];
            let row = run_at(
                SEED,
                &spec,
                Some(&[1, 2, c - 1, c, c + 1, c + 30, c + 899, c + 900, c + 901]),
            )
            .unwrap();
            assert_eq!(row["receipt"]["ticks"], ticks, "{id} {i}");
            assert_eq!(row["receipt"]["rng"], rng, "{id} {i}");
            rows.push(row);
        }
    }
    verify(&rows);
}

#[test]
fn andreana_targets_and_personal_kill_cap_follow_the_holder() {
    let mut base = field();
    base["players"][0]["units"][0]["chessId"] = json!("chess_char_2_23_a");
    let mut rows = vec![];
    for (other, dup, damage) in [
        ("1_03_a", false, 25413.),
        ("1_03_a", true, 19048.),
        ("1_05_a", false, 26074.),
    ] {
        let mut spec = base.clone();
        spec["players"][0]["units"][1]["chessId"] = json!(format!("chess_char_{other}"));
        if dup {
            add(&mut spec, "2_23_a", 5);
        }
        waves(&mut spec, 6., 0.6, Some(5));
        let row = run_at(SEED, &spec, Some(&[1, 15, 30, 983, 984, 985])).unwrap();
        assert_eq!(
            row["receipt"]["result"]["perPlayer"]["p_0"]["unitStats"][0]["dmg"].as_f64(),
            Some(damage)
        );
        rows.push(row);
    }
    // A teammate can take the same kill. Only the holder awards layers,
    // capped at nine even when several later shots also kill an enemy.
    for (other, count, ticks, gain) in
        [(false, 3, 612, 9.), (false, 5, 774, 9.), (true, 3, 377, 3.)]
    {
        let mut spec = base.clone();
        if other {
            add(&mut spec, "2_22_a", 5);
        }
        bond(&mut spec, "deputShip", 2, 5);
        waves(&mut spec, 0.8, 0.6, Some(count));
        let wave = &mut spec["spawns"][1];
        wave["enemyKey"] = json!("enemy_1005_yokai");
        wave["preview"]["fly"] = json!(true);
        wave["time"] = json!(4);
        let row = run(SEED, &spec, true).unwrap();
        assert_eq!(row["receipt"]["ticks"], ticks);
        assert_eq!(
            row["receipt"]["result"]["perPlayer"]["p_0"]["layerGains"]["deputShip"].as_f64(),
            Some(gain)
        );
        rows.push(row);
    }
    verify(&rows);
}

#[test]
fn liesel_skill_overlaps_but_each_enemy_takes_only_one_dot_per_cast() {
    let mut base = field();
    base["players"][0]["units"][0]["chessId"] = json!("chess_char_2_07_a");
    let mut rows = vec![];
    for (num, pair, cast, damage) in [
        (2, false, 528, 49325.),
        (3, false, 528, 94380.),
        (5, true, 624, 67057.),
    ] {
        let mut spec = base.clone();
        if pair {
            add(&mut spec, "2_07_a", 5);
        }
        waves(&mut spec, 6., 0.5, Some(num));
        spec["spawns"][0]["interval"] = json!(0.15);
        let row = run_at(
            SEED,
            &spec,
            Some(&[
                cast - 1,
                cast,
                cast + 1,
                cast + 29,
                cast + 30,
                cast + 31,
                cast + 180,
                cast + 210,
            ]),
        )
        .unwrap();
        assert_eq!(row["receipt"]["ticks"], 2700);
        assert_eq!(row["receipt"]["rng"], 3733537534_u32);
        assert_eq!(
            row["receipt"]["result"]["perPlayer"]["p_0"]["unitStats"][0]["dmg"].as_f64(),
            Some(damage)
        );
        rows.push(row);
    }
    base["players"][0]["units"][1]["chessId"] = json!("chess_char_2_12_a");
    waves(&mut base, 5., 0.9, Some(4));
    let w = &mut base["spawns"][1];
    w["enemyKey"] = json!("enemy_1005_yokai");
    w["preview"]["fly"] = json!(true);
    w["time"] = json!(3);
    let row = run_at(SEED, &base, Some(&[489, 490, 491, 519, 520, 521])).unwrap();
    assert_eq!(row["receipt"]["ticks"], 583);
    rows.push(row);
    verify(&rows);
}

#[test]
fn astesia_stacks_in_combat_and_gravel_splits_physical_damage_after_defense() {
    let mut rows = vec![];
    for (id, boosted, ticks, rng, damage) in [
        ("2_18_a", false, 1686, 510417987_u32, 5342.),
        ("2_18_a", true, 2700, 2845937076, 24506.),
        ("2_06_a", false, 2080, 3541713943, 3413.),
        ("2_06_a", true, 2700, 2845937076, 9932.),
    ] {
        let mut spec = field();
        spec["players"][0]["units"][1]["chessId"] = json!(format!("chess_char_{id}"));
        if boosted {
            waves(&mut spec, 4., 0.5, Some(4));
        }
        let row = run_at(
            SEED,
            &spec,
            Some(&[
                1, 29, 30, 31, 209, 210, 211, 599, 600, 601, 750, 751, 752, 1080, 1081, 1082, 1199,
                1200, 1201,
            ]),
        )
        .unwrap();
        assert_eq!(row["receipt"]["ticks"], ticks, "{id} {boosted}");
        assert_eq!(row["receipt"]["rng"], rng, "{id} {boosted}");
        assert_eq!(
            row["receipt"]["result"]["perPlayer"]["p_0"]["unitStats"][1]["dmg"].as_f64(),
            Some(damage)
        );
        rows.push(row);
    }
    verify(&rows);
}

#[test]
fn unverified_alternate_skills_and_potentials_stay_closed() {
    let mut field = field();
    for (id, alternate) in [("2_18_a", 0), ("2_06_a", 1), ("2_07_a", 0)] {
        let chess_id = format!("chess_char_{id}");
        for (slot, potential, variant) in [
            (json!(alternate), 6, format!("{alternate}/-/6")),
            (Value::Null, 5, "-/-/5".to_owned()),
        ] {
            let u = &mut field["players"][0]["units"][1];
            u["chessId"] = json!(chess_id);
            u["skillIndex"] = slot;
            u["potential"] = json!(potential);
            assert_eq!(
                run(SEED, &field, false).unwrap_err(),
                format!("raw {chess_id}: unsupported loadout {variant}")
            );
        }
    }
}

#[test]
fn gravel_early_contact_checks_defense_steps_and_expiry() {
    let mut rows = vec![];
    for (speed, ticks, rng, damage) in [
        (2, 2051, 4173549613_u32, 7961.),
        (4, 1961, 2973819470, 6432.),
    ] {
        let mut spec = field();
        spec["players"][0]["units"][1]["chessId"] = json!("chess_char_2_06_a");
        waves(&mut spec, 6., 1.3, Some(3));
        for (index, time) in [0, 25].into_iter().enumerate() {
            spec["spawns"][index]["time"] = json!(time);
            spec["spawns"][index]["mods"]["speedMul"] = json!(speed);
        }
        let row = run_at(
            SEED,
            &spec,
            Some(&[
                89, 90, 91, 119, 120, 121, 149, 150, 151, 168, 169, 170, 179, 180, 181, 209, 210,
                211,
            ]),
        )
        .unwrap();
        assert_eq!(row["receipt"]["ticks"], ticks);
        assert_eq!(row["receipt"]["rng"], rng);
        assert_eq!(
            row["receipt"]["result"]["perPlayer"]["p_0"]["unitStats"][1]["dmg"].as_f64(),
            Some(damage)
        );
        rows.push(row);
    }
    verify(&rows);
}

#[test]
fn map_medic_extends_range_and_grants_sp_on_additional_heal() {
    let mut rows = vec![];
    for (other, module, partner, atk, cast, rng, heal) in [
        ("1_11_b", "quercu", false, 1.5, 610, 3733537534_u32, 551.),
        ("1_11_b", "quercu", true, 3.3, 610, 758606475, 14070.),
        ("1_18_b", "whitew", true, 3.3, 599, 3917784825, 20156.),
        ("1_13_b", "frostl", true, 3.3, 599, 566782884, 13055.),
    ] {
        let mut spec = field();
        let u = &mut spec["players"][0]["units"][0];
        u["chessId"] = json!("chess_char_1_11_b");
        u["moduleId"] = json!("uniequip_002_quercu");
        add(&mut spec, other, 5);
        spec["players"][0]["units"][2]["moduleId"] = json!(format!("uniequip_002_{module}"));
        if partner {
            add(&mut spec, "1_05_a", 5);
            let u = &mut spec["players"][0]["units"][3];
            u["row"] = json!(9);
            u["moduleId"] = Value::Null;
        }
        waves(&mut spec, 6., atk, Some(5));
        let row = run_at(
            SEED,
            &spec,
            Some(&[cast - 1, cast, cast + 1, cast + 29, cast + 30, cast + 31]),
        )
        .unwrap();
        assert_eq!(row["receipt"]["ticks"], 2700);
        assert_eq!(row["receipt"]["rng"], rng);
        let medic = row["receipt"]["result"]["perPlayer"]["p_0"]["unitStats"]
            .as_array()
            .unwrap()
            .last()
            .unwrap();
        assert_eq!(medic["defId"], "char_613_acmedc");
        assert_eq!(medic["heal"].as_f64(), Some(heal));
        rows.push(row);
    }
    verify(&rows);
}
