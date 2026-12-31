//! Change one command or ledger on a public battle. No private plans or data.
#![cfg(not(ash_preview))]

mod field_parity;
use field_parity::{Case, prepared, run, tapes, verify};
use serde_json::{Value, json};

// Node serializes integral HP and damage as 1, while Rust can emit 1.0.
// Normalize only exactly integral, safe JS integers. No rounding or epsilon.
fn js_integers(v: &mut Value) {
    match v {
        Value::Array(rows) => rows.iter_mut().for_each(js_integers),
        Value::Object(obj) => obj.values_mut().for_each(js_integers),
        Value::Number(n) if n.is_f64() => {
            let x = n.as_f64().unwrap();
            if x.fract() == 0. && x.abs() < (1_u64 << 53) as f64 {
                *n = (x as i64).into();
            }
        }
        _ => {}
    }
}

#[test]
fn deputy_battle_boundary_including_unites() {
    // This corpus is selected by the archived prep-end error. The Node
    // reference supplies only test inputs and expected terminal receipts.
    let output = field_parity::oracle().arg("deputy").output().unwrap();
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    let rows: Vec<Value> = serde_json::from_slice(&output.stdout).unwrap();
    let mut counts = [(0, 0_u64); 3];
    for row in rows {
        let seed = row["seed"].as_u64().unwrap() as u32;
        let spec = &row["spec"];
        let mut got = run(seed, spec, false)
            .unwrap_or_else(|e| panic!("seed {seed} {}: {e}", spec["fieldId"]));
        js_integers(&mut got["receipt"]);
        assert_eq!(
            got["receipt"], row["receipt"],
            "seed {seed} {}",
            spec["fieldId"]
        );
        let ticks = got["receipt"]["ticks"].as_u64().unwrap();
        let normal = spec["kind"] == "normal";
        let index = if normal {
            0
        } else {
            assert_eq!(spec["kind"], "unite");
            1
        };
        counts[index].0 += 1;
        counts[index].1 += ticks;
        if normal && spec["players"][0]["bonds"]["deputShip"]["active"] == true {
            assert_eq!(spec["players"][0]["bonds"]["deputShip"]["layers"], 3);
            counts[2].0 += 1;
            counts[2].1 += ticks;
        }
    }
    assert_eq!(counts, [(76, 79431), (13, 6757), (19, 20833)]);
}

fn with_command(cases: &[Case], seed: u32, seat: usize, band: &str, effect: u32) -> Value {
    let case = cases.iter().find(|c| c.seed == seed).unwrap();
    assert!(case.first_unsupported.is_some());
    let mut spec = prepared(case).unwrap().normal_fields().unwrap()[seat].take();
    spec["players"][0]["bandId"] = json!(format!("band_{band}"));
    spec["players"][0]["commandEffectId"] = json!(format!("aceffect_band_{effect}"));
    spec
}

fn bonuses(row: &Value, tick: u64, unit: usize) -> &Value {
    &row["samples"]
        .as_array()
        .unwrap()
        .iter()
        .find(|s| s[0] == tick)
        .unwrap()[2][unit][25]
}

#[test]
fn regulation_weakness_retypes_melee_damage_too() {
    let seed = 200352;
    let cases = tapes(991337);
    let case = cases.iter().find(|c| c.seed == seed).unwrap();
    let mut spec = prepared(case).unwrap().normal_fields().unwrap()[0].take();
    for unit in spec["players"][0]["units"].as_array_mut().unwrap() {
        unit.as_object_mut().unwrap().remove("garrisonTags");
        unit["skillIndex"] = Value::Null;
    }
    spec["players"][0]["units"][1]["chessId"] = json!("chess_char_1_03_a");
    let control = run(seed, &spec, true).unwrap();
    spec["players"][0]["bandId"] = json!("band_weakness");
    spec["players"][0]["commandEffectId"] = json!("aceffect_band_12");
    let changed = run(seed, &spec, true).unwrap();
    assert_eq!(control["receipt"]["ticks"], 1614);
    assert_eq!(changed["receipt"]["ticks"], 1535);
    assert_eq!(changed["receipt"]["rng"], 1142253657);
    verify(&[control, changed]);
}

#[test]
fn opening_commands_bind_to_the_owner_and_count_active_bonds() {
    let cases = tapes(991337);
    let mut rows = Vec::new();
    let row = run(
        200670,
        &with_command(&cases, 200670, 0, "weakness", 12),
        true,
    )
    .unwrap();
    assert_eq!(row["receipt"]["ticks"], 1280);
    assert_eq!(row["receipt"]["rng"], 455081932);
    rows.push(row);
    // One existing active bond. Check the last matching threshold wins.
    for (n, bonus, ticks) in [(2, 0., 960), (3, 0.2, 960), (4, 0.3, 811), (5, 0.4, 811)] {
        let mut spec = with_command(&cases, 200009, 1, "amiya", 22);
        for k in ["swiftShip", "indomShip", "steadShip", "maniShip"]
            .into_iter()
            .take(n - 1)
        {
            spec["players"][0]["bonds"][k] = json!({"active":true,"tier":1,"layers":0,"count":2});
        }
        let row = run(200009, &spec, true).unwrap();
        assert_eq!(row["receipt"]["ticks"], ticks);
        assert_eq!(row["receipt"]["rng"], 2021131790);
        for i in 0..2 {
            let buffs = bonuses(&row, 1, i);
            if n == 2 {
                assert_eq!(buffs, &json!([]));
            } else {
                assert_eq!(buffs[0][1]["atkPct"].as_f64(), Some(bonus));
                assert_eq!(buffs[0][1]["hpPct"].as_f64(), Some(bonus));
            }
        }
        rows.push(row);
    }
    verify(&rows);
}

#[test]
fn inactive_replacements_and_bounded_counters_are_match_only() {
    let cases = tapes(991337);
    let mut rows = Vec::new();
    for (band, effect, kind, total, source, replacement, target) in [
        (
            "victoria",
            66,
            "purchase",
            3,
            "victoria",
            "victoria_2",
            "victoriaShip",
        ),
        (
            "siracusa",
            65,
            "refresh-income",
            1,
            "siracusa",
            "siracusa_2",
            "siracusaShip",
        ),
        (
            "sargon",
            69,
            "shop-discount",
            3,
            "sargon_2",
            "sargon",
            "sargonShip",
        ),
        ("kjerag", 81, "discount", 1, "", "", ""),
        ("mlynar", 20, "income", 3, "", "", ""),
        ("equipment", 78, "equipment-merge", 1, "", "", ""),
        ("rich", 53, "spend", 60, "", "", ""),
        ("substitute", 98, "exchange", 1, "", "", ""),
        ("ursus", 71, "", 0, "", "", ""),
        ("kjerag2", 104, "", 0, "kjerag", "kjerag_2", "kjeragShip"),
        (
            "kazimier",
            62,
            "",
            0,
            "kazimierz_2",
            "kazimierz",
            "kazimierzShip",
        ),
        ("yan2", 83, "", 0, "yan_2", "yan", "yanShip"),
        ("egir", 67, "", 0, "egir", "egir_2", "egirShip"),
    ] {
        let mut spec = with_command(&cases, 200352, 0, band, effect);
        let p = &mut spec["players"][0];
        if total > 0 {
            p["bandProgress"] = json!({"progressType":kind,"progress":{"current":1,"total":total}});
        }
        if !target.is_empty() {
            p["bondEffectOverrides"] =
                json!({format!("bondeffect_{source}"):format!("bondeffect_{replacement}")});
        }
        let row = run(200352, &spec, false).unwrap();
        assert_eq!(row["receipt"]["ticks"], 2357);
        assert_eq!(row["receipt"]["rng"], 2278042603_u32);
        rows.push(row);
        if !target.is_empty() {
            let mut wrong = spec.clone();
            wrong["players"][0]["bonds"][target]["active"] = json!(true);
            let error = run(200352, &wrong, false).unwrap_err();
            assert_eq!(error, "raw player p_0: bondEffectOverrides registration");
            let mut extra = spec.clone();
            extra["players"][0]["bondEffectOverrides"]["unexpected"] = json!("override");
            assert_eq!(run(200352, &extra, false).unwrap_err(), error);
        }
        if total > 0 {
            let mut wrong = spec.clone();
            wrong["players"][0]["bandProgress"]["progress"]["current"] =
                json!(if kind == "purchase" { total } else { total + 1 });
            assert_eq!(
                run(200352, &wrong, false).unwrap_err(),
                "unmapped player option bandProgress"
            );
            spec["players"][0]["commandEffectId"] = json!("aceffect_band_7");
            assert_eq!(
                run(200352, &spec, false).unwrap_err(),
                "unmapped player option bandProgress"
            );
        }
    }
    verify(&rows);
}

#[test]
fn regulation_refresh_counters_require_the_matching_command_and_exact_shape() {
    let cases = tapes(991337);
    let mut rows = Vec::new();
    let refresh = |progress, awarded| json!({"progress":{"current":progress,"total":4},"roundProgress":{"current":awarded,"total":1}});
    let charge = |n| json!({"progressType":"special-refresh","remaining":n});
    for (band, effect, valid, invalid) in [
        (
            "bond",
            82,
            vec![refresh(0, 0), refresh(3, 0), refresh(4, 1)],
            vec![
                refresh(4, 0),
                refresh(0, 1),
                refresh(4, 2),
                charge(0),
                json!({"progress":{"current":0,"total":4}}),
            ],
        ),
        (
            "pepe",
            29,
            vec![charge(0), charge(3)],
            vec![
                charge(4),
                charge(-1),
                refresh(0, 0),
                json!({"progressType":"special-refresh","remaining":0,"unknown":false}),
            ],
        ),
    ] {
        let mut spec = with_command(&cases, 200352, 0, band, effect);
        for v in valid {
            spec["players"][0]["bandProgress"] = v;
            let row = run(200352, &spec, false).unwrap();
            assert_eq!(row["receipt"]["ticks"], 2357);
            assert_eq!(row["receipt"]["rng"], 2278042603_u32);
            rows.push(row);
        }
        for v in invalid {
            spec["players"][0]["bandProgress"] = v;
            assert_eq!(
                run(200352, &spec, false).unwrap_err(),
                "unmapped player option bandProgress"
            );
        }
    }
    verify(&rows);
}
