//! Public V7 tapes and deterministic perturbations of their battle inputs.
#![cfg(not(ash_preview))]

mod field_parity;
use field_parity::{Case, prepared, run, tapes, verify};
use serde_json::{Value, json};

fn field(cases: &[Case], seed: u32, seat: usize) -> Value {
    let case = cases.iter().find(|case| case.seed == seed).unwrap();
    assert!(
        case.first_unsupported
            .as_deref()
            .is_some_and(|e| e.contains("raw chess construction"))
    );
    prepared(case).unwrap().normal_fields().unwrap()[seat].take()
}

fn units_at(row: &Value, tick: u64) -> &Value {
    &row["samples"]
        .as_array()
        .unwrap()
        .iter()
        .find(|s| s[0] == tick)
        .unwrap()[2]
}

fn add_operator(spec: &mut Value, uid: u32, slot: &str, r: i32, c: i32) {
    let ops = spec["players"][0]["units"].as_array_mut().unwrap();
    let mut piece = ops[0].clone();
    piece["uid"] = json!(uid);
    piece["chessId"] = json!(format!("chess_char_1_{slot}_a"));
    piece["skillIndex"] = Value::Null;
    piece["row"] = json!(r);
    piece["col"] = json!(c);
    ops.push(piece);
}

#[test]
fn skillful_coverage_tracks_occupancy_and_live_layers() {
    let cases = tapes(991337);
    let mut rows = Vec::new();
    for (seed, ticks, rng) in [(200009, 960, 189565977), (200164, 550, 607314126)] {
        let row = run(seed, &field(&cases, seed, 1), true).unwrap();
        assert_eq!(row["receipt"]["ticks"], ticks);
        assert_eq!(row["receipt"]["rng"], rng);
        rows.push(row);
    }

    // The first nonmember is diagonal to both sources, the second is between them.
    // An in-battle layer gain crosses the threshold in the first scenario.
    for layers in [39, 40] {
        let mut spec = field(&cases, 200009, 1);
        spec["players"][0]["bonds"]["skillfulShip"]["layers"] = json!(layers);
        add_operator(&mut spec, 96, "05", 9, 5);
        add_operator(&mut spec, 97, "06", 10, 5);
        let row = run(200009, &spec, true).unwrap();
        let initial = units_at(&row, 1);
        assert_eq!(
            initial[2][23],
            if layers == 39 {
                json!([])
            } else {
                json!([50.0])
            }
        );
        for i in [0, 1, 3] {
            assert_eq!(initial[i][23], json!([f64::from(layers + 10)]));
        }
        let end = units_at(&row, row["receipt"]["ticks"].as_u64().unwrap());
        assert_eq!(end[2][23], json!([f64::from(layers + 11)]));
        rows.push(row);
    }

    // Two knockouts, a quiet interval to allow redeployment, and a second wave.
    let mut spec = field(&cases, 200009, 1);
    let source = &mut spec["players"][0]["units"][1];
    source["chessId"] = json!("chess_char_1_13_a");
    source["skillIndex"] = Value::Null;
    source["row"] = json!(9);
    source["col"] = json!(7);
    add_operator(&mut spec, 96, "05", 9, 6);
    spec["timeLimit"] = json!(100);
    let waves = spec["spawns"].as_array_mut().unwrap();
    for wave in waves.iter_mut() {
        wave["mods"]["atkMul"] = json!(30);
        wave["mods"]["hpMul"] = json!(12);
    }
    let mut last = waves[0].clone();
    last["time"] = json!(84);
    last["count"] = json!(1);
    waves.push(last);
    let row = run(200009, &spec, true).unwrap();
    let down = units_at(&row, 240);
    assert_eq!(down[1][1], false);
    assert_eq!(down[1][23], json!([]));
    assert_eq!(down[2][23], json!([11.0]));
    let back = units_at(&row, 2340);
    assert_eq!(back[1][1], true);
    assert_eq!(back[1][23], json!([12.0]));
    assert_eq!(back[2][23], json!([12.0]));
    assert_eq!(row["receipt"]["ticks"], 2842);
    rows.push(row);
    // With the same two waves, one command accelerates each redeployment.
    // Another gives surviving allies a new stack on each qualifying death.
    for (band, effect, ticks, rng) in [
        ("band_emperor", "aceffect_band_10", 2842, 3156920736_u32),
        ("band_qalaisa", "aceffect_band_11", 2770, 1325354923),
    ] {
        spec["players"][0]["bandId"] = json!(band);
        spec["players"][0]["commandEffectId"] = json!(effect);
        let row = run(200009, &spec, true).unwrap();
        assert_eq!(row["receipt"]["ticks"], ticks);
        assert_eq!(row["receipt"]["rng"], rng);
        if band == "band_emperor" {
            assert_eq!(units_at(&row, 1)[1][25][0][2].as_f64(), Some(1.));
            assert_eq!(units_at(&row, 1140)[1][25][0][2].as_f64(), Some(2.));
        } else {
            assert_eq!(
                units_at(&row, 240)[0][25][0][1]["atkPct"].as_f64(),
                Some(0.2)
            );
            assert_eq!(
                units_at(&row, 360)[0][25][0][1]["atkPct"].as_f64(),
                Some(0.4)
            );
            assert_eq!(units_at(&row, 360)[1][25], json!([]));
        }
        rows.push(row);
    }
    verify(&rows);
}

#[test]
fn swift_rolls_for_members_and_power_bonus_are_independent() {
    let cases = tapes(991337);
    let mut rows = Vec::new();
    // Inject the battle-side bond ledger. Only Meteorite is a member.
    for (layers, ticks, rng, sp) in [
        (0, 2339, 2845937076_u32, 0.0),
        (40, 2207, 886488869, 4.0),
        (999, 2021, 1390442145, 4.0),
    ] {
        let mut spec = field(&cases, 200352, 0);
        spec["players"][0]["bonds"]["swiftShip"] =
            json!({"active":true,"tier":1,"count":2,"layers":layers});
        let row = run(200352, &spec, true).unwrap();
        assert_eq!(row["receipt"]["ticks"], ticks);
        assert_eq!(row["receipt"]["rng"], rng);
        assert_eq!(units_at(&row, 720)[0][19][1].as_f64(), Some(sp));
        rows.push(row);
    }
    verify(&rows);
}
