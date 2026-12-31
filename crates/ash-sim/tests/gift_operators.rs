//! Substitute a command operator into a public field. Remove the displaced
//! operator's garrison and resolve the replacement's own default skill.
#![cfg(not(ash_preview))]

mod field_parity;
use field_parity::{prepared, run, run_at, tapes, verify};
use serde_json::{Value, json};

fn replace(spec: &Value, bot: bool, scale: Option<(f64, f64)>) -> Value {
    let mut out = spec.clone();
    let p = &mut out["players"][0];
    let (slot, band, effect, id) = if bot {
        (1, "band_mech", 103, "chess_char_5_22_a")
    } else {
        (0, "band_pith", 14, "chess_char_3_22_a")
    };
    p["bandId"] = json!(band);
    p["commandEffectId"] = json!(format!("aceffect_band_{effect}"));
    let unit = &mut p["units"][slot];
    unit["chessId"] = json!(id);
    unit["skillIndex"] = Value::Null;
    unit.as_object_mut().unwrap().remove("garrisonTags");
    if let Some((hp, attack)) = scale {
        for wave in out["spawns"].as_array_mut().unwrap() {
            wave["mods"]["hpMul"] = json!(hp);
            wave["mods"]["atkMul"] = json!(attack);
        }
    }
    out
}

fn with_empty_bond(spec: &Value, scale: Option<(f64, f64)>) -> Value {
    let mut out = replace(spec, true, scale);
    let p = &mut out["players"][0];
    let mut mirror = p["units"][0].clone();
    mirror["uid"] = json!(99);
    mirror["chessId"] = json!("chess_char_1_20_a");
    mirror["skillIndex"] = Value::Null;
    mirror["row"] = json!(9);
    mirror["col"] = json!(7);
    p["units"].as_array_mut().unwrap().push(mirror);
    p["bonds"]["emptyShip"] = json!({"active":true,"count":2,"layers":0,"tier":1});
    out
}

fn at(row: &Value, tick: u32) -> &Value {
    &row["samples"]
        .as_array()
        .unwrap()
        .iter()
        .find(|f| f[0] == tick)
        .unwrap()[2]
}

#[test]
fn empty_ship_reduces_damage_for_the_whole_seat_but_boosts_only_members() {
    let seed = 200352;
    let cases = tapes(991337);
    let case = cases.iter().find(|c| c.seed == seed).unwrap();
    let spec = prepared(case).unwrap().normal_fields().unwrap()[0].take();
    let row = run(seed, &with_empty_bond(&spec, None), true).unwrap();
    assert_eq!(row["receipt"]["ticks"], 1355);
    assert_eq!(row["receipt"]["rng"], 1774089327);
    let initial = at(&row, 1);
    for unit in 0..3 {
        assert_eq!(
            initial[unit][29][0],
            json!(["bond:emptyShip",{"physTakenMul":0.8,"artsTakenMul":0.8}])
        );
    }
    assert_eq!(initial[0][29].as_array().unwrap().len(), 1);
    for member in [1, 2] {
        assert_eq!(
            initial[member][29][1],
            json!(["bond:emptyShip:dmg",{"dmgDealtMul":1.2}])
        );
    }
    verify(&[row]);
}

#[test]
fn default_gift_kits_and_nonlethal_element_hits() {
    let seed = 200352;
    let cases = tapes(991337);
    let case = cases.iter().find(|c| c.seed == seed).unwrap();
    assert!(case.first_unsupported.is_some());
    let spec = prepared(case).unwrap().normal_fields().unwrap()[0].take();
    let mut rows = Vec::new();
    for (bot, scale, ticks, rng) in [
        (false, None, 1436, 3733537534_u32),
        (false, Some((4., 0.02)), 2231, 3733537534),
        (false, Some((12., 30.)), 961, 3733537534),
        (true, Some((12., 30.)), 991, 1206194854),
    ] {
        let row = run(seed, &replace(&spec, bot, scale), true).unwrap();
        assert_eq!(row["receipt"]["ticks"], ticks);
        assert_eq!(row["receipt"]["rng"], rng);
        let frames = row["samples"].as_array().unwrap();
        if bot {
            let f = frames.iter().find(|s| s[0] == 480).unwrap();
            assert_eq!(f[2][1][1], false);
            assert!(f[2].as_array().unwrap().iter().any(|u| u[21][3] == true));
        } else {
            assert!(frames.iter().any(|s| s[2][0][19][3] == true));
            if scale == Some((4., 0.02)) {
                // Each interrupted swing consumes one stack. The burst lock
                // remains active after the third interrupt.
                for (tick, stacks) in [(1080, 3.), (1140, 2.), (1200, 1.), (1260, 0.)] {
                    let target = &frames.iter().find(|s| s[0] == tick).unwrap()[2][5];
                    assert_eq!(target[1], true);
                    assert_eq!(target[26][2], true);
                    assert_eq!(target[26][3].as_f64(), Some(stacks));
                }
            }
            assert!(
                frames
                    .iter()
                    .any(|s| s[2].as_array().unwrap().iter().any(|u| {
                        let element = &u[26];
                        element[0].as_f64().is_some_and(|f| f > 0.)
                            && element[0] == u[24][0]
                            && element[0] == element[1]
                    }))
            );
        }
        rows.push(row);
    }
    verify(&rows);
}

#[test]
fn acrbot_cleanses_on_cast_and_hits_allies_even_between_waves() {
    let seed = 200352;
    let cases = tapes(991337);
    let case = cases.iter().find(|c| c.seed == seed).unwrap();
    let spec = prepared(case).unwrap().normal_fields().unwrap()[0].take();

    // The original cast boundary. No friendly operator is in range.
    let ordinary = run_at(
        seed,
        &replace(&spec, true, Some((4., 0.02))),
        Some(&[1397, 1398]),
    )
    .unwrap();
    assert_eq!(ordinary["receipt"]["ticks"], 1955);
    assert_eq!(ordinary["receipt"]["rng"], 3541713943_u32);
    assert_eq!(at(&ordinary, 1397)[1][19][3], false);
    assert_eq!(at(&ordinary, 1398)[1][19][3], true);

    // Cold from the first death blast is removed at cast. A second
    // blast lands during the skill and cannot reapply cold.
    let mut cold = replace(&spec, true, Some((8., 0.02)));
    for s in cold["spawns"].as_array_mut().unwrap() {
        s["enemyKey"] = json!("enemy_1067_snslime");
    }
    let cleanse = run_at(seed, &cold, Some(&[1217, 1218, 1248])).unwrap();
    assert_eq!(cleanse["receipt"]["ticks"], 1278);
    assert_eq!(cleanse["receipt"]["rng"], 1774089327);
    assert_eq!(at(&cleanse, 1217)[1][27], true);
    for tick in [1218, 1248] {
        assert_eq!(at(&cleanse, tick)[1][19][3], true);
        assert_eq!(at(&cleanse, tick)[1][27], false);
    }

    // One enemy plus one ally, then only an ally. A late spawn keeps
    // the field alive through the entire skill window.
    let mut gap = with_empty_bond(&spec, Some((4., 0.02)));
    gap["spawns"][1]["mods"]["hpMul"] = json!(1.25);
    let mut delayed = gap["spawns"][0].clone();
    delayed["time"] = json!(78.);
    delayed["count"] = json!(1);
    gap["spawns"].as_array_mut().unwrap().push(delayed);
    let rage = run_at(seed, &gap, Some(&[1398, 1427, 1428, 1998])).unwrap();
    assert_eq!(rage["receipt"]["ticks"], 2657);
    assert_eq!(rage["receipt"]["rng"], 510417987);
    assert_eq!(at(&rage, 1398)[2][1], true);
    assert_eq!(at(&rage, 1427)[2][1], true);
    assert_eq!(at(&rage, 1428)[2][1], false);
    assert_eq!(at(&rage, 1428)[1][20][0], 18);
    assert_eq!(at(&rage, 1998)[1][19][3], false);
    let stats = &rage["receipt"]["result"]["perPlayer"]["p_0"]["unitStats"];
    assert_eq!(stats[1]["dmg"].as_f64(), Some(8035.));
    assert_eq!(stats[1]["kills"], 3);
    assert_eq!(stats[2]["taken"].as_f64(), Some(2721.));
    verify(&[ordinary, cleanse, rage]);
}
