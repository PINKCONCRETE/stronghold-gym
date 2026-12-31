//! Substitute a command operator into a public field. Remove the displaced
//! operator's garrison and resolve the replacement's own default skill.
#![cfg(not(ash_preview))]

mod field_parity;
use field_parity::{prepared, run, tapes, verify};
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
    // A skill window with friendly attacks must not turn into normal strikes.
    assert_eq!(
        run(seed, &replace(&spec, true, Some((4., 0.02))), false).unwrap_err(),
        r#"tick 1397: ally action 2: "skchr_acrbot_1" before attack on 6: Acrbot S1 cleanse, status immunity and friendly attacks"#
    );
}
