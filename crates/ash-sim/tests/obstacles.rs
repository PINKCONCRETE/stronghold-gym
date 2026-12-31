//! Controlled collisions complement the natural R1 tapes, where crates only affect routing.
#![cfg(not(ash_preview))]

mod field_parity;
use field_parity::{prepared, run, tapes, verify};
use serde_json::{Value, json};

fn single_walker(spec: &mut Value, start: [u8; 2], end: [u8; 2], via: &[[u8; 2]]) {
    spec["routes"] = json!([{"motion":"WALK","start":start,"end":end,"checkpoints":via}]);
    spec["players"] = json!([{"playerId":"p_0","units":[]}]);
    spec["spawns"].as_array_mut().unwrap().truncate(1);
    spec["spawns"][0]["time"] = json!(0);
    spec["spawns"][0]["count"] = json!(1);
    spec["spawns"][0]["routeIndex"] = json!(0);
}

#[test]
fn obstacle_stages_match_frozen_battles() {
    let mut rows = Vec::new();
    for case in tapes(439900).iter().filter(|c| {
        matches!(
            c.seed,
            439900 | 200023 | 200417 | 200657 | 200211 | 200635 | 200843 | 200946
        )
    }) {
        let game = prepared(case).unwrap();
        let mut spec = game.normal_fields().unwrap()[0].take();
        if case.seed == 200843 {
            // Compare the full mire battle, then keep the isolated first wave as a control.
            assert_eq!(spec["spawns"][1]["enemyKey"], "enemy_10083_hlbird");
            let row = run(case.seed, &spec, true).unwrap();
            assert_eq!(row["receipt"]["ticks"], 639);
            assert_eq!(row["receipt"]["rng"], 2783628724_u32);
            rows.push(row);
            spec["spawns"].as_array_mut().unwrap().truncate(1);
        }
        rows.push(run(case.seed, &spec, true).unwrap());
        match case.seed {
            439900 => {
                single_walker(&mut spec, [12, 9], [10, 8], &[[12, 8]]);
                for (scale, ticks) in [(6., 204), (0., 230), (0.05, 230)] {
                    spec["spawns"][0]["mods"]["atkMul"] = json!(scale);
                    let row = run(case.seed, &spec, true).unwrap();
                    assert_eq!(row["receipt"]["ticks"], ticks);
                    rows.push(row);
                }
                // Turning off the devices must also suppress their obstacles and callbacks.
                spec["devices"] = json!(false);
                rows.push(run(case.seed, &spec, true).unwrap());
            }
            200635 => {
                single_walker(&mut spec, [12, 7], [9, 7], &[]);
                for key in ["enemy_1007_slime", "enemy_1006_shield"] {
                    spec["spawns"][0]["enemyKey"] = json!(key);
                    rows.push(run(case.seed, &spec, true).unwrap());
                }
            }
            _ => {}
        }
    }
    assert_eq!(rows.len(), 15);
    verify(&rows);
}

#[test]
fn salt_cannon_battles_match_the_pinned_stage() {
    let mut rows = Vec::new();
    for case in tapes(439900)
        .iter()
        .filter(|c| matches!(c.seed, 200038 | 200236 | 200244 | 201003))
    {
        assert_eq!(
            case.first_unsupported.as_deref(),
            Some(
                "R1 act3autochess_m10 n:p_0 construction: raw salt cannon battleStart registration"
            )
        );
        let mut game = prepared(case).unwrap();
        let spec = game.normal_fields().unwrap()[0].take();
        let row = run(case.seed, &spec, true).unwrap();
        let ticks = match case.seed {
            200038 => 1230,
            200236 => 900,
            200244 => 1089,
            201003 => 657,
            _ => unreachable!(),
        };
        assert_eq!(row["receipt"]["ticks"], ticks);
        rows.push(row);
        if matches!(case.seed, 200236 | 200244) {
            game.resolve_normal_fields().unwrap();
            game.resolve_post_combat().unwrap();
            game.settle_round_one().unwrap();
            assert_eq!(game.advance_prep_wire().unwrap().len(), 20303);
        }
    }
    assert_eq!(rows.len(), 4);
    verify(&rows);
}
