//! Pinned battles from the public V7 audit. Check transient states as well as receipts.
#![cfg(not(ash_preview))]

mod field_parity;
use field_parity::{prepared, run, tapes, verify};
use serde_json::Value;

fn at(row: &Value, tick: u64, index: usize) -> &Value {
    &row["samples"]
        .as_array()
        .unwrap()
        .iter()
        .find(|s| s[0] == tick)
        .unwrap()[2][index]
}

#[test]
fn enemy_traits_and_terrain_match_in_flight() {
    let cases = tapes(991337);
    let mut rows = Vec::new();
    for (seed, seat, ticks, rng) in [
        (200001, 0, 678, 1956130399_u32),
        (200010, 0, 661, 1013939719),
        (200012, 1, 1026, 911220549),
        (200552, 3, 1623, 484201929),
        (200643, 0, 1174, 365120336),
        (200059, 0, 938, 183607495),
        (200604, 0, 2130, 3381740753),
        (200079, 0, 691, 1574135449),
        (200060, 2, 1136, 1696393693),
        (200248, 0, 1292, 3963224921),
    ] {
        let case = cases.iter().find(|c| c.seed == seed).unwrap();
        assert!(case.first_unsupported.is_some());
        let spec = prepared(case).unwrap().normal_fields().unwrap();
        let row = run(seed, &spec[seat], true).unwrap();
        assert_eq!(row["receipt"]["ticks"], ticks);
        assert_eq!(row["receipt"]["rng"], rng);
        match seed {
            200010 => {
                // Delayed offspring are kills but do not inflate wave totals.
                let result = &row["receipt"]["result"];
                assert_eq!(result["total"], 3);
                assert_eq!(result["killed"], 5);
            }
            200012 => assert_eq!(at(&row, 840, 1)[24][1], true),
            200552 => assert_eq!(at(&row, 660, 0)[24][1], true),
            200643 => assert!(at(&row, 900, 5)[24][0].as_f64().unwrap() > 0.),
            200059 => assert_eq!(at(&row, 240, 3)[24][2], true),
            200604 => assert_eq!(at(&row, 1, 0)[24][2], true),
            200079 => {
                let bird = at(&row, 540, 5);
                assert_eq!(bird[24][3], true);
                assert_eq!(bird[24][4], true);
            }
            200060 => {
                let husk = at(&row, 900, 5);
                assert_eq!(husk[2].as_f64(), Some(5.));
                assert!(husk[24].as_array().unwrap()[5..9].iter().all(|b| b == true));
            }
            200248 => {
                assert_eq!(at(&row, 720, 7)[24][5], true);
                let revived = at(&row, 1260, 8);
                assert_eq!(revived[2].as_f64(), Some(6000.));
                assert_eq!(revived[24][5], false);
                assert_eq!(revived[24][7], false);
            }
            _ => {}
        }
        rows.push(row);
    }
    verify(&rows);
}

#[test]
fn downed_carry_enters_unite_and_can_redeploy() {
    let cases = tapes(991337);
    let mut rows = Vec::new();
    for (seed, ticks, rng) in [
        (200086, 910, 350162821_u32),
        (200259, 392, 2269919912),
        (200321, 876, 4090446238),
        (200409, 1067, 310886589),
    ] {
        let case = cases.iter().find(|c| c.seed == seed).unwrap();
        let mut game = prepared(case).unwrap();
        game.resolve_normal_fields().unwrap();
        let post = game.resolve_post_combat().unwrap();
        let spec = &post["options"];
        let down = spec["players"]
            .as_array()
            .unwrap()
            .iter()
            .flat_map(|p| p["units"].as_array().unwrap())
            .filter(|u| u["carryState"]["down"] == true)
            .count();
        assert_eq!(down, 1);
        let row = run(seed, spec, true).unwrap();
        assert_eq!(row["receipt"], post["uniteReceipt"]);
        assert_eq!(row["receipt"]["ticks"], ticks);
        assert_eq!(row["receipt"]["rng"], rng);
        game.settle_round_one().unwrap();
        assert_eq!(game.advance_prep_wire().unwrap().len(), 20303);
        rows.push(row);
    }
    verify(&rows);
}
