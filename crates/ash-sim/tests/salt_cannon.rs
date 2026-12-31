//! Replay from player intents only. The separate Node process is a test oracle.
#![cfg(not(ash_preview))]

use ash_sim::{opening::MatchOpening, raw_field::FieldCatalog};
use serde_json::{Value, json};
use std::process::{Command, Stdio};

fn bench_opening(seed: u32) -> (MatchOpening, Value) {
    let bands = ["band_bonus", "band_sarkazb", "band_amedic", "band_amiya"];
    let mut m = MatchOpening::reset("mode_multi_abyss", seed, 4).unwrap();
    let mut picks = Vec::new();
    let mut prep = Vec::new();
    while let Some(seat) = m.active() {
        let primary = 64
            + m.legal_bands()
                .iter()
                .position(|&b| b == bands[seat])
                .unwrap();
        picks.push(json!({"seat":seat, "action":[primary,0,0]}));
        m.draft_step(seat, primary).unwrap();
    }
    for seat in 0..4 {
        m.buy(seat, 0).unwrap();
        assert_eq!(m.ready(seat).unwrap().is_none(), seat == 3);
        for action in [0, 63] {
            prep.push(json!({"seat":seat,"action":[action,0,0]}));
        }
    }
    (m, json!({"seed":seed,"picks":picks,"prepTape":prep}))
}

fn verify(rows: &[Value], mode: &str) {
    let mut node = Command::new("node")
        .arg(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/tests/salt_cannon.mjs"
        ))
        .arg(mode)
        .stdin(Stdio::piped())
        .spawn()
        .unwrap();
    serde_json::to_writer(node.stdin.take().unwrap(), rows).unwrap();
    assert!(node.wait().unwrap().success());
}

#[test]
fn salt_cannon_to_round_two() {
    let mut rows = Vec::new();
    for seed in [
        97337, 97342, 97346, 97359, 97364, 97368, 97371, 97379, 97384,
    ] {
        let (mut game, tape) = bench_opening(seed);
        let fields = game.normal_fields().unwrap();
        assert_eq!(fields[0]["stageId"], "act3autochess_m10");
        if seed == 97379 {
            assert_eq!(
                game.resolve_normal_fields().unwrap_err(),
                concat!(
                    "R1 act3autochess_m10 n:p_0 battle: tick 360: unmapped enemy kit ",
                    "\"6ef4a6e8dccc25ca748c3a68212f1773860e941ecea34d83912bd5ee91daf4bb\" on enemy_1305_mhslim"
                )
            );
            continue;
        }
        let normal = game.resolve_normal_fields().unwrap();
        let unite = game.resolve_post_combat().unwrap();
        let settled = game.settle_round_one().unwrap();
        let opening = game.start_after_settlement().unwrap();
        let wire = game.advance_prep_wire().unwrap();
        assert_eq!(wire.len(), 20303);
        rows.push(
            json!({"tape":tape,"fields":fields,"normal":normal,"unite":unite,
            "settled":settled,"opening":opening,"wire":wire}),
        );
    }
    assert_eq!(rows.len(), 8);
    verify(&rows, env!("CARGO_TARGET_TMPDIR"));
}

#[test]
fn shell_captures_only_the_passenger_aboard_at_launch() {
    let (game, _) = bench_opening(97337);
    let mut input = game.normal_fields().unwrap()[0].take();
    input["spawns"].as_array_mut().unwrap().truncate(1);
    input["spawns"][0]["count"] = json!(1);
    input["routes"] = json!([{"motion":"WALK","start":[12,6],"end":[9,2],"checkpoints":[]}]);
    let mut rows = Vec::new();
    for (variant, ticks) in [
        ("ordinary", 797),
        ("late", 1337),
        ("sailor", 794),
        ("shield", 875),
        ("max-weight", 797),
        ("overweight", 511),
        ("both", 797),
        ("disabled", 511),
    ] {
        let mut spec = input.clone();
        match variant {
            "sailor" => spec["spawns"][0]["enemyKey"] = json!("enemy_10043_sailor"),
            "shield" => spec["spawns"][0]["enemyKey"] = json!("enemy_1006_shield"),
            "max-weight" | "overweight" => {
                let weight = if variant == "max-weight" { 3 } else { 4 };
                spec["enemyOverrides"] = json!({"enemy_1007_slime":{"stats":{"massLevel":weight}}});
            }
            "late" => spec["spawns"][0]["time"] = json!(18.2),
            "both" => spec["rect"]["c1"] = json!(20),
            "disabled" => spec["devices"] = json!(false),
            _ => {}
        }
        let mut samples = Vec::new();
        let field = FieldCatalog::pinned()
            .unwrap()
            .construct_value(&spec)
            .unwrap();
        field
            .rollout(None, |f| {
                let (tick, rng, end) = f.progress();
                if matches!(
                    tick,
                    1 | 91 | 92 | 539 | 540 | 547 | 564 | 565 | 566 | 595 | 1080 | 1105
                ) || end
                {
                    let s = serde_json::to_value(f).unwrap();
                    let units: Vec<_> = s["units"]
                        .as_array()
                        .unwrap()
                        .iter()
                        .map(|u| {
                            let m = &u["extras"]["memory"];
                            let c = &m["saltCannon"];
                            let speed = u["buffs"]
                                .as_array()
                                .unwrap()
                                .iter()
                                .find(|b| b["key"] == "ab:sailorCannon");
                            json!([
                                u["id"],
                                u["position"],
                                u["hidden"],
                                m["carrier"]["$entity"],
                                m["cannonBoardAfter"],
                                c["passenger"]["$entity"],
                                c["sp"],
                                c["flights"]["$set"][0]["passenger"]["$entity"],
                                speed.map(|b| &b["mods"]["moveMul"])
                            ])
                        })
                        .collect();
                    let shots: Vec<_> = s["lifecycle"]["projectiles"]
                        .as_array()
                        .unwrap()
                        .iter()
                        .map(|p| {
                            json!([
                                p["source"]["$entity"],
                                p["x"],
                                p["y"],
                                p["tx"],
                                p["ty"],
                                p["age"]
                            ])
                        })
                        .collect();
                    samples.push(json!([tick, rng, units, shots]));
                }
                Ok(())
            })
            .unwrap();
        let raw = FieldCatalog::pinned()
            .unwrap()
            .construct_value(&spec)
            .unwrap()
            .run_battle()
            .unwrap();
        let receipt: Value = serde_json::from_slice(&raw).unwrap();
        assert_eq!(receipt["ticks"], ticks, "{variant}");
        rows.push(json!({"variant":variant,"spec":spec,"samples":samples,"receipt":receipt}));
    }
    verify(&rows, "passengers");
}
