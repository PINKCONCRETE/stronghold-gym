//! Offline differential against f25db976. No model, generated fixtures or live game required.
#![cfg(not(ash_preview))]

mod field_parity;
use ash_sim::raw_field::FieldCatalog;
use field_parity::{prepared, run, tapes, verify};
use serde_json::json;

#[test]
fn mirror_and_anger_match_frozen_battles() {
    let mut rows = Vec::new();
    for case in tapes(991337)
        .iter()
        .filter(|c| matches!(c.seed, 991337 | 200093 | 200475 | 200465 | 200224))
    {
        let mut game = prepared(case).unwrap();
        let mut spec = game.normal_fields().unwrap()[0].take();
        rows.push(run(case.seed, &spec, true).unwrap());
        if case.seed == 200224 {
            game.resolve_normal_fields().unwrap();
            game.resolve_post_combat().unwrap();
            game.settle_round_one().unwrap();
            assert!(!game.advance_prep_wire().unwrap().is_empty());
        }
        if case.seed == 200093 {
            // Keep both blocked targets alive through cooldown and skill expiry.
            let wave = spec["spawns"].as_array_mut().unwrap().last_mut().unwrap();
            wave["mods"]["hpMul"] = json!(30);
            wave["mods"]["atkMul"] = json!(0.45);
            rows.push(run(case.seed, &spec, true).unwrap());
            // Arts hits interrupt S2 on death. Existing anger pulses keep their credit.
            let wave = spec["spawns"].as_array_mut().unwrap().last_mut().unwrap();
            wave["enemyKey"] = json!("enemy_1376_ltndru");
            wave["mods"]["hpMul"] = json!(8);
            wave["mods"]["atkMul"] = json!(3.5);
            rows.push(run(case.seed, &spec, true).unwrap());
            spec["players"][0]["units"][0]["skillIndex"] = json!(0);
            let err = FieldCatalog::pinned()
                .unwrap()
                .construct_value(&spec)
                .unwrap_err();
            assert!(err.contains("unsupported loadout"), "{err}");
        }
    }
    assert_eq!(rows.len(), 7);
    verify(&rows);
}

#[test]
#[ignore = "replay all 1,024 public openings, then compare every completed target field to Node"]
fn mirror_opening_coverage() {
    const MIRROR: &str = "chess_char_1_20_a";
    const CRATE: &str = "trap_1105_accrate";
    const SALT: &str = "raw salt cannon battleStart registration";
    let catalog = FieldCatalog::pinned().unwrap();
    let mut rows = Vec::new();
    let mut reached = Vec::new();
    let (mut steps, mut mirror, mut mirror_ok) = (0, 0, 0);
    let (mut crates, mut hidden, mut crate_ok, mut ticks) = (0, 0, 0, 0);
    let (mut salt, mut salt_ok, mut salt_ticks, mut zones) = (0, 0, 0, 0);
    let cases = tapes(991337);
    let panel: Vec<_> = cases
        .iter()
        .filter(|c| (200000..=201023).contains(&c.seed))
        .collect();
    assert_eq!(panel.len(), 1024);
    for (index, case) in panel.into_iter().enumerate() {
        assert_eq!(case.seed, 200000 + index as u32);
        assert_eq!(case.tape.last().unwrap()[0], 63);
        let mut game = prepared(case).unwrap();
        let old = case.first_unsupported.as_deref().unwrap_or_default();
        let caledo = old.contains(MIRROR);
        let cannon = old.ends_with(SALT);
        let zone = old.contains("unmapped enemy kit \"255dd3dd")
            || old.contains("unmapped enemy kit \"b85fa5d2");
        if caledo || old.contains(CRATE) || cannon || zone {
            mirror += usize::from(caledo);
            salt += usize::from(cannon);
            zones += usize::from(zone);
            let fields = game.normal_fields().unwrap();
            let spec = fields
                .as_array()
                .unwrap()
                .iter()
                .find(|f| old.contains(f["fieldId"].as_str().unwrap()))
                .unwrap();
            // A device is reached only after all roster and other construction checks pass.
            // Count a crate hidden behind Caledo in both cohorts, and verify its receipt once.
            let crate_field = catalog.construct_value(spec).is_ok_and(|field| {
                let state = serde_json::to_value(&field).unwrap();
                state["opening"]["devices"]
                    .as_array()
                    .unwrap()
                    .iter()
                    .any(|d| d["key"] == CRATE)
            });
            assert!(!old.contains(CRATE) || crate_field, "seed {}", case.seed);
            crates += usize::from(crate_field);
            hidden += usize::from(crate_field && caledo);
            match run(case.seed, spec, false) {
                Ok(row) => {
                    mirror_ok += usize::from(caledo);
                    if cannon {
                        salt_ok += 1;
                        salt_ticks += row["receipt"]["ticks"].as_u64().unwrap();
                    }
                    if crate_field {
                        crate_ok += 1;
                        ticks += row["receipt"]["ticks"].as_u64().unwrap();
                    }
                    rows.push(row);
                }
                Err(e) if zone => panic!("seed {}: {e}", case.seed),
                Err(e) if cannon => {
                    assert!(
                        e.starts_with("raw chess construction for ")
                            || e.starts_with("tick 360: unmapped enemy kit "),
                        "seed {}: {e}",
                        case.seed
                    );
                }
                Err(e) if crate_field => {
                    assert!(e.contains("unmapped enemy kit"), "seed {}: {e}", case.seed);
                }
                Err(e) => assert!(!e.contains(MIRROR), "seed {}: {e}", case.seed),
            }
        }
        let result = game
            .resolve_normal_fields()
            .and_then(|_| game.resolve_post_combat())
            .and_then(|_| game.settle_round_one())
            .and_then(|_| game.advance_prep_wire());
        steps += case.tape.len() - 1;
        match result {
            Ok(wire) => {
                assert_eq!(wire.len(), 20303);
                reached.push(case.seed);
                steps += 1;
            }
            Err(e) if zone => {
                assert!(
                    e.contains("construction: raw chess construction for "),
                    "seed {}: {e}",
                    case.seed
                );
            }
            Err(e) if caledo || old.contains(CRATE) || cannon => {
                assert!(
                    !e.contains(MIRROR) && !e.contains(CRATE) && !e.contains(SALT),
                    "seed {}: {e}",
                    case.seed
                );
            }
            Err(e) => assert_eq!(e, old, "seed {}", case.seed),
        }
    }
    verify(&rows);
    println!(
        "Caledo {mirror_ok}/{mirror}, crate {crate_ok}/{crates} ({hidden} behind Caledo), {ticks} crate ticks, salt {salt_ok}/{salt}, {salt_ticks} salt ticks, zones {zones}, {} unique receipts, {steps} steps, R2 {reached:?}",
        rows.len()
    );
    assert_eq!((mirror_ok, mirror), (88, 133));
    assert_eq!((crate_ok, crates, hidden, ticks), (102, 126, 43, 126895));
    assert_eq!((salt_ok, salt, salt_ticks), (40, 131, 49116));
    assert_eq!(zones, 11);
    assert_eq!((rows.len(), steps), (204, 30556));
    assert_eq!(
        reached,
        [
            200082, 200210, 200211, 200224, 200236, 200244, 200507, 200635, 200651, 200779, 200946
        ]
    );
}
