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
#[ignore = "replay 1,024 public openings and compare target fields and all completed quartets to Node"]
fn mirror_opening_coverage() {
    const MIRROR: &str = "chess_char_1_20_a";
    const CRATE: &str = "trap_1105_accrate";
    const SALT: &str = "raw salt cannon battleStart registration";
    let catalog = FieldCatalog::pinned().unwrap();
    let mut rows = Vec::new();
    // Fingerprint (seed, exact error) in tape order for each boundary.
    // A different blocked seed, first failing frame or reason must fail even
    // when the aggregate number reaching R2 happens to stay unchanged.
    let mut failures = [0xcbf29ce484222325_u64; 2];
    let mut record = |boundary: usize, seed: u32, error: &str| {
        for byte in format!("{seed}:{error}\n").bytes() {
            failures[boundary] = (failures[boundary] ^ u64::from(byte)).wrapping_mul(0x100000001b3);
        }
    };
    let (mut targets, mut receipt_count, mut field_ticks) = (0, 0, 0);
    let (mut operators, mut operator_ok, mut operator_ticks) = (0, 0, 0);
    let (mut normal, mut reached) = (0, 0);
    let (mut checked, mut quartet_ticks) = (0, 0);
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
        let operator = !caledo && old.contains("raw chess construction for \"chess_char_1_");
        let fields = game.normal_fields();
        let mut individual = None;
        if old.contains(" n:p_") {
            targets += 1;
            operators += usize::from(operator);
            mirror += usize::from(caledo);
            salt += usize::from(cannon);
            zones += usize::from(zone);
            let spec = fields
                .as_ref()
                .unwrap()
                .as_array()
                .unwrap()
                .iter()
                .find(|f| old.contains(f["fieldId"].as_str().unwrap()))
                .unwrap();
            // A device is reached only after all roster and other construction checks pass.
            // Count a crate hidden behind Caledo in both cohorts, and verify its receipt once.
            let crate_field = (caledo || old.contains(CRATE))
                && catalog.construct_value(spec).is_ok_and(|field| {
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
            let target = run(case.seed, spec, false);
            if let Err(e) = &target {
                record(0, case.seed, e);
            }
            match target {
                Ok(row) => {
                    let frames = row["receipt"]["ticks"].as_u64().unwrap();
                    receipt_count += 1;
                    field_ticks += frames;
                    if operator {
                        operator_ok += 1;
                        operator_ticks += frames;
                    }
                    mirror_ok += usize::from(caledo);
                    if cannon {
                        salt_ok += 1;
                        salt_ticks += row["receipt"]["ticks"].as_u64().unwrap();
                    }
                    if crate_field {
                        crate_ok += 1;
                        ticks += row["receipt"]["ticks"].as_u64().unwrap();
                    }
                    individual = Some(row["receipt"].clone());
                    rows.push(row);
                }
                Err(e) if zone => panic!("seed {}: {e}", case.seed),
                Err(e) if cannon => {
                    assert!(
                        e == "raw active bond skillfulShip"
                            || e.starts_with("tick 360: unmapped enemy kit "),
                        "seed {}: {e}",
                        case.seed
                    );
                }
                Err(e) if crate_field => {
                    assert!(e.contains("unmapped enemy kit"), "seed {}: {e}", case.seed);
                }
                Err(e) => assert!(
                    e.starts_with("tick 360: unmapped enemy kit ")
                        || e.contains("terrain effect 5 on entity ")
                        || e.contains("deployment terrain at ")
                        || (operator && e == "raw active bond skillfulShip"),
                    "seed {}: {e}",
                    case.seed
                ),
            }
        }
        let result = game
            .resolve_normal_fields()
            .and_then(|receipts| {
                normal += 1;
                let specs = fields.as_ref().unwrap().as_array().unwrap();
                let receipts = receipts.as_array().unwrap();
                assert_eq!((specs.len(), receipts.len()), (4, 4));
                for (spec, receipt) in specs.iter().zip(receipts) {
                    quartet_ticks += receipt["ticks"].as_u64().unwrap();
                    // The archived first blocker isn't always seat zero. Check
                    // its actual match receipt, but only run that oracle once.
                    if old.contains(spec["fieldId"].as_str().unwrap()) {
                        assert_eq!(individual.as_ref(), Some(receipt), "seed {}", case.seed);
                    } else {
                        rows.push(
                            json!({"seed":case.seed,"spec":spec,"samples":[],"receipt":receipt}),
                        );
                    }
                }
                game.resolve_post_combat()
            })
            .and_then(|_| game.settle_round_one())
            .and_then(|_| game.advance_prep_wire());
        if rows.len() >= 128 {
            checked += rows.len();
            verify(&rows);
            rows.clear();
            println!("through seed {}: {checked} receipts match", case.seed);
        }
        steps += case.tape.len() - 1;
        if let Err(e) = &result {
            record(1, case.seed, e);
        }
        match result {
            Ok(wire) => {
                assert_eq!(wire.len(), 20303);
                reached += 1;
                steps += 1;
            }
            Err(e) if caledo || old.contains(CRATE) || cannon || operator || zone => {
                assert!(
                    !e.contains("raw chess construction for ")
                        && !e.contains(CRATE)
                        && !e.contains(SALT),
                    "seed {}: {e}",
                    case.seed
                );
            }
            Err(e) => assert_eq!(e, old, "seed {}", case.seed),
        }
    }
    if !rows.is_empty() {
        checked += rows.len();
        verify(&rows);
    }
    println!("quartet ticks {quartet_ticks}, unique comparisons {checked}");
    assert_eq!(checked, 3168);
    println!(
        "Caledo {mirror_ok}/{mirror}, crate {crate_ok}/{crates} ({hidden} behind Caledo), {ticks} crate ticks, salt {salt_ok}/{salt}, {salt_ticks} salt ticks, zones {zones}"
    );
    println!(
        "operators {operator_ok}/{operators}, {operator_ticks} ticks, receipts {receipt_count}/{targets}, {field_ticks} ticks, normal {normal}, R2 {reached}, {steps} steps, failures {failures:x?}"
    );
    assert_eq!((mirror_ok, mirror), (113, 133));
    assert_eq!((crate_ok, crates, hidden, ticks), (113, 139, 56, 137966));
    assert_eq!((salt_ok, salt, salt_ticks), (114, 131, 129428));
    assert_eq!(zones, 11);
    assert_eq!((operator_ok, operators, operator_ticks), (527, 632, 545345));
    assert_eq!((receipt_count, targets, field_ticks), (830, 1004, 908644));
    assert_eq!((normal, reached, steps), (779, 775, 31320));
    assert_eq!(failures, [0xbdb0_a0c0_2465_8988, 0xc294_1aad_0e30_8ced]);
}
