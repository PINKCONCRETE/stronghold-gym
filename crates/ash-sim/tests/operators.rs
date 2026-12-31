//! First-tier skills from the public V7 opening panel. No model or private tapes.
#![cfg(not(ash_preview))]

mod field_parity;
use ash_sim::raw_field::FieldCatalog;
use field_parity::{prepared, run, tapes, verify};
use serde_json::{Value, json};

#[test]
fn versioned_shop_slots_select_the_pinned_default_kit() {
    let cases = tapes(991337);
    let game = prepared(cases.iter().find(|c| c.seed == 200352).unwrap()).unwrap();
    let mut field = game.normal_fields().unwrap()[0].take();
    let catalog = FieldCatalog::pinned().unwrap();
    field["players"][0]["units"]
        .as_array_mut()
        .unwrap()
        .truncate(1);
    // Include the seven pre-existing default kits. In particular, Estelle's
    // builder key is Jackie's current shop ID, and Earthspirit's is Quercus's.
    let existing = [
        ("02", 0, "skcom_atk_up[2]", "duration"),
        ("03", 0, "skcom_atk_up[3]", "duration"),
        ("06", 1, "skchr_yak_2", "duration"),
        ("10", 1, "skchr_varkis_2", "duration"),
        ("14", 0, "skcom_def_up[3]", "duration"),
        ("19", 0, "skcom_atk_up[2]", "duration"),
        ("20", 1, "skchr_caledo_2", "duration"),
    ];
    let added = [
        ("01", 1, "skchr_branch_2", "duration"),
        ("04", 1, "skchr_wildmn_2", "duration"),
        ("05", 0, "skchr_frncat_1", "instant"),
        ("07", 1, "skchr_swllow_2", "duration"),
        ("08", 1, "skchr_indigo_2", "duration"),
        ("09", 1, "skchr_cammou_2", "duration"),
        ("11", 1, "skchr_quercu_2", "duration"),
        ("12", 0, "skchr_jaksel_1", "instant"),
        ("13", 1, "skchr_frostl_2", "duration"),
        ("15", 0, "skchr_chnut_1", "instant"),
        ("16", 1, "skchr_leto_2", "duration"),
        ("17", 0, "skchr_meteo_1", "instant"),
        ("18", 1, "skchr_whitew_2", "duration"),
    ];
    for (slot, index, skill, kind) in existing.into_iter().chain(added) {
        let key = format!("chess_char_1_{slot}_a");
        let piece = &mut field["players"][0]["units"][0];
        piece["chessId"] = json!(key);
        piece["skillIndex"] = Value::Null;
        let state = serde_json::to_value(catalog.construct_value(&field).unwrap()).unwrap();
        let sk = &state["units"][0]["skill"];
        assert_eq!(sk["id"], skill, "shop slot {slot}");
        assert_eq!(sk["kind"], kind);
        field["players"][0]["units"][0]["skillIndex"] = json!(index);
        let explicit = serde_json::to_value(catalog.construct_value(&field).unwrap()).unwrap();
        assert_eq!(state, explicit, "explicit skill index {index} for {key}");
        if added.iter().any(|entry| entry.0 == slot) {
            field["players"][0]["units"][0]["skillIndex"] = json!(1 - index);
            let err = catalog.construct_value(&field).unwrap_err();
            assert_eq!(
                err,
                format!("raw {key}: unsupported loadout {}/-/6", 1 - index)
            );
        }
    }
}

#[test]
fn deployed_skills_match_pinned_battles() {
    let cases = tapes(991337);
    let mut rows = Vec::new();
    for (seed, ticks, skills) in [
        (200005, 956, &["skchr_branch_2"][..]),
        (200014, 736, &["skchr_jaksel_1"][..]),
        (200069, 1196, &["skchr_leto_2"]),
        (200104, 1245, &["skchr_wildmn_2", "skchr_whitew_2"]),
        (200147, 1490, &["skchr_jaksel_1"]),
        (200214, 1919, &["skchr_frncat_1"]),
        (200218, 967, &["skchr_whitew_2"]),
        (200352, 2357, &["skchr_meteo_1"]),
        (200588, 1690, &["skchr_cammou_2", "skchr_quercu_2"]),
        (200670, 1280, &["skchr_indigo_2", "skchr_meteo_1"]),
        (200688, 1172, &["skchr_indigo_2"]),
        (200734, 2198, &["skchr_chnut_1", "skchr_quercu_2"]),
        (200774, 1204, &["skchr_swllow_2"]),
        (200809, 2154, &["skchr_frostl_2"]),
    ] {
        let case = cases.iter().find(|c| c.seed == seed).unwrap();
        assert!(
            case.first_unsupported
                .as_deref()
                .is_some_and(|s| s.contains("n:p_0"))
        );
        let spec = prepared(case).unwrap().normal_fields().unwrap()[0].take();
        let row = run(seed, &spec, true).unwrap_or_else(|e| panic!("seed {seed}: {e}"));
        assert_eq!(row["receipt"]["ticks"], ticks, "seed {seed}");
        for skill in skills {
            let cast = row["samples"].as_array().unwrap().iter().any(|sample| {
                sample[2].as_array().unwrap().iter().any(|u| {
                    let state = &u[19];
                    state[0] == *skill && state[5].as_u64().is_some_and(|n| n > 0)
                })
            });
            assert!(cast, "seed {seed} did not exercise {skill}");
        }
        rows.push(row);
    }
    verify(&rows);
}

#[test]
fn extended_waves_exercise_student_activation_and_bound_damage() {
    let cases = tapes(991337);
    let mut rows = Vec::new();
    for (seed, ticks) in [(200362, 1719), (200670, 1370), (200688, 2700)] {
        let case = cases.iter().find(|c| c.seed == seed).unwrap();
        let mut spec = prepared(case).unwrap().normal_fields().unwrap()[0].take();
        let wave = spec["spawns"].as_array_mut().unwrap().last_mut().unwrap();
        wave["mods"]["hpMul"] = json!(12);
        wave["mods"]["atkMul"] = json!(0.3);
        let row = run(seed, &spec, true).unwrap_or_else(|e| panic!("seed {seed}: {e}"));
        assert_eq!(row["receipt"]["ticks"], ticks);
        let samples = row["samples"].as_array().unwrap();
        let at = |tick: u32| {
            samples.iter().find(|v| v[0] == tick).unwrap()[2]
                .as_array()
                .unwrap()
        };
        if seed == 200362 {
            // Skill callbacks see the entering tick. Samples are post-step.
            let before = at(1032);
            assert_eq!(before[0][19][5], 0);
            assert_eq!(before[1][19][5], 0);
            let pair = at(1033);
            assert_eq!(pair[0][19][5], 1);
            assert_eq!(pair[1][19][5], 1);
            assert_eq!(pair[0][19][6], pair[1][19][6]);
            assert!(
                samples
                    .iter()
                    .any(|s| s[2][0][22].as_array().unwrap().len() == 2)
            );
        } else {
            // One mystic per field. The store fills before the first release.
            let caster = usize::from(seed == 200688);
            assert!(samples.iter().any(|s| s[2][caster][20][7] == 3));
            assert!(samples.iter().any(|s| s[2][caster][19][3] == true
                && s[2].as_array().unwrap().iter().any(|u| u[21][4] == true)));
            if seed == 200670 {
                // The first S2 pulse damages a bound target without a new attack.
                let (before, after) = (&at(1124)[caster], &at(1125)[caster]);
                assert_eq!(before[20][0], after[20][0]);
                assert!(after[4].as_f64().unwrap() > before[4].as_f64().unwrap());
            }
        }
        rows.push(row);
    }
    verify(&rows);
}
