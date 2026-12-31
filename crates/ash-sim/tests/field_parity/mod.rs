use ash_sim::{opening::MatchOpening, raw_field::FieldCatalog};
use serde::Deserialize;
use serde_json::{Value, json};
use std::{
    path::Path,
    process::{Command, Stdio},
};

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct Case {
    pub seed: u32,
    pub tape: Vec<[usize; 3]>,
    pub first_unsupported: Option<String>,
}

pub fn oracle() -> Command {
    let mut cmd = Command::new("node");
    cmd.arg(Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/field_parity.mjs"));
    cmd
}

pub fn tapes(extra: u32) -> Vec<Case> {
    let output = oracle()
        .arg("tapes")
        .arg(extra.to_string())
        .output()
        .unwrap();
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    serde_json::from_slice(&output.stdout).unwrap()
}

pub fn prepared(case: &Case) -> Result<MatchOpening, String> {
    let mut m = MatchOpening::reset("mode_multi_abyss", case.seed, 4)?;
    for &[p, tile, dir] in &case.tape {
        if let Some(seat) = m.active() {
            m.draft_step(seat, p)?;
            continue;
        }
        let seat = m.prep_seat().ok_or("unexpected action after prep")?;
        match p {
            0..5 => {
                m.buy(seat, p)?;
            }
            7 => {
                m.freeze(seat)?;
            }
            37..55 => {
                m.place(seat, p - 37, tile, dir)?;
            }
            63 => {
                m.ready(seat)?;
            }
            _ => return Err(format!("unmapped audit action {p}")),
        }
    }
    Ok(m)
}

pub fn run(seed: u32, spec: &Value, trace: bool) -> Result<Value, String> {
    run_at(seed, spec, trace.then_some(&[]))
}

pub fn run_at(seed: u32, spec: &Value, trace: Option<&[u32]>) -> Result<Value, String> {
    let catalog = FieldCatalog::pinned()?;
    let bytes = catalog.construct_value(spec)?.run_battle()?;
    let receipt: Value = serde_json::from_slice(&bytes).unwrap();
    let mut samples = Vec::new();
    if let Some(extra) = trace {
        catalog.construct_value(spec)?.rollout(None, |f| {
            let (tick, rng, end) = f.progress();
            if extra.contains(&tick)
                || tick.is_multiple_of(60)
                || matches!(
                    tick,
                    1 | 34 | 45 | 84 | 85 | 1002 | 1032 | 1033 | 1124 | 1125 | 1452
                )
                || end
            {
                let state = serde_json::to_value(f).unwrap();
                let units: Vec<_> = state["units"]
                    .as_array()
                    .unwrap()
                    .iter()
                    .map(|u| {
                        let e = &u["extras"];
                        let sk = &u["skill"];
                        let has = |key: &str| {
                            u["buffs"]
                                .as_array()
                                .unwrap()
                                .iter()
                                .any(|b| b["key"] == key)
                        };
                        json!([
                            u["id"],
                            u["alive"],
                            u["hp"],
                            u["taken"],
                            e["dmg"],
                            e["elementCredit"].as_f64().unwrap_or_default(),
                            e["elem"]["anger"],
                            has("caledo:mirror"),
                            has("angerBurst"),
                            u["position"],
                            u["action"]["blockedBy"],
                            u["action"]["blocking"],
                            u["action"]["ground"],
                            u["terrainMem"]["terrain"],
                            e["memory"]["terrainSince"],
                            e["memory"]["mireStacks"],
                            e["memory"]["mireTriggers"],
                            e["memory"]["pollutedAt"],
                            has("ab:refraction"),
                            [
                                sk["id"],
                                sk["sp"],
                                sk["charges"],
                                sk["active"],
                                sk["pending"],
                                sk["activations"],
                                sk["lastStart"].as_f64()
                            ],
                            [
                                e["attacks"],
                                u["heal"],
                                e["memory"]["meteoLastId"],
                                e["memory"]["meteoProc"],
                                e["memory"]["chnutDirect"],
                                e["trait"]["funnelScale"],
                                e["trait"]["funnelTarget"],
                                e["trait"]["stored"],
                                e["memory"]["indigoAcc"]
                            ],
                            [
                                has("frncat:s1"),
                                has("protect"),
                                has("jaksel:evadeAspd"),
                                has("stun"),
                                has("bind"),
                                has("slow"),
                                has("tremble")
                            ],
                            u["buffs"]
                                .as_array()
                                .unwrap()
                                .iter()
                                .filter_map(|b| b["key"].as_str())
                                .filter(|k| k.starts_with("leto:rush:"))
                                .collect::<Vec<_>>(),
                            u["buffs"]
                                .as_array()
                                .unwrap()
                                .iter()
                                .filter(|b| b["key"] == "bond:skillfulShip")
                                .map(|b| &b["mods"]["aspd"])
                                .collect::<Vec<_>>(),
                            [
                                e["elem"]["burn"],
                                has("burnBurst"),
                                has("terrain:speedup"),
                                has("fear"),
                                has("ab:fearRun"),
                                has("ab:ember"),
                                has("ab:ember:reborn"),
                                has("ab:hitCount"),
                                has("stealthOff:ab:ember"),
                                has("freeze")
                            ],
                            u["buffs"]
                                .as_array()
                                .unwrap()
                                .iter()
                                .filter(|b| b["key"]
                                    .as_str()
                                    .is_some_and(|k| k.starts_with("band:")))
                                .map(|b| json!([b["key"], b["mods"], b["stacks"], b["visible"]]))
                                .collect::<Vec<_>>(),
                            [
                                e["elem"]["neural"],
                                e["elem"]["apoptosis"],
                                has("neuralBurst"),
                                u["buffs"]
                                    .as_array()
                                    .unwrap()
                                    .iter()
                                    .find(|b| b["key"] == "palsy")
                                    .and_then(|b| b["stacks"].as_f64())
                                    .unwrap_or(0.0)
                            ],
                            has("cold"),
                            if sk["id"] == "skchr_acrbot_1" {
                                u["attackCd"].clone()
                            } else {
                                Value::Null
                            },
                            u["buffs"]
                                .as_array()
                                .unwrap()
                                .iter()
                                .filter(|b| matches!(
                                    b["key"].as_str(),
                                    Some("bond:emptyShip" | "bond:emptyShip:dmg")
                                ))
                                .map(|b| json!([b["key"], b["mods"]]))
                                .collect::<Vec<_>>(),
                            [
                                e["trait"]["ammo"],
                                e["trait"]["reloadAcc"],
                                has("sluggish"),
                                has("silence"),
                                has("talent:podego"),
                                has("swllow:ground")
                            ],
                            u["buffs"]
                                .as_array()
                                .unwrap()
                                .iter()
                                .find(|b| b["key"] == "papyrs:shield")
                                .map(|b| &b["details"]["shield"])
                        ])
                    })
                    .collect();
                let board = &state["board"];
                let obstacles: Vec<_> = board["obstacles"]
                    .as_array()
                    .unwrap()
                    .iter()
                    .enumerate()
                    .filter(|(_, v)| v.as_u64() != Some(0))
                    .map(|(idx, v)| json!([idx, v, board["occupants"][idx]]))
                    .collect();
                samples.push(json!([tick, rng, units, board["version"], obstacles]));
            }
            Ok(())
        })?;
    }
    Ok(json!({"seed":seed, "spec":spec, "samples":samples, "receipt":receipt}))
}

pub fn verify(rows: &[Value]) {
    let mut child = oracle().stdin(Stdio::piped()).spawn().unwrap();
    serde_json::to_writer(child.stdin.take().unwrap(), rows).unwrap();
    assert!(child.wait().unwrap().success());
}
