//! Battle garrisons are collected in ally/definition order. Their installers are
//! dispatched once per effect, preserving the first appearance of each effect.
use super::{
    FieldCatalog, Result,
    bonds::{global, passive},
    list,
    operators::Roster,
};
use serde_json::{Value, json};
use std::collections::BTreeSet;

const START: &str = "act3autochess_gar_event_battlestart";
const STACKMAX: &str = "act3autochess_gar_effect_bondstackmax";
const READER: &str = "act1autochess_gar_eff_attrByBond";
const SELF_KILL: &str = "act1autochess_gar_event_selfkillenemy";
const KILL: &str = "act1autochess_gar_event_enemykilled_inrange";
const DEPLOY: &str = "act2autochess_gar_event_onstart";
const STATUS: &str = "act1autochess_gar_event_enemy_abflag_inrange";
const SP: &str = "act3autochess_gar_effect_addsp_inrange";
const USE_SKILL: &str = "act1autochess_gar_event_useskill";
const WEAKNESS: &str = "act1autochess_gar_eff_chaos";
const GAIN_BUFF: &str = "GAIN_BUFF";

#[derive(Default)]
pub(super) struct Domains {
    pub rows: Vec<Value>,
    pub opening: Value,
    pub caps: Vec<Value>,
    pub layers: Option<Value>,
    pub items: Value,
}
impl FieldCatalog {
    pub(super) fn install_remaining(
        &self,
        spec: &Value,
        r: &mut Roster,
        hooks: &mut Value,
        layers: bool,
    ) -> Result<Domains> {
        let mut state = Domains {
            opening: json!({}),
            ..Default::default()
        };
        let mut effects: Vec<String> = Vec::new();
        for u in &r.units {
            let key = u["defId"].as_str().ok_or("missing operator key")?;
            let def = &self.operators[key];
            let gids = list(def, "battleGarrisons")?;
            let children: BTreeSet<_> = gids
                .iter()
                .filter_map(|gid| {
                    let rec = &self.garrisons[gid.as_str()?]["record"]["bbStr"];
                    (rec["garrison_type"] == "garrison_trigger_buff")
                        .then(|| rec["garrison_trigger_buff_garrison_key"].as_str())
                        .flatten()
                })
                .collect();
            for gid in gids {
                let g = gid.as_str().ok_or("invalid garrison id")?;
                let s = &self.garrisons[g];
                let rec = &s["record"];
                let effect = rec["effectKey"].as_str().ok_or("missing garrison effect")?;
                let ss = &rec["bbStr"];
                if !matches!(
                    effect,
                    START
                        | STACKMAX
                        | READER
                        | KILL
                        | SELF_KILL
                        | DEPLOY
                        | STATUS
                        | SP
                        | USE_SKILL
                        | WEAKNESS
                        | GAIN_BUFF
                ) {
                    return Err(format!("raw domain garrison {g} [{effect}]"));
                }
                if !effects.iter().any(|e| e == effect) {
                    effects.push(effect.into());
                }
                let payload = children.contains(g)
                    || (ss["garrison_event_key"].is_string() && !ss["garrison_type"].is_string());
                state.rows.push(json!({"id":u["id"],"gid":g,"effect":effect,"bb":rec["bb"],"strings":ss,
                    "payload":payload,"mode":s["mode"],"grid":s["grid"],"excludeSelf":s["excludeSelf"]}));
                let cap = rec["bb"]["max_add_count_per_battle"]
                    .as_f64()
                    .filter(|v| *v > 0.);
                state
                    .caps
                    .push(json!({"id":u["id"],"gid":g,"cap":cap,"cnt":0,"stack":false}));
            }
        }
        for effect in &effects {
            let list: Vec<_> = state
                .rows
                .iter()
                .filter(|v| v["effect"] == effect.as_str())
                .collect();
            match effect.as_str() {
                GAIN_BUFF => {
                    for row in list {
                        let unit = row["id"].as_u64().ok_or("missing passive holder")? as usize - 1;
                        let gid = row["gid"].as_str().ok_or("missing passive garrison")?;
                        let mut mods = json!({});
                        for (key, stat) in
                            [("atk", "atkMul"), ("max_hp", "hpMul"), ("def", "defMul")]
                        {
                            if row["bb"][key].as_f64().is_some_and(|n| n > 0.) {
                                mods[stat] = row["bb"][key].clone();
                            }
                        }
                        if !mods.as_object().unwrap().is_empty() {
                            passive(r, unit, &format!("gar:{gid}"), mods);
                        }
                    }
                }
                WEAKNESS => {
                    // One late listener for all holders, after source ATK modifiers.
                    let mut members = Vec::new();
                    for row in list {
                        if !members.contains(&row["id"]) {
                            members.push(row["id"].clone());
                        }
                    }
                    global(
                        hooks,
                        "damageCalculate",
                        -10,
                        json!({"kind":"weakness_damage","members":members}),
                    );
                }
                START | STACKMAX => {
                    let sym = if effect == START {
                        "4509cae54301dcd55e6f8c86e0f4e8c0838526888348c51e1745720bcebb7fa7"
                    } else {
                        "0f080c0fb70b873ad7c4fbd5ae9a48f530f49e9d317f7251deb5a07a026a7bf5"
                    };
                    state.opening[sym] = json!(
                        list.iter()
                            .map(|v| json!([v["id"], v["gid"]]))
                            .collect::<Vec<_>>()
                    );
                    global(
                        hooks,
                        "battleStart",
                        0,
                        json!({"kind":"unknown","symbol":sym}),
                    );
                }
                USE_SKILL => {
                    let mut grants = Vec::with_capacity(list.len());
                    for r in list {
                        let strings = &r["strings"];
                        let mut grant =
                            json!({"id":r["id"],"gid":r["gid"],"bb":r["bb"],"strings":strings});
                        if strings["garrison_type"] == "garrison_trigger_buff" {
                            let child = strings["garrison_trigger_buff_garrison_key"]
                                .as_str()
                                .and_then(|k| self.garrisons.get(k))
                                .ok_or("missing skill garrison payload")?;
                            let record = &child["record"];
                            if record["effectKey"] != SP
                                || child["mode"] != "grid"
                                || child["excludeSelf"] != true
                                || !record["bbStr"]["bond_id"].is_null()
                                || !strings["conditionkey"].is_null()
                            {
                                return Err(format!(
                                    "unsupported skill garrison payload {}",
                                    r["gid"]
                                ));
                            }
                            grant["spRange"] = json!({"grid":child["grid"],"extraKeys":[], "sp":record["bb"]["sp"]});
                        }
                        grants.push(grant);
                    }
                    global(
                        hooks,
                        "skillStart",
                        0,
                        json!({"kind":"skill_garrison","grants":grants}),
                    );
                }
                DEPLOY => {
                    let rows=list.iter().map(|r|json!({"id":r["id"],"gid":r["gid"],"bb":r["bb"],"strings":r["strings"]})).collect::<Vec<_>>();
                    global(
                        hooks,
                        "deploy",
                        0,
                        json!({"kind":"deploy_filter","filter":"equipped","descriptor":{"symbol":"7cebe15c21a6deacdd0f0b576b5ab41d5272614c510164c2eccf851851486e53","rows":rows}}),
                    );
                }
                KILL | SELF_KILL => {
                    let mut rows = Vec::new();
                    for r in list {
                        let mut rule = json!({"owner":r["id"],"gid":r["gid"],"payload":r["payload"],"count":0,"threshold":r["bb"]["kill_count"].as_f64().unwrap_or(1.).max(1.),
                            "effect":r["strings"]["garrison_type"],"bond":r["strings"]["bond_type"],"mode":r["mode"]});
                        if effect == SELF_KILL {
                            let key = r["gid"].as_str().ok_or("missing self-kill garrison")?;
                            let desc = self.garrisons[key]["record"]["desc"]
                                .as_str()
                                .ok_or("missing self-kill conditions")?;
                            rule["threshold"] =
                                json!(r["bb"]["check_cnt"].as_f64().unwrap_or(1.).max(1.));
                            rule["mode"] = json!(if desc.contains("我方干员") {
                                "killer_or_ally"
                            } else {
                                "killer"
                            });
                        }
                        if layers {
                            rule["grant"] =
                                json!({"gid":r["gid"],"bb":r["bb"],"strings":r["strings"]});
                        }
                        if r["mode"] == "grid" {
                            rule["grid"] = r["grid"].clone();
                            rule["exclude_self"] = r["excludeSelf"].clone();
                        }
                        rows.push(rule);
                    }
                    global(
                        hooks,
                        "kill",
                        0,
                        json!({"kind":"garrison_kill","rows":rows}),
                    );
                }
                STATUS => {
                    let rows=list.iter().map(|r|{
                        let child=r["strings"]["garrison_trigger_buff_garrison_key"].as_str().and_then(|k|self.garrisons.get(k)).map(|s|&s["record"]);
                        json!({"owner":r["id"],"gid":r["gid"],"bb":r["bb"],"strings":r["strings"],"child":child})
                    }).collect::<Vec<_>>();
                    global(
                        hooks,
                        "statusApplied",
                        0,
                        json!({"kind":"garrison_status","rows":rows}),
                    );
                }
                SP | READER => {}
                _ => return Err(format!("unsupported raw garrison effect {effect}")),
            }
        }
        let mut steps = json!({});
        let mut holders = json!({});
        let mut readers = Vec::new();
        for row in &state.rows {
            let unit = row["id"].as_u64().ok_or("invalid garrison holder")? as usize - 1;
            let u = &r.units[unit];
            if row["strings"]["garrison_type"] == "garrison_add_bond" {
                let own = list(&r.pieces[&u["id"].to_string()], "bonds")?;
                holders[u["id"].to_string()] = json!(
                    own.iter()
                        .filter(|b| b
                            .as_str()
                            .is_some_and(|b| !self.no_stack.iter().any(|v| v == b)))
                        .collect::<Vec<_>>()
                );
            }
            if row["effect"] != READER {
                continue;
            }
            let p = list(spec, "players")?
                .iter()
                .find(|v| v["playerId"] == u["owner"])
                .ok_or("missing reader player")?;
            let names: Vec<_> = row["strings"]["bond_id"]
                .as_str()
                .unwrap_or("")
                .split(',')
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .collect();
            let total: f64 = names
                .iter()
                .filter(|b| {
                    p["bonds"][**b]["active"] == true && !self.no_stack.iter().any(|x| x == **b)
                })
                .map(|b| p["bonds"][*b]["layers"].as_f64().unwrap_or(0.))
                .sum();
            let bb = &row["bb"];
            let n = (total / bb["divide_num"].as_f64().unwrap_or(1.).max(1.)).floor();
            let g = row["gid"].as_str().ok_or("invalid reader ID")?;
            steps[format!("{}|{g}", u["id"])] = json!(n);
            if n > 0. {
                let mut mods = json!({});
                for (src, dst) in [
                    ("atk", "atkPct"),
                    ("def", "defPct"),
                    ("max_hp", "hpPct"),
                    ("attack_speed", "aspd"),
                    ("hp_recovery_per_sec", "hpRegen"),
                    ("sp_recovery_per_sec", "spRecoveryFlat"),
                ] {
                    if let Some(v) = bb[src].as_f64().filter(|v| *v != 0.) {
                        mods[dst] = json!(v * n);
                    }
                }
                passive(r, unit, &format!("gar:{g}"), mods);
            }
            readers.push(json!({"id":row["id"],"gid":g,"effect":READER,"bb":bb,"bonds":names}));
        }
        if !readers.is_empty() {
            let rule = if layers {
                json!({"kind":"layer_listener","scope":"garrison","targets":[],"readers":readers})
            } else {
                json!({"kind":"unknown","symbol":"2786f2795c6601def07d88ea1cad92e079b4f1b82a398cd6129090e4d8bdcca7"})
            };
            global(hooks, "bondLayersChanged", 0, rule);
        }
        if layers && holders.as_object().is_some_and(|v| !v.is_empty()) {
            let mut temp = json!({});
            let mut no_stack = Vec::new();
            for p in list(spec, "players")? {
                let pid = p["playerId"].as_str().ok_or("invalid player ID")?;
                temp[pid] = json!({});
                for k in &self.no_stack {
                    if p["bonds"].get(k).is_some() && !no_stack.contains(k) {
                        no_stack.push(k.clone());
                    }
                }
            }
            state.layers = Some(
                json!({"holders":holders,"noStack":no_stack,"caps":{},"steps":steps,"temporary":temp}),
            );
        }
        let mut copy_seq = 0;
        for u in &r.units {
            let items = list(&r.pieces[&u["id"].to_string()]["visual"], "items")?;
            for (slot, item) in items.iter().enumerate() {
                let key = item.as_str().ok_or("unknown item ID")?;
                let rec = self
                    .items
                    .get(key)
                    .ok_or_else(|| format!("raw equipment or module registration for {key}"))?;
                if state.items.is_null() {
                    global(
                        hooks,
                        "deploy",
                        0,
                        json!({"kind":"deploy_filter","filter":"operator","descriptor":{"symbol":"738faa527f5adc69e79ac54f374bc0f0e20299e6d361f5b5f83a4aea90c61803"}}),
                    );
                    global(
                        hooks,
                        "death",
                        0,
                        json!({"kind":"combat_guard","guard":"operator_death"}),
                    );
                    state.items = json!({"$map":[]});
                }
                let suffix = if items[..slot].contains(item) {
                    copy_seq += 1;
                    format!("#{copy_seq}")
                } else {
                    String::new()
                };
                let mut on = |event: &str, rule: Value| -> Result<()> {
                    if hooks[event].is_null() {
                        hooks[event] = json!([]);
                    }
                    hooks[event]
                        .as_array_mut()
                        .ok_or("invalid item hooks")?
                        .push(json!({"owner":u["id"],"once":false,"rule":rule}));
                    Ok(())
                };
                match rec["key"].as_str() {
                    Some("act1autochess_equip_acarm063_global_buff") => on(
                        "hit",
                        json!({
                        "kind":"guarded_hit","guard":"source","effect":{"name":"distance_damage",
                        "radius":rec["radius"],"scale":rec["damage_scale"]}}),
                    )?,
                    Some("act3autochess_equip_acarm132_global_buff") => {
                        let seq = r.timers.len() + 1;
                        r.timers
                            .push(json!({"seq":seq,"owner":u["id"],"members":null,
                            "due":1.,"interval":1.,"count":0,"cancelled":false,
                            "rule":{"kind":"glove","key":format!("item:{key}{suffix}:glove"),
                                    "step":rec["attack_speed"],"cap":rec["atk_speed_layer_max"],
                                    "layers":0,"broken":false}}));
                        for event in ["damaged", "deploy"] {
                            on(event, json!({"kind":"glove_reset","seq":seq}))?;
                        }
                    }
                    None if rec["effect"] == "damaged_cold" => on(
                        "damaged",
                        json!({
                        "kind":"damaged_cold","prob":rec["prob"],"duration":rec["duration"]}),
                    )?,
                    _ => return Err(format!("raw item behaviour for {key}")),
                }
            }
        }
        Ok(state)
    }
}
