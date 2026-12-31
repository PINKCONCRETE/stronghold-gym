//! Match commands with a battle effect. Install after garrisons and before map summons.
use super::{
    FieldCatalog, Result,
    bonds::{global, passive},
    operators::Roster,
};
use serde_json::{Value, json};

#[derive(serde::Deserialize)]
pub(super) struct CommandView {
    command: String,
    progress: Option<(String, u64)>,
    overrides: Value,
    targets: Vec<String>,
}

impl CommandView {
    pub(super) fn matches_counter(&self, view: &Value) -> bool {
        let Some((kind, total)) = &self.progress else {
            return false;
        };
        let Some(current) = view["progress"]["current"].as_u64() else {
            return false;
        };
        // Purchase progress wraps. The other counters are capped.
        current <= *total
            && (kind != "purchase" || current < *total)
            && *view == json!({"progressType":kind,"progress":{"current":current,"total":total}})
    }

    pub(super) fn inactive_replacements(&self, p: &Value) -> bool {
        !self.targets.is_empty()
            && p["bondEffectOverrides"] == self.overrides
            && self.targets.iter().all(|target| {
                let state = &p["bonds"][target];
                state["active"] == false && state["tier"] == 0
            })
    }
}

fn attributes(atk: f64, hp: f64) -> Value {
    let mut mods = json!({});
    if atk != 0. {
        mods["atkPct"] = json!(atk);
    }
    if hp != 0. {
        mods["hpPct"] = json!(hp);
    }
    mods
}

impl FieldCatalog {
    pub(super) fn command_view(&self, p: &Value) -> Option<&CommandView> {
        let view = self.command_views.get(p["bandId"].as_str()?)?;
        (p["commandEffectId"] == view.command).then_some(view)
    }

    pub(super) fn install_band(
        &self,
        p: &Value,
        effect: &Value,
        roster: &mut Roster,
        hooks: &mut Value,
    ) -> Result<()> {
        let player = p["playerId"].as_str().ok_or("missing command owner")?;
        let key = format!("band:{}", p["bandId"].as_str().unwrap_or("null"));
        let bb = &effect["params"];
        let num = |k: &str| bb[k].as_f64().unwrap_or(0.);
        let ops = || {
            roster
                .units
                .iter()
                .enumerate()
                .filter_map(|(i, u)| (u["kind"] == "op" && u["owner"] == player).then_some(i))
                .collect::<Vec<_>>()
        };
        match effect["key"].as_str() {
            Some("act1autochess_band2_buff") => {
                let active = p["bonds"]
                    .as_object()
                    .into_iter()
                    .flat_map(|o| o.values())
                    .filter(|b| b["active"] == true)
                    .count();
                let (mut atk, mut hp) = (0., 0.);
                for n in 1..=9 {
                    let Some(threshold) = bb[format!("value_{n}")].as_f64() else {
                        break;
                    };
                    if active as f64 >= threshold {
                        atk = num(&format!("atk_{n}"));
                        hp = num(&format!("max_hp_{n}"));
                    }
                }
                if atk > 0. || hp > 0. {
                    for i in ops() {
                        passive(roster, i, &key, attributes(atk, hp));
                    }
                }
            }
            Some("act1autochess_band15_buff") => {
                let step = num("atk");
                let cap = bb["max_stack_cnt"].as_f64().unwrap_or(10.).floor().max(1.);
                if step > 0. {
                    global(
                        hooks,
                        "death",
                        0,
                        json!({"kind":"ally_fall_command","player":player,"key":key,"step":step,"cap":cap}),
                    );
                }
            }
            Some("act1autochess_band16_buff") => {
                let mul = (1. + num("respawn_time")).max(0.);
                if mul != 1. {
                    global(
                        hooks,
                        "deploy",
                        0,
                        json!({"kind":"redeploy_command","player":player,"key":key,"mul":mul}),
                    );
                }
            }
            Some("act1autochess_band19_buff") => {
                let members: Vec<_> = ops()
                    .into_iter()
                    .map(|i| &roster.units[i])
                    .filter(|u| self.operators[u["defId"].as_str().unwrap()]["ranged"] == true)
                    .map(|u| &u["id"])
                    .collect();
                global(
                    hooks,
                    "hit",
                    5,
                    json!({"kind":"weakness_damage","members":members}),
                );
            }
            Some("attr_common_global_buff") => {
                if p["commandEffectId"].is_string() {
                    let key = format!("{key}:attributes");
                    let mut mods = attributes(num("atk"), num("max_hp"));
                    mods["aspd"] = json!(num("attack_speed"));
                    for i in ops() {
                        let id = roster.units[i]["id"].to_string();
                        if num("filter_autochess_golden") == 0.
                            || roster.pieces[&id]["visual"]["golden"] == true
                        {
                            passive(roster, i, &key, mods.clone());
                        }
                    }
                }
            }
            Some("act2autochess_band3_buff") => {
                let atk = num("atk_per_cnt");
                let hp = num("max_hp_per_cnt");
                if atk > 0. || hp > 0. {
                    global(
                        hooks,
                        "battleStart",
                        0,
                        json!({"kind":"elite_command","player":player,"key":key,"atk":atk,"hp":hp}),
                    );
                }
            }
            _ => return Err(format!("raw band registration {}", effect["key"])),
        }
        Ok(())
    }
}
