//! Bond installation follows core.install, regulation.installExtra, then addon.install.
use super::{
    FieldCatalog, Rect, Result, list,
    operators::{Roster, stat_talent},
};
use crate::field::skillful;
use serde_json::{Value, json};

fn number(bb: &Value, key: &str, fallback: f64) -> f64 {
    bb[key].as_f64().unwrap_or(fallback)
}
fn tier(p: &Value, bond: &str) -> u64 {
    let state = &p["bonds"][bond];
    if state["active"] == true {
        state["tier"].as_u64().unwrap_or(1).max(1)
    } else {
        0
    }
}
fn reached(p: &Value, bond: &str, spec: &Value) -> bool {
    let n = number(&spec["params"], "power_bond_char_cnt", 0.);
    if n <= 0. || tier(p, bond) == 0 {
        return false;
    }
    number(&p["bonds"][bond], "count", 0.) >= n
        || spec["thresholds"]
            .as_array()
            .and_then(|v| v.iter().position(|v| v.as_f64() == Some(n)))
            .is_some_and(|i| tier(p, bond) > i as u64)
}
fn members(roster: &Roster, p: &Value, bond: &str, core: bool) -> Vec<usize> {
    let mani = core && tier(p, "maniShip") > 0;
    roster
        .units
        .iter()
        .enumerate()
        .filter_map(|(i, u)| {
            if u["kind"] != "op" || u["owner"] != p["playerId"] {
                return None;
            }
            let own = roster.pieces[&u["id"].to_string()]["bonds"].as_array()?;
            own.iter()
                .any(|b| b == bond || (mani && b == "maniShip"))
                .then_some(i)
        })
        .collect()
}
pub(super) fn passive(roster: &mut Roster, i: usize, key: &str, mods: Value) {
    roster.buff_seq += 1;
    let mut buff = stat_talent(key, mods, roster.buff_seq);
    buff["details"]["tags"] = json!([]);
    roster.units[i]["buffs"].as_array_mut().unwrap().push(buff);
}
pub(super) fn global(hooks: &mut Value, event: &str, priority: i64, rule: Value) {
    let mut entry = json!({"owner":null,"once":false,"rule":rule});
    if priority != 0 {
        entry["priority"] = json!(priority);
    }
    if hooks[event].is_null() {
        hooks[event] = json!([]);
    }
    hooks[event].as_array_mut().unwrap().push(entry);
}
pub(super) struct Installed {
    pub hit: Vec<Value>,
    pub lethania: bool,
    pub swift: serde_json::Map<String, Value>,
}
impl FieldCatalog {
    pub(crate) fn addon_params(&self, id: &str) -> Result<&Value> {
        self.bonds
            .get(id)
            .and_then(|b| b.get("params"))
            .ok_or_else(|| format!("missing addon bond parameters for {id}"))
    }

    pub(crate) fn precision_mods(&self, layers: f64, wide: bool) -> Result<Value> {
        let bb = self.addon_params("preciShip")?;
        let value = |k: &str| {
            bb[k]
                .as_f64()
                .ok_or_else(|| format!("missing precision parameter {k}"))
        };
        let mut mods = json!({"atkPct":value("base_atk")?+value("atk_per_stack")?*layers});
        if wide {
            mods["defIgnorePct"] = json!(value("power_def_penetrate")?);
            mods["resIgnorePct"] = json!(value("power_magic_resist_penetrate")?);
        }
        Ok(mods)
    }

    // Combat receives layers after prep-end grants. Both initial installation
    // and deferred layer refreshes must use the same formula, exactly once.
    pub(crate) fn team_passive(&self, id: &str, layers: f64) -> Result<Value> {
        let bb = self.addon_params(id)?;
        let mut mods = json!({});
        let (stat, base, step) = match id {
            "steadShip" => ("hpPct", "base_max_hp", "max_hp_per_stack"),
            "deputShip" => {
                mods["redeployMul"] = json!((1. + number(bb, "respawn_time", 0.)).max(0.));
                ("defPct", "base_def", "def_per_stack")
            }
            _ => return Err(format!("unmapped team passive {id}")),
        };
        let value = number(bb, base, 0.) + number(bb, step, 0.) * layers;
        if value != 0. {
            mods[stat] = json!(value);
        }
        Ok(mods)
    }

    pub(super) fn install_bonds(
        &self,
        opts: &Value,
        roster: &mut Roster,
        hooks: &mut Value,
        bounds: Rect,
    ) -> Result<Installed> {
        let players = list(opts, "players")?;
        for p in players {
            for (id, _) in p["bonds"].as_object().into_iter().flatten() {
                if tier(p, id) == 0 {
                    continue;
                }
                if !self.bonds.contains_key(id) {
                    return Err(format!("raw active bond {id}"));
                }
                if id == "suntShip" && tier(p, id) >= 2 {
                    return Err("raw elite summon SP-cost installation".into());
                }
                if id == "steadShip" && tier(p, id) >= 2 {
                    return Err("raw steadShip shared damage and thorns registration".into());
                }
            }
        }
        let mut hit = Vec::new();
        for p in players {
            let id = "kjeragShip";
            if tier(p, id) == 0 {
                continue;
            }
            let def = &self.bonds[id];
            if def["effect"] != "bondeffect_kjerag" {
                return Err(format!("raw Kjerag effect {}", def["effect"]));
            }
            let units = members(roster, p, id, def["core"] == true);
            if units.is_empty() {
                continue;
            }
            let bb = &def["params"];
            let base = number(bb, "base_damage_scale", 1.);
            if hit.is_empty() {
                global(
                    hooks,
                    "hit",
                    0,
                    json!({"kind":"combat_guard","guard":"source_bonds"}),
                );
            }
            for i in units {
                passive(roster, i, "bond:kjerag", json!({"dmgDealtMul":base}));
                hit.push(json!([roster.units[i]["id"],[{"symbol":"63b236d97e152a07667ae06f06284167e11c8077c7317242ed9ead1653e0c0cd","pid":p["playerId"],
                    "base":base,"ex":number(bb,"base_ex_damage_scale",base),"per":number(bb,"ex_damage_scale_per_stack",0.)}]]));
            }
            let iv = number(bb, "bond_eff_kjerag[storm].interval", 0.);
            if reached(p, id, def) && iv > 0. {
                let seq = roster.timers.len() + 1;
                roster.timers.push(json!({"seq":seq,"owner":null,"interval":0,"count":null,"members":null,"due":iv,"cancelled":false,
                    "rule":{"kind":"cold_wind","player":p["playerId"],"owner_only":false,"base":number(bb,"bond_eff_kjerag[storm].base_time",0.),
                    "per":number(bb,"bond_eff_kjerag[storm].time_per_stack",0.),"bond":id,"temporary":0,"no_stack":self.no_stack.iter().any(|b|b==id),
                    "center":[(bounds.c0+bounds.c1) as f64/2.,(bounds.r0+bounds.r1) as f64/2.],"cancelled":false,"gusts":0,"first_period":iv}}));
            }
        }
        let mut lethania = false;
        let mut readers = Vec::new();
        let mut layer_keys = Vec::new();
        for p in players {
            if tier(p, "docShip") > 0 {
                let def = &self.bonds["docShip"];
                if reached(p, "docShip", def) || tier(p, "docShip") > 1 {
                    return Err("unsupported powered docShip shelter".into());
                }
                let ids: Vec<_> = members(roster, p, "docShip", false)
                    .into_iter()
                    .map(|i| roster.units[i]["id"].clone())
                    .collect();
                if !ids.is_empty() {
                    let bb = &def["params"];
                    for (interval, element, base, per) in [
                        (0.25, false, "heal_base", "heal_per_stack"),
                        (1., true, "ep_heal_base", "ep_heal_per_stack"),
                    ] {
                        roster.timers.push(json!({"seq":roster.timers.len()+1,"owner":null,"members":ids,
                            "interval":interval,"due":interval,"count":0,"cancelled":false,
                            "rule":{"kind":"doc_recovery","pid":p["playerId"],"base":bb[base],"per":bb[per],"element":element}}));
                    }
                }
            }
            let id = "lethaniaShip";
            if tier(p, id) == 0 {
                continue;
            }
            let def = &self.bonds[id];
            if def["effect"] != "bondeffect_lethania" {
                return Err(format!("raw Lethania effect {}", def["effect"]));
            }
            let units = members(roster, p, id, def["core"] == true);
            if units.is_empty() {
                continue;
            }
            let bb = &def["params"];
            let no_stack = self.no_stack.iter().any(|b| b == id);
            let layers = if no_stack {
                0.
            } else {
                number(&p["bonds"][id], "layers", 0.).max(0.)
            };
            let atk = number(bb, "atk_base", 0.);
            let per = number(bb, "atk_per_stack", 0.);
            let mut ids = Vec::new();
            for i in units {
                let bonus = atk + per * layers;
                passive(
                    roster,
                    i,
                    "bond:lethania",
                    if bonus != 0. {
                        json!({"atkPct":bonus})
                    } else {
                        json!({})
                    },
                );
                ids.push(roster.units[i]["id"].clone());
            }
            lethania = true;
            let power = reached(p, id, def);
            let note = "enemy_9025_aclts";
            let chorus = "enemy_9026_acltm";
            let target = format!(
                "{}|{id}",
                p["playerId"].as_str().ok_or("invalid player ID")?
            );
            layer_keys.push(target.clone());
            readers.push(json!({"target":target,"effect":"lethania","members":ids,"note":note,"chorus":chorus,
                "bb":bb,"talent":self.enemies[chorus]["ability"]["talents"]}));
            global(
                hooks,
                "death",
                0,
                json!({"kind":"lethania_death","pid":p["playerId"],"power":power,"note":note,"chorus":chorus,
                "dir":if matches!(opts["kind"].as_str(), Some("boss"|"hidden")) && p["side"]=="R" {"LEFT"}else{"RIGHT"},"has_note":self.summons.get(note).is_some(),"members":ids,"atk":atk,"atk_per":per,
                "has_chorus":self.summons.get(chorus).is_some(),"no_stack":no_stack,"temporary":0,
                "cap":if power{number(bb,"summon_cnt_max_2",20.)}else{number(bb,"summon_cnt_max_1",10.)},
                "prob":number(bb,"summon_prob_base",1.),"per":number(bb,"summon_prob_per_stack",0.),"max":number(bb,"summon_prob_max",1.),
                "big_prob":number(bb,"big_prob_base",0.),"big_per":number(bb,"big_prob_per_stack",0.),"big_max":number(bb,"big_prob_max",1.)}),
            );
        }
        if lethania {
            let layers = opts["flags"]["layerGainsEnabled"]
                .as_bool()
                .unwrap_or(opts["kind"].as_str().unwrap_or("normal") == "normal");
            let rule = if layers {
                json!({"kind":"layer_listener","scope":"bond","targets":layer_keys,"readers":readers})
            } else {
                json!({"kind":"unknown","symbol":"92f852dbaac60f9168e12f14a90a444462438220f2c9e5693ddd33a49d76112c"})
            };
            global(hooks, "bondLayersChanged", -100, rule);
        }
        let mut rows = Vec::new();
        let mut solo = false;
        let mut player_layers = Vec::new();
        let mut indom = Vec::new();
        let mut swift = serde_json::Map::new();
        let mut arcane = serde_json::Map::new();
        let mut aura = false;
        for p in players {
            let pid = p["playerId"].as_str().ok_or("missing player ID")?;
            if tier(p, "arcaneShip") > 0 {
                let def = &self.bonds["arcaneShip"];
                let bb = &def["params"];
                if reached(p, "arcaneShip", def)
                    || tier(p, "arcaneShip") > 1
                    || !bb["atk_base"].is_number()
                    || !bb["atk_per_stack"].is_number()
                    || !bb["base_damage_scale"].is_null()
                {
                    return Err("unsupported powered arcaneShip reveal or resistance rules".into());
                }
                let ids: Vec<_> = members(roster, p, "arcaneShip", false)
                    .into_iter()
                    .map(|i| &roster.units[i]["id"])
                    .collect();
                arcane.insert(pid.to_owned(), json!({"tier":1,"members":ids,"bb":bb}));
                player_layers.push(format!("{pid}|arcaneShip"));
            }
            if tier(p, "preciShip") > 0 {
                let wide = tier(p, "preciShip") >= 2;
                let mods = self
                    .precision_mods(number(&p["bonds"]["preciShip"], "layers", 0.).max(0.), wide)?;
                let own = members(roster, p, "preciShip", false);
                for i in 0..roster.units.len() {
                    let u = &roster.units[i];
                    if u["owner"] != pid || u["kind"] != "op" {
                        continue;
                    }
                    let ranged = self.operators
                        [u["defId"].as_str().ok_or("missing precision operator")?]["ground"]
                        == false;
                    if own.contains(&i) || (wide && ranged) {
                        passive(roster, i, "bond:preciShip", mods.clone());
                    }
                }
                player_layers.push(format!("{pid}|preciShip"));
            }
            if tier(p, "swiftShip") > 0 {
                let ids: Vec<_> = members(roster, p, "swiftShip", false)
                    .into_iter()
                    .map(|i| &roster.units[i]["id"])
                    .collect();
                swift.insert(
                    pid.to_owned(),
                    json!({"bb":self.addon_params("swiftShip")?,"members":ids}),
                );
                player_layers.push(format!("{pid}|swiftShip"));
            }
            if tier(p, "skillfulShip") > 0 {
                aura = true;
                player_layers.push(format!("{pid}|skillfulShip"));
            }
            for bond in ["steadShip", "deputShip"] {
                if tier(p, bond) == 0 {
                    continue;
                }
                let layers = number(&p["bonds"][bond], "layers", 0.).max(0.);
                let mods = self.team_passive(bond, layers)?;
                let key = format!("bond:{bond}");
                for i in 0..roster.units.len() {
                    if roster.units[i]["owner"] == pid && roster.units[i]["kind"] == "op" {
                        passive(roster, i, &key, mods.clone());
                    }
                }
                player_layers.push(format!("{pid}|{bond}"));
            }
            if tier(p, "indomShip") > 0 {
                let bb = &self.bonds["indomShip"]["params"];
                let ops: Vec<_> = roster
                    .units
                    .iter()
                    .filter(|u| u["kind"] == "op" && u["owner"] == pid)
                    .collect();
                let ground: Vec<_> = ops
                    .iter()
                    .filter(|u| self.operators[u["defId"].as_str().unwrap()]["ground"] == true)
                    .map(|u| &u["id"])
                    .collect();
                indom.push(json!({"pid":pid,"ops":ops.iter().map(|u|&u["id"]).collect::<Vec<_>>(),"ground":ground,"tier":tier(p,"indomShip"),
                    "base":number(bb,"base_prob",0.),"per":number(bb,"prob_per_stack",0.),"sp":number(bb,"sp",0.),
                    "temporary":number(&p["tempLayers"],"indomShip",0.)}));
                player_layers.push(format!("{pid}|indomShip"));
            }
            // Static 协防 applies once, including in ordinary fields. The
            // reduction covers every operator of this player. Only members
            // receive the extra outgoing damage in the pinned regulation.
            if tier(p, "emptyShip") > 0 {
                let def = &self.bonds["emptyShip"];
                let bb = &def["params"];
                let taken = (1. - number(bb, "damage_resistance", 0.)).max(0.);
                let own = members(roster, p, "emptyShip", def["core"] == true);
                for i in 0..roster.units.len() {
                    let u = &roster.units[i];
                    if u["owner"] != pid || u["kind"] != "op" {
                        continue;
                    }
                    passive(
                        roster,
                        i,
                        "bond:emptyShip",
                        json!({"physTakenMul":taken,"artsTakenMul":taken}),
                    );
                    if own.contains(&i) {
                        let u = &roster.units[i];
                        let elite = roster.pieces[&u["id"].to_string()]["visual"]["golden"] == true
                            || u["defId"].as_str().is_some_and(|id| id.ends_with("_b"));
                        let key = if elite {
                            "damage_scale_extra"
                        } else {
                            "damage_scale_normal"
                        };
                        passive(
                            roster,
                            i,
                            "bond:emptyShip:dmg",
                            json!({"dmgDealtMul":number(bb,key,1.)}),
                        );
                    }
                }
            }
            if tier(p, "soloShip") > 0 {
                solo = true;
                let bb = &self.bonds["soloShip"]["params"];
                for i in members(roster, p, "soloShip", false) {
                    passive(
                        roster,
                        i,
                        "bond:soloShip",
                        json!({"atkPct":bb["atk"],"hpPct":bb["max_hp"]}),
                    );
                    rows.push(json!({"id":roster.units[i]["id"],"sp":bb["sp"]}));
                }
            }
            if tier(p, "suntShip") > 0 {
                for i in 0..roster.units.len() {
                    let u = &roster.units[i];
                    if u["owner"] != p["playerId"]
                        || u["kind"] != "op"
                        || roster.pieces[&u["id"].to_string()]["visual"]["golden"] != true
                    {
                        continue;
                    }
                    passive(
                        roster,
                        i,
                        "bond:suntShip",
                        json!({"atkPct":self.bonds["suntShip"]["params"]["power_atk"]}),
                    );
                }
            }
        }
        if !player_layers.is_empty() {
            global(
                hooks,
                "bondLayersChanged",
                0,
                json!({"kind":"layer_listener","scope":"player","targets":player_layers,"readers":[]}),
            );
        }
        if aura {
            let poll = json!({"kind":"unknown","symbol":skillful::POLL});
            global(hooks, "battleStart", 0, poll.clone());
            for event in ["deploy", "death"] {
                global(
                    hooks,
                    event,
                    0,
                    json!({"kind":"unknown","symbol":skillful::CHANGE}),
                );
            }
            roster.timers.push(json!({"seq":roster.timers.len()+1,"owner":null,"members":null,
                "interval":skillful::INTERVAL,"due":skillful::INTERVAL,"count":0,"cancelled":false,"rule":poll}));
        }
        if !arcane.is_empty() {
            global(
                hooks,
                "damaged",
                0,
                json!({"kind":"after_hit","effect":{"name":"bond_damage","players":arcane}}),
            );
        }
        if !swift.is_empty() {
            global(
                hooks,
                "skillEnd",
                0,
                json!({"kind":"unknown","symbol":skillful::SWIFT_END}),
            );
        }
        if solo {
            global(
                hooks,
                "deploy",
                0,
                json!({"kind":"deploy_filter","filter":"board_piece","descriptor":{"symbol":"86c181b1aa70346aa4fa20ba0dcc5cd1d16d27a7439fc5eac35ebbb2242b466e","rows":rows}}),
            );
        }
        if !indom.is_empty() {
            global(
                hooks,
                "death",
                10,
                json!({"kind":"indom_death","seats":indom}),
            );
            global(
                hooks,
                "dollSwap",
                0,
                json!({"kind":"indom_swap","seats":indom}),
            );
            global(hooks, "deploy", 0, json!({"kind":"indom_deploy"}));
        }
        Ok(Installed {
            hit,
            lethania,
            swift,
        })
    }
}
