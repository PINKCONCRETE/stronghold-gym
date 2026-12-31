use super::{Field, Result, Rule, Timer, js_round};
use crate::raw_field::FieldCatalog;
use serde_json::{Value, json};

impl Field {
    pub(super) fn grant_holder_layers(
        &mut self,
        i: usize,
        row: &Value,
        show_effect: bool,
    ) -> Result<()> {
        let life = self.lifecycle.as_ref().ok_or("missing lifecycle")?;
        if life["layerGains"] == false {
            return Ok(());
        }
        let id = self.units[i].id;
        let Some(pid) = self.units[i].owner.clone() else {
            return Ok(());
        };
        let p = self
            .players
            .iter()
            .position(|p| p.id == pid)
            .ok_or("garrison player")?;
        let gid = row["gid"].as_str().ok_or("missing garrison identifier")?;
        let holder = id.to_string();
        let state = &life["layerState"];
        let bonds: Vec<String> = match row["strings"]["bond_type"].as_str() {
            Some("bond_self") => serde_json::from_value(state["holders"][&holder].clone())
                .map_err(|_| "missing holder layer memberships")?,
            Some("bond_by_id") => row["strings"]["bond_id"]
                .as_str()
                .unwrap_or("")
                .split(',')
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .map(str::to_owned)
                .collect(),
            _ => return Err(format!("unmapped garrison grant {}", row["gid"])),
        };
        let no_stack: Vec<String> = serde_json::from_value(state["noStack"].clone())
            .map_err(|_| "missing no-stack bond rules")?;
        let cap = life["garrisonCaps"]
            .as_array()
            .and_then(|a| a.iter().find(|r| r["id"] == id && r["gid"] == gid))
            .ok_or("missing garrison instance cap")?["cap"]
            .as_f64();
        let n = row["bb"]["bond_add_count"].as_f64().unwrap_or(0.0).floor();
        let mut total = 0.0;
        for bond in &bonds {
            if no_stack.contains(bond) {
                continue;
            }
            let ledger_key = format!("gar:{gid}:{id}|{bond}");
            let caps = &self.lifecycle.as_ref().unwrap()["layerState"]["caps"];
            let used = caps[&ledger_key].as_f64().unwrap_or(0.0);
            let k = n.min(cap.map_or(f64::INFINITY, |v| v.floor() - used));
            let c = self.players[p]
                .counters
                .as_mut()
                .ok_or("missing player layer ledger")?;
            if k <= 0.0 || c["bonds"][bond]["active"] != true {
                continue;
            }
            let live = c["bonds"][bond]["layers"].as_f64().unwrap_or(0.0);
            let add = k.min(999.0 - live.max(0.0));
            if add <= 0.0 {
                continue;
            }
            if self.hooks.get("layerGain").is_some_and(|hs| !hs.is_empty()) {
                return Err(format!("layerGain modifier for {pid}|{bond}"));
            }
            c["layerGains"][bond] = json!(c["layerGains"][bond].as_f64().unwrap_or(0.0) + add);
            c["bonds"][bond]["layers"] = json!(live + add);
            self.event(json!(["layer", pid, bond, add]));
            self.notify_layers(&pid, bond)?;
            if cap.is_some() {
                self.lifecycle.as_mut().unwrap()["layerState"]["caps"][&ledger_key] =
                    json!(used + k);
            }
            total += add;
        }
        if show_effect && total > 0.0 {
            let [x, y] = self.units[i].position;
            self.event(
                json!(["fx","garrison",js_round(x*100.0)/100.0,js_round(y*100.0)/100.0,
                {"id":id,"src":format!("gar:{gid}"),"key":row["strings"]["key"],"n":total}]),
            );
        }
        Ok(())
    }

    fn notify_layers(&mut self, pid: &str, bond: &str) -> Result<()> {
        let target = format!("{pid}|{bond}");
        for h in self
            .hooks
            .get("bondLayersChanged")
            .cloned()
            .unwrap_or_default()
        {
            let Rule::LayerListener { scope, targets, .. } = h.rule else {
                return Err(format!("unmapped bondLayersChanged listener {:?}", h.rule));
            };
            if h.once || h.owner.is_some() {
                return Err("unsupported owned/one-shot layer listener".into());
            }
            let key = match scope.as_str() {
                "garrison" => "",
                "bond" | "core" | "player" if !targets.contains(&target) => continue,
                "bond" | "core" => &target,
                "player" => pid,
                _ => return Err(format!("unknown layer listener scope {scope}")),
            };
            if self.timers.iter().any(|t| {
                !t.cancelled
                    && matches!(&t.rule,Rule::LayerRefresh{scope:s,key:k} if s==&scope && k==key)
            }) {
                continue;
            }
            let life = self.lifecycle.as_mut().unwrap();
            let seq = life["schedulerSeq"]
                .as_u64()
                .and_then(|i| i.checked_add(1))
                .ok_or("invalid layer timer sequence")?;
            life["schedulerSeq"] = json!(seq);
            self.timers.push(Timer {
                seq,
                owner: None,
                due: self.time,
                interval: 0.0,
                count: None,
                cancelled: false,
                holds_battle: None,
                members: None,
                rule: Rule::LayerRefresh {
                    scope,
                    key: key.into(),
                },
            });
        }
        Ok(())
    }

    pub(super) fn refresh_layers(&mut self, scope: &str, key: &str) -> Result<()> {
        let mut registrations = self
            .hooks
            .get("bondLayersChanged")
            .into_iter()
            .flatten()
            .filter_map(|h| match &h.rule {
                Rule::LayerListener {
                    scope: s, readers, ..
                } if s == scope => Some(readers),
                _ => None,
            });
        let readers = registrations
            .next()
            .ok_or("unregistered layer refresh")?
            .clone();
        if registrations.next().is_some() {
            return Err("ambiguous layer refresh registration".into());
        }
        if scope == "player" {
            return self.refresh_player_passives(key);
        }
        if matches!(scope, "bond" | "core") {
            let (pid, bond) = key.split_once('|').ok_or("invalid bond refresh key")?;
            for r in readers.iter().filter(|r| r["target"] == key) {
                if r["effect"] == "kazimierz" && bond == "kazimierzShip" {
                    self.refresh_kazimierz(pid)?;
                    continue;
                }
                if r["effect"] != "lethania" || bond != "lethaniaShip" {
                    return Err(format!("deferred {key} callback {}", r["symbol"]));
                }
                self.refresh_lethania(pid, bond, r)?;
            }
            return Ok(());
        }
        if scope != "garrison" {
            return Err(format!("unmapped layer refresh {scope}"));
        }
        for r in readers {
            let i = self.lookup(
                serde_json::from_value(r["id"].clone()).map_err(|_| "missing reader owner")?,
            )?;
            let pid = self.units[i]
                .owner
                .as_ref()
                .ok_or("missing reader player")?;
            let counters = self
                .players
                .iter()
                .find(|p| &p.id == pid)
                .and_then(|p| p.counters.as_ref())
                .ok_or("missing reader counters")?;
            let life = &self.lifecycle.as_ref().unwrap()["layerState"];
            let mut sum = 0.0;
            for b in r["bonds"].as_array().ok_or("missing reader bonds")? {
                let bond = b.as_str().ok_or("invalid reader bond")?;
                let live = &counters["bonds"][bond];
                if live["active"] == true {
                    sum += live["layers"].as_f64().unwrap_or(0.0).max(0.0)
                        + life["temporary"][pid][bond].as_f64().unwrap_or(0.0);
                }
            }
            let steps = (sum / r["bb"]["divide_num"].as_f64().unwrap_or(1.0).max(1.0)).floor();
            let handle = format!(
                "{}|{}",
                self.units[i].id,
                r["gid"].as_str().ok_or("missing reader identifier")?
            );
            if life["steps"][&handle].as_f64() == Some(steps) {
                continue;
            }
            self.lifecycle.as_mut().unwrap()["layerState"]["steps"][&handle] = json!(steps);
            let key = format!("gar:{}", r["gid"].as_str().unwrap());
            let mut mods = json!({});
            let bb = &r["bb"];
            let amount = |k: &str| bb[k].as_f64().unwrap_or(0.0) * steps;
            match r["effect"].as_str() {
                Some("act2autochess_gar_eff_ab_damageScaleByBond") => continue,
                Some("act2autochess_gar_eff_attrByBond_add_onstart") => {
                    let time = self.units[i]
                        .buffs
                        .iter()
                        .find(|b| b.key == key)
                        .and_then(|b| b.time_left)
                        .unwrap_or(0.0);
                    if time <= 0.0 {
                        continue;
                    }
                    if steps <= 0.0 {
                        self.remove_layer_buff(i, &key)?;
                    } else if self.units[i].alive {
                        self.replace(
                            i,
                            &key,
                            time,
                            None,
                            json!({"atkFlat":amount("atk"),"hpFlat":amount("max_hp")}),
                        )?;
                    }
                    continue;
                }
                Some("act1autochess_gar_eff_respawnTimeByBond") => {
                    mods["redeployMul"] = json!((1.0 + amount("respawn_time")).max(0.0))
                }
                Some("act1autochess_gar_eff_attrByBond") => {
                    for (source, field) in [
                        ("atk", "atkPct"),
                        ("def", "defPct"),
                        ("max_hp", "hpPct"),
                        ("attack_speed", "aspd"),
                        ("hp_recovery_per_sec", "hpRegen"),
                        ("sp_recovery_per_sec", "spRecoveryFlat"),
                    ] {
                        let v = amount(source);
                        if v != 0.0 {
                            mods[field] = json!(v);
                        }
                    }
                }
                _ => return Err(format!("unmapped garrison reader {}", r["effect"])),
            }
            if steps > 0.0 {
                self.indefinite_buff(i, &key, mods, true)?;
            } else {
                self.remove_layer_buff(i, &key)?;
            }
        }
        Ok(())
    }

    pub(super) fn effective_layers(&self, pid: &str, bond: &str) -> Result<f64> {
        let state = &self.lifecycle.as_ref().ok_or("missing layer state")?["layerState"];
        if state["noStack"]
            .as_array()
            .is_some_and(|xs| xs.iter().any(|x| x == bond))
        {
            return Ok(0.);
        }
        self.addon_layers(pid, bond)
    }

    pub(super) fn addon_layers(&self, pid: &str, bond: &str) -> Result<f64> {
        let c = self
            .players
            .iter()
            .find(|p| p.id == pid)
            .and_then(|p| p.counters.as_ref())
            .ok_or("missing addon bond owner")?;
        let temporary = self
            .lifecycle
            .as_ref()
            .and_then(|v| v["layerState"]["temporary"][pid][bond].as_f64())
            .unwrap_or(0.);
        Ok(c["bonds"][bond]["layers"].as_f64().unwrap_or(0.).max(0.) + temporary)
    }

    fn refresh_player_passives(&mut self, pid: &str) -> Result<()> {
        let bonds = &self
            .players
            .iter()
            .find(|p| p.id == pid)
            .and_then(|p| p.counters.as_ref())
            .ok_or("missing passive owner")?["bonds"];
        let aura = bonds["skillfulShip"]["active"] == true;
        let passives = ["steadShip", "deputShip"].map(|id| (id, bonds[id]["active"] == true));
        if bonds["raidShip"]["active"] == true {
            return Err(format!("deferred player passives for {pid}|raidShip"));
        }
        // Eligibility is fixed at battle construction. A layer change
        // refreshes only operators which received the original passive.
        if bonds["preciShip"]["active"] == true {
            let wide = bonds["preciShip"]["tier"].as_u64().unwrap_or(1) >= 2;
            let mods = FieldCatalog::pinned()?
                .precision_mods(self.addon_layers(pid, "preciShip")?, wide)?;
            for i in 0..self.units.len() {
                let u = &self.units[i];
                if u.kind == "op"
                    && u.owner.as_deref() == Some(pid)
                    && u.buffs.iter().any(|b| b.key == "bond:preciShip")
                {
                    self.indefinite_buff(i, "bond:preciShip", mods.clone(), true)?;
                }
            }
        }
        // Arcane reads live layers on damage, swift and indomitable on proc.
        for (id, active) in passives {
            if !active {
                continue;
            }
            let mods = FieldCatalog::pinned()?.team_passive(id, self.addon_layers(pid, id)?)?;
            let key = format!("bond:{id}");
            for i in 0..self.units.len() {
                let u = &self.units[i];
                if u.kind == "op" && u.owner.as_deref() == Some(pid) {
                    self.indefinite_buff(i, &key, mods.clone(), true)?;
                }
            }
        }
        if aura {
            self.update_skillful_layers(pid)?;
        }
        Ok(())
    }

    pub(super) fn remove_layer_buff(&mut self, i: usize, key: &str) -> Result<()> {
        let u = &mut self.units[i];
        if let Some(index) = u.buffs.iter().position(|b| b.key == key) {
            if u.buffs[index].on_remove.is_some() {
                return Err(format!("remove callback on {key}"));
            }
            u.buffs.remove(index);
            u.invalidate_stats();
        }
        Ok(())
    }

    fn refresh_lethania(&mut self, pid: &str, bond: &str, r: &Value) -> Result<()> {
        let counters = self
            .players
            .iter()
            .find(|p| p.id == pid)
            .and_then(|p| p.counters.as_ref())
            .ok_or("missing bond player")?;
        let layers = counters["bonds"][bond]["layers"]
            .as_f64()
            .unwrap_or(0.0)
            .max(0.0)
            + self.lifecycle.as_ref().unwrap()["layerState"]["temporary"][pid][bond]
                .as_f64()
                .unwrap_or(0.0);
        let bb = &r["bb"];
        let atk = bb["atk_base"].as_f64().unwrap_or(0.0)
            + bb["atk_per_stack"].as_f64().unwrap_or(0.0) * layers;
        let mods = if atk == 0.0 {
            json!({})
        } else {
            json!({"atkPct":atk})
        };
        let members: Vec<super::EntityId> =
            serde_json::from_value(r["members"].clone()).map_err(|_| "missing bond members")?;
        for id in &members {
            self.indefinite_buff(self.lookup(*id)?, "bond:lethania", mods.clone(), true)?;
        }
        let mut choruses = 0;
        for id in self.allies.clone() {
            let i = self.lookup(id)?;
            let u = &self.units[i];
            if u.kind == "token"
                && u.owner.as_deref() == Some(pid)
                && (r["note"] == u.def_id || r["chorus"] == u.def_id)
            {
                choruses += u32::from(u.alive && r["chorus"] == u.def_id);
                self.indefinite_buff(i, "bond:lethania", mods.clone(), true)?;
            }
        }
        let talent = &r["talent"];
        let step = talent["Aura.stackStep"].as_f64().unwrap_or(0.0);
        let count = if step > 0.0 {
            (layers / step).floor()
        } else {
            0.0
        };
        let each = talent["Aura.base_attack_speed"].as_f64().unwrap_or(0.0)
            + talent["Aura.attack_speed_per_stack"]
                .as_f64()
                .unwrap_or(0.0)
                * count;
        for id in members {
            let i = self.lookup(id)?;
            if choruses > 0 && each != 0.0 {
                self.indefinite_buff(
                    i,
                    "bond:lethania:aura",
                    json!({"aspd":choruses as f64*each}),
                    true,
                )?;
            } else {
                self.remove_layer_buff(i, "bond:lethania:aura")?;
            }
        }
        Ok(())
    }
}
