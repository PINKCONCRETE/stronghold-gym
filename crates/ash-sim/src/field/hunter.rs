//! Snowhunt S2 and its skill-start cloudbeast strike.
use super::{Field, Result, Rule, js_round};
use serde_json::{Value, json};
pub(super) const START: &str = "c94d016276111751b25400bfc26bd0afde8d6abc82fc8902ce6f74d153711362";
pub(super) const IMPACT: &str = "2551de0ebc7204b2adc9d397c8c50235ac78a69e3afec8c9ff7ce5e58fe3bbd8";

impl Field {
    pub(super) fn hunter_impact(&mut self, i: usize, j: usize) -> Result<()> {
        if !self.units[j].alive {
            return Ok(());
        }
        let t = &mut self.units[j];
        let still = if t.act().blocked_by.is_some() {
            true
        } else {
            t.read_stats()?;
            t.stunned() || t.flag("noMove") || !t.act().moving
        };
        let params =
            &self.units[i].skill.as_ref().ok_or("missing hunter skill")?["startRules"]["params"];
        let shots = params["shots"]
            .as_u64()
            .ok_or("missing frozen combo count")?;
        let scale = params[if still { "s2" } else { "s1" }]
            .as_f64()
            .ok_or("missing combo attack scale")?;
        for _ in 0..shots {
            if !self.units[j].alive {
                break;
            }
            let raw = self.units[i].attack()? * scale;
            self.direct_hit_observed(i, j, "phys", raw, false, &mut |_, _, _| Ok(()))?;
        }
        Ok(())
    }
    pub(super) fn hunter_volley(
        &mut self,
        i: usize,
        before_attack: bool,
        observe: &mut impl FnMut(&str, Option<u64>, &Self) -> Result<()>,
    ) -> Result<()> {
        let u = &self.units[i];
        let (id, [x, y]) = (u.id, u.position);
        let mut sk = u.skill.clone().ok_or("missing hunter skill")?;
        let rules = &sk["startRules"];
        if rules["onStart"] != START
            || sk["active"] == true
            || sk["hasAttack"] == true
            || !rules["mods"].is_null()
            || !rules["flags"].is_null()
            || rules["targeting"] != false
        {
            return Err("unsupported hunter charge activation".into());
        }
        let params = rules["params"].clone();
        let charges = sk["charges"].as_f64().ok_or("missing charges")?;
        if charges < 1.0 {
            return Err("hunter activated before ready".into());
        }
        if sk["maxCharges"] == 1 || sk["maxCharges"].as_f64() == Some(charges) {
            sk["sp"] = json!(0);
        }
        sk["charges"] = json!(charges - 1.0);
        sk["activations"] = json!(
            sk["activations"]
                .as_u64()
                .ok_or("missing activation count")?
                + 1
        );
        sk["lastStart"] = json!(self.time);
        sk["skillAnimUntil"] = json!(self.time + 0.5);
        if sk["manual"] == true {
            sk["opReadyAt"] = json!(self.time + 3.0);
        }
        sk["active"] = json!(true);
        let keys = u.range.clone();
        let spec = u.act().target_spec.clone();
        self.units[i].skill = Some(sk.clone());
        self.units[i].skill_active = true;
        self.event(json!(["skill", id, 1]));
        let mut targets = self.range_candidates(&keys, &spec)?;
        self.rank_enemies(i, &mut targets, spec["priority"].as_str())?;
        let target = targets.first().copied();
        self.units[i].extras.as_mut().unwrap()["memory"]["snTarget"] =
            target.map_or(Value::Null, |t| json!({"$entity":t}));
        if let Some(t) = target {
            let j = self.lookup(t)?;
            self.launch_shot(i, j, 0, "arrow")?;
            let p = self.lifecycle.as_mut().unwrap().materialize()["projectiles"]
                .as_array_mut()
                .unwrap()
                .last_mut()
                .unwrap();
            p["speed"] = json!(16);
            p["onHit"] = json!({"$callback":IMPACT});
            p["impact"] = Value::Null;
            self.event(json!(["fx","volley",js_round(x*100.0)/100.0,js_round(y*100.0)/100.0,{"id":id,"target":t,"skill":"snhunt_2"}]));
        }
        for hook in self.hooks.get("skillStart").cloned().unwrap_or_default() {
            if hook.once {
                return Err("one-shot skillStart".into());
            }
            match hook.rule {
                Rule::Librator { .. } => {
                    if hook.owner == Some(id) {
                        self.librator_stance(i, None)?;
                    }
                }
                Rule::DeployBond(ref rule @ super::deploy_bonds::DeployBond::KazWindow { .. }) => {
                    self.deploy_bond(i, hook.owner, false, rule)?
                }
                Rule::AmmoTalent { .. } => {}
                Rule::Unknown { symbol }
                    if symbol
                        == "e6a7433decc03f9979fba28ae432c85cac75c54e34bfd0a00863d0bd0f49ea60"
                        && sk["kind"] != "ammo" => {}
                Rule::Unknown { symbol }
                    if symbol
                        == "6c2266b41a1a1f937a1c6fd53e0b05f5e87c3e9e4ba327c991885c7dad2526ee" =>
                {
                    if hook.owner != Some(id) {
                        continue;
                    }
                    if let Some(t) = target {
                        let j = self.lookup(t)?;
                        let raw = self.units[i].attack()?
                            * params["talent"]["atk"]
                                .as_f64()
                                .ok_or("missing cloudbeast damage")?;
                        self.direct_hit_observed(i, j, "phys", raw, false, observe)?;
                        if self.units[j].alive {
                            self.enemy_status(
                                Some(i),
                                j,
                                "cold",
                                params["talent"]["cold"]
                                    .as_f64()
                                    .ok_or("missing cloudbeast cold")?,
                                false,
                            )?;
                        }
                        let [tx, ty] = self.units[j].position;
                        self.event(json!(["fx","strike",js_round(tx*100.0)/100.0,js_round(ty*100.0)/100.0,{"id":t,"src":id,"talent":"snhunt_beast"}]));
                    }
                }
                other => return Err(format!("unmapped hunter skillStart {other:?}")),
            }
        }
        self.end_duration(i, &mut sk, observe)?;
        if !before_attack && self.units[i].alive {
            self.units[i].read_stats()?;
            let interval = self.units[i].interval();
            if interval > 0.0 {
                sk["nextCastAt"] = json!(self.time + interval);
            }
        }
        self.units[i].skill = Some(sk);
        Ok(())
    }
    pub(super) fn swift_skill_end(&mut self, i: usize) -> Result<()> {
        let u = &self.units[i];
        if !u.alive || u.kind != "op" || u.skill.is_none() {
            return Ok(());
        }
        let pid = u.owner.as_deref().ok_or("missing skill owner")?;
        let cfg = &self.lifecycle.as_ref().unwrap()["swiftSkillEnd"];
        if !cfg.is_object() {
            return Err("missing swift skill-end bond parameters".into());
        }
        let row = &cfg[pid];
        if row.is_null() {
            return Ok(());
        }
        let counters = self
            .players
            .iter()
            .find(|p| p.id == pid)
            .and_then(|p| p.counters.as_ref())
            .ok_or("missing bond layers")?;
        let layers = counters["bonds"]["swiftShip"]["layers"]
            .as_f64()
            .unwrap_or(0.0);
        let bb = &row["bb"];
        let p = (bb["base_prob"].as_f64().unwrap_or(0.0)
            + bb["prob_per_stack"].as_f64().unwrap_or(0.0) * layers)
            .clamp(0.0, 1.0);
        let member = row["members"]
            .as_array()
            .ok_or("missing swift members")?
            .contains(&json!(u.id));
        let power = layers >= bb["power_bond_stack_cnt"].as_f64().unwrap_or(f64::INFINITY);
        let parts = [
            (member, bb["normal_sp"].as_f64().unwrap_or(0.0)),
            (power, bb["power_sp"].as_f64().unwrap_or(0.0)),
        ];
        let (id, [x, y]) = (u.id, u.position);
        let mut gained = 0.0;
        for (on, amount) in parts {
            if on && self.draw() < p {
                gained += self.gain_sp_amount(i, amount, "bond", false)?;
            }
        }
        if gained > 0.0 {
            self.event(json!(["fx","sp",js_round(x*100.0)/100.0,js_round(y*100.0)/100.0,{"id":id,"src":"bond:swiftShip","key":"proc","n":gained}]));
        }
        Ok(())
    }
}
