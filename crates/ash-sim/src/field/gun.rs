//! Gun leader, template patrols and multiplayer mirrors.
use super::{EntityId, Field, Result, Rule, Timer};
use serde_json::{Value, json};

const HAROLD_GUARD: &str = "8b158c0731ee36ff12473d8c6e7196fa9ac28967463eec5c502bffda43511a0c";
pub(super) const GUN: &str = "enemy_9017_achunt";
pub(super) const TICK: &str = "dc6749fef115eac42c9af6d82385c8f2414677477193d8e8ea2b4839cd14210d";
const PATROL: &str = "3879049038bd1b62a24e59115ac816c86cee78795af6b4c748d26e08ffcd4bf4";
const SPAWN: &str = "835b5a1012a263c11701297d1e5b3c888bda8e3d83825475942164ebb9c0a3bf";
const BEFORE: &str = "e440abbc2e6357e357bfd02fdae8fa391b40e224f1fe52a42522603aff085caf";
const ATTACK: &str = "fd429ebe8778080e7537caa1d56d465a7fbbee24f2ce65b3d89118a555ba01d6";
const DEALT: &str = "138311bf847326abab5bccbd67e53b2ab8fe59e6cabcb5821574b856b0e15936";
const CHARGE_COND: &str = "b432ab45682ba7b9cf452e597d033c1866f3a175ae4f992f1544e40c51728012";
const CHARGE_FIRE: &str = "55dc9f8dd441523c54fe451d0eed86a0bc38ebc9b7bbb6726218d5c442b47095";

fn same_legs(a: &Value, b: &Value) -> bool {
    let (Some(a), Some(b)) = (a.as_array(), b.as_array()) else {
        return false;
    };
    a.len() == b.len()
        && a.iter().zip(b).all(|(l, r)| {
            l["t"] == r["t"]
                && ["r", "c", "time"]
                    .iter()
                    .all(|&k| l[k].as_f64() == r[k].as_f64())
        })
}

impl Field {
    pub(super) fn install_gun(
        &mut self,
        i: usize,
        mut ability: Value,
        rules: &Value,
    ) -> Result<()> {
        self.indefinite_buff(i, "boss:unblockable", Value::Null, true)?;
        let buff = self.units[i]
            .buffs
            .iter_mut()
            .find(|b| b.key == "boss:unblockable")
            .unwrap();
        buff.flags = json!({"unblockable":true});
        buff.plain = false;
        self.gun_aspd(i, 0.0)?;
        let u = &mut self.units[i];
        let mut list = vec![
            json!({"spawn":{"$callback":SPAWN},"before":{"$callback":BEFORE},"attack":{"$callback":ATTACK},"dealt":{"$callback":DEALT},"tick":{"$callback":TICK}}),
        ];
        let sk = &ability["sk"]["1"];
        if !sk.is_null() {
            list.push(json!({"cd":sk["cd"],"icd":sk["icd"],"sk":sk,"cond":{"$callback":CHARGE_COND},"fire":{"$callback":CHARGE_FIRE},"left":sk["icd"]}));
        }
        let paths = rules["patrolRoutes"]
            .as_array()
            .ok_or("missing boss template routes")?;
        if paths
            .iter()
            .find(|p| same_legs(&p["legs"], &u.route["legs"]))
            .is_some_and(|p| p["patrol"] == true)
        {
            list.push(json!({"tick":{"$callback":PATROL}}));
        }
        ability["list"] = Value::Array(list);
        u.enemy_ability = ability.into();
        let extra = u.extras.as_mut().ok_or("missing gun memory")?;
        extra["gunState"] = json!({"last":null,"n":0,"charge":null});
        if self.players.len() < 2 || !u.leader || extra["memory"]["mirror"] == true {
            return Ok(());
        }
        let Some(branch) = rules["mirrorBranch"].as_array() else {
            return Ok(());
        };
        let life = self.lifecycle.as_mut().unwrap();
        let mirrored = life["bossMirrors"]
            .as_array_mut()
            .ok_or("missing mirror registry")?;
        let key = &u.def_id;
        if mirrored.iter().any(|k| k.as_str() == Some(key.as_str())) {
            return Ok(());
        }
        mirrored.push(json!(key));
        for row in branch
            .iter()
            .filter(|r| r["key"].as_str() == Some(key.as_str()))
        {
            let at = row["time"].as_f64().ok_or("missing mirror spawn time")?;
            let seq = life["schedulerSeq"]
                .as_u64()
                .and_then(|n| n.checked_add(1))
                .ok_or("invalid sequence")?;
            life["schedulerSeq"] = json!(seq);
            self.timers.push(Timer {
                seq,
                owner: None,
                interval: 0.0,
                count: None,
                members: None,
                holds_battle: None,
                due: self.time + (at - self.time).max(0.0),
                cancelled: false,
                rule: Rule::BossMirror {
                    source: u.id,
                    key: key.clone(),
                    route: row["route"].clone(),
                },
            });
        }
        Ok(())
    }

    fn gun_priority_target(
        &mut self,
        i: usize,
        ground_only: bool,
        radius: Option<f64>,
    ) -> Result<Option<usize>> {
        let mut best = None;
        for j in self.boss_targets(i, false, None, radius)? {
            let a = &self.units[j];
            if ground_only && !a.act().ground {
                continue;
            }
            let st = a.extras.as_ref().unwrap();
            let next = (
                st.stat("def").ok_or("missing DEF")?,
                st.stat("taunt").unwrap_or(0.0),
                a.aggro_order(),
            );
            if best.is_none_or(|(priority, _)| next > priority) {
                best = Some((next, j));
            }
        }
        Ok(best.map(|(_, j)| j))
    }

    pub(super) fn gun_before(&mut self, i: usize) -> Result<Option<usize>> {
        let r = self.units[i].base["rangeRadius"]
            .as_f64()
            .filter(|v| *v != 0.0)
            .unwrap_or(2.);
        self.gun_priority_target(i, false, Some(r))
    }

    pub(super) fn gun_attack(&mut self, i: usize, target: Option<EntityId>) -> Result<()> {
        let u = &mut self.units[i];
        let state = &mut u.extras.as_mut().unwrap()["gunState"];
        let t = target.map_or_else(|| json!({"$undefined":true}), |id| json!({"$entity":id}));
        let n = if state["last"] == t {
            (state["n"].as_f64().ok_or("missing gun stack count")? + 1.).min(
                u.enemy_ability["t"]["2.max_stack_cnt"]
                    .as_f64()
                    .unwrap_or(0.),
            )
        } else {
            state["last"] = t;
            0.0
        };
        state["n"] = json!(n);
        let step = u.enemy_ability["t"]["2.attack_speed"]
            .as_f64()
            .unwrap_or(0.);
        self.gun_aspd(i, step * n)
    }

    pub(super) fn gun_tick(&mut self, i: usize) -> Result<()> {
        if !self.units[i].extras.as_ref().unwrap()["gunState"].is_object() {
            return Err("missing imported gun charge and attack stack state".into());
        }
        if !self.units[i].extras.as_ref().unwrap()["gunState"]["charge"].is_null() {
            self.gun_move(i)?;
        }
        let count = self.units[i].enemy_ability["list"]
            .as_array()
            .ok_or("missing gun handlers")?
            .len();
        for k in 1..count {
            let u = &mut self.units[i];
            let a = &mut u.enemy_ability["list"][k];
            if a["tick"]["$callback"] == PATROL {
                let r = &mut u.route;
                if let Some(legs) = r["legs"].as_array()
                    && legs.len() >= 2
                    && r["legIdx"]
                        .as_u64()
                        .is_some_and(|k| k as usize >= legs.len() - 1)
                {
                    r["legIdx"] = json!(0);
                    r["pts"] = Value::Null;
                    r["waitLeft"] = Value::Null;
                }
            } else if a["fire"]["$callback"] == CHARGE_FIRE {
                let left = a["left"].as_f64().ok_or("missing gun cast cooldown")? - self.dt;
                a["left"] = json!(left);
                if left <= super::EPS && u.alive && !u.hidden {
                    u.read_stats()?;
                    if !u.flag("stun")
                        && !u
                            .act()
                            .unbalance
                            .is_some_and(|end| self.time < end - super::EPS)
                    {
                        let has_ground = self.gun_priority_target(i, true, None)?.is_some();
                        if has_ground
                            && self.units[i].extras.as_ref().unwrap()["gunState"]["charge"]
                                .is_null()
                        {
                            self.gun_cast(i, k)?;
                        }
                    }
                }
            } else {
                return Err(format!("unknown gun ability: {a}"));
            }
        }
        Ok(())
    }

    fn gun_cast(&mut self, i: usize, k: usize) -> Result<()> {
        let t = self
            .gun_priority_target(i, true, None)?
            .ok_or("gun charge target vanished")?;
        let [tx, ty] = self.units[t].position;
        let u = &mut self.units[i];
        let [x, y] = u.position;
        let id = u.id;
        let dur = u.enemy_ability["t"]["3.duration"].as_f64().unwrap_or(0.);
        let a = &mut u.enemy_ability["list"][k];
        a["left"] = json!((1. / 30_f64).max(a["cd"].as_f64().ok_or("missing charge cooldown")?));
        a["casts"] = json!(a["casts"].as_u64().unwrap_or(0) + 1);
        let slot = a["sk"]["slot"].as_u64().ok_or("missing gun skill slot")?;
        let display =
            super::js_round(a["sk"]["bb"]["duration"].as_f64().unwrap_or(0.) * 100.) / 100.;
        let extra = u.extras.as_mut().unwrap();
        extra["enemySkillAnimUntil"] = json!(self.time + 0.5);
        extra["gunState"]["charge"] =
            json!({"target":{"x":tx,"y":ty},"until":self.time+dur,"hit":{"$set":[]}});
        self.event(if display > 0. {
            json!(["cast", id, slot, display])
        } else {
            json!(["cast", id, slot])
        });
        self.replace(i, "boss:charge", dur, None, Value::Null)?;
        let b = self.units[i]
            .buffs
            .iter_mut()
            .find(|b| b.key == "boss:charge")
            .unwrap();
        b.flags = json!({"noMove":true,"disarm":true});
        b.visible = true;
        b.plain = false;
        self.event(json!(["status", id, "boss:charge", 1]));
        self.event(json!(["fx","charge",super::js_round(x*100.)/100.,super::js_round(y*100.)/100.,{"id":id,"tx":tx,"ty":ty,"kind":"finalPenance"}]));
        Ok(())
    }

    fn gun_move(&mut self, i: usize) -> Result<()> {
        let u = &mut self.units[i];
        if u.act()
            .unbalance
            .is_some_and(|end| self.time < end - super::EPS)
        {
            return Ok(());
        }
        u.read_stats()?;
        let e = u.extras.as_ref().unwrap();
        let charge = &e["gunState"]["charge"];
        let x = charge["target"]["x"].as_f64().ok_or("missing charge x")?;
        let y = charge["target"]["y"].as_f64().ok_or("missing charge y")?;
        let until = charge["until"].as_f64().ok_or("missing charge end")?;
        let dist = (e.stat("moveSpeed").ok_or("missing charge speed")?
            + u.enemy_ability["t"]["3.move_speed"].as_f64().unwrap_or(0.))
            * 0.5
            * self.dt;
        let start = u.position;
        let (dx, dy) = (x - start[0], y - start[1]);
        let len = (dx * dx + dy * dy).sqrt();
        let arrived = len <= dist + super::EPS;
        let p = if arrived {
            [x, y]
        } else {
            [start[0] + dx / len * dist, start[1] + dy / len * dist]
        };
        if self
            .board
            .as_ref()
            .ok_or("missing grid")?
            .ground_passable([super::js_round(p[1]) as i32, super::js_round(p[0]) as i32])
        {
            u.position = p;
        }
        for j in self.boss_targets(i, true, None, Some(0.35))? {
            let tgt = self.units[j].id;
            let u = &mut self.units[i];
            let members = u.extras.as_mut().unwrap()["gunState"]["charge"]["hit"]["$set"]
                .as_array_mut()
                .ok_or("missing gun charge targets")?;
            if !members
                .iter()
                .any(|t| t["$entity"].as_u64() == Some(tgt as u64))
            {
                members.push(json!({"$entity":tgt}));
                u.read_stats()?;
                let raw = u.attack()? * u.enemy_ability["t"]["3.atk_scale"].as_f64().unwrap_or(1.);
                self.direct_hit_observed(i, j, "phys", raw, false, &mut |_, _, _| Ok(()))?;
            }
        }
        let u = &mut self.units[i];
        if arrived || self.time >= until || u.position == start {
            u.extras.as_mut().unwrap()["gunState"]["charge"] = Value::Null;
            if let Some(k) = u.buffs.iter().position(|b| b.key == "boss:charge") {
                u.buffs.remove(k);
                u.invalidate_stats();
                let id = u.id;
                self.event(json!(["status", id, "boss:charge", 0]));
            }
            if !self.units[i].route.is_null() {
                self.units[i].route["pts"] = Value::Null;
            }
        }
        Ok(())
    }

    pub(super) fn gun_erosion(&mut self, i: usize, j: usize) -> Result<()> {
        let u = &mut self.units[i];
        u.read_stats()?;
        let raw = u.attack()?
            * u.enemy_ability["t"]["1.ep_damage_ratio"]
                .as_f64()
                .unwrap_or(0.0);
        self.element_hit(i, j, "erosion", raw)
    }

    pub(super) fn element_hit(&mut self, i: usize, j: usize, el: &str, raw: f64) -> Result<()> {
        let u = &mut self.units[i];
        let hit_sleep = u
            .attack_profile
            .as_ref()
            .is_some_and(|p| p.overrides.get("hitSleep") == Some(&Value::Bool(true)))
            || u.extras.as_ref().unwrap()["enemyProfile"]["hitSleep"] == true;
        let ground_enemy = u.ground_enemy();
        let blocking = u.active() && !u.removed && !u.act().blocking.is_empty();
        let source = u.id;
        let t = &mut self.units[j];
        if raw <= 0. || !t.active() || t.removed || t.hidden || t.hp <= 0. {
            return Ok(());
        }
        t.read_stats()?;
        if t.flag("invulnerable")
            || t.flag("sleep") && !hit_sleep
            || t.flag("liftoff") && ground_enemy
            || t.flag("burstLock")
        {
            return Ok(());
        }
        let t = &self.units[j];
        let e = t.extras.as_ref().unwrap();
        if e["burstPending"]
            .as_object()
            .is_some_and(|p| p.values().any(|v| v == true))
        {
            return Ok(());
        }
        let mut factor = 1.;
        let mut harold_cut = 0.;
        for h in self.hooks.get("elementHit").into_iter().flatten() {
            if !h.once && matches!(&h.rule, Rule::Unknown { symbol } if symbol == HAROLD_GUARD) {
                let i = self.lookup(h.owner.ok_or("missing Harold holder")?)?;
                let healer = &self.units[i];
                let cut = self.operator_captures(i)?["talent"]["ep_damage_resistance"]
                    .as_f64()
                    .filter(|v| *v > 0.)
                    .ok_or("missing Harold resistance")?
                    .min(1.);
                // Check the largest gauge before this hit, regardless of its
                // element. Overlapping medics replace the weaker reduction.
                if t.side == "ally"
                    && healer.active()
                    && cut > harold_cut
                    && healer.range.contains(&(t.tile[0] * 21 + t.tile[1]))
                    && [
                        "burn",
                        "neural",
                        "necrosis",
                        "apoptosis",
                        "erosion",
                        "anger",
                    ]
                    .iter()
                    .any(|k| e["elem"][*k].as_f64().is_some_and(|v| v > 500.))
                {
                    factor *= (1. - cut) / (1. - harold_cut);
                    harold_cut = cut;
                }
                continue;
            }
            if let Rule::BlockingElementScale { scale } = h.rule
                && !h.once
            {
                if h.owner == Some(source) && blocking && scale > 0. {
                    factor *= scale;
                }
                continue;
            }
            if matches!(&h.rule,Rule::Unknown{symbol} if !h.once && symbol=="96e47b486d4a45db81b277a1f8aa22c418ac7e7b312637b9af35d9720f5fbe74")
            {
                if let Some(buff) = t.buffs.iter().find(|b| b.key == "agoat2:ash")
                    && buff.source == h.owner
                {
                    let cut = buff
                        .data
                        .as_ref()
                        .and_then(|d| d["epCut"].as_f64())
                        .unwrap_or(0.);
                    if cut > 0. {
                        factor *= (1. - cut).max(0.);
                    }
                }
                continue;
            }
            if !matches!(&h.rule,Rule::Unknown{symbol} if !h.once && symbol=="97b4d9952f56859d39c90f9014f17ecd75bc1dd8a398dd20438b42eed72acf72")
            {
                return Err(format!("elementHit: {:?}", h.rule));
            }
            if el == "erosion" && t.leader {
                return Ok(());
            }
        }
        let resist = e["epResistance"]
            .as_f64()
            .or_else(|| {
                self.spawn_config
                    .defs
                    .get(&t.def_id)
                    .and_then(|d| d["epResistance"].as_f64())
            })
            .unwrap_or(0.0);
        let intake = e
            .stat("elemTakenMul")
            .ok_or("missing element damage multiplier")?
            * (1.0 - (resist / 100.0).clamp(0.0, 1.0)).max(0.05);
        let amount = raw * factor * intake;
        if !(amount > 0. && amount.is_finite()) {
            return Ok(());
        }
        let fill = e["elem"][el].as_f64().ok_or("missing element gauge")? + amount;
        let max = if (t.kind == "enemy" || t.def_id.starts_with("enemy_"))
            && (t.leader
                || self
                    .spawn_config
                    .defs
                    .get(&t.def_id)
                    .is_some_and(|d| d["rank"] == "BOSS"))
        {
            2000.
        } else {
            1000.
        };
        let id = t.id;
        self.units[j].extras.as_mut().unwrap()["elem"][el] = json!(fill.min(max));
        self.event(json!(["dmg", id, super::js_round(amount), el]));
        let e = self.units[i].extras.as_mut().unwrap();
        e["elementCredit"] = json!(e["elementCredit"].as_f64().unwrap_or(0.0) + amount);
        if self.hooks.contains_key("modifierApplied") {
            return Err("element modifierApplied listeners".into());
        }
        self.after_damage(
            i,
            j,
            amount,
            "element",
            super::strike::HitOrigin::Element,
            &mut |_, _, _| Ok(()),
        )?;
        if self.hooks.contains_key("elementApplied") {
            return Err("elementApplied listeners".into());
        }
        if fill >= max {
            if el == "anger" && self.units[j].alive {
                return self.start_enemy_anger(i, j);
            }
            if el == "burn" && self.units[j].alive && self.units[j].side == "ally" {
                return self.start_ally_burn(i, j);
            }
            if el == "neural" && self.units[j].alive && self.units[j].side == "enemy" {
                return self.start_enemy_neural(i, j);
            }
            return Err(format!("{el} burst settlement and cooldown on {id}"));
        }
        Ok(())
    }

    fn gun_aspd(&mut self, i: usize, extra: f64) -> Result<()> {
        let def = &self.spawn_config.defs[&self.units[i].def_id];
        if def["ability"]["gun"]["rawAspd"].as_f64() == Some(0.0) {
            let normal = def["aspd"]
                .as_f64()
                .or_else(|| self.units[i].base["aspd"].as_f64())
                .ok_or("missing base ASPD")?;
            self.indefinite_buff(
                i,
                "boss:aspd",
                json!({"aspd":20.0_f64.max(extra)-normal}),
                true,
            )?;
        }
        Ok(())
    }

    pub(super) fn spawn_boss_mirror(
        &mut self,
        source: EntityId,
        key: String,
        route: Value,
    ) -> Result<()> {
        let mut live = 0;
        for &id in &self.enemies {
            let u = &self.units[self.lookup(id)?];
            if u.alive && u.leader && u.def_id == key {
                live += 1;
                if live >= 2 {
                    return Ok(());
                }
            }
        }
        let mods = self.units[self.lookup(source)?].spawn_meta["mods"].clone();
        let p=serde_json::from_value(json!({"at":self.time,"key":key,"routeIndex":0,"explicitRoute":route,"mods":mods,"bounty":null,"tag":"boss","inTotal":true})).map_err(|e|format!("invalid mirror spawn: {e}"))?;
        let id = self.spawn(p)?;
        self.deploy_enemy(id)?;
        self.install_enemy(id)?;
        let j = self.lookup(id)?;
        self.units[j].extras.as_mut().unwrap()["memory"]["mirror"] = json!(true);
        Ok(())
    }
}
