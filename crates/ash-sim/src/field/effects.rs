use super::SkillState;
use super::{EPS, Field, Result, Rule};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct RadiusMark {
    key: String,
    radius: f64,
    duration: f64,
    cooldown: f64,
    active_cooldown: f64,
    keep_active: bool,
    alternate_active: bool,
    heal_scale: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub(super) enum DamageFilter {
    EnemyAbility,
    RequiresAttack,
    RequiresEnemySourceOnOwner,
    ExceptHpLoss,
}

// Timer descriptors can be shared by all pulses. Only the scheduler's
// membership and the target buffs are mutable.
#[derive(Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct EnemyAura {
    key: String,
    duration: f64,
    threshold: f64,
    mods: Value,
}

#[derive(Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct FactionAura {
    key: String,
    bond: String,
    nation: String,
    after: f64,
    duration: f64,
    mods: std::collections::BTreeMap<String, f64>,
    #[serde(skip)]
    levels: [std::sync::OnceLock<Value>; 2],
}

pub(super) const DEATH_BOOM: &str =
    "4a73d5abe3e9dd257914a6cebe9667da83cdc8123e2f1539b08a4a579c6ff1fa";

impl Field {
    pub(super) fn death_blast(
        &mut self,
        i: usize,
        observe: &mut impl FnMut(&str, Option<u64>, &Self) -> Result<()>,
    ) -> Result<()> {
        let u = &mut self.units[i];
        if u.extras.as_ref().unwrap()["removedReason"] != "killed" {
            return Ok(());
        }
        let data = &self
            .spawn_config
            .defs
            .get(&u.def_id)
            .ok_or("missing blast definition")?["ability"];
        if data["factory"] != "ec99c80f86c0fe51e1e41790ac8af684934d48601e8d5a743a4f701466285416" {
            return Err("unmapped death blast parameters".into());
        }
        let radius = data
            .get("rawRangeRadius")
            .ok_or("missing death blast radius metadata")?
            .as_f64()
            .filter(|r| *r != 0.0)
            .unwrap_or(1.25);
        let (id, [x, y]) = (u.id, u.position);
        let attack = u.attack()?;
        let scale = u.enemy_ability["t"]["boom.atk_scale"]
            .as_f64()
            .unwrap_or(0.0);
        let duration = u.enemy_ability["t"]["boom.freeze"].as_f64().unwrap_or(0.0);
        let flies =
            u.flag("levitate") || (!u.flag("groundbind") && (u.act().fly || u.flag("float")));
        self.event(json!(["fx","explode",super::js_round(x*100.0)/100.0,super::js_round(y*100.0)/100.0,{"r":radius,"kind":"deathBoom","id":id}]));
        let mut targets = Vec::new();
        for &aid in &self.allies {
            let j = self.index[&aid];
            let a = &mut self.units[j];
            if !a.active() || a.hidden || a.kind == "device" {
                continue;
            }
            let dx = a.position[0] - x;
            let dy = a.position[1] - y;
            if dx * dx + dy * dy > radius * radius + EPS {
                continue;
            }
            a.read_stats()?;
            let f = a.extras.as_ref().unwrap().stored_flags();
            if f["untargetable"] != true
                && f["sleep"] != true
                && f["stealth"] != true
                && (flies || f["liftoff"] != true)
                && !a.act().fly
            {
                targets.push(j);
            }
        }
        for j in targets {
            if scale > 0.0 {
                self.direct_hit_observed(i, j, "phys", attack * scale, false, observe)?;
            }
            if self.units[j].alive {
                self.enemy_status(Some(i), j, "cold", duration, false)?;
            }
        }
        Ok(())
    }

    pub(super) fn radius_mark(&mut self, src: usize, spec: &RadiusMark) -> Result<()> {
        let u = &self.units[src];
        if !u.active() {
            return Ok(());
        }
        let active = u.skill_active;
        if active && spec.alternate_active {
            return Err("radius mark: offensive skill branch".into());
        }
        let owner = u.id;
        let radius2 = spec.radius * spec.radius + EPS;
        for n in 0..self.allies.len() {
            let i = self.lookup(self.allies[n])?;
            let a = &self.units[i];
            if i == src
                || !a.active()
                || a.hidden
                || a.kind != "op"
                || (self.units[src].owner.is_some() && a.owner != self.units[src].owner)
            {
                continue;
            }
            let [x, y] = a.position;
            let dx = x - self.units[src].position[0];
            let dy = y - self.units[src].position[1];
            if dx * dx + dy * dy > radius2 || a.buffs.iter().any(|b| b.key == spec.key) {
                continue;
            }
            let target = a.id;
            if !(active && spec.keep_active) {
                let charges = self.units[src]
                    .charge_times
                    .as_mut()
                    .ok_or("missing radius mark cooldowns")?;
                let Some(slot) = charges
                    .iter_mut()
                    .find(|t| t.is_none_or(|t| t <= self.time + EPS))
                else {
                    break;
                };
                *slot = Some(
                    self.time
                        + if active {
                            spec.active_cooldown
                        } else {
                            spec.cooldown
                        },
                );
            }
            self.replace(i, &spec.key, spec.duration, Some(owner), Value::Null)?;
            // No matching key survived the selection above; this is a new visible instance.
            self.units[i].buffs.last_mut().unwrap().visible = true;
            if self.units[i]
                .buffs
                .iter()
                .filter(|b| b.status.as_ref().unwrap_or(&b.key) == &spec.key)
                .count()
                == 1
            {
                self.event(json!(["status", target, spec.key, 1]));
            }
            if spec.heal_scale > 0.0 {
                return Err(format!("radius mark healing on entity {target}"));
            }
            let q = |v: f64| crate::field::js_round(v * 100.0) / 100.0;
            self.event(json!(["fx","mote",q(x),q(y),{"id":target}]));
        }
        Ok(())
    }

    pub(super) fn self_loss(&mut self, i: usize, ratio: f64) -> Result<()> {
        let u = &mut self.units[i];
        if !u.alive {
            return Ok(());
        }
        u.read_stats()?;
        let amount = ratio * u.cached_max.ok_or("missing max HP")?;
        self.self_loss_amount(i, amount)
    }

    pub(super) fn self_loss_amount(&mut self, i: usize, amount: f64) -> Result<()> {
        self.direct_loss(i, amount, Some(i))
    }

    pub(super) fn direct_loss(
        &mut self,
        i: usize,
        amount: f64,
        credit: Option<usize>,
    ) -> Result<()> {
        let u = &mut self.units[i];
        if !u.alive || amount <= 0.0 {
            return Ok(());
        }
        if u.leader || u.boss_pool {
            return Err("HP loss on a leader or shared pool".into());
        }
        let target = u.id;
        let fatal = !u.practice && u.hp <= amount;
        if fatal {
            if self.format < 5 || !matches!(u.kind.as_str(), "op" | "token") {
                return Err(format!("fatal HP loss on entity {target}"));
            }
            if let Some(source) = credit {
                self.strike_hooks("fatal", source, i)?;
            } else if self.hooks.contains_key("fatal") {
                return Err("unmapped sourceless fatal losses".into());
            }
        }
        let u = &mut self.units[i];
        let dealt = if u.practice {
            amount
        } else {
            let before = u.hp;
            u.hp = (u.hp - amount).max(0.0);
            (before - u.hp.max(0.0)).max(0.0)
        };
        u.taken += dealt;
        u.last_hit = Some(self.time);
        if let Some(source) = credit
            && self.units[source].side != self.units[i].side
        {
            self.credit_damage(source, dealt)?;
        }
        if amount >= 0.5 {
            self.event(json!([
                "dmg",
                target,
                super::js_round(amount) as u64,
                "true"
            ]));
        }
        if dealt > 0.0 && !self.hooks.apply_hp_change(&mut self.units[i])? {
            return Err(format!("hooks.hpChanged on entity {target}"));
        }
        if let Some(list) = self.hooks.get_mut("damaged") {
            for h in list.iter() {
                // Loss bypasses damage triggers. The damaged event still runs.
                // Admit only listeners whose guard excludes this source and target.
                let skip = match &h.rule {
                    // A standalone HP-loss request has neither a parent hit nor mark/reflection tags.
                    Rule::Unknown { symbol } if symbol == super::injury_runtime::TRACK_HIT => true,
                    Rule::AfterHit { effect } => match effect["name"].as_str() {
                        Some("defibrillate") => h.owner != Some(target),
                        Some("yan_rider" | "kaz_rider") => self.units[i].side != "enemy",
                        _ => false,
                    },
                    Rule::DamagedCold { .. } | Rule::GloveReset { .. } => true,
                    Rule::DamageFilter { filter, .. } => match filter {
                        DamageFilter::EnemyAbility => {
                            self.units[i].side != "enemy"
                                && credit.is_none_or(|s| {
                                    self.units[s].side != "enemy"
                                        || super::strike::no_enemy_callback(&self.units[s], "dealt")
                                })
                        }
                        DamageFilter::RequiresEnemySourceOnOwner => {
                            h.owner != Some(target)
                                || credit.is_none_or(|s| self.units[s].side != "enemy")
                        }
                        DamageFilter::ExceptHpLoss | DamageFilter::RequiresAttack => true,
                    },
                    _ => false,
                };
                if !skip {
                    return Err(format!("hooks.damaged on entity {target}: {:?}", h.rule));
                }
            }
            list.retain(|h| !h.once);
            if list.is_empty() {
                self.hooks.remove("damaged");
            }
        }
        if fatal {
            self.remove_ally_with_credit(credit, i, "killed", false, &mut |_, _, _| Ok(()))?;
        }
        Ok(())
    }

    pub(super) fn faction_aura(&mut self, src: usize, aura: &FactionAura) -> Result<()> {
        let source = &self.units[src];
        if !source.active() || source.removed {
            return Ok(());
        }
        let age = self.time - source.deployed_at.unwrap_or(f64::NEG_INFINITY);
        let boosted = age >= aura.after - EPS;
        let values = aura.levels[usize::from(boosted)].get_or_init(|| {
            let scale = if boosted { 2.0 } else { 1.0 };
            Value::Object(
                aura.mods
                    .iter()
                    .filter(|(_, v)| **v != 0.0)
                    .map(|(k, v)| (k.clone(), Value::from(v * scale)))
                    .collect(),
            )
        });
        for n in 0..self.allies.len() {
            let i = self.lookup(self.allies[n])?;
            let u = &self.units[i];
            if u.active()
                && u.kind == "op"
                && (u.bonds.contains(&aura.bond) || u.nation.as_deref() == Some(&aura.nation))
            {
                self.refresh_plain(i, &aura.key, aura.duration, None, values)?;
            }
        }
        Ok(())
    }

    pub(super) fn enemy_aura(&mut self, timer: usize, src: usize, aura: &EnemyAura) -> Result<()> {
        let next = self.collect_enemy_aura(
            src,
            &aura.key,
            aura.duration,
            Some(aura.threshold),
            &aura.mods,
        )?;
        let old = self.timers[timer]
            .members
            .take()
            .ok_or("missing captured aura membership")?;
        let result = self.drop_aura(src, &aura.key, &old, &next);
        self.timers[timer].members = Some(next);
        result
    }

    pub(super) fn shred_aura(&mut self, i: usize, sk: &SkillState, clear: bool) -> Result<()> {
        let key = "skill:slbell_shred";
        let e = self.units[i].extras.as_mut().ok_or("missing aura memory")?;
        let first = e["memory"]["slbellAura"].is_null();
        let old: Vec<u32> = if first {
            if clear {
                return Ok(());
            }
            e["memory"]["slbellAura"] = json!({"$callback":"9b98f19956369f2b6b5e7895a1a13f2cab718317cc7e9ba18d39862c9a6c6c0e"});
            Vec::new()
        } else {
            Vec::deserialize(&e["shredMembers"]).map_err(|_| "missing shred aura membership")?
        };
        let next = if clear {
            Vec::new()
        } else {
            let bb = &sk["bb"];
            let mut mods = json!({"defPct":bb["def"].as_f64().unwrap_or(0.0)});
            let mr = bb["magic_resistance"].as_f64().unwrap_or(0.0);
            if mr != 0.0 {
                if mr.abs() < 1.0 {
                    mods["resMul"] = json!((1.0 + mr).max(0.0))
                } else {
                    mods["resFlat"] = json!(mr)
                }
            }
            self.collect_enemy_aura(i, key, 0.1 + 0.05, None, &mods)?
        };
        if first || old != next {
            self.drop_aura(i, key, &old, &next)?;
            self.units[i].extras.as_mut().unwrap()["shredMembers"] = json!(next);
        }
        Ok(())
    }

    fn collect_enemy_aura(
        &mut self,
        src: usize,
        key: &str,
        duration: f64,
        threshold: Option<f64>,
        mods: &Value,
    ) -> Result<Vec<u32>> {
        let source = self.units[src].id;
        let mut next = Vec::new();
        if self.units[src].active() {
            for n in 0..self.enemies.len() {
                let i = self.lookup(self.enemies[n])?;
                let e = &self.units[i];
                if !e.active() || e.hidden || e.kind == "device" {
                    continue;
                }
                let range = &self.units[src].range;
                if !e.body_overlaps(&self.spawn_config.defs, range)? {
                    continue;
                }
                let e = &mut self.units[i];
                if let Some(threshold) = threshold {
                    e.read_stats()?;
                    if e.hp / e.cached_max.ok_or("missing max HP")? >= threshold {
                        continue;
                    }
                }
                next.push(e.id);
                if let Some(pos) = e.buffs.iter().position(|b| b.key == key) {
                    // makeBuff consumes a sequence even when extend keeps the existing instance.
                    self.next_buff_seq = self
                        .next_buff_seq
                        .checked_add(1)
                        .ok_or("buff sequence overflow")?;
                    if e.buffs.extend_status(pos, duration, &Value::Null, mods) {
                        e.invalidate_stats();
                    } else {
                        e.refresh_same_modifiers();
                    }
                } else {
                    self.replace(i, key, duration, Some(source), mods.clone())?;
                    self.units[i].buffs.last_mut().unwrap().details =
                        Some(super::buff_list::BuffDetails::extended_aura());
                }
            }
        }
        Ok(next)
    }

    fn drop_aura(&mut self, src: usize, key: &str, old: &[u32], next: &[u32]) -> Result<()> {
        let source = self.units[src].id;
        for &id in old {
            if next.contains(&id) {
                continue;
            }
            let i = self.lookup(id)?;
            let u = &mut self.units[i];
            if let Some(n) = u.buffs.iter().position(|b| b.key == key)
                && u.buffs[n].source == Some(source)
            {
                let b = u.buffs.remove(n);
                u.invalidate_stats();
                if b.on_remove.is_some() || b.visible || b.status.is_some() {
                    return Err(format!("aura removal effects on entity {id}"));
                }
            }
        }
        Ok(())
    }
}
