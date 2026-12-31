use super::coverage::{CoverageMode, InjuryAura};
use super::strike::HitOrigin;
use super::{Buff, Field, Result, Rule};
use serde_json::{Value, json};

pub(super) struct Injury {
    pub amount: f64,
    pub deferred_anger: f64,
    pub dodged: bool,
}

pub(super) const TRACK_HIT: &str =
    "82b264c5d425b73ae0709e03f727cf4f705c36b4d6b7829595ae47964d4ae006";
pub(super) const SETTLE_ATTACK: &str =
    "dc3441586714f867f8d36c526049fddaf6496a7c3965350827839d878df52e09";
pub(super) const CREDIT_KILL: &str =
    "e48af52fc8c440a139c67d36a6525dc46d3aeb9e69fc4a5a4ee82d4acbd08b9d";

impl Buff {
    fn injury_priority(&self) -> Result<f64> {
        self.details.as_ref().ok_or("missing injury descriptor")?["injuryPriority"]
            .as_f64()
            .ok_or_else(|| "invalid injury priority".into())
    }

    fn apply_injury_scale(&self, ty: &str, key: &str, mut amount: f64) -> Result<f64> {
        let d = self.details.as_ref().ok_or("missing injury descriptor")?;
        let dodge = match ty {
            "phys" => self.mods["dodgePhys"].as_f64(),
            "arts" => self.mods["dodgeArts"].as_f64(),
            _ => None,
        };
        if d["damageReduction"][ty].as_f64().unwrap_or(0.) > 0.
            || (dodge.unwrap_or(0.) > 0.
                && !(ty == "phys" && self.key == "jaksel:talentDodge" && self.stacks == 1.))
        {
            return Err(format!("ordered injury effect {}", self.key));
        }
        if self.stacks.fract() != 0. || self.stacks > 65535. {
            return Err("unsupported injury stacks".into());
        }
        let m = if ty == "elemental" {
            1.
        } else {
            self.mods["dmgTakenMul"].as_f64().unwrap_or(1.)
        } * self.mods[key].as_f64().unwrap_or(1.);
        for _ in 0..self.stacks as usize {
            amount = (amount * m).max(0.);
        }
        Ok(amount)
    }
}

impl Field {
    pub(super) fn ordered_hp_injury(
        &mut self,
        source: Option<usize>,
        target: usize,
        super::strike::DamageKind { ty, origin }: super::strike::DamageKind<'_>,
        key: &str,
        (mut amount, expected): (f64, f64),
        observe: &mut impl FnMut(&str, Option<u64>, &Self) -> Result<()>,
    ) -> Result<Injury> {
        let buffs = &self.units[target].buffs;
        let mut order = Vec::new();
        for b in buffs.iter() {
            let d = b.details.as_ref().ok_or("missing injury descriptor")?;
            if d["injury"].is_null()
                && d["observeInjury"].is_null()
                && d["damageReduction"][ty].as_f64().unwrap_or(0.) <= 0.
                && d["shield"].as_f64().unwrap_or(0.) <= 0.
                && d["shieldHits"].as_f64().unwrap_or(0.) <= 0.
                && b.mods["dodgePhys"].as_f64().unwrap_or(0.) <= 0.
                && b.mods["dodgeArts"].as_f64().unwrap_or(0.) <= 0.
                && b.mods["dmgTakenMul"].is_null()
                && b.mods[key].is_null()
            {
                continue;
            }
            order.push((b.injury_priority()?, b.seq));
        }
        order.sort_by(|(ap, an), (bp, bn)| bp.total_cmp(ap).then(an.cmp(bn)));
        let mut shield_changed = false;
        let mut deferred_anger = 0.;
        let mut dodged = false;
        for (_, seq) in order {
            let Some(idx) = self.units[target].buffs.iter().position(|b| b.seq == seq) else {
                continue;
            };
            let b = &self.units[target].buffs[idx];
            if amount > 0. {
                amount = b.apply_injury_scale(ty, key, amount)?;
            }
            let d = b.details.as_ref().unwrap();
            let dodge = if ty == "phys" && origin != HitOrigin::Counter {
                b.mods["dodgePhys"].as_f64().unwrap_or(0.)
            } else {
                0.
            };
            let mirror =
                b.key == super::caledo::MIRROR && d["injury"]["$callback"] == super::caledo::CUT;
            if !d["injury"].is_null() && !mirror && amount > 0. {
                return Err(format!("ordered injury effect {}", b.key));
            }
            let registered = (!d["observeInjury"].is_null())
                .then(|| (b.key.clone(), b.source, d["observeInjury"].clone()));
            let type_filter = &d["shieldType"];
            let absorbs = type_filter.is_null()
                || type_filter == ty
                || type_filter
                    .as_array()
                    .is_some_and(|xs| xs.iter().any(|x| x == ty));
            if amount > 0. && absorbs {
                let hits = d["shieldHits"].as_f64().unwrap_or(0.);
                let capacity = d["shield"].as_f64().unwrap_or(0.);
                if hits > 0. || capacity > 0. {
                    let (next_hits, next_capacity) = if hits > 0. {
                        amount = 0.;
                        (hits - 1., capacity)
                    } else {
                        let take = amount.min(capacity);
                        amount -= take;
                        (
                            hits,
                            if capacity - take <= super::EPS {
                                0.
                            } else {
                                capacity - take
                            },
                        )
                    };
                    shield_changed = true;
                    if amount <= 0. && self.hooks.contains_key("block") {
                        return Err("ordered shield block registration".into());
                    }
                    let empty = next_hits <= 0.
                        && next_capacity <= 0.
                        && d["keepEmptyShield"] != true
                        && b.mods.is_null()
                        && b.flags.is_null()
                        && d["injury"].is_null()
                        && d["observeInjury"].is_null()
                        && d["damageReduction"].is_null();
                    if empty {
                        let barrier = b.on_remove.as_deref() == Some(super::varkis::REMOVE);
                        if b.on_remove.is_some() && !barrier {
                            return Err(format!("shield removal callback {}", b.key));
                        }
                        let removed = self.units[target].buffs.remove(idx);
                        self.units[target].invalidate_stats();
                        if barrier {
                            self.barrier_fx(target, "varkisShieldEnd");
                        }
                        if removed.visible || removed.status.is_some() {
                            let key = removed.status.unwrap_or(removed.key);
                            if !self.units[target]
                                .buffs
                                .iter()
                                .any(|x| x.status.as_deref().unwrap_or(&x.key) == key)
                            {
                                self.event(json!(["status", self.units[target].id, key, 0]));
                            }
                        }
                    } else {
                        let d = self.units[target].buffs[idx].details.as_mut().unwrap();
                        d["shield"] = json!(next_capacity);
                        d["shieldHits"] = json!(next_hits);
                    }
                }
            }
            if mirror && amount > 0. && matches!(ty, "phys" | "arts") {
                let sk = self.units[target]
                    .skill
                    .as_ref()
                    .filter(|s| s["id"] == super::caledo::SKILL && s["active"] == true)
                    .ok_or("mirror injury outside Caledo S2")?;
                let bb = &sk["bb"];
                let resist = bb["damage_resistance"]
                    .as_f64()
                    .ok_or("missing mirror resistance")?;
                let ratio = bb["ep_damage_ratio"]
                    .as_f64()
                    .ok_or("missing mirror ratio")?;
                if ratio > 0. && source.is_some_and(|i| i != target && self.units[i].alive) {
                    deferred_anger = amount * ratio;
                }
                amount *= 1. - resist.clamp(0., 1.);
            }
            // A dodge is attempted after this buff's shield and injury effects.
            // Later observers still see the cancellation, but there is no HP hit.
            if amount > 0. && dodge > 0. && self.draw() < dodge.min(1.) {
                self.physical_dodge(target, amount + super::EPS >= expected * 1.5)?;
                amount = 0.;
                dodged = true;
            }
            let Some((key, provider, descriptor)) = registered else {
                continue;
            };
            if (key == "bubble:spikeObserver" && descriptor["$callback"] == super::bubble::SPIKE)
                || (key == "bubble:counter" && descriptor["$callback"] == super::bubble::COUNTER)
            {
                self.bubble_injury(target, source, key == "bubble:counter", observe)?;
                continue;
            }
            let id = provider.ok_or("missing injury observer source")?;
            let owner = self.lookup(id)?;
            let aura = self
                .hooks
                .get("tick")
                .into_iter()
                .flatten()
                .find_map(|h| match &h.rule {
                    Rule::InjuryAura(aura)
                        if h.owner == Some(id)
                            && aura.key == key
                            && descriptor["$callback"] == aura.observer.as_str() =>
                    {
                        Some(aura.clone())
                    }
                    _ => None,
                })
                .ok_or_else(|| format!("unknown injury observer {key}"))?;
            self.injury_observer(owner, source, target, &aura, origin, observe)?;
        }
        if shield_changed {
            self.units[target].invalidate_stats();
        }
        Ok(Injury {
            amount,
            deferred_anger,
            dodged,
        })
    }

    fn injury_observer(
        &mut self,
        o: usize,
        source: Option<usize>,
        target: usize,
        aura: &InjuryAura,
        origin: HitOrigin,
        observe: &mut impl FnMut(&str, Option<u64>, &Self) -> Result<()>,
    ) -> Result<()> {
        let Some(i) = source else { return Ok(()) };
        let unit = &self.units[o];
        if !unit.active() || unit.removed {
            return Ok(());
        }
        let src = &self.units[i];
        let (receiver, kind) = match aura.mode {
            CoverageMode::Reflection => {
                if src.side != "enemy"
                    || !src.alive
                    || self.allies.iter().copied().find(|id| {
                        let a = &self.units[self.index[id]];
                        a.active() && !a.removed && aura.peers.contains(&a.def_id)
                    }) != Some(unit.id)
                {
                    return Ok(());
                }
                (i, HitOrigin::Reflection)
            }
            CoverageMode::Mark => {
                if !unit.skill_active
                    || !self.units[target].alive
                    || src.side != "ally"
                    || src.kind != "op"
                    || (!src.bonds.iter().any(|key| key == "kazimierzShip")
                        && src.nation.as_deref() != Some("kazimierz"))
                    || !self.units[target].body_overlaps(&self.spawn_config.defs, &unit.range)?
                {
                    return Ok(());
                }
                match origin {
                    HitOrigin::Normal | HitOrigin::SkillAttack | HitOrigin::Splash => {
                        (target, HitOrigin::Mark(i == o))
                    }
                    HitOrigin::Reflection => (target, HitOrigin::Mark(false)),
                    HitOrigin::Addition | HitOrigin::Mark(_) => return Ok(()),
                    _ => return Err("missing attack type for Mlynar mark".into()),
                }
            }
        };
        self.units[o].read_stats()?;
        let amount = self.units[o].attack()? * aura.scale;
        self.hit_damage(o, receiver, "true", amount, kind, observe)
    }

    pub(super) fn track_carried_damage(
        &mut self,
        o: u32,
        i: usize,
        j: usize,
        origin: HitOrigin,
    ) -> Result<()> {
        if self.units[i].id != o {
            return Ok(());
        }
        let target = self.units[j].id;
        let add = match origin {
            HitOrigin::Normal
            | HitOrigin::SkillAttack
            | HitOrigin::Splash
            | HitOrigin::Mark(true) => true,
            HitOrigin::Reflection | HitOrigin::Mark(false) => false,
            HitOrigin::Addition | HitOrigin::Element => return Ok(()),
            _ => return Err("missing Mlynar carried-damage origin".into()),
        };
        let key = o.to_string();
        let life = self.lifecycle.as_mut().unwrap();
        if add {
            let groups = life
                .as_object_mut()
                .ok_or("missing field lifecycle")?
                .entry("mlynarHits")
                .or_insert_with(|| json!({}));
            let list = groups
                .as_object_mut()
                .ok_or("invalid Mlynar hits")?
                .entry(&key)
                .or_insert_with(|| json!([]))
                .as_array_mut()
                .ok_or("invalid carried-hit list")?;
            if !list.contains(&json!(target)) {
                list.push(json!(target));
            }
        } else if let Some(list) = life
            .get_mut("mlynarHits")
            .and_then(|g| g.get_mut(&key))
            .and_then(Value::as_array_mut)
        {
            list.retain(|id| *id != target);
            if list.is_empty() {
                self.close_carried_damage(o)?;
            }
        }
        Ok(())
    }

    pub(super) fn settle_carried_kill(&mut self, o: usize, j: usize) -> Result<()> {
        let u = &mut self.units[o];
        if !u.skill_active || self.units[j].side != "enemy" {
            return Ok(());
        }
        let u = &self.units[o];
        if !self.lifecycle.as_ref().unwrap()["mlynarHits"][u.id.to_string()]
            .as_array()
            .is_some_and(|xs| xs.iter().any(|x| *x == self.units[j].id))
        {
            return Ok(());
        }
        let skill = u.skill.as_ref().ok_or("missing Mlynar skill")?["id"]
            .as_str()
            .ok_or("missing selected skill")?
            .to_owned();
        let mem = &mut self.units[o].extras.as_mut().unwrap()["memory"];
        match skill.as_str() {
            "skchr_mlynar_2" => mem["mlyKeep"] = json!(true),
            "skchr_mlynar_3" => {
                mem["mlyPending"] = json!(mem["mlyPending"].as_f64().unwrap_or(0.) + 1.)
            }
            s => return Err(format!("unsupported Mlynar kill skill {s}")),
        }
        Ok(())
    }

    pub(super) fn settle_carried_attack(&mut self, o: usize) -> Result<()> {
        self.close_carried_damage(self.units[o].id)?;
        let u = &mut self.units[o];
        let ex = u.extras.as_mut().unwrap();
        let ramp = ex["trait"]["ramp"].as_f64().unwrap_or(0.);
        let mem = &mut ex["memory"];
        let pending = mem["mlyPending"].as_f64().unwrap_or(0.);
        if pending == 0. || mem["mlyUp"] != true {
            return Ok(());
        }
        let kills = mem["mlyKills"].as_f64().unwrap_or(0.) + pending;
        mem["mlyKills"] = json!(kills);
        mem["mlyPending"] = json!(0.);
        let bb = &u.skill.as_ref().ok_or("missing Mlynar S3")?["bb"];
        let extra = (ramp * bb["trait_up"].as_f64().unwrap_or(1.)
            + bb["per_kill_reduce"].as_f64().unwrap_or(0.) * kills)
            .max(0.)
            - ramp;
        if extra != 0. {
            self.indefinite_buff(o, "mlynar:traitUp", json!({"atkPct":extra}), false)
        } else {
            self.remove_layer_buff(o, "mlynar:traitUp")
        }
    }

    pub(super) fn close_carried_damage(&mut self, o: u32) -> Result<()> {
        let life = self
            .lifecycle
            .as_mut()
            .unwrap()
            .as_object_mut()
            .ok_or("missing field lifecycle")?;
        if let Some(groups) = life.get_mut("mlynarHits").and_then(Value::as_object_mut) {
            groups.remove(&o.to_string());
            if groups.is_empty() {
                life.remove("mlynarHits");
            }
        }
        Ok(())
    }
}
