//! Source-free damage. Each registered target
//! callback must be dispatched or ruled out before advancing the field.
use super::{
    DamageFilter, Field, Result, Rule, js_round,
    strike::{CombatGuard, no_enemy_callback, no_non_water_hit_callback},
};
use serde_json::json;

#[derive(Clone, Copy)]
enum Periodic {
    Arts {
        credit: Option<usize>,
    },
    Burn {
        credit: usize,
    },
    Elemental {
        credit: usize,
        element: &'static str,
    },
    Infection,
}

impl Field {
    pub(super) fn periodic_enemy_arts(&mut self, j: usize, raw: f64) -> Result<()> {
        self.periodic_damage(j, raw, Periodic::Arts { credit: None })
    }

    pub(super) fn credited_arts(&mut self, j: usize, raw: f64, credit: usize) -> Result<()> {
        self.periodic_damage(
            j,
            raw,
            Periodic::Arts {
                credit: Some(credit),
            },
        )
    }

    pub(super) fn periodic_enemy_anger(&mut self, j: usize, raw: f64, credit: usize) -> Result<()> {
        self.periodic_damage(
            j,
            raw,
            Periodic::Elemental {
                credit,
                element: "anger",
            },
        )
    }

    pub(super) fn neural_damage(&mut self, j: usize, raw: f64, credit: usize) -> Result<()> {
        self.periodic_damage(
            j,
            raw,
            Periodic::Elemental {
                credit,
                element: "neural",
            },
        )
    }

    pub(super) fn infection_damage(&mut self, j: usize, raw: f64) -> Result<()> {
        self.periodic_damage(j, raw, Periodic::Infection)
    }

    pub(super) fn ally_burn_damage(&mut self, j: usize, raw: f64, credit: usize) -> Result<()> {
        self.periodic_damage(j, raw, Periodic::Burn { credit })
    }

    fn periodic_damage(&mut self, j: usize, raw: f64, kind: Periodic) -> Result<()> {
        let t = &mut self.units[j];
        if !t.active() || t.removed || t.hidden {
            return Ok(());
        }
        t.read_stats()?;
        if t.flag("invulnerable") || t.flag("sleep") {
            return Ok(());
        }
        let ally = t.side == "ally"
            && match kind {
                Periodic::Infection => t.kind == "op",
                Periodic::Burn { .. } => matches!(t.kind.as_str(), "op" | "token"),
                _ => false,
            };
        if (!ally && t.side != "enemy") || t.practice {
            return Err("unsupported periodic damage recipient".into());
        }
        // Source-free BUFF damage still emits hit. Re-evaluate any active
        // ground coverage, including after movement within the same tick.
        let mut wards = Vec::new();
        let mut ward_mul = 1.;
        for n in 0..self.hooks.get("hit").map_or(0, Vec::len) {
            if let Rule::AlchemyCoverage(zone) = self.hooks["hit"][n].rule {
                self.sync_alchemy(zone)?;
            }
            let h = &self.hooks["hit"][n];
            if let Rule::SaltWard(ward) = h.rule
                && matches!(kind, Periodic::Burn { .. })
                && self.ward_covers(h.owner, j)?
            {
                ward_mul *= ward.scale;
                wards.push(ward);
            }
        }
        let t = &mut self.units[j];
        t.read_stats()?;
        let life = self.lifecycle.as_ref().unwrap();
        for h in self.hooks.get("hit").into_iter().flatten() {
            let inactive = match &h.rule {
                Rule::AlchemyCoverage(_) if h.owner.is_none() => true,
                Rule::SaltWard(_) if h.owner.is_some() => true,
                // 摆渡人 requires an actual Minos attacker. Burst credit is not a source.
                Rule::MinosPeak { .. } | Rule::WeaknessDamage { .. } => true,
                Rule::Unknown { symbol }
                    if symbol == super::drones::CLICK_HIT && h.owner.is_some() =>
                {
                    true
                }
                Rule::GuardedHit { guard, effect } => match guard.as_str() {
                    "source" | "pack" | "pack_owner" => true,
                    // Liesel boosts only attacks made by the registered caster.
                    "liesel" => h.owner.is_some(),
                    "target" => h.owner != Some(t.id) || effect["name"] == "blocked_source",
                    _ => false,
                },
                Rule::CombatGuard { guard } => match guard {
                    CombatGuard::EnemySource
                    | CombatGuard::SourceOwner
                    | CombatGuard::SourceBonds => true,
                    CombatGuard::EnemyTargetAbility => no_non_water_hit_callback(t),
                    CombatGuard::Chalice => life["chalices"].as_u64() == Some(0),
                    _ => false,
                },
                _ => false,
            };
            if h.once || !inactive {
                return Err(format!(
                    "sourceless hit registration on {}: {:?}",
                    t.id, h.rule
                ));
            }
        }
        // The source calculation and before-apply events require a source. Target-side events still run.
        for name in [
            "damageCalculateTarget",
            "damageOutput",
            "damageApplying",
            "hpDamage",
            "modifierApplied",
            "damageApplied",
        ] {
            if name == "damageOutput"
                && self.hooks.get(name).is_some_and(|hs| {
                    hs.iter().all(|h| {
                        !h.once && h.owner.is_some() && matches!(h.rule, Rule::MushaRecovery { .. })
                    })
                })
            {
                continue;
            }
            if self.hooks.contains_key(name) {
                return Err(format!("sourceless {name} registration"));
            }
        }
        let stats = t
            .extras
            .as_ref()
            .ok_or("missing periodic damage target stats")?;
        let stat = |key: &str| {
            stats
                .stat(key)
                .ok_or_else(|| format!("missing periodic target stat {key}"))
        };
        let (ty, key, display, expected, estimate, credit) = match kind {
            Periodic::Infection => (
                "true",
                "trueTakenMul",
                "true",
                raw,
                raw * (stat("dmgTakenMul")? * stat("trueTakenMul")?),
                None,
            ),
            Periodic::Arts { .. } | Periodic::Burn { .. } => {
                let input = raw + stat("artsAttackAddition")?;
                let base = (input * (1.0 - stat("res")?.clamp(0.0, 100.0) / 100.0))
                    .max(input * 0.05)
                    * ward_mul;
                (
                    "arts",
                    "artsTakenMul",
                    "arts",
                    base,
                    base * (stat("dmgTakenMul")? * stat("artsTakenMul")?),
                    match kind {
                        Periodic::Burn { credit } => Some(credit),
                        Periodic::Arts { credit } => credit,
                        _ => unreachable!(),
                    },
                )
            }
            Periodic::Elemental { credit, element } => {
                if t.boss_pool || t.leader || t.flag("liftoff") {
                    return Err(format!("unsupported enemy {element} recipient"));
                }
                let res = self
                    .spawn_config
                    .defs
                    .get(&t.def_id)
                    .and_then(|d| d["epDamageResistance"].as_f64())
                    .unwrap_or(0.);
                let base = (raw * (1. - res.clamp(0., 100.) / 100.)).max(raw * 0.05);
                (
                    "elemental",
                    "elementalTakenMul",
                    element,
                    base,
                    base * stat("elementalTakenMul")?,
                    Some(credit),
                )
            }
        };
        if t.leader
            && estimate.ceil() >= 300000.0
            && matches!(life["kind"].as_str(), Some("boss" | "hidden"))
        {
            let id = t.id;
            let [x, y] = t.position;
            self.event(json!(["fx","hitCap",js_round(x*100.0)/100.0,js_round(y*100.0)/100.0,{"id":id,"n":estimate.ceil()}]));
            return Ok(());
        }
        let injury = self.ordered_hp_injury(
            None,
            j,
            super::strike::DamageKind {
                ty,
                origin: if credit.is_some() {
                    super::strike::HitOrigin::Periodic
                } else {
                    super::strike::HitOrigin::Unclassified
                },
            },
            key,
            (expected, expected),
            &mut |_, _, _| Ok(()),
        )?;
        if injury.dodged {
            return Ok(());
        }
        let amount = injury.amount;
        let t = &mut self.units[j];
        let hp_amount = if amount > 0.0 && (t.flag("hitCount") || t.flag("hitCountArts")) {
            f64::from(t.flag("hitCount") || matches!(ty, "arts" | "true"))
        } else {
            amount
        };
        let is_pool = t.boss_pool;
        let dealt = if is_pool {
            self.damage_shared_pool(None, j, hp_amount)?
        } else {
            if t.hp <= hp_amount
                && self.hooks.get("fatal").is_some_and(|hooks| {
                    hooks.iter().any(|h| {
                        t.is_salt_cannon() || !h.cannon_listener(super::salt_cannon::FATAL)
                    })
                })
            {
                return Err("sourceless fatal registrations".into());
            }
            let before = t.hp;
            t.hp = (before - hp_amount).max(0.0);
            (before - t.hp).max(0.0)
        };
        let t = &mut self.units[j];
        if dealt > 0. && !self.hooks.apply_hp_change(t)? {
            return Err("sourceless hpChanged registration".into());
        }
        t.taken += dealt;
        t.last_hit = Some(self.time);
        let id = t.id;
        if let Some(i) = credit
            && self.units[i].side != self.units[j].side
        {
            self.credit_damage(i, dealt)?;
        }
        if amount >= 0.5 {
            let mut event = json!(["dmg", id, js_round(amount), display]);
            if amount + super::EPS >= expected * 1.5 {
                event.as_array_mut().unwrap().push(json!("r"));
            }
            self.event(event);
        }
        for n in 0..self.hooks.get("damaged").map_or(0, Vec::len) {
            let h = &self.hooks["damaged"][n];
            if h.once {
                return Err("one-shot sourceless damaged registration".into());
            }
            match &h.rule {
                Rule::PithstElements { .. } if h.owner.is_some() => {}
                Rule::DamageFilter {
                    filter: DamageFilter::EnemyAbility,
                    ..
                } if no_enemy_callback(&self.units[j], "taken") => {}
                Rule::DamageFilter {
                    filter: DamageFilter::EnemyAbility,
                    ..
                } if self.units[j].enemy_ability["list"][0]["taken"]["$callback"]
                    == super::self_fear::TAKEN =>
                {
                    self.trigger_self_fear(j)?;
                }
                Rule::DamageFilter {
                    filter: DamageFilter::RequiresAttack,
                    ..
                }
                | Rule::PianistStacks { .. }
                | Rule::DamagedCold { .. } => {}
                Rule::GloveReset { seq } => {
                    if h.owner == Some(id) && dealt > 0. {
                        self.reset_glove(j, *seq, true)?;
                    }
                }
                Rule::AfterHit { effect } => match effect["name"].as_str() {
                    Some("yan_rider" | "kaz_rider" | "defibrillate") => {}
                    Some("arcane_res") if ally => {}
                    Some("arcane_res") => self.apply_arcane_res(j, &effect.clone())?,
                    Some(
                        "vigil_bonus" | "wolf_bonus" | "outgoing" | "demetr_idle" | "bond_outgoing"
                        | "bond_damage",
                    ) => {}
                    _ => return Err(format!("sourceless damaged[{n}]: {effect}")),
                },
                Rule::Unknown { symbol } if symbol == super::injury_runtime::TRACK_HIT => {}
                other => return Err(format!("sourceless damaged[{n}]: {other:?}")),
            }
        }
        if !wards.is_empty() {
            self.defer_injury(None, j, amount, &wards)?;
        }
        // Both the terrain tick and burst HP damage can charge a hurt skill.
        if ally {
            self.ally_damaged_skill(j, &mut |_, _, _| Ok(()))?;
        }
        let dead = if is_pool {
            self.lifecycle.as_ref().unwrap()["settlement"]["bossHp"].as_f64() == Some(0.0)
        } else {
            self.units[j].hp <= 0.0
        };
        if dead && self.units[j].alive {
            if ally {
                self.remove_ally_with_credit(credit, j, "killed", false, &mut |_, _, _| Ok(()))?;
            } else {
                self.kill_enemy(credit, j, &mut |_, _, _| Ok(()))?;
            }
        }
        Ok(())
    }
}
