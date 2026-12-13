//! Source-free periodic arts damage against enemies. Each registered target
//! callback must be dispatched or ruled out before advancing the field.
use super::{
    DamageFilter, Field, Result, Rule, js_round,
    strike::{CombatGuard, no_enemy_callback},
};
use serde_json::json;

impl Field {
    pub(super) fn periodic_enemy_arts(&mut self, j: usize, raw: f64) -> Result<()> {
        let t = &mut self.units[j];
        if !t.active() || t.removed || t.hidden {
            return Ok(());
        }
        t.read_stats()?;
        if t.flag("invulnerable") || t.flag("sleep") {
            return Ok(());
        }
        if t.side != "enemy" || t.practice {
            return Err("unsupported periodic damage recipient".into());
        }
        let life = self.lifecycle.as_ref().unwrap();
        for h in self.hooks.get("hit").into_iter().flatten() {
            let inactive = match &h.rule {
                Rule::GuardedHit { guard, .. } => match guard.as_str() {
                    "source" | "pack" | "pack_owner" => true,
                    "target" => h.owner != Some(t.id),
                    _ => false,
                },
                Rule::CombatGuard { guard } => match guard {
                    CombatGuard::EnemySource
                    | CombatGuard::SourceOwner
                    | CombatGuard::SourceBonds => true,
                    CombatGuard::EnemyTargetAbility => no_enemy_callback(t, "hitIn"),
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
            "hpChanged",
            "modifierApplied",
            "damageApplied",
        ] {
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
        let input = raw + stat("artsAttackAddition")?;
        let expected = (input * (1.0 - stat("res")?.clamp(0.0, 100.0) / 100.0)).max(input * 0.05);
        let estimate = expected * (stat("dmgTakenMul")? * stat("artsTakenMul")?);
        if t.leader
            && estimate.ceil() >= 300000.0
            && matches!(life["kind"].as_str(), Some("boss" | "hidden"))
        {
            let id = t.id;
            let [x, y] = t.position;
            self.event(json!(["fx","hitCap",js_round(x*100.0)/100.0,js_round(y*100.0)/100.0,{"id":id,"n":estimate.ceil()}]));
            return Ok(());
        }
        let amount = self.ordered_hp_injury(
            None,
            j,
            super::strike::DamageKind {
                ty: "arts",
                origin: super::strike::HitOrigin::Unclassified,
            },
            "artsTakenMul",
            expected,
            &mut |_, _, _| Ok(()),
        )?;
        let t = &mut self.units[j];
        let hp_amount = if amount > 0.0 && (t.flag("hitCount") || t.flag("hitCountArts")) {
            1.0
        } else {
            amount
        };
        let is_pool = t.boss_pool;
        let dealt = if is_pool {
            self.damage_shared_pool(None, j, hp_amount)?
        } else {
            if t.hp <= hp_amount && self.hooks.contains_key("fatal") {
                return Err("sourceless fatal registrations".into());
            }
            let before = t.hp;
            t.hp = (before - hp_amount).max(0.0);
            (before - t.hp).max(0.0)
        };
        let t = &mut self.units[j];
        t.taken += dealt;
        t.last_hit = Some(self.time);
        let id = t.id;
        if amount >= 0.5 {
            let mut event = json!(["dmg", id, js_round(amount), "arts"]);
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
                Rule::DamageFilter {
                    filter: DamageFilter::EnemyAbility,
                    ..
                } if no_enemy_callback(&self.units[j], "taken") => {}
                Rule::DamageFilter {
                    filter: DamageFilter::RequiresAttack,
                    ..
                }
                | Rule::PianistStacks { .. }
                | Rule::DamagedCold { .. } => {}
                Rule::AfterHit { effect } => match effect["name"].as_str() {
                    Some("yan_rider" | "kaz_rider" | "defibrillate") => {}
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
        let dead = if is_pool {
            self.lifecycle.as_ref().unwrap()["settlement"]["bossHp"].as_f64() == Some(0.0)
        } else {
            self.units[j].hp <= 0.0
        };
        if dead && self.units[j].alive {
            self.kill_enemy(None, j, &mut |_, _, _| Ok(()))?;
        }
        Ok(())
    }
}
