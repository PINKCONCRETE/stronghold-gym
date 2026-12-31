//! Christ S2 uses the caster's live ATK on each pulse. The zone stops
//! with her skill. Her talent listens to an enemy entering palsy.
use super::{Field, Result, Rule, SkillState, js_round, strike::HitOrigin};
use serde::{Deserialize, Serialize};
use serde_json::json;

pub(super) const START: &str = "316e5dbb8a294cd3801d8541eb02f262c3a7d5e886295d2c5b46ac845ed9756b";

#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Spirit {
    center: [f64; 2],
    radius: f64,
    pulses: u64,
    arts: f64,
    elemental: f64,
}

impl Field {
    pub(super) fn cast_spirit(&mut self, i: usize, sk: &SkillState) -> Result<()> {
        let Some(center) = self.zone_target(i, false)? else {
            return Ok(());
        };
        let bb = &sk["bb"];
        let number = |key: &str| {
            bb[key]
                .as_f64()
                .ok_or_else(|| format!("missing spirit {key}"))
        };
        let interval = number("interval")?.max(1. / 30.);
        let pulses = js_round(number("projectile_delay_time")? / interval).max(1.) as u64;
        let radius = number("projectile_range")?;
        let source = self.units[i].id;
        let zone = Spirit {
            center,
            radius,
            pulses,
            arts: number("atk_scale")?,
            elemental: number("atk_scale_ep")?,
        };
        self.schedule_zone(Some(source), interval, false, Rule::SpiritPulse(zone))?;
        let [x, y] = center;
        self.event(json!(["fx","zone",js_round(x*100.)/100.,js_round(y*100.)/100.,{"radius":radius,"dur":pulses as f64*interval,"id":source,"skill":"christ:spirit"}]));
        Ok(())
    }

    pub(super) fn spirit_pulse(&mut self, timer: usize, zone: Spirit) -> Result<()> {
        let i = self.lookup(self.timers[timer].owner.ok_or("missing spirit caster")?)?;
        let caster = &self.units[i];
        if !caster.active()
            || !caster
                .skill
                .as_ref()
                .is_some_and(|s| s["active"] == true && s["id"] == "skchr_christ_2")
        {
            self.timers[timer].cancelled = true;
            return Ok(());
        }
        for j in self.foes_in_radius(zone.center, zone.radius, false)? {
            if self.units[j].alive {
                self.spirit_damage(i, j, "arts", zone.arts)?;
                if zone.elemental > 0.
                    && self.units[j].alive
                    && self.units[j].buffs.iter().any(|b| b.key == "neuralBurst")
                {
                    self.spirit_damage(i, j, "elemental", zone.elemental)?;
                }
            }
        }
        let task = &mut self.timers[timer];
        if task.count.ok_or("missing spirit count")? >= zone.pulses {
            task.cancelled = true;
        }
        Ok(())
    }

    pub(super) fn palsy_feast(&mut self, i: usize, j: usize, scale: f64) -> Result<()> {
        if self.units[i].active() {
            let keys = self.units[i].range.clone();
            if self
                .range_candidates(&keys, &json!({"canHitFly":true}))?
                .contains(&self.units[j].id)
            {
                self.spirit_damage(i, j, "elemental", scale)?;
            }
        }
        Ok(())
    }

    fn spirit_damage(&mut self, i: usize, j: usize, ty: &str, scale: f64) -> Result<()> {
        let raw = self.units[i].attack()? * scale;
        self.hit_damage(i, j, ty, raw, HitOrigin::Addition, &mut |_, _, _| Ok(()))
    }
}
