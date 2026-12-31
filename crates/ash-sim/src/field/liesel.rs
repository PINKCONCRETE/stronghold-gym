//! Liesel S2. A target may be inside several blasts. Each cast leaves
//! just one damage-over-time stream per enemy, in enemy-list order.
use super::{
    EntityId, Field, Result, Rule, SkillState, flight::number, js_round, strike::HitOrigin,
};
use serde_json::json;

pub(crate) const START: &str = "c66bc2730948c5f7aa434663c9c7bd0b563628df22b5319d6dcc810f8d85b45d";
pub(super) const SKILL: &str = "skchr_liesel_2";
// The fixed kit defines the larger cast radius separately from its profession.
const BLAST_RADIUS: f64 = 1.7;

impl Field {
    pub(super) fn cast_liesel(&mut self, i: usize, sk: &SkillState) -> Result<()> {
        let bb = &sk["bb"];
        let scale = number(bb, "atk_scale")?;
        let count = number(bb, "max_target_cnt")?.floor().max(1.) as usize;
        let talent = &self.operator_captures(i)?["talent"];
        let threshold = number(talent, "min_target_cnt")?;
        let boost = number(talent, "damage_scale")?;
        let keys = self.units[i].range.clone();
        let mut targets =
            self.range_candidates(&keys, &json!({"canHitFly":true,"groundOnly":false}))?;
        self.rank_enemies(i, &mut targets, None)?;
        let mut hit = Vec::new();
        for id in targets.into_iter().take(count) {
            let j = self.lookup(id)?;
            if !self.units[j].alive {
                continue;
            }
            // Rebuild the cluster after the preceding explosion's kills.
            let nearby = self.foes_in_center_radius(self.units[j].position, BLAST_RADIUS)?;
            let mul = if nearby.len() as f64 >= threshold {
                boost
            } else {
                1.
            };
            let amount = self.units[i].attack()? * scale * mul;
            for k in std::iter::once(j).chain(nearby.into_iter().filter(|&k| k != j)) {
                if !self.units[k].alive {
                    continue;
                }
                self.hit_damage(i, k, "arts", amount, HitOrigin::Ability, &mut |_, _, _| {
                    Ok(())
                })?;
                if !hit.contains(&self.units[k].id) {
                    hit.push(self.units[k].id);
                }
            }
        }
        let ticks = js_round(number(bb, "liesel_s_2[dot].duration")?) as u64;
        let per = number(bb, "liesel_s_2[dot].atk_scale")?;
        if !hit.is_empty() && ticks > 0 && per > 0. {
            let amount = self.units[i].attack()? * per;
            self.schedule_zone(
                Some(self.units[i].id),
                1.,
                false,
                Rule::LieselPulses { hit, amount, ticks },
            )?;
        }
        Ok(())
    }

    pub(super) fn liesel_pulse(
        &mut self,
        timer: usize,
        hit: &[EntityId],
        amount: f64,
        ticks: u64,
    ) -> Result<()> {
        let t = &self.timers[timer];
        let i = self.lookup(t.owner.ok_or("missing Liesel pulse owner")?)?;
        if !self.units[i].active() || t.count.ok_or("missing Liesel pulse count")? > ticks {
            self.timers[timer].cancelled = true;
            return Ok(());
        }
        for p in 0..self.enemies.len() {
            let id = self.enemies[p];
            if hit.contains(&id) {
                let j = self.lookup(id)?;
                if self.units[j].alive {
                    self.hit_damage(i, j, "arts", amount, HitOrigin::Periodic, &mut |_, _, _| {
                        Ok(())
                    })?;
                }
            }
        }
        Ok(())
    }
}
