//! Podenco S2. The vial fixes its position and damage at cast time. The
//! scheduler owns the cloud, so losing the operator does not remove it.
use super::{EntityId, Field, Result, Rule, SkillState, Timer, js_round, strike::HitOrigin};
use serde::{Deserialize, Serialize};
use serde_json::json;

pub(super) const START: &str = "134e32ae911434266aef9e8c70ab6cc9fcba338ce68fce8d6532281b7a8aebc0";
const RADIUS: f64 = 0.9;

#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Spores {
    source: EntityId,
    center: [f64; 2],
    amount: f64,
    pulses: u64,
}

impl Field {
    pub(super) fn zone_target(&mut self, i: usize, ground_only: bool) -> Result<Option<[f64; 2]>> {
        let keys = self.units[i].range.clone();
        let mut candidates = self.range_candidates(
            &keys,
            &json!({"canHitFly":!ground_only,"groundOnly":ground_only}),
        )?;
        self.rank_enemies(i, &mut candidates, None)?;
        candidates
            .first()
            .map(|&id| Ok(self.units[self.lookup(id)?].position))
            .transpose()
    }

    pub(super) fn zone_landing(&mut self, i: usize) -> Result<[f64; 2]> {
        let center = self.zone_target(i, false)?;
        let u = &self.units[i];
        Ok(if let Some(center) = center {
            center
        } else {
            let [x, y] = u.position;
            match u.extras.as_ref().unwrap()["dir"].as_str() {
                Some("RIGHT") => [x + 1., y],
                Some("LEFT") => [x - 1., y],
                Some("UP") => [x, y + 1.],
                Some("DOWN") => [x, y - 1.],
                _ => return Err("missing throw direction".into()),
            }
        })
    }

    pub(super) fn cast_spores(&mut self, i: usize, sk: &SkillState) -> Result<()> {
        let [x, y] = self.zone_landing(i)?;
        let source = self.units[i].id;
        let duration = sk["bb"]["projectile_delay_time"]
            .as_f64()
            .ok_or("missing spore duration")?;
        let amount = self.units[i].attack()?
            * sk["bb"]["atk_scale"]
                .as_f64()
                .ok_or("missing spore scale")?;
        let cloud = Spores {
            source,
            center: [x, y],
            amount,
            pulses: js_round(duration).max(1.) as u64,
        };
        self.schedule_zone(None, 1., true, Rule::SporePulse(cloud))?;
        self.event(json!(["fx","zone",js_round(x*100.)/100.,js_round(y*100.)/100.,{"radius":RADIUS,"dur":duration,"id":source,"skill":"spores"}]));
        Ok(())
    }

    pub(super) fn schedule_zone(
        &mut self,
        owner: Option<EntityId>,
        interval: f64,
        immediate: bool,
        rule: Rule,
    ) -> Result<()> {
        let state = self.lifecycle.as_mut().ok_or("missing scheduler state")?;
        let seq = state["schedulerSeq"]
            .as_u64()
            .and_then(|s| s.checked_add(1))
            .ok_or("invalid zone sequence")?;
        state["schedulerSeq"] = json!(seq);
        // The scheduler snapshots due entries before attacks. Immediate means
        // due now, with the first callback in the next scheduler phase.
        self.timers.push(Timer {
            seq,
            owner,
            members: None,
            holds_battle: Some(false),
            due: if immediate {
                self.time
            } else {
                self.time + interval
            },
            interval,
            count: Some(0),
            cancelled: false,
            rule,
        });
        Ok(())
    }

    pub(super) fn spore_pulse(&mut self, timer: usize, cloud: Spores) -> Result<()> {
        let i = self.lookup(cloud.source)?;
        for j in self.foes_in_radius(cloud.center, RADIUS, false)? {
            self.enemy_status(Some(i), j, "sluggish", 1.05, false)?;
            self.enemy_status(Some(i), j, "silence", 1.05, false)?;
            self.hit_damage(
                i,
                j,
                "arts",
                cloud.amount,
                HitOrigin::Periodic,
                &mut |_, _, _| Ok(()),
            )?;
        }
        let task = &mut self.timers[timer];
        if task.count.ok_or("missing spore count")? >= cloud.pulses {
            task.cancelled = true;
        }
        Ok(())
    }
}
