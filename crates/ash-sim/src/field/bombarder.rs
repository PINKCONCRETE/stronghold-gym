//! The class aftershock and Greyy's S2 use independent, unowned timers.
//! The former hits ground units only. The ball needs a ground target at
//! launch but its damage and slow can reach airborne units.
use super::{
    EntityId, Field, Result, Rule, SkillState, flight::number, js_round, strike::HitOrigin,
};
use serde::{Deserialize, Serialize};
use serde_json::{Map, Value, json};

pub(super) const START: &str = "82e7726a15a2eb3608728b6a7dba363cd6ef9da91200b05fb7ba9c8c8bd4a6c8";
const AFTER_HIT: &str = "111d0fa383c291b08a536ac367f1439b25747cc0ac03b883da50cf1df6023e8d";

pub(super) fn profile(p: &Map<String, Value>) -> bool {
    p.get("afterHit")
        .is_some_and(|v| v["$callback"] == AFTER_HIT)
        && p.get("sub").is_some_and(|v| v == "bombarder")
        && p.get("groundOnly").is_some_and(|v| v == true)
        && p.get("splashRadius")
            .and_then(Value::as_f64)
            .is_some_and(|v| v > 0.)
        && p.get("shockTimes").and_then(Value::as_u64) == Some(2)
        && p.get("shockScale").is_some_and(Value::is_number)
}

pub(super) fn profile_key(key: &str) -> bool {
    matches!(key, "afterHit" | "shockTimes" | "shockScale")
}

#[derive(Clone, Copy, Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Ball {
    source: EntityId,
    center: [f64; 2],
    elapsed: f64,
    duration: f64,
    attack: f64,
    scale: f64,
    chance: f64,
    slow: f64,
}

impl Field {
    pub(super) fn aftershock(&mut self, source: EntityId, center: [f64; 2]) -> Result<()> {
        let i = self.lookup(source)?;
        let p = &self.units[i]
            .extras
            .as_ref()
            .ok_or("missing aftershock source")?["combat"];
        let radius = number(p, "splashRadius")?;
        let scale = number(p, "shockScale")?;
        for j in self.foes_in_center_radius(center, radius)? {
            let u = &mut self.units[j];
            u.read_stats()?;
            if u.flag("levitate") || (!u.flag("groundbind") && (u.act().fly || u.flag("float"))) {
                continue;
            }
            let amount = self.units[i].attack()? * scale;
            self.hit_damage(i, j, "phys", amount, HitOrigin::Addition, &mut |_, _, _| {
                Ok(())
            })?;
        }
        Ok(())
    }

    pub(super) fn cast_ball(&mut self, i: usize, sk: &SkillState) -> Result<()> {
        let Some(center) = self.zone_target(i, true)? else {
            return Ok(());
        };
        let bb = &sk["bb"];
        let mut ball = Ball {
            source: self.units[i].id,
            center,
            elapsed: 0.,
            duration: number(bb, "projectile_delay_time")?,
            attack: self.units[i].attack()?,
            scale: number(bb, "atk_scale")?,
            chance: number(bb, "prob")?,
            slow: number(bb, "sluggish")?,
        };
        self.ball_pulse(&mut ball)?;
        if ball.duration > 0. {
            self.schedule_zone(
                None,
                number(bb, "interval")?.max(0.05),
                false,
                Rule::LightningBall(ball),
            )?;
        }
        Ok(())
    }

    pub(super) fn ball_timer(&mut self, timer: usize, mut ball: Ball) -> Result<()> {
        ball.elapsed += self.timers[timer].interval;
        // Elapsed time is measured in scheduled intervals, including the
        // last fractional interval before the duration expires.
        if ball.elapsed > ball.duration + 1e-9 {
            self.timers[timer].cancelled = true;
        } else {
            self.ball_pulse(&mut ball)?;
            self.timers[timer].rule = Rule::LightningBall(ball);
        }
        Ok(())
    }

    fn ball_pulse(&mut self, ball: &mut Ball) -> Result<()> {
        let i = self.lookup(ball.source)?;
        if self.units[i].active() {
            ball.attack = self.units[i].attack()?;
        }
        let [x, y] = ball.center;
        self.event(json!(["fx","zone",js_round(x*100.)/100.,js_round(y*100.)/100.,{"radius":1,"dur":ball.duration,"id":ball.source,"skill":"skchr_greyy2_2"}]));
        for j in self.foes_in_center_radius(ball.center, 1.)? {
            self.hit_damage(
                i,
                j,
                "arts",
                ball.attack * ball.scale,
                HitOrigin::Addition,
                &mut |_, _, _| Ok(()),
            )?;
            if self.units[j].alive && ball.slow > 0. && self.draw() < ball.chance {
                self.enemy_status(Some(i), j, "sluggish", ball.slow, false)?;
            }
        }
        Ok(())
    }
}
