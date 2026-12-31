//! Timed resistance and corruption effects on ordinary enemy waves.
//! The combat-clock signatures are checked against the pinned rule definitions.
use super::{Field, Result, Rule, Timer, js_round, strike::HitOrigin};
use serde_json::json;

pub(super) const REFRACTION: &str =
    "b85fa5d2d5d130b2c4cfe1c5542f9a729d528db681389bf0901ca6d3ab6e6359";
pub(super) const REFRACTION_TICK: &str =
    "30873496f0f0ce70b0e5a5df2b0b2535e355e9ef3a1affac0466948059755cae";
pub(super) const POLLUTED: &str =
    "255dd3dd23306ea30e251b28239f64f27443261d80ad6516ae5e4e5613999ff3";
pub(super) const POLLUTED_DEATH: &str =
    "6c1ca348a20f6cc1b3ca53169511e0871ad13a7cb1530b24ce81bfae8d637cb7";

impl Field {
    pub(super) fn refraction_tick(&mut self, i: usize) -> Result<()> {
        const KEY: &str = "ab:refraction";
        let u = &mut self.units[i];
        u.read_stats()?;
        let on = !u.flag("silence");
        if u.enemy_ability["list"][0]["on"].as_bool() == Some(on) {
            return Ok(());
        }
        u.enemy_ability["list"][0]["on"] = json!(on);
        let id = u.id;
        if on {
            let t = &u.enemy_ability["t"];
            let res = t["refracting.magic_resistance"]
                .as_f64()
                .or_else(|| t["Refracting.magic_resistance"].as_f64())
                .unwrap_or_default();
            self.indefinite_buff(i, KEY, json!({"resFlat":res}), true)?;
            self.units[i]
                .buffs
                .iter_mut()
                .find(|b| b.key == KEY)
                .ok_or("refraction missing")?
                .visible = true;
            self.event(json!(["status", id, KEY, 1]));
        } else if u.buffs.iter().any(|b| b.key == KEY) {
            self.remove_layer_buff(i, KEY)?;
            self.event(json!(["status", id, KEY, 0]));
        }
        Ok(())
    }

    pub(super) fn begin_pollution(&mut self, i: usize) -> Result<()> {
        let u = &self.units[i];
        if u.extras.as_ref().ok_or("missing removal metadata")?["removedReason"] != "killed" {
            return Ok(());
        }
        let id = u.id;
        let [x, y] = u.position;
        let params = &u.enemy_ability["t"];
        let radius = params["PollutedDie.projectile_range"]
            .as_f64()
            .unwrap_or(1.);
        let life = params["PollutedDie.projectile_life_time"]
            .as_f64()
            .unwrap_or_default();
        let amount = [
            params["PollutedDie.polluted_damage_low"]
                .as_f64()
                .unwrap_or_default(),
            params["PollutedDie.polluted_damage_high"]
                .as_f64()
                .unwrap_or_default(),
        ];
        // Independent of the dead owner. The first pulse occurs one second later.
        let state = self.lifecycle.as_mut().ok_or("missing scheduler state")?;
        let seq = state["schedulerSeq"]
            .as_u64()
            .and_then(|n| n.checked_add(1))
            .ok_or("invalid zone sequence")?;
        state["schedulerSeq"] = json!(seq);
        self.timers.push(Timer {
            seq,
            owner: None,
            members: None,
            holds_battle: Some(false),
            due: self.time + 1.,
            interval: 1.,
            count: Some(0),
            cancelled: false,
            rule: Rule::Pollution {
                source: id,
                center: [x, y],
                radius,
                amount,
                life,
            },
        });
        self.event(json!(["fx","zone",js_round(x*100.)/100.,js_round(y*100.)/100.,{"r":radius,"kind":"pollution","dur":life,"id":id}]));
        Ok(())
    }

    pub(super) fn pollution_pulse(&mut self, timer: usize) -> Result<()> {
        let Rule::Pollution {
            source,
            center: [x, y],
            radius,
            amount,
            life,
        } = self.timers[timer].rule
        else {
            return Err("expected pollution timer".into());
        };
        let origin = self.lookup(source)?;
        let targets = self
            .allies
            .iter()
            .map(|a| self.index[a])
            .filter(|&j| {
                let u = &self.units[j];
                let dx = u.position[0] - x;
                let dy = u.position[1] - y;
                u.active()
                    && !u.hidden
                    && u.kind != "device"
                    && dx * dx + dy * dy <= radius * radius + 1e-9
            })
            .collect::<Vec<_>>();
        for j in targets {
            let u = &mut self.units[j];
            let damage = amount[usize::from(!u.act().ground)];
            if damage <= 0. {
                continue;
            }
            let mem = &mut u.extras.as_mut().ok_or("missing operator memory")?["memory"];
            // All clouds on the board share the recipient's last pulse time.
            if mem["pollutedAt"]
                .as_f64()
                .is_some_and(|t| self.time - t < 1. - 1e-6)
            {
                continue;
            }
            mem["pollutedAt"] = json!(self.time);
            self.hit_damage(
                origin,
                j,
                "true",
                damage,
                HitOrigin::EnemyAbility,
                &mut |_, _, _| Ok(()),
            )?;
        }
        if self.timers[timer]
            .count
            .ok_or("pollution timer is not periodic")? as f64
            + 1e-6
            >= life
        {
            self.timers[timer].cancelled = true;
        }
        Ok(())
    }
}
