//! A landed alchemy unit is independent of the thrower's deployment.
//! Movement can change recovery before the next tick, so refresh on hits too.
use super::{EntityId, Field, Hook, Result, Rule, SkillState, js_round};
use serde::{Deserialize, Serialize};
use serde_json::json;

pub(crate) const START: &str = "be41073e167c528dc43061edf51593661a8cfc491be0071601f722a8e514d569";
pub(super) const SKILL: &str = "skchr_tinman_2";

#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Zone {
    source: EntityId,
    seq: u64,
    center: [f64; 2],
    radius: f64,
    regen: f64,
    damage: f64,
    pulses: u64,
}

impl Zone {
    fn key(self) -> String {
        format!("tinman:zone:{}:{}", self.source, self.seq)
    }
    fn same(self, other: Self) -> bool {
        self.source == other.source && self.seq == other.seq
    }
}

impl Field {
    pub(super) fn cast_alchemy(&mut self, i: usize, sk: &SkillState) -> Result<()> {
        let center = if let Some(pos) = self.zone_target(i, true)? {
            pos
        } else {
            self.zone_landing(i)?
        };
        let bb = &sk["bb"];
        let value = |k: &str| {
            bb[k]
                .as_f64()
                .ok_or_else(|| format!("missing alchemy parameter {k}"))
        };
        let duration = value("projectile_delay_time")?;
        let atk = self.units[i].attack()?;
        let source = self.units[i].id;
        let mem = &mut self.units[i]
            .extras
            .as_mut()
            .ok_or("missing Tin Man memory")?["memory"];
        let seq = mem["tinZoneSeq"].as_u64().unwrap_or(0) + 1;
        mem["tinZoneSeq"] = json!(seq);
        mem["tinZones"] = json!(mem["tinZones"].as_u64().unwrap_or(0) + 1);
        let zone = Zone {
            source,
            seq,
            center,
            radius: value("projectile_range")?,
            regen: atk * value("hp_recovery_per_sec_ratio")?,
            damage: atk * value("atk_scale")?,
            pulses: js_round(duration).max(1.) as u64,
        };
        for event in ["tick", "hit"] {
            let hooks = self.hooks.entry(event.into()).or_default();
            let at = hooks.partition_point(|h| h.priority.unwrap_or(0.) >= 0.);
            hooks.insert(
                at,
                Hook {
                    priority: Some(0.),
                    owner: None,
                    once: false,
                    rule: Rule::AlchemyCoverage(zone),
                },
            );
        }
        self.schedule_zone(None, duration, false, Rule::AlchemyExpire(zone))?;
        self.sync_alchemy(zone)?;
        let [x, y] = center;
        self.event(
            json!(["fx","zone",js_round(x*100.)/100.,js_round(y*100.)/100.,
            {"radius":zone.radius,"dur":duration,"id":source,"skill":"tinman"}]),
        );
        self.schedule_zone(None, 1., true, Rule::AlchemyPulse(zone))
    }

    pub(super) fn sync_alchemy(&mut self, zone: Zone) -> Result<()> {
        let key = zone.key();
        for n in 0..self.allies.len() {
            let j = self.lookup(self.allies[n])?;
            let a = &mut self.units[j];
            let dx = a.position[0] - zone.center[0];
            let dy = a.position[1] - zone.center[1];
            let mut inside = a.active()
                && !a.hidden
                && a.kind != "device"
                && dx * dx + dy * dy <= zone.radius * zone.radius + 1e-9;
            if inside && a.id != zone.source {
                a.read_stats()?;
                inside = !a.flag("isolated");
            }
            if !inside {
                self.remove_layer_buff(j, &key)?;
            } else if !a.buffs.iter().any(|b| b.key == key) {
                self.indefinite_buff(j, &key, json!({"hpRegen":zone.regen}), false)?;
                let buff = self.units[j]
                    .buffs
                    .iter_mut()
                    .find(|b| b.key == key)
                    .ok_or("missing alchemy aura")?;
                buff.source = Some(zone.source);
            }
        }
        Ok(())
    }

    pub(super) fn alchemy_pulse(&mut self, timer: usize, zone: Zone) -> Result<()> {
        let i = self.lookup(zone.source)?;
        self.sync_alchemy(zone)?;
        for j in self.foes_in_radius(zone.center, zone.radius, false)? {
            if self.units[j].is_flying() || self.units[j].flag("untargetable") {
                continue;
            }
            self.credited_arts(j, zone.damage, i)?;
        }
        let t = &mut self.timers[timer];
        if t.count.ok_or("missing alchemy pulse count")? >= zone.pulses {
            t.cancelled = true;
        }
        Ok(())
    }

    pub(super) fn expire_alchemy(&mut self, timer: usize, zone: Zone) -> Result<()> {
        self.timers[timer].cancelled = true;
        for event in ["tick", "hit"] {
            let hs = self.hooks.get_mut(event).ok_or("missing alchemy hooks")?;
            hs.retain(|h| !matches!(h.rule,Rule::AlchemyCoverage(z) if z.same(zone)));
        }
        let key = zone.key();
        for n in 0..self.allies.len() {
            let j = self.lookup(self.allies[n])?;
            self.remove_layer_buff(j, &key)?;
        }
        let i = self.lookup(zone.source)?;
        let mem = &mut self.units[i]
            .extras
            .as_mut()
            .ok_or("missing Tin Man memory")?["memory"];
        mem["tinZones"] = json!(mem["tinZones"].as_u64().unwrap_or(1).saturating_sub(1));
        Ok(())
    }
}
