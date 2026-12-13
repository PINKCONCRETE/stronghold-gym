use super::{Field, Result};
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct RaidMembers {
    pid: String,
    members: Vec<u32>,
    idle: Option<f64>,
}

impl Field {
    pub(super) fn raid_poll(&mut self, rows: &[RaidMembers]) -> Result<()> {
        for row in rows {
            for &id in &row.members {
                let i = self.lookup(id)?;
                let u = &mut self.units[i];
                if !u.active() || u.hidden {
                    continue;
                }
                u.read_stats()?;
                if u.flag("stun") {
                    continue;
                }
                let ext = u.extras.as_ref().ok_or("missing Raid member state")?;
                if ext["memory"]["raidReviveSeq"].as_u64() == Some(u64::from(u.deploy_seq)) {
                    return Err(format!(
                        "Raid member {id} post-revival contact and redeploy"
                    ));
                }
                let since = ext["lastAttack"]
                    .as_f64()
                    .unwrap_or(f64::NEG_INFINITY)
                    .max(u.deployed_at.unwrap_or(f64::NEG_INFINITY))
                    .max(
                        ext["memory"]["bond:raidShip"]
                            .as_f64()
                            .unwrap_or(f64::NEG_INFINITY),
                    );
                let ready = u.skill.as_ref().is_some_and(|sk| {
                    let active = sk["active"] == true;
                    let timed = matches!(sk["kind"].as_str(), Some("duration" | "ammo" | "toggle"));
                    sk["noSkill"] != true
                        && ((sk["kind"] != "passive"
                            && sk["charges"].as_f64().unwrap_or(0.0) >= 1.0
                            && !(active && timed))
                            || (active && (sk["kind"] == "passive" || sk["spType"] == "none")))
                });
                if !ready && self.time - since < row.idle.unwrap_or(f64::INFINITY) - super::EPS {
                    continue;
                }
                let keys = &u.range;
                let spec = &u.act().target_spec;
                let board = self.board.as_ref().ok_or("missing raid grid")?;
                let buckets = if ext["combat"]["rangeTiles"] == true {
                    &board.tile_buckets
                } else {
                    &board.buckets
                };
                let mut candidates = Vec::new();
                for k in keys {
                    if let Some(row) = buckets.get(*k) {
                        for &target in row {
                            if !candidates.contains(&target) {
                                candidates.push(target);
                            }
                        }
                    }
                }
                let spec = spec.clone();
                let mut valid = false;
                for target in candidates {
                    let j = self.lookup(target)?;
                    if self.units[j].alive && self.units[j].selectable(&spec)? {
                        valid = true;
                    }
                }
                if valid {
                    continue;
                }
                let mut eligible_ground = false;
                for n in 0..self.enemies.len() {
                    let j = self.lookup(self.enemies[n])?;
                    if !self.units[j].alive {
                        continue;
                    }
                    self.units[j].read_stats()?;
                    let e = &self.units[j];
                    if !e.stealthed() {
                        continue;
                    }
                    let fly = e.flag("levitate")
                        || (!e.flag("groundbind") && (e.act().fly || e.flag("float")));
                    if e.deployed
                        && !e.hidden
                        && !fly
                        && !e.flag("sleep")
                        && !e.flag("untargetable")
                    {
                        if !spec["skipEnemy"].is_null() {
                            return Err("Raid stealth skipEnemy predicate".into());
                        }
                        if e.body_overlaps(&self.spawn_config.defs, &self.units[i].range)? {
                            eligible_ground = true;
                            break;
                        }
                    }
                }
                if eligible_ground {
                    continue;
                }
                for n in 0..self.enemies.len() {
                    let j = self.lookup(self.enemies[n])?;
                    let e = &mut self.units[j];
                    e.read_stats()?;
                    let fly = e.flag("levitate")
                        || (!e.flag("groundbind") && (e.act().fly || e.flag("float")));
                    if fly || !e.active() || e.hidden || e.flag("sleep") || e.flag("untargetable") {
                        continue;
                    }
                    if !spec["skipEnemy"].is_null() {
                        return Err("Raid ground skipEnemy predicate".into());
                    }
                    return Err(format!(
                        "Raid member {id} has ground target {}; needs landing and redeployment",
                        e.id
                    ));
                }
            }
        }
        Ok(())
    }
}
