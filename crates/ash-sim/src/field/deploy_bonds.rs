use super::{Field, Result, Rule, Unit};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

pub(super) const SIRACUSA_END: &str =
    "dedcc7ea2727756215089244eadbe550561f54db3d7700747a4aff523159b164";

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Layers {
    player: String,
    no_stack: bool,
    temporary: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "effect", rename_all = "snake_case", deny_unknown_fields)]
pub(super) enum DeployBond {
    KazWindow {
        player: String,
        duration: f64,
        core: bool,
    },
    GarrisonStart {
        rows: Vec<GarrisonStart>,
    },
    Siracusa {
        layers: Layers,
        members: Vec<u32>,
        six: bool,
        duration: [f64; 2],
        aspd: [f64; 2],
    },
    Kazimierz {
        layers: Layers,
        members: Vec<u32>,
        step: f64,
        cap: [f64; 2],
    },
    RaidRevive {
        members: Vec<u32>,
    },
    RationSp {
        each: f64,
    },
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct GarrisonStart {
    id: u32,
    gid: String,
    bonds: Vec<String>,
    divide: f64,
    atk: f64,
    hp: f64,
    duration: f64,
}

impl Unit {
    fn granted_bonds(&self) -> Option<&Vec<Value>> {
        self.extras.as_ref()?.get("effectiveBonds")?.as_array()
    }
    pub(super) fn has_deploy_bond(&self, id: &str) -> bool {
        match self.granted_bonds() {
            Some(bonds) => bonds.iter().any(|b| b.as_str() == Some(id)),
            None => self.bonds.iter().any(|b| b == id),
        }
    }
    fn shares_deploy_bond(&self, other: &Unit) -> bool {
        match self.granted_bonds() {
            Some(bonds) => bonds
                .iter()
                .filter_map(Value::as_str)
                .any(|b| other.has_deploy_bond(b)),
            None => self.bonds.iter().any(|b| other.has_deploy_bond(b)),
        }
    }
}

impl Field {
    pub(super) fn deploy_bond_layers(&self, l: &Layers, bond: &str) -> Result<f64> {
        if l.no_stack {
            return Ok(0.0);
        }
        let counters = self
            .players
            .iter()
            .find(|p| p.id == l.player)
            .and_then(|p| p.counters.as_ref())
            .ok_or("missing deploying player's bond counters")?;
        let temporary = self
            .lifecycle
            .as_ref()
            .and_then(|v| v["layerState"]["temporary"][&l.player][bond].as_f64())
            .unwrap_or(l.temporary);
        Ok(counters["bonds"][bond]["layers"]
            .as_f64()
            .unwrap_or(0.0)
            .max(0.0)
            + temporary)
    }

    pub(super) fn deploy_bond(
        &mut self,
        target: usize,
        owner: Option<u32>,
        initial: bool,
        rule: &DeployBond,
    ) -> Result<()> {
        let id = self.units[target].id;
        match rule {
            DeployBond::KazWindow {
                player,
                duration,
                core,
            } if self.units[target].kind == "op"
                && self.units[target].owner.as_ref() == Some(player) =>
            {
                let t = &self.units[target];
                let counters = self
                    .players
                    .iter()
                    .find(|p| p.id == *player)
                    .and_then(|p| p.counters.as_ref())
                    .ok_or("missing Kazimierz player")?;
                if *duration > 0.0
                    && (t.has_deploy_bond("kazimierzShip")
                        || (*core
                            && t.has_deploy_bond("maniShip")
                            && counters["bonds"]["maniShip"]["active"] == true))
                {
                    self.lifecycle.as_mut().ok_or("missing battle state")?["kazWindows"][player]
                        [id.to_string()] = json!(self.time + duration);
                }
            }
            DeployBond::GarrisonStart { rows } => {
                for row in rows.iter().filter(|r| r.id == id) {
                    let player = self.units[target]
                        .owner
                        .as_ref()
                        .ok_or("garrison has no owner")?;
                    let counters = self
                        .players
                        .iter()
                        .find(|p| p.id == *player)
                        .and_then(|p| p.counters.as_ref())
                        .ok_or("missing garrison bonds")?;
                    let layers =
                        &mut self.lifecycle.as_mut().ok_or("missing garrison state")?["layerState"];
                    let mut sum = 0.0;
                    for bond in &row.bonds {
                        if counters["bonds"][bond]["active"] == true
                            && !layers["noStack"]
                                .as_array()
                                .is_some_and(|v| v.iter().any(|b| b == bond.as_str()))
                        {
                            sum += counters["bonds"][bond]["layers"]
                                .as_f64()
                                .unwrap_or(0.0)
                                .max(0.0)
                                + layers["temporary"][player][bond].as_f64().unwrap_or(0.0);
                        }
                    }
                    let k = (sum / row.divide).floor();
                    layers["steps"][format!("{id}|{}", row.gid)] = json!(k);
                    let key = format!("gar:{}", row.gid);
                    if k <= 0.0 || row.duration <= 0.0 {
                        self.remove_layer_buff(target, &key)?;
                    } else if self.units[target].alive {
                        self.replace(
                            target,
                            &key,
                            row.duration,
                            None,
                            json!({"atkFlat":row.atk*k,"hpFlat":row.hp*k}),
                        )?;
                    }
                }
            }
            DeployBond::Siracusa {
                layers,
                members,
                six,
                duration,
                aspd,
            } if members.contains(&id) => {
                let l = self.deploy_bond_layers(layers, "siracusaShip")?;
                let dur = duration[0] + duration[1] * l;
                if dur <= 0.0 {
                    return Ok(());
                }
                let alive = self.units[target].alive;
                if alive {
                    self.replace(
                        target,
                        "bond:siracusa",
                        dur,
                        None,
                        json!({"aspd":aspd[0]+aspd[1]*l}),
                    )?;
                }
                if *six {
                    let t = &mut self.units[target];
                    t.extras.as_mut().ok_or("missing Siracusa memory")?["memory"]["siraStealthEnd"] =
                        json!({"$number":"Infinity"});
                    if alive {
                        let first = !t.buffs.iter().any(|b| {
                            b.key == "bond:siracusa:stealth"
                                || b.status.as_deref().unwrap_or(&b.key) == "stealth"
                        });
                        self.replace(target, "bond:siracusa:stealth", dur, None, Value::Null)?;
                        let buff = self.units[target]
                            .buffs
                            .iter_mut()
                            .find(|b| b.key == "bond:siracusa:stealth")
                            .unwrap();
                        buff.status = Some("stealth".into());
                        buff.flags = json!({"stealth":true});
                        buff.on_expire = Some(SIRACUSA_END.into());
                        buff.on_remove = Some(SIRACUSA_END.into());
                        if first {
                            self.event(json!(["status", id, "stealth", 1]));
                        }
                    }
                }
            }
            DeployBond::Kazimierz { layers, .. }
                if self.units[target].kind == "op"
                    && self.units[target].owner.as_ref() == Some(&layers.player) =>
            {
                let deposit = &mut self.lifecycle.as_mut().ok_or("missing battle state")?["kazimierzDeploys"]
                    [&layers.player];
                let count = deposit
                    .as_u64()
                    .ok_or("missing Kazimierz deployment count")?
                    + 1;
                *deposit = json!(count);
                self.apply_kazimierz(rule)?;
            }
            DeployBond::RaidRevive { members } if !initial && members.contains(&id) => {
                let t = &mut self.units[target];
                let extra = t.extras.as_mut().ok_or("missing revive state")?;
                if extra["removedReason"] == "killed"
                    && extra["respawnAt"]
                        .as_f64()
                        .is_some_and(|v| v > self.time + 1e-9)
                {
                    extra["memory"]["raidReviveSeq"] = json!(t.deploy_seq);
                }
            }
            DeployBond::RationSp { each }
                if owner == Some(id) && self.units[target].skill.is_some() =>
            {
                let t = &self.units[target];
                let n = self
                    .allies
                    .iter()
                    .filter(|id| {
                        let i = self.index[id];
                        let other = &self.units[i];
                        i != target
                            && other.kind == "op"
                            && other.owner == t.owner
                            && !other.removed
                            && (initial || other.active())
                            && other.shares_deploy_bond(t)
                    })
                    .count();
                self.gain_sp(target, *each * (1 + n) as f64, "item", false)?;
            }
            _ => {}
        }
        Ok(())
    }

    fn apply_kazimierz(&mut self, rule: &DeployBond) -> Result<()> {
        let DeployBond::Kazimierz {
            layers,
            members,
            step,
            cap,
        } = rule
        else {
            return Err("unexpected Kazimierz reader".into());
        };
        let n = self.lifecycle.as_ref().ok_or("missing battle state")?["kazimierzDeploys"]
            [&layers.player]
            .as_f64()
            .ok_or("missing Kazimierz deploys")?;
        let max = cap[0] + cap[1] * self.deploy_bond_layers(layers, "kazimierzShip")?;
        let bonus = (n * step).min(max).max(0.0);
        if bonus > 0.0 {
            for &id in members {
                let i = self.lookup(id)?;
                self.indefinite_buff(i, "bond:kazimierz", json!({"atkPct":bonus}), true)?;
            }
        }
        Ok(())
    }

    pub(super) fn refresh_kazimierz(&mut self, pid: &str) -> Result<()> {
        let mut rules =
            self.hooks
                .get("deploy")
                .into_iter()
                .flatten()
                .filter_map(|hook| match &hook.rule {
                    Rule::DeployBond(r @ DeployBond::Kazimierz { layers, .. })
                        if layers.player == pid =>
                    {
                        Some(r)
                    }
                    _ => None,
                });
        let rule = rules.next().ok_or("missing Kazimierz reader")?.clone();
        if rules.next().is_some() {
            return Err("ambiguous Kazimierz reader".into());
        }
        self.apply_kazimierz(&rule)
    }
}
