//! Terrain encountered on the obstacle stages. Only the pinned stage definitions
//! supply the parameters. The contact clock is part of the unit's exported memory.
use super::{EPS, Field, Result};
use serde::Deserialize;
use serde_json::{Value, json};

pub(super) const INFECTION_TICK: &str =
    "39fd1bf0dc52b679ec2008cb826425e9989ad0f2fa19635c41c18f93bedad349";
const INFECTION: &str = "terrain:infection";
const MIRE: &str = "terrain:mire";
const GRASS: &str = "terrain:duelGrass";
const SPEEDUP: &str = "terrain:speedup";

#[derive(Debug, Clone, Copy, Default, Deserialize)]
#[serde(rename_all = "camelCase")]
pub(crate) struct Parameters {
    mire: Option<Mire>,
    infection: Option<Infection>,
    duel_grass: Option<Grass>,
    speedup: Option<Speedup>,
}

#[derive(Debug, Clone, Copy, Deserialize)]
struct Speedup {
    attack_speed: f64,
    move_speed: f64,
}

#[derive(Debug, Clone, Copy, Deserialize)]
#[serde(rename_all = "camelCase")]
struct Mire {
    interval_sec: f64,
    aspd_per_stack: f64,
    move_mul_per_stack: f64,
    max_stacks: u64,
    heavy_weight: f64,
    cleared_on_leave: bool,
}

#[derive(Debug, Clone, Copy, Deserialize)]
struct Infection {
    damage: f64,
    atk: f64,
    attack_speed: f64,
    duration: f64,
}

#[derive(Debug, Clone, Copy, Deserialize)]
#[serde(rename_all = "camelCase")]
struct Grass {
    cleared_on_leave: bool,
    enemy_stealth_restore_sec: f64,
}

impl Parameters {
    pub(super) fn has_mire(&self) -> bool {
        self.mire
            .is_some_and(|v| v.cleared_on_leave && v.interval_sec > 0. && v.max_stacks > 0)
    }
}

fn aspd(v: f64) -> f64 {
    if v.abs() < 1. { v * 100. } else { v }
}

impl Field {
    pub(super) fn apply_tile_contact(&mut self, i: usize, code: u8) -> Result<()> {
        let old = self.units[i].terrain_mem.terrain;
        if old != Some(code.into()) {
            match old {
                Some(0 | 4 | 5) => {} // Infection and speedup persist after leaving.
                Some(1) => self.remove_layer_buff(i, MIRE)?,
                Some(6) => self.remove_layer_buff(i, GRASS)?,
                _ => return Err(format!("unsupported terrain transition {old:?} -> {code}")),
            }
            self.units[i].terrain_mem.enter(code);
            let mem = &mut self.units[i]
                .extras
                .as_mut()
                .ok_or("missing terrain memory")?["memory"];
            mem["terrainSince"] = json!(self.time);
            mem["mireStacks"] = json!(0);
            mem["mireTriggers"] = json!(0);
        }
        match code {
            0 => Ok(()),
            1 if self.obstacle_terrain.has_mire() => self.tick_mire(i),
            4 => self.touch_infection(i),
            5 => self.touch_speedup(i),
            6 => {
                let grass = self
                    .obstacle_terrain
                    .duel_grass
                    .filter(|v| v.cleared_on_leave)
                    .ok_or("missing duel grass rules")?;
                self.indefinite_buff(i, GRASS, Value::Null, false)?;
                let b = self.units[i]
                    .buffs
                    .iter_mut()
                    .find(|b| b.key == GRASS)
                    .unwrap();
                b.flags = json!({"stealth":true});
                b.data = Some(json!({"stealthRestore":grass.enemy_stealth_restore_sec}));
                Ok(())
            }
            _ => Err(format!(
                "terrain effect {code} on entity {}",
                self.units[i].id
            )),
        }
    }

    fn touch_speedup(&mut self, i: usize) -> Result<()> {
        let u = &self.units[i];
        if u.buffs.iter().any(|b| b.key == SPEEDUP) {
            return Ok(());
        }
        let info = self
            .obstacle_terrain
            .speedup
            .ok_or("missing speedup rules")?;
        let mods = if u.side == "enemy" {
            json!({"moveMul":info.move_speed})
        } else {
            let profession = u.deployment.as_ref().and_then(|d| d.profession.as_deref());
            if !matches!(
                profession,
                Some(
                    "PIONEER"
                        | "WARRIOR"
                        | "TANK"
                        | "SNIPER"
                        | "CASTER"
                        | "MEDIC"
                        | "SUPPORT"
                        | "SPECIAL"
                        | "TOKEN"
                )
            ) {
                if profession.is_none() {
                    return Err(format!("missing speedup profession on {}", u.def_id));
                }
                return Ok(());
            }
            json!({"aspd":aspd(info.attack_speed)})
        };
        self.indefinite_buff(i, SPEEDUP, mods, false)
    }

    fn tick_mire(&mut self, i: usize) -> Result<()> {
        let m = self.obstacle_terrain.mire.ok_or("missing mire rules")?;
        let u = &mut self.units[i];
        let extras = u.extras.as_mut().ok_or("missing mire memory")?;
        let mem = &extras["memory"];
        let entered = mem["terrainSince"]
            .as_f64()
            .ok_or("missing mire entry time")?;
        let triggers = mem["mireTriggers"]
            .as_u64()
            .ok_or("missing mire trigger count")?;
        let due = 1 + ((self.time - entered + EPS) / m.interval_sec).floor() as u64;
        if due <= triggers {
            return Ok(());
        }
        let enemy = u.side == "enemy";
        let heavy = enemy
            && extras
                .stat("massLevel")
                .ok_or("missing mire enemy weight")?
                >= m.heavy_weight;
        let old = mem["mireStacks"].as_u64().ok_or("missing mire stacks")?;
        let stacks = (old + (due - triggers) * if heavy { 2 } else { 1 }).min(m.max_stacks);
        extras["memory"]["mireTriggers"] = json!(due);
        if stacks == old {
            return Ok(());
        }
        extras["memory"]["mireStacks"] = json!(stacks);
        let n = stacks as f64;
        let mut mods = json!({"aspd":aspd(m.aspd_per_stack)*n});
        if enemy {
            mods["moveMul"] = json!((1. + m.move_mul_per_stack * n).max(0.));
        }
        self.indefinite_buff(i, MIRE, mods, false)
    }

    fn touch_infection(&mut self, i: usize) -> Result<()> {
        let p = self
            .obstacle_terrain
            .infection
            .filter(|p| p.duration > 0.)
            .ok_or("missing infection rules")?;
        // Contact only refreshes the expiry. Replacing the buff would reset the pulse clock.
        if let Some(b) = self.units[i].buffs.iter_mut().find(|b| b.key == INFECTION) {
            if b.time_left.is_some_and(|left| left < p.duration) {
                b.time_left = Some(p.duration);
            }
            return Ok(());
        }
        let mut b = self.make_field_buff(
            INFECTION,
            p.duration,
            None,
            json!({"atkPct":p.atk,"aspd":aspd(p.attack_speed)}),
        )?;
        b.interval = 1.;
        b.on_tick = Some(INFECTION_TICK.into());
        self.units[i].buffs.push(b);
        self.units[i].invalidate_stats();
        Ok(())
    }

    pub(super) fn infection_tick(&mut self, i: usize) -> Result<()> {
        let p = self
            .obstacle_terrain
            .infection
            .ok_or("missing infection pulse parameters")?;
        if p.damage > 0. && self.units[i].alive {
            self.infection_damage(i, p.damage)?;
        }
        Ok(())
    }
}
