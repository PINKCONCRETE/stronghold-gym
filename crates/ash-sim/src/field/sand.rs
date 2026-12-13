use super::{EntityId, Field, Result, Rule, Timer, selection::BodyRect};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub(super) struct SandPulse {
    player: String,
    victim: EntityId,
    generation: u64,
    members: Vec<EntityId>,
    base: f64,
    per: f64,
    cap: Option<f64>,
}

impl Field {
    fn on_sand(&self, i: usize, tiles: &[Value]) -> Result<bool> {
        let unit = &self.units[i];
        let contains =
            |key: i16| key >= 0 && tiles.iter().any(|v| v.as_i64() == Some(i64::from(key)));
        if unit.has_body_rect {
            Ok(BodyRect::from_unit(unit, &self.spawn_config.defs)?
                .keys()
                .any(contains))
        } else {
            Ok(contains(crate::grid::collider_tiles(unit.position)[0]))
        }
    }

    fn still_on_sand(&self, i: usize, pulse: &SandPulse) -> Result<bool> {
        let life = self.lifecycle.as_ref().ok_or("missing battle lifecycle")?;
        if !self.units[i].alive || life["finished"] == true {
            return Ok(false);
        }
        let sand = &life["sargonSand"][&pulse.player];
        let current = sand["tracked"]
            .as_array()
            .ok_or("missing sand occupancy")?
            .iter()
            .any(|row| {
                row[0] == pulse.victim && row[1]["generation"].as_u64() == Some(pulse.generation)
            });
        Ok(current && self.on_sand(i, sand["tiles"].as_array().ok_or("missing sand tiles")?)?)
    }

    pub(super) fn sand_aura_pulse(&mut self, pulse: SandPulse) -> Result<()> {
        let i = self.lookup(pulse.victim)?;
        if !self.still_on_sand(i, &pulse)? {
            return Ok(());
        }
        let life = self.lifecycle.as_ref().unwrap();
        for &id in &pulse.members {
            let u = &self.units[self.lookup(id)?];
            if u.alive
                && u.deployed
                && u.skill_active
                && self.units[i].body_overlaps(&self.spawn_config.defs, &u.range)?
            {
                let player = self
                    .players
                    .iter()
                    .find(|p| p.id == pulse.player)
                    .ok_or("missing sand bond player")?;
                let permanent = player.counters.as_ref().ok_or("missing player counters")?["bonds"]
                    ["sargonShip"]["layers"]
                    .as_f64()
                    .unwrap_or(0.0)
                    .max(0.0);
                let temporary = life["layerState"]["temporary"][&pulse.player]["sargonShip"]
                    .as_f64()
                    .unwrap_or(0.0);
                let no_stack = life["layerState"]["noStack"]
                    .as_array()
                    .is_some_and(|keys| keys.iter().any(|key| key == "sargonShip"));
                let layers = if no_stack { 0.0 } else { permanent + temporary };
                let mut amount = pulse.base + pulse.per * layers;
                if let Some(cap) = pulse.cap.filter(|&cap| cap != 0.0) {
                    amount = amount.min(cap);
                }
                if amount > 0.0 {
                    self.periodic_enemy_arts(i, amount)?;
                    if !self.still_on_sand(i, &pulse)? {
                        return Ok(());
                    }
                }
                break;
            }
        }
        let life = self.lifecycle.as_mut().unwrap();
        let seq = life["schedulerSeq"]
            .as_u64()
            .and_then(|n| n.checked_add(1))
            .ok_or("invalid scheduler sequence")?;
        life["schedulerSeq"] = json!(seq);
        self.timers.push(Timer {
            seq,
            owner: None,
            due: self.time + 1.0,
            count: None,
            interval: 0.0,
            cancelled: false,
            members: None,
            holds_battle: None,
            rule: Rule::SandAuraPulse(pulse),
        });
        Ok(())
    }

    pub(super) fn lay_sand(&mut self, source: usize, player: &str) -> Result<()> {
        let u = &self.units[source];
        if !u.active() || u.removed {
            return Ok(());
        }
        let state =
            &self.lifecycle.as_ref().ok_or("missing field lifecycle")?["sargonSand"][player];
        let sand = state["tiles"].as_array().ok_or("missing Sargon tiles")?;
        let board = self.board.as_ref().ok_or("missing sand grid")?;
        let [r, c] = u.tile;
        let nearest = u
            .range
            .iter()
            .copied()
            .filter(|&k| {
                self.spawn_config.contains([k / 21, k % 21])
                    && usize::try_from(k).ok().is_some_and(|i| {
                        board.layers.get(i).is_some_and(|flags| flags & 1 != 0)
                            && board.obstacles[i] & 1 == 0
                    })
                    && !sand.iter().any(|tile| *tile == k)
            })
            .min_by_key(|&k| {
                let row = k / 21;
                let col = k % 21;
                ((row - r).pow(2) + (col - c).pow(2), row, col)
            });
        if let Some(k) = nearest {
            self.lifecycle.as_mut().unwrap()["sargonSand"][player]["tiles"]
                .as_array_mut()
                .unwrap()
                .push(json!(k));
        }
        self.scan_sand(player)
    }

    pub(super) fn scan_sand(&mut self, player: &str) -> Result<()> {
        let state =
            &self.lifecycle.as_ref().ok_or("missing battle lifecycle")?["sargonSand"][player];
        let tiles = state["tiles"].as_array().ok_or("missing sand tiles")?;
        if tiles.is_empty() {
            return Ok(());
        }
        let tracked = state["tracked"]
            .as_array()
            .ok_or("missing sand occupancy")?;
        let mut departed = Vec::new();
        for &id in &self.enemies {
            let i = self.lookup(id)?;
            if self.units[i].alive && self.on_sand(i, tiles)? {
                return Err(format!(
                    "Sargon sand slow and bind registration for {player}, enemy {id}"
                ));
            }
            if tracked.iter().any(|row| row[0] == id) {
                departed.push(id);
            }
        }
        for row in tracked {
            let id = row[0]
                .as_u64()
                .and_then(|n| u32::try_from(n).ok())
                .ok_or("invalid tracked sand occupant")?;
            if !self.enemies.contains(&id) {
                departed.push(id);
            }
        }
        for id in departed {
            self.lifecycle.as_mut().unwrap()["sargonSand"][player]["tracked"]
                .as_array_mut()
                .unwrap()
                .retain(|row| row[0] != id);
            self.remove_layer_buff(self.lookup(id)?, "bond:sargon:slow")?;
        }
        Ok(())
    }
}
