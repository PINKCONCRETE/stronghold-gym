//! 灵巧. One polling clock per battle, one union of recipients per owner.
use super::{EntityId, Field, Hook, Result, Rule};
use crate::raw_field::FieldCatalog;
use serde_json::json;

// Format 5 identifies the same callbacks at start/poll and at deploy/death.
pub(crate) const POLL: &str = "f3e915eeba3e2d39ca9c4feb9f6db3cfe8cad0a0e233f49ce0a77636c279ce86";
pub(crate) const CHANGE: &str = "281d87f0a6bc55c9e8461e158e034c6c5df6a05857fa4a6b6bbd988bc9b413a2";
pub(crate) const SWIFT_END: &str =
    "69bf1d63039ac8fa9c3109cdf28022aa5e6d61a1c4e8591b22e26b98974248af";
pub(crate) const INTERVAL: f64 = 0.25;
const KEY: &str = "bond:skillfulShip";
const CROSS: &[[i32; 2]] = &[[1, 0], [-1, 0], [0, 1], [0, -1]];
const WIDE: &[[i32; 2]] = &[
    [1, -1],
    [1, 0],
    [1, 1],
    [0, -1],
    [0, 1],
    [-1, -1],
    [-1, 0],
    [-1, 1],
];

#[derive(Debug)]
pub(super) struct Aura {
    player: usize,
    sources: Vec<EntityId>,
    speed: f64,
    offsets: &'static [[i32; 2]],
    recipients: Vec<EntityId>,
    scratch: Vec<EntityId>,
}

impl Hook {
    pub(super) fn skillful_change(&self) -> bool {
        !self.once
            && self.owner.is_none()
            && matches!(&self.rule, Rule::Unknown { symbol } if symbol == CHANGE)
    }
}

impl Field {
    pub(super) fn bind_skillful(&mut self) -> Result<()> {
        if !self
            .hooks
            .get("battleStart")
            .into_iter()
            .flatten()
            .any(|h| matches!(&h.rule, Rule::Unknown { symbol } if symbol == POLL))
        {
            return Ok(());
        }
        for (player, p) in self.players.iter().enumerate() {
            if !p
                .counters
                .as_ref()
                .is_some_and(|c| c["bonds"]["skillfulShip"]["active"] == true)
            {
                continue;
            }
            let mut sources = Vec::new();
            for &id in &self.allies {
                let u = &self.units[self.lookup(id)?];
                if u.kind == "op"
                    && u.owner.as_ref() == Some(&p.id)
                    && u.bonds.iter().any(|k| k == "skillfulShip")
                {
                    sources.push(id);
                }
            }
            let (speed, offsets) = self.skillful_values(&p.id)?;
            self.skillful.push(Aura {
                player,
                sources,
                speed,
                offsets,
                recipients: Vec::new(),
                scratch: Vec::new(),
            });
        }
        if self.skillful.is_empty() {
            return Err("skillful aura without active owner".into());
        }
        Ok(())
    }

    fn skillful_values(&self, pid: &str) -> Result<(f64, &'static [[i32; 2]])> {
        let bb = FieldCatalog::pinned()?.addon_params("skillfulShip")?;
        let layers = self.addon_layers(pid, "skillfulShip")?;
        let speed = bb["base_attack_speed"]
            .as_f64()
            .ok_or("missing aura base")?
            + bb["attack_speed_per_stack"]
                .as_f64()
                .ok_or("missing aura step")?
                * layers;
        let wide = layers >= bb["power_bond_stack_cnt"].as_f64().unwrap_or(f64::INFINITY);
        Ok((speed, if wide { WIDE } else { CROSS }))
    }

    // A layer change is visible to the aura only when the deferred passive refresh fires.
    pub(super) fn update_skillful_layers(&mut self, pid: &str) -> Result<()> {
        let n = self
            .skillful
            .iter()
            .position(|a| self.players[a.player].id == pid)
            .ok_or("unbound skillful layer refresh")?;
        let (speed, offsets) = self.skillful_values(pid)?;
        self.skillful[n].speed = speed;
        self.skillful[n].offsets = offsets;
        self.refresh_aura(n)
    }

    pub(super) fn refresh_skillful(&mut self, changed: Option<usize>) -> Result<()> {
        if self.skillful.is_empty() {
            return Err("unbound skillful callback".into());
        }
        for n in 0..self.skillful.len() {
            if let Some(i) = changed {
                let u = &self.units[i];
                let pid = &self.players[self.skillful[n].player].id;
                if u.kind != "op" || u.owner.as_ref() != Some(pid) {
                    continue;
                }
            }
            self.refresh_aura(n)?;
        }
        Ok(())
    }

    fn refresh_aura(&mut self, n: usize) -> Result<()> {
        // Preserve insertion order: a newly covered unit consumes a buff sequence number.
        let mut next = std::mem::take(&mut self.skillful[n].scratch);
        next.clear();
        let aura = &self.skillful[n];
        let board = self.board.as_ref().ok_or("missing skillful occupancy")?;
        let speed = aura.speed;
        for &id in &aura.sources {
            let u = &self.units[self.lookup(id)?];
            let [r, c] = if u.active() {
                if !next.contains(&id) {
                    next.push(id);
                }
                u.tile
            } else if u.down()
                && u.extras
                    .as_ref()
                    .is_some_and(|e| e["removedReason"] == "killed")
            {
                u.rest_tile()?
            } else {
                continue;
            };
            for &[dr, dc] in aura.offsets {
                let k = ((r + dr) * 21 + c + dc) as usize;
                let Some(&Some(other)) = board.occupants.get(k) else {
                    continue;
                };
                let v = &self.units[self.lookup(other)?];
                if v.kind == "op" && v.owner == u.owner && v.active() && !next.contains(&other) {
                    next.push(other);
                }
            }
        }
        let old = std::mem::take(&mut self.skillful[n].recipients);
        for &id in &old {
            if !next.contains(&id) {
                self.remove_layer_buff(self.lookup(id)?, KEY)?;
            }
        }
        for &id in &next {
            let i = self.lookup(id)?;
            let u = &mut self.units[i];
            if let Some(k) = u.buffs.iter().position(|b| b.key == KEY) {
                if u.buffs[k].mods["aspd"].as_f64() != Some(speed) {
                    u.buffs[k].mods = json!({"aspd":speed});
                    u.invalidate_stats();
                }
            } else {
                self.indefinite_buff(i, KEY, json!({"aspd":speed}), false)?;
            }
        }
        self.skillful[n].scratch = old;
        self.skillful[n].recipients = next;
        Ok(())
    }
}
