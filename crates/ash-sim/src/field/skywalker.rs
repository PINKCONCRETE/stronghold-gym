//! Versioned airborne attacks. Target limits apply after the normal enemy ordering.
use super::{EntityId, Field, Result, Unit};
pub(crate) const START: &str = "b2e0901e8c47748f603c88ae2724e5b1de2733b778a5e8e9562a3072b9f891e4";
pub(crate) const END: &str = "18b08783a59739ebc53ab3b05e25b71c3878da39675886281ade7edb5ee0c0e0";
pub(crate) const HIT: &str = "daaec838c25907abe95370ded7ed6e2f306a24cdda903322cfad6ae9dbcfb769";
pub(super) const SKILL: &str = "skchr_ctrail_2";

impl Unit {
    pub(super) fn is_flying(&self) -> bool {
        self.flag("levitate")
            || (!self.flag("groundbind") && (self.act().fly || self.flag("float")))
    }

    pub(super) fn ground_enemy(&self) -> bool {
        self.side == "enemy" && !self.is_flying()
    }
}

impl Field {
    pub(super) fn airborne_targets(&mut self, i: usize, targets: &mut Vec<EntityId>) -> Result<()> {
        let sk = self.units[i]
            .skill
            .as_ref()
            .ok_or("missing airborne skill")?;
        if sk["id"] != SKILL || sk["active"] != true {
            return Err("unexpected airborne target selection".into());
        }
        let bb = &sk["bb"];
        let limit = bb["attack@max_target"]
            .as_u64()
            .ok_or("missing airborne attack limit")? as usize;
        let mut ground = bb["attack@max_walk_target"]
            .as_u64()
            .ok_or("missing ground attack limit")?;
        let mut chosen = Vec::new();
        for id in self.ranked_targets(i, false)? {
            if chosen.len() >= limit {
                break;
            }
            if !self.units[self.lookup(id)?].is_flying() {
                if ground == 0 {
                    continue;
                }
                ground -= 1;
            }
            chosen.push(id);
        }
        if !chosen.is_empty() {
            *targets = chosen;
        }
        Ok(())
    }
    pub(super) fn airborne_hit(&mut self, i: usize, j: usize) -> Result<()> {
        if self.units[j].alive && self.units[j].is_flying() {
            let duration = self.units[i]
                .skill
                .as_ref()
                .ok_or("missing airborne skill")?["bb"]["attack@sluggish"]
                .as_f64()
                .ok_or("missing airborne slow duration")?;
            self.enemy_status(Some(i), j, "sluggish", duration, false)?;
        }
        Ok(())
    }
}
