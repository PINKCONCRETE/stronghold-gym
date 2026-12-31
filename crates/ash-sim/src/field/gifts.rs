//! In-battle talents of operators granted at the start of preparation.
use super::{Field, Result, strike::HitOrigin};

impl Field {
    pub(super) fn pithst_elements(
        &mut self,
        i: usize,
        j: usize,
        normal: f64,
        elite: f64,
    ) -> Result<()> {
        let t = &self.units[j];
        if t.side != "enemy" || t.hp <= 0. || !t.alive {
            return Ok(());
        }
        let special = t.leader
            || self
                .spawn_config
                .defs
                .get(&t.def_id)
                .is_some_and(|d| matches!(d["rank"].as_str(), Some("ELITE" | "BOSS")));
        let u = &mut self.units[i];
        u.read_stats()?;
        let raw = u.attack()? * if special { elite } else { normal };
        for el in ["neural", "burn", "apoptosis"] {
            // Each hit can lock further gauges, or kill the target.
            self.element_hit(i, j, el, raw)?;
        }
        Ok(())
    }

    pub(super) fn acrbot_explosion(
        &mut self,
        i: usize,
        scale: f64,
        radius: f64,
        stun: f64,
        observe: &mut impl FnMut(&str, Option<u64>, &Self) -> Result<()>,
    ) -> Result<()> {
        let u = &mut self.units[i];
        u.read_stats()?;
        let amount = u.attack()? * scale;
        let pos = u.position;
        for j in self.foes_in_center_radius(pos, radius)? {
            self.hit_damage(i, j, "arts", amount, HitOrigin::Addition, observe)?;
            if stun > 0. && self.units[j].alive {
                self.enemy_status(Some(i), j, "stun", stun, false)?;
            }
        }
        Ok(())
    }
}
