//! In-battle talents of operators granted at the start of preparation.
use super::{EntityId, Field, Hooks, Result, Rule, Unit, js_round, strike::HitOrigin};
use serde_json::json;

pub(super) const RAGE: &str = "skchr_acrbot_1";
pub(super) const RAGE_START: &str =
    "f27f7277d001f329864734415a3ce43023b54f11fa93eac3e3752a6dee71d900";

impl Unit {
    pub(super) fn acrbot_raging(&self) -> bool {
        self.skill_active && self.skill.as_ref().is_some_and(|s| s["id"] == RAGE)
    }
}

impl Hooks {
    pub(super) fn acrbot_immunity(&self, id: EntityId) -> Result<&[String]> {
        self.get("beforeStatus")
            .into_iter()
            .flatten()
            .find_map(|h| match &h.rule {
                Rule::AcrbotImmunity { statuses } if !h.once && h.owner == Some(id) => {
                    Some(statuses.as_slice())
                }
                _ => None,
            })
            .ok_or_else(|| format!("missing Acrbot status registration for {id}"))
    }
}

impl Field {
    pub(super) fn acrbot_cleanse(&mut self, i: usize) -> Result<()> {
        let u = &self.units[i];
        let id = u.id;
        let blocked = self.hooks.acrbot_immunity(id)?;
        let keys: Vec<_> = u
            .buffs
            .iter()
            .filter_map(|b| b.status.as_ref())
            .filter(|s| blocked.contains(s))
            .cloned()
            .collect();
        if keys.is_empty() {
            return Ok(());
        }
        let [x, y] = u.position;
        for key in keys {
            while let Some(n) = self.units[i].buffs.iter().rposition(|b| b.key == key) {
                let u = &mut self.units[i];
                if u.buffs[n].on_remove.is_some() {
                    return Err(format!("unmapped Acrbot cleanse callback on {key}"));
                }
                let b = u.buffs.remove(n);
                u.invalidate_stats();
                let label = b.status.as_ref().unwrap_or(&b.key);
                if (b.visible || b.status.is_some())
                    && !u
                        .buffs
                        .iter()
                        .any(|other| other.status.as_ref().unwrap_or(&other.key) == label)
                {
                    self.event(json!(["status", id, label, 0]));
                }
            }
        }
        self.event(json!(["fx","cleanse",js_round(x*100.)/100.,js_round(y*100.)/100.,{"id":id}]));
        Ok(())
    }

    // Existing targets keep the attack selector's order. Fill the remaining
    // block slots from the same grid used by alliesInGridOf, across owners.
    pub(super) fn acrbot_targets(&mut self, i: usize, targets: &mut Vec<EntityId>) -> Result<()> {
        let u = &self.units[i];
        let id = u.id;
        let limit = u.attack_target_limit();
        let [x, y] = u.position;
        let mut next = Vec::new();
        for &t in targets.iter() {
            if next.len() == limit {
                break;
            }
            if t != id && self.units[self.lookup(t)?].alive && !next.contains(&t) {
                next.push(t);
            }
        }
        if next.len() < limit {
            let mut allies = self.allies_in_grid(i)?;
            allies.retain(|&j| j != i && !next.contains(&self.units[j].id));
            let distance = |j: usize| {
                let [a, b] = self.units[j].position;
                ((a - x) * (a - x) + (b - y) * (b - y)).sqrt()
            };
            allies.sort_unstable_by(|&a, &b| {
                distance(a)
                    .total_cmp(&distance(b))
                    .then_with(|| self.units[a].id.cmp(&self.units[b].id))
            });
            next.extend(
                allies
                    .into_iter()
                    .take(limit - next.len())
                    .map(|j| self.units[j].id),
            );
        }
        *targets = next;
        Ok(())
    }

    // The tick hook runs after projectile impacts and redeploys. A forced
    // swing consumes the normal cooldown without changing enemy acquisition.
    pub(super) fn acrbot_idle_swing(
        &mut self,
        i: usize,
        observe: &mut impl FnMut(&str, Option<u64>, &Self) -> Result<()>,
    ) -> Result<()> {
        let u = &self.units[i];
        if !u.active()
            || u.hidden
            || u.attack_cd != 0.
            || !u.acrbot_raging()
            || u.stunned()
            || u.flag("disarm")
        {
            return Ok(());
        }
        let mut targets = Vec::new();
        self.acrbot_targets(i, &mut targets)?;
        if !targets.is_empty() {
            self.perform_strike(i, targets, false, observe)?;
        }
        Ok(())
    }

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
