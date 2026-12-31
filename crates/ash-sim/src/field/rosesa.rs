//! Rosesa S2 moves part of each physical/arts hit into a separate HP loss.
//! The debt is based on post-injury damage. It must not trigger another
//! mitigation pass, give damage SP, or vanish when the medic leaves.
use super::{EntityId, Field, Result, js_round};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

pub(crate) const START: &str = "253e9fe84aa2c0cf1ee417562f3199e45d995d1c1f546b235ee54e46c5dffc98";
pub(super) const TICK: &str = "2bbc95d662eef0d754860b28fe8dd93b8acc00921d6a4b7f680a0178646f9885";
pub(super) const SKILL: &str = "skchr_rosesa_2";

#[derive(Debug, Clone, Copy, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Ward {
    pub scale: f64,
    duration: f64,
    interval: f64,
}

impl Field {
    pub(super) fn herbalist_aura(&mut self, i: usize, multiplier: f64) -> Result<()> {
        if !self.units[i].active() {
            return Ok(());
        }
        let key = format!("rosesa:heal:{}", self.units[i].id);
        for j in self.allies_in_grid(i)? {
            if self.units[j].kind == "op" {
                self.replace(j, &key, 0.25, None, json!({"healingTakenMul":multiplier}))?;
            }
        }
        Ok(())
    }

    pub(super) fn ward_covers(&self, owner: Option<EntityId>, target: usize) -> Result<bool> {
        let i = self.lookup(owner.ok_or("missing Rosesa ward owner")?)?;
        let medic = &self.units[i];
        let t = &self.units[target];
        Ok(medic.alive
            && medic.skill_active
            && t.side == "ally"
            && t.kind == "op"
            && medic.range.contains(&(t.tile[0] * 21 + t.tile[1])))
    }

    pub(super) fn defer_injury(
        &mut self,
        source: Option<usize>,
        target: usize,
        amount: f64,
        wards: &[Ward],
    ) -> Result<()> {
        if amount <= 0. || !self.units[target].alive {
            return Ok(());
        }
        let enemy =
            source.and_then(|i| (self.units[i].side == "enemy").then_some(self.units[i].id));
        for w in wards {
            let total = amount * (1. - w.scale) / w.scale.max(1e-6);
            let per = total / js_round(w.duration / w.interval).max(1.);
            if self.units[target]
                .buffs
                .iter()
                .filter(|b| b.key == "rosesa:dot")
                .count()
                >= 1000
            {
                return Err("Rosesa independent stack cap".into());
            }
            let mut b = self.make_field_buff("rosesa:dot", w.duration + 1e-6, None, Value::Null)?;
            let d = b.details.as_mut().ok_or("missing ward metadata")?;
            d["maxStacks"] = json!(1000);
            d["refresh"] = json!("independent");
            b.data = Some(json!({"per":per,"credit":enemy}));
            b.interval = w.interval;
            b.on_tick = Some(TICK.into());
            self.units[target].buffs.push(b);
            self.units[target].invalidate_stats();
        }
        Ok(())
    }
}
