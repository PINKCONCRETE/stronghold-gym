//! Gravel's S1 uses one independent clock per deployment. The DEF bonus
//! changes in whole-second steps, including after a partial prior deployment.
use super::{Field, Result, SkillState};
use serde_json::json;

pub(crate) const START: &str = "2ea51dab7bbaa6831b2013d5b5dc99e1fb89626813277ab06e2e5dfa5b3784db";
pub(crate) const END: &str = "4db78fbb219273662cd5c50ddec543bb0439b01c66e6460a603b0ea72d79d31b";
pub(super) const TICK: &str = "23d906735387ca91f689b8b6ecfe4323dba79474575a7fb2bcfbf24dc110c02a";
pub(super) const SKILL: &str = "skchr_gravel_1";
pub(super) const KEY: &str = "gravel:shadow";

impl Field {
    pub(super) fn gravel_shadow(&mut self, i: usize, sk: &SkillState) -> Result<()> {
        let bonus = sk["bb"]["def"].as_f64().ok_or("missing shadow bonus")?;
        let duration = sk["bb"]["duration"]
            .as_f64()
            .ok_or("missing shadow duration")?;
        if bonus <= 0. || duration <= 0. {
            return Err("invalid shadow stats".into());
        }
        self.replace(i, KEY, duration, None, json!({"defPct":bonus}))?;
        let u = &mut self.units[i];
        let b = u.buffs.iter_mut().find(|b| b.key == KEY).unwrap();
        b.interval = 1.;
        b.on_tick = Some(TICK.into());
        b.visible = true;
        b.details.as_mut().ok_or("missing shadow metadata")?["tags"] = json!(["skill"]);
        b.data = Some(json!({"bonus":bonus,"elapsed":0}));
        let id = u.id;
        let [x, y] = u.position;
        self.event(json!(["fx","buff",x,y,{"id":id,"kind":"def"}]));
        Ok(())
    }

    pub(super) fn decay_shadow(&mut self, i: usize, j: usize, count: u32) -> Result<()> {
        let u = &mut self.units[i];
        let b = &mut u.buffs[j];
        let d = b.data.as_mut().ok_or("missing shadow state")?;
        let duration = b
            .duration
            .filter(|v| *v > 0.)
            .ok_or("invalid shadow duration")?;
        let bonus = d["bonus"].as_f64().ok_or("missing initial defense")?;
        let elapsed = d["elapsed"].as_f64().ok_or("missing shadow timer")? + f64::from(count);
        d["elapsed"] = json!(elapsed);
        b.mods = json!({"defPct":bonus * (duration-elapsed).max(0.) / duration});
        u.invalidate_stats();
        Ok(())
    }
}
