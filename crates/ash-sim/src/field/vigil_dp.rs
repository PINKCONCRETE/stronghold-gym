use super::{Field, Result, SkillState, js_round};
use serde_json::json;

pub(super) const START: &str = "7d251bfd15ef8036d226359b4bf38aca025aa3220d16281061012d234ca20a2e";
pub(super) const TICK: &str = "1fcf159880806490415620ff3d01810b861164e7ae255c82d3932babe0be1560";
pub(super) const END: &str = "4bfbbb6c235c972997d31576c780a847b145f467d222072b15bb49712670f1c3";

// stepOf uses the pinned season's minimum positive interval (0.03) and cost (1).
fn bounded_step(value: f64, minimum: f64) -> f64 {
    if value <= 0.0 || value + 1e-12 >= minimum {
        value
    } else {
        value.max((minimum / 10.0).max(1.0 / 30.0))
    }
}

impl Field {
    pub(super) fn vigil_dp_tick(&mut self, i: usize, skill: &SkillState) -> Result<()> {
        let bb = &skill["bb"];
        let interval = bounded_step(bb["interval"].as_f64().unwrap_or(1.5), 0.03);
        let step = bounded_step(bb["cost"].as_f64().unwrap_or(1.0), 1.0);
        if interval <= 0.0 || step <= 0.0 {
            return Ok(());
        }
        let cap = bb["value"].as_f64().unwrap_or(0.0);
        let memory = &self.units[i].extras.as_ref().unwrap()["memory"];
        let mut acc = memory["vigilAcc"]
            .as_f64()
            .ok_or("missing Vigil skill clock")?
            + self.dt;
        let mut earned = memory["vigilDp"].as_f64().ok_or("missing Vigil skill DP")?;
        for _ in 0..8 {
            if acc < interval - 1e-9 || earned + step > cap + 1e-9 {
                break;
            }
            acc -= interval;
            earned += step;
            self.add_owner_dp(i, step);
        }
        let memory = &mut self.units[i].extras.as_mut().unwrap()["memory"];
        memory["vigilAcc"] = json!(acc);
        memory["vigilDp"] = json!(earned);
        Ok(())
    }

    pub(super) fn vigil_dp_end(
        &mut self,
        i: usize,
        skill: &SkillState,
        duration_expired: bool,
    ) -> Result<()> {
        let u = &self.units[i];
        let id = u.id;
        let xy = u.position.map(|n| js_round(n * 100.0) / 100.0);
        let mut earned = u.extras.as_ref().ok_or("missing Vigil state")?["memory"]["vigilDp"]
            .as_f64()
            .unwrap_or(0.0);
        let rest = skill["bb"]["value"].as_f64().unwrap_or(0.0) - earned;
        if duration_expired && rest > 1e-9 {
            self.add_owner_dp(i, rest);
            earned += rest;
            self.units[i].extras.as_mut().unwrap()["memory"]["vigilDp"] = json!(earned);
        }
        self.event(json!(["fx", "dp", xy[0], xy[1], {"id": id, "n": earned}]));
        Ok(())
    }
}
