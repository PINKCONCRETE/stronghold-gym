//! 不屈 uses the ground deployment classification and live bond layers at the instant of death.
use super::{EntityId, Field, Result, js_round};
use serde::{Deserialize, Serialize};
use serde_json::json;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub(super) struct Seat {
    pid: String,
    ops: Vec<EntityId>,
    ground: Vec<EntityId>,
    tier: u32,
    base: f64,
    per: f64,
    sp: f64,
    temporary: f64,
}
impl Field {
    pub(super) fn spend_free_deploy(&mut self, i: usize) -> Result<()> {
        let e = self.units[i]
            .extras
            .as_mut()
            .ok_or("missing deployment memory")?;
        if e["memory"]["indomFreeDeploy"] == true {
            e["memory"]["indomFreeDeploy"] = json!(false);
        }
        Ok(())
    }
    pub(super) fn indom_death(
        &mut self,
        i: usize,
        seats: &[Seat],
        observe: &mut dyn FnMut(&str, Option<u64>, &Self) -> Result<()>,
    ) -> Result<()> {
        let u = &self.units[i];
        let e = u.extras.as_ref().ok_or("missing death memory")?;
        let reason = e["removedReason"].as_str();
        if !matches!(reason, Some("killed" | "retreat" | "merchant")) || u.kind != "op" {
            return Ok(());
        }
        let id = u.id;
        let seat = seats
            .iter()
            .find(|s| Some(&s.pid) == u.owner.as_ref() && s.ground.contains(&id));
        let banked = e["memory"]["indomFreeDeploy"] == true;
        if seat.is_none() && !banked {
            return Ok(());
        }
        if let Some(s) = seat.filter(|s| reason == Some("killed") && s.tier >= 2 && s.sp > 0.) {
            for &op in &s.ops {
                let j = self.lookup(op)?;
                if self.units[j].active() && self.units[j].skill.is_some() {
                    self.gain_sp(j, s.sp, "bond", false)?;
                }
            }
        }
        let u = &self.units[i];
        if u.alive
            || u.removed
            || u.extras.as_ref().unwrap()["memory"]["indomShip"].as_f64() == Some(self.time)
        {
            return Ok(());
        }
        if !banked {
            let s = seat.ok_or("missing indomitable owner")?;
            let p = self
                .players
                .iter()
                .find(|p| p.id == s.pid)
                .ok_or("missing indomitable player")?;
            let n = p
                .counters
                .as_ref()
                .ok_or("missing indomitable bond state")?["bonds"]["indomShip"]["layers"]
                .as_f64()
                .unwrap_or(0.);
            if self.draw() >= (s.base + s.per * (n + s.temporary).max(0.)).clamp(0., 1.) {
                return Ok(());
            }
        }
        let u = &mut self.units[i];
        u.extras.as_mut().unwrap()["memory"]["indomShip"] = json!(self.time);
        let tile = u.rest_tile()?;
        let home = u
            .deployment
            .as_ref()
            .ok_or("missing free redeployment home")?
            .home;
        if self.occupied_by_other(tile, id)? {
            return Ok(());
        }
        if tile != home {
            for a in &self.units {
                if a.id != id && a.down() && a.rest_tile()? == tile {
                    return Ok(());
                }
            }
        }
        self.units[i].read_stats()?;
        self.deploy_operator(i, tile, None, false, observe)?;
        if self.units[i].active() {
            let [x, y] = self.units[i].position;
            self.event(json!(["fx","revive",js_round(x*100.)/100.,js_round(y*100.)/100.,{"id":id,"src":"bond:indomShip","key":"redeploy"}]));
        }
        Ok(())
    }
}
