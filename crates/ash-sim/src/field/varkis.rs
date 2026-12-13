//! 摆渡人 S2. Healing is once per attack time, even when multiple blocked targets are struck.
use super::{Field, Result, js_round};
use serde_json::{Value, json};

pub(super) const START: &str = "0ec31dc61b4714b21c75a33612b47643115c215b5f350022ff6f85cd9bd9fcf9";
pub(super) const END: &str = "39b50aad4b7f52ae91c11201669fc9b172c6ac65f7ae5645b6131c543b59dca3";
pub(super) const HIT: &str = "ac9c55015b2a677bffd05c880efb34046a0b572f7a61ce25a15f65eb6409ea05";
pub(super) const REMOVE: &str = "8166e4183a6fdbef0007220863c6569f30ef46057423976bf378be7568b53ce9";
pub(super) const DECAY: &str = "e71d341c5d597a0d10509635b73f10348b365d884e6bb6881963524a32e1c59e";
pub(super) const LIVE_DECAY: &str =
    "84f5341fe7aa32245ce749ff362b848823f913b58d0a94af11e39cfd698e729c";
const KEY: &str = "varkis:barrier";
impl Field {
    pub(super) fn set_varkis_decay(&mut self, i: usize, rate: Option<f64>) -> Result<()> {
        let u = &mut self.units[i];
        let mem = &mut u.extras.as_mut().ok_or("missing barrier owner")?["memory"];
        mem["varkisDecay"] = json!(rate.is_some());
        if let Some(rate) = rate {
            mem["varkisRate"] = json!(rate);
        }
        if let Some(b) = u.buffs.iter_mut().find(|b| b.key == KEY) {
            b.on_tick = rate.map(|_| DECAY.to_string());
        }
        Ok(())
    }
    pub(super) fn barrier_fx(&mut self, i: usize, name: &str) {
        let u = &self.units[i];
        let [x, y] = u.position;
        self.event(json!(["fx",name,js_round(x*100.)/100.,js_round(y*100.)/100.,{"id":u.id,"skill":"varkis:shield"}]));
    }
    pub(super) fn varkis_hit(&mut self, i: usize) -> Result<()> {
        let u = &mut self.units[i];
        let mem = &mut u.extras.as_mut().ok_or("missing barrier owner")?["memory"];
        if mem["varkisHealT"].as_f64() == Some(self.time) {
            return Ok(());
        }
        mem["varkisHealT"] = json!(self.time);
        let bb = &u.skill.as_ref().ok_or("missing barrier skill")?["bb"];
        let ratio = bb["attack@hp_ratio"].as_f64().unwrap_or(0.);
        let cap_ratio = bb["max_hp_ratio"]
            .as_f64()
            .filter(|r| *r > 0.)
            .unwrap_or(1.);
        u.read_stats()?;
        let max = u.cached_max.ok_or("missing barrier owner HP")?;
        let heal = max * ratio;
        let room = (max - u.hp).max(0.);
        self.apply_direct_heal(i, i, heal)?;
        let excess = heal - room;
        if excess <= 0. {
            return Ok(());
        }
        let u = &mut self.units[i];
        u.read_stats()?;
        let cap = u.cached_max.ok_or("missing shield maximum")? * cap_ratio;
        if let Some(b) = u.buffs.iter_mut().find(|b| b.key == KEY) {
            let d = b.details.as_mut().ok_or("missing barrier capacity")?;
            d["shield"] =
                json!(cap.min(d["shield"].as_f64().ok_or("missing barrier HP")? + excess));
            return Ok(());
        }
        let decay = u.extras.as_ref().unwrap()["memory"]["varkisDecay"] == true;
        self.indefinite_buff(i, KEY, Value::Null, false)?;
        let b = self.units[i]
            .buffs
            .iter_mut()
            .find(|b| b.key == KEY)
            .unwrap();
        b.details.as_mut().ok_or("missing shield details")?["shield"] = json!(cap.min(excess));
        b.on_remove = Some(REMOVE.into());
        b.on_tick = decay.then(|| LIVE_DECAY.into());
        self.barrier_fx(i, "varkisShield");
        Ok(())
    }
    pub(super) fn decay_barrier(&mut self, i: usize, seq: u64) -> Result<()> {
        let u = &mut self.units[i];
        let mem = &u.extras.as_ref().ok_or("missing barrier owner")?["memory"];
        let rate = mem["varkisRate"].as_f64().unwrap_or(0.);
        if mem["varkisDecay"] != true || rate <= 0. {
            return Ok(());
        }
        let Some(j) = u.buffs.iter().position(|b| b.seq == seq) else {
            return Ok(());
        };
        let details = u.buffs[j]
            .details
            .as_mut()
            .ok_or("missing barrier capacity")?;
        let hp = details["shield"].as_f64().ok_or("missing barrier HP")? - rate * self.dt;
        if hp > 1e-6 {
            details["shield"] = json!(hp);
        } else {
            u.buffs.remove(j);
            u.invalidate_stats();
            self.barrier_fx(i, "varkisShieldEnd");
        }
        Ok(())
    }
}
