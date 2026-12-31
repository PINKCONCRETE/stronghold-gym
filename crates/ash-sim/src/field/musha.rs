//! Musha receives its own flat heal before the target's injury handlers.
use super::{Field, Result, Rule, SkillState, js_round};
use serde_json::json;

pub(crate) const START: &str = "d4904749d1c6b11e6c82815a195cfebf94f7f027b1bc2a9f1e72e3a34669c340";
pub(super) const SKILL: &str = "skchr_utage_2";

impl Field {
    pub(super) fn utage_breach(&mut self, i: usize, sk: &SkillState) -> Result<()> {
        let hp = self.units[i].hp;
        let amount = hp
            * sk["bb"]["hp_ratio"]
                .as_f64()
                .ok_or("missing breach HP cost")?;
        if amount > 0. && hp - amount >= 1. {
            self.self_loss_amount(i, amount)?;
        }
        let u = &self.units[i];
        let [x, y] = u.position;
        self.event(json!(["fx","aoe",js_round(x*100.)/100.,js_round(y*100.)/100.,{"radius":1,"id":u.id,"skill":"breach"}]));
        Ok(())
    }

    pub(super) fn serious_mode(&mut self, i: usize, max: f64, threshold: f64) -> Result<()> {
        const KEY: &str = "utage:serious";
        let u = &mut self.units[i];
        if !u.active() {
            return Ok(());
        }
        u.read_stats()?;
        let hp = u.hp / u.cached_max.ok_or("missing max HP for Serious Mode")?;
        let aspd = max * ((1. - hp) / (1. - threshold)).clamp(0., 1.);
        if let Some(buff) = u.buffs.iter().find(|b| b.key == KEY) {
            let before = buff
                .data
                .as_ref()
                .and_then(|d| d["v"].as_f64())
                .ok_or("missing Serious Mode strength")?;
            if (before - aspd).abs() < 0.5 {
                return Ok(());
            }
        }
        if aspd < 0.5 {
            return self.remove_layer_buff(i, KEY);
        }
        self.indefinite_buff(i, KEY, json!({"aspd":aspd}), false)?;
        let b = self.units[i]
            .buffs
            .iter_mut()
            .find(|b| b.key == KEY)
            .ok_or("missing Serious Mode buff")?;
        b.data = Some(json!({"v":aspd}));
        b.details.as_mut().ok_or("missing Serious Mode details")?["tags"] = json!(["talent"]);
        Ok(())
    }

    pub(super) fn musha_output(&mut self, i: usize) -> Result<()> {
        for n in 0..self.hooks.get("damageOutput").map_or(0, Vec::len) {
            let h = &self.hooks["damageOutput"][n];
            if h.owner == Some(self.units[i].id)
                && self.units[i].alive
                && let Rule::MushaRecovery { amount } = h.rule
            {
                self.apply_heal(i, i, amount, false, true)?;
            }
        }
        Ok(())
    }
}
