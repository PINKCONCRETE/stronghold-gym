//! Bubble's passive observes injury before her active counter. Only the
//! passive has the normal target-selection constraints.
use super::{Field, Result, js_round, strike::HitOrigin};
use serde_json::json;

pub(crate) const START: &str = "a2e1da1181a4a586476b6c029d2695e633e94b725c15f4349b3cc6407aefb31e";
pub(crate) const END: &str = "c65547f4a85c83e8f79a50428bc3380f8ddb712d5274694c02cfb41e78d56aec";
pub(crate) const SPIKE: &str = "dd8fe08e70faa7eaceb8fdc9df7809ad0c80618bf6c4e5d01e51f7ff7c0d9848";
pub(super) const COUNTER: &str = "09dc37bfc6ab2692fc9e1cda0cd64eaa603b5af2ef8264a87fd3c60213623bf6";
pub(super) const SKILL: &str = "skchr_bubble_2";

impl Field {
    pub(super) fn start_counter(&mut self, i: usize) -> Result<()> {
        self.indefinite_buff(i, "bubble:counter", serde_json::Value::Null, false)?;
        let b = self.units[i]
            .buffs
            .iter_mut()
            .find(|b| b.key == "bubble:counter")
            .ok_or("missing counter")?;
        let details = b.details.as_mut().ok_or("missing counter metadata")?;
        details["tags"] = json!(["skill"]);
        details["observeInjury"] = json!({"$callback":COUNTER});
        Ok(())
    }
    pub(super) fn bubble_injury(
        &mut self,
        i: usize,
        source: Option<usize>,
        counter: bool,
        observe: &mut impl FnMut(&str, Option<u64>, &Self) -> Result<()>,
    ) -> Result<()> {
        let Some(j) = source.filter(|&j| self.units[j].side == "enemy") else {
            return Ok(());
        };
        if !self.units[i].alive {
            return Ok(());
        }
        let id = self.units[i].id;
        if !counter {
            let profile = self.units[i].act().target_spec.clone();
            if self.units[j].selectable(&profile)? {
                let t = &self.operator_captures(i)?["talent"];
                let duration = t["duration"].as_f64().ok_or("missing spike duration")?;
                let key = "bubble:spike";
                if let Some(b) = self.units[j].buffs.iter_mut().find(|b| b.key == key) {
                    self.next_buff_seq = self
                        .next_buff_seq
                        .checked_add(1)
                        .ok_or("buff sequence overflow")?;
                    b.duration = b.duration.map(|d| d.max(duration));
                    b.time_left = b.time_left.map(|d| d.max(duration));
                    self.units[j].invalidate_stats();
                } else {
                    self.replace(j, key, duration, Some(id), json!({"atkPct":t["atk"]}))?;
                    let b = self.units[j]
                        .buffs
                        .iter_mut()
                        .find(|b| b.key == key)
                        .ok_or("missing spike")?;
                    b.details = Some(super::buff_list::BuffDetails::extended());
                }
            }
        } else if self.units[j].alive {
            self.units[i].read_stats()?;
            let def = self.units[i]
                .extras
                .as_ref()
                .and_then(|e| e.stat("def"))
                .ok_or("missing defender DEF")?;
            let scale = self.units[i]
                .skill
                .as_ref()
                .ok_or("missing counter skill")?["bb"]["atk_scale"]
                .as_f64()
                .ok_or("missing counter ratio")?;
            self.hit_damage(i, j, "phys", def * scale, HitOrigin::Counter, observe)?;
            let [x, y] = self.units[j].position;
            self.event(json!(["fx","counter",js_round(x*100.)/100.,js_round(y*100.)/100.,{"id":id,"target":self.units[j].id}]));
        }
        Ok(())
    }
}
