//! Swim component of content/enemies/element.js kitDeepsea.
use super::{EPS, Field, Result, js_round};
use serde_json::{Value, json};

pub(super) const SWIM: &str = "897016c117224b7dffd6e430b09331d72a958755cc64549fe50e6135683b1b72";
pub(super) const TICK: &str = "e6d089242913642139bb004b824fffa2b12873fa2d2b8884cded8014df0d11a5";
pub(super) const HIT: &str = "ac6a5badf2e9f95569860d3ee5896d3baafa3c8657dd5f1e566da43be44fb4f6";

pub(super) fn handlers() -> Value {
    json!([{"iv":0.25,"spawn":{"$callback":"ed924079de9f295621b34fb8f97e4d0e9c4afdd29334344971165e58b90b2bbf"},
        "tick":{"$callback":TICK},"hitIn":{"$callback":HIT}}])
}

impl Field {
    pub(super) fn swim_tick(&mut self, i: usize, iv: f64) -> Result<()> {
        let u = &self.units[i];
        let ability = &u.enemy_ability["list"][0];
        let mut acc = ability["_acc"].as_f64().unwrap_or(0.) + self.dt;
        if acc < iv - EPS {
            self.units[i]
                .enemy_ability
                .set_swim_phase("_acc", json!(acc));
            return Ok(());
        }
        let [x, y] = u.position;
        let (r, c) = (js_round(y) as i32, js_round(x) as i32);
        let wet = (0..19).contains(&r)
            && (0..21).contains(&c)
            && self
                .terrain
                .as_ref()
                .and_then(|t| t.codes.get((r * 21 + c) as usize))
                == Some(&3);
        let mut active = ability["wet"] == true;
        for _ in 0..4 {
            if acc < iv - EPS {
                break;
            }
            acc -= iv;
            if wet && !active {
                let atk = self.units[i].enemy_ability["t"]["Swim.atk"]
                    .as_f64()
                    .unwrap_or(0.);
                self.indefinite_buff(i, "ab:swim", json!({"atkPct":atk}), false)?;
                let u = &mut self.units[i];
                let buff = u.buffs.iter_mut().find(|b| b.key == "ab:swim").unwrap();
                buff.flags = json!({"stealth":true});
                buff.visible = true;
                let id = u.id;
                self.event(json!(["status", id, "ab:swim", 1]));
            }
            if !wet && active {
                self.remove_swim_buff(i, "ab:swim")?;
            }
            if wet {
                self.remove_swim_buff(i, "terrain:deepsea")?;
            }
            active = wet;
            self.units[i]
                .enemy_ability
                .set_swim_phase("wet", json!(wet));
        }
        self.units[i]
            .enemy_ability
            .set_swim_phase("_acc", json!(acc));
        Ok(())
    }

    fn remove_swim_buff(&mut self, i: usize, key: &str) -> Result<()> {
        let u = &mut self.units[i];
        if let Some(j) = u.buffs.iter().position(|b| b.key == key) {
            let b = u.buffs.remove(j);
            if b.on_remove.is_some() {
                return Err(format!("unmapped {key} removal callback"));
            }
            u.invalidate_stats();
            if b.visible || b.status.is_some() {
                let id = u.id;
                self.event(json!(["status", id, b.status.as_deref().unwrap_or(key), 0]));
            }
        }
        Ok(())
    }
}
