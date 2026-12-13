//! Enemy shot speed is shared by all active Logos casters. The first entrant
//! owns the baseline speed and the final departing caster restores it.
use super::{EntityId, Field, Result, js_round};
use serde_json::{Value, json};

pub(super) const TICK: &str = "4046c8926b160df88b50700385ddc7d7b19049cff95283a80e7f6af4832ffd7d";
pub(super) const END: &str = "53abb70d51b19c250b3416421a6c588ce9fc4934da6a89382a7c1e5ceb661ca5";

fn release(shot: &mut Value, caster: EntityId) -> Result<()> {
    let Some(state) = shot.get_mut("logosSlow") else {
        return Ok(());
    };
    let by = state["by"]
        .as_array_mut()
        .ok_or("invalid projectile speed owner set")?;
    if let Some(i) = by.iter().position(|id| *id == caster) {
        by.remove(i);
        if by.is_empty() {
            let orig = state["orig"]
                .as_f64()
                .ok_or("missing projectile baseline speed")?;
            shot["speed"] = json!(orig);
            shot.as_object_mut().unwrap().remove("logosSlow");
        }
    }
    Ok(())
}

impl Field {
    pub(super) fn change_enemy_shots(&mut self, i: usize, scale: Option<f64>) -> Result<()> {
        let unit = &self.units[i];
        let caster = unit.id;
        let position = unit.position;
        let clear = scale.is_none() && unit.alive && !unit.flag("disarm");
        let list = self
            .lifecycle
            .as_mut()
            .ok_or("missing battle lifecycle")?
            .materialize()["projectiles"]
            .as_array_mut()
            .ok_or("missing projectile list")?;
        let mut removed = 0;
        for shot in list.iter_mut() {
            if shot["source"].is_null() {
                continue;
            }
            let source = shot["source"]["$entity"]
                .as_u64()
                .and_then(|n| u32::try_from(n).ok())
                .and_then(|id| self.index.get(&id))
                .ok_or("missing projectile source")?;
            if self.units[*source].side != "enemy"
                || (scale.is_some() && shot["speedChangeable"] != true)
            {
                continue;
            }
            let col = js_round(shot["x"].as_f64().ok_or("missing projectile x")?);
            let row = js_round(shot["y"].as_f64().ok_or("missing projectile y")?);
            let inside = (0.0..21.0).contains(&col)
                && (0.0..19.0).contains(&row)
                && unit.range.contains(&(row as i32 * 21 + col as i32));
            if clear && inside && shot["removable"] == true {
                *shot = Value::Null;
                removed += 1;
            } else if let Some(factor) = scale.filter(|_| inside) {
                if shot.get("logosSlow").is_none() {
                    let orig = shot["speed"].as_f64().ok_or("missing projectile speed")?;
                    shot["logosSlow"] = json!({"orig":orig, "by":[]});
                }
                let state = &mut shot["logosSlow"];
                let orig = state["orig"]
                    .as_f64()
                    .ok_or("missing projectile baseline speed")?;
                let by = state["by"]
                    .as_array_mut()
                    .ok_or("invalid projectile owners")?;
                if !by.iter().any(|id| *id == caster) {
                    by.push(json!(caster));
                }
                shot["speed"] = json!(orig * factor);
                let age = shot["age"].as_f64().ok_or("missing projectile age")?;
                let limit = shot["maxAge"]
                    .as_f64()
                    .ok_or("missing projectile lifetime")?;
                shot["maxAge"] = json!(limit.max(age + 1.0));
            } else {
                release(shot, caster)?;
            }
        }
        if removed != 0 {
            list.retain(|p| !p.is_null());
            self.event(json!(["fx","bulletClear",js_round(position[0]*100.0)/100.0,
                js_round(position[1]*100.0)/100.0,{"id":caster,"n":removed}]));
        }
        Ok(())
    }
}
