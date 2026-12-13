use super::SkillState;
use super::{EPS, EntityId, Field, Result, js_round};
use serde_json::{Value, json};

fn number(data: &Value, key: &str) -> Result<f64> {
    data[key]
        .as_f64()
        .ok_or_else(|| format!("invalid drone field {key}"))
}
fn lock(drone: &Value) -> Result<Option<EntityId>> {
    if drone["lock"].is_null() {
        return Ok(None);
    }
    let n = drone["lock"]["$entity"]
        .as_u64()
        .ok_or("invalid drone lock")?;
    Ok(Some(n.try_into().map_err(|_| "invalid drone entity ID")?))
}
impl Field {
    pub(super) fn drone_tick(&mut self, i: usize, sk: &SkillState) -> Result<()> {
        let e = self.units[i]
            .extras
            .as_ref()
            .ok_or("missing drone memory")?;
        let rel = &e["memory"]["kjeraRel"];
        if rel.is_null() {
            return Ok(());
        }
        let spec = self.units[i].act().target_spec.clone();
        let f = &e["combat"]["funnel"];
        let init = f["init"].as_f64().unwrap_or(0.2);
        let delta = f["delta"].as_f64().unwrap_or(0.15);
        let max = f["max"].as_f64().unwrap_or(1.1);
        let restart = rel["restart"].as_bool().ok_or("missing drone ramp rule")?;
        let candidates = self.ranked_targets(i, false)?;
        let rel = &self.units[i].extras.as_ref().unwrap()["memory"]["kjeraRel"];
        let cd = (number(rel, "cd")? - self.dt).max(0.0);
        let mut locks = rel["drones"]
            .as_array()
            .ok_or("invalid drones")?
            .iter()
            .map(lock)
            .collect::<Result<Vec<_>>>()?;
        let mut held = Vec::with_capacity(locks.len());
        for current in &mut locks {
            if let Some(id) = *current {
                let j = self.lookup(id)?;
                if self.units[j].selectable(&spec)? {
                    held.push(id);
                } else {
                    *current = None;
                }
            }
        }
        // Wait until selection has read every target. Only an actual attack
        // needs an independent view of the ramp map across damage callbacks.
        let rel = self.units[i]
            .extras
            .as_mut()
            .unwrap()
            .get_mut("memory")
            .unwrap()
            .get_mut("kjeraRel")
            .unwrap();
        *rel.get_mut("cd").unwrap() = json!(cd);
        let drones = rel.get_mut("drones").unwrap().as_array_mut().unwrap();
        for (d, current) in drones.iter_mut().zip(locks) {
            if current.is_some() {
                continue;
            }
            d["scale"] = Value::Null;
            if let Some(&id) = candidates
                .iter()
                .find(|id| !held.contains(id))
                .or_else(|| candidates.first())
                .or_else(|| held.first())
            {
                d["lock"] = json!({"$entity":id});
                held.push(id);
            } else {
                d["lock"] = Value::Null;
            }
        }
        if !held.is_empty() && cd <= EPS {
            let mut rel = rel.clone();
            self.units[i].read_stats()?;
            rel["cd"] = json!(self.units[i].interval());
            let count = rel["drones"].as_array().unwrap().len();
            let cold = sk["bb"]["attack@cold"].as_f64().unwrap_or(0.0);
            let prob = sk["bb"]["attack@prob"].as_f64().unwrap_or(0.0);
            for n in 0..count {
                let Some(id) = lock(&rel["drones"][n])? else {
                    continue;
                };
                let j = self.lookup(id)?;
                if !self.units[j].alive {
                    continue;
                }
                let scale = if restart {
                    let scale = rel["drones"][n]["scale"]
                        .as_f64()
                        .map_or(init, |s| (s + delta).min(max));
                    rel["drones"][n]["scale"] = json!(scale);
                    scale
                } else {
                    let map = rel["ramp"]["$map"]
                        .as_array_mut()
                        .ok_or("invalid drone ramp map")?;
                    if let Some(row) = map.iter_mut().find(|v| v[0] == id) {
                        let mut s = number(&row[1], "s")?;
                        if number(&row[1], "t")? != self.time {
                            s = (s + delta).min(max);
                            row[1] = json!({"s":s,"t":self.time});
                        }
                        s
                    } else {
                        map.push(json!([id,{"s":init,"t":self.time}]));
                        init
                    }
                };
                self.units[i].extras.as_mut().unwrap()["memory"]["kjeraRel"] = rel.clone();
                let [x, y] = self.units[j].position;
                self.event(json!(["fx","drone",js_round(x*100.0)/100.0,js_round(y*100.0)/100.0,{"id":self.units[i].id}]));
                let raw = self.units[i].attack()? * self.units[i].mul("atkScaleMul")? * scale;
                self.direct_hit_observed(i, j, "arts", raw, false, &mut |_, _, _| Ok(()))?;
                if self.units[j].alive && cold > 0.0 && self.draw() < prob {
                    self.enemy_status(Some(i), j, "cold", cold, false)?;
                }
            }
            self.units[i].extras.as_mut().unwrap()["memory"]["kjeraRel"] = rel;
        }
        Ok(())
    }
}
