use super::SkillState;
use super::{EPS, EntityId, Field, Result, js_round};
use serde_json::{Value, json};

pub(super) const SINGLE_RAMP: &str =
    "6fcb712af243016427c2f45c389b95dfc510a7c3e30a655e09555917fc9f82e6";
pub(super) const CLICK_HIT: &str =
    "a7f77f69aa0f8eff9ca3461cbd2ae329ffc80de64ccb2aea4e217bfbc20d8a7d";
pub(super) const CLICK_START: &str =
    "d5f04ea9ac232bafc62047e66effd2f86d1ff18cb856d5485526fadb3bbff281";
pub(super) const CLICK_TICK: &str =
    "b6e5aed391c6283f715a3afcd4f76312c8b73a4154aef61e04494fd419de18cc";
pub(super) const CLICK_END: &str =
    "aff1aeb898d2454f28cf7d114673fa1b1ac515b2b783593292d17f3860c0f8a7";

pub(super) fn click_stun_params(sk: &SkillState) -> Result<(f64, f64)> {
    Ok((
        number(&sk["bb"], "attack@prob")?,
        number(&sk["bb"], "attack@stun")?,
    ))
}

fn ramp(f: &Value, previous: Option<f64>) -> Result<f64> {
    match previous {
        Some(v) => Ok((v + number(f, "delta")?).min(number(f, "max")?)),
        None => number(f, "init"),
    }
}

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
    pub(super) fn single_funnel_scale(&mut self, i: usize, j: usize, prof: &Value) -> Result<f64> {
        let id = self.units[j].id;
        let t = &mut self.units[i].extras.as_mut().unwrap()["trait"];
        let previous = (t["funnelTarget"] == id)
            .then(|| t["funnelScale"].as_f64())
            .flatten();
        let scale = ramp(&prof["funnel"], previous)?;
        t["funnelTarget"] = json!(id);
        t["funnelScale"] = json!(scale);
        Ok(scale)
    }

    pub(super) fn click_start(&mut self, i: usize, sk: &mut SkillState) -> Result<()> {
        self.units[i].read_stats()?;
        let cd = self.units[i].interval();
        let base = &mut sk["endRules"]["baseProfile"];
        let mul = base["funnelMul"].take();
        if mul["$callback"] != SINGLE_RAMP {
            return Err("unexpected Click drone ramp".into());
        }
        let e = self.units[i].extras.as_mut().unwrap();
        e["combat"]["funnelMul"] = Value::Null;
        e["memory"]["cammou"] =
            json!({"key":"funnelMul","mul":mul,"cd":cd,"lock":null,"scale":null,"done":false});
        Ok(())
    }

    pub(super) fn click_stun(
        &mut self,
        i: usize,
        j: usize,
        (prob, duration): (f64, f64),
    ) -> Result<()> {
        if duration > 0. && self.units[j].alive && self.draw() < prob {
            self.enemy_status(Some(i), j, "stun", duration, false)?;
        }
        Ok(())
    }

    // A released Click drone gets a fresh ramp, waits one attack interval,
    // follows one target out of range and stops permanently when it dies.
    pub(super) fn click_tick(&mut self, i: usize, sk: &SkillState) -> Result<()> {
        let rel = &mut self.units[i].extras.as_mut().unwrap()["memory"]["cammou"];
        if rel.is_null() || rel["done"] == true {
            return Ok(());
        }
        let cd = number(rel, "cd")? - self.dt;
        rel["cd"] = json!(cd);
        let j = if let Some(id) = lock(rel)? {
            let j = self.lookup(id)?;
            if !self.units[j].alive {
                let rel = &mut self.units[i].extras.as_mut().unwrap()["memory"]["cammou"];
                rel["done"] = json!(true);
                rel["lock"] = Value::Null;
                return Ok(());
            }
            j
        } else {
            let range = self.units[i].range.clone();
            let mut candidates = self.range_candidates(&range, &json!({"canHitFly":true}))?;
            self.rank_enemies(i, &mut candidates, None)?;
            let Some(&id) = candidates.first() else {
                return Ok(());
            };
            let rel = &mut self.units[i].extras.as_mut().unwrap()["memory"]["cammou"];
            rel["lock"] = json!({"$entity":id});
            rel["scale"] = Value::Null;
            self.lookup(id)?
        };
        if cd > EPS {
            return Ok(());
        }
        self.units[i].read_stats()?;
        let interval = self.units[i].interval();
        let e = self.units[i].extras.as_mut().unwrap();
        let scale = ramp(
            &e["combat"]["funnel"],
            e["memory"]["cammou"]["scale"].as_f64(),
        )?;
        e["memory"]["cammou"]["cd"] = json!(interval);
        e["memory"]["cammou"]["scale"] = json!(scale);
        let [x, y] = self.units[j].position;
        self.event(json!(["fx","drone",js_round(x*100.)/100.,js_round(y*100.)/100.,{"id":self.units[i].id}]));
        let raw = self.units[i].attack()? * self.units[i].mul("atkScaleMul")? * scale;
        // A released drone deals an independent skill hit. Only the
        // attached funnel carries the addition tag that suppresses Arcane.
        self.hit_damage(
            i,
            j,
            "arts",
            raw,
            super::strike::HitOrigin::Ability,
            &mut |_, _, _| Ok(()),
        )?;
        self.click_stun(i, j, click_stun_params(sk)?)
    }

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
