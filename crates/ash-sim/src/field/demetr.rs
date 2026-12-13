use super::{Buff, Field, Result};
use serde_json::{Value, json};

pub(super) const TIMER: &str = "0a42122a6cf315fd75b6316dae471d8028020ce6fefec81795b862c0dbdf6d32";
pub(super) const EXPIRY: &str = "71359057154d7ee0ac378166510e1ab20eefef979b89d489718d44bb5852fadf";
const MEANS: &str = "talent:demetr:means";
const SLOW: &str = "talent:demetr:means:sluggish";

fn is_means(b: &Buff) -> bool {
    b.key == MEANS || b.key.starts_with("talent:demetr:means#")
}
fn value(d: &Value, key: &str) -> Result<f64> {
    d[key]
        .as_f64()
        .ok_or_else(|| format!("invalid Demetr mark {key}"))
}

impl Field {
    pub(super) fn apply_demetr_means(&mut self, i: usize, j: usize, params: &Value) -> Result<()> {
        let src = &self.units[i];
        let id = src.id;
        let pct = value(params, "pct")?;
        if pct <= 0. {
            return Ok(());
        }
        let cap5 = value(params, "cap5")?;
        let cap8 = value(params, "cap8")?;
        let cap = if src.active()
            && src
                .skill
                .as_ref()
                .is_some_and(|s| s["active"] == true && s["id"] == "skchr_demetr_2")
        {
            cap8
        } else {
            cap5
        };
        let buffs = &self.units[j].buffs;
        let previous = buffs.iter().find(|b| is_means(b) && b.source == Some(id));
        let key = if let Some(old) = previous {
            old.key.clone()
        } else if buffs.iter().any(|b| b.key == MEANS) {
            format!("{MEANS}#{id}")
        } else {
            MEANS.into()
        };
        let old = previous
            .and_then(|b| b.data.as_ref())
            .and_then(|d| d["stacks"].as_f64())
            .unwrap_or(0.);
        self.replace(
            j,
            &key,
            value(params, "dur")?,
            Some(id),
            json!({"defMul":1}),
        )?;
        let b = self.units[j]
            .buffs
            .iter_mut()
            .find(|b| b.key == key)
            .unwrap();
        b.data = Some(
            json!({"src":{"$entity":id},"stacks":if old<cap{old+1.}else{old},"pct":pct,"cap5":cap5,"cap8":cap8}),
        );
        b.details.as_mut().ok_or("missing Demetr mark details")?["tags"] = json!(["talent"]);
        b.on_expire = Some(EXPIRY.into());
        self.demetr_recount(j)
    }

    pub(super) fn demetr_caps(&mut self) -> Result<()> {
        for n in 0..self.enemies.len() {
            let j = self.lookup(self.enemies[n])?;
            let target = &self.units[j];
            if !target.alive {
                continue;
            }
            let mut pending = Vec::new();
            for b in target.buffs.iter().filter(|b| is_means(b)) {
                let Some(data) = b.data.as_ref() else {
                    continue;
                };
                if value(data, "stacks")? <= value(data, "cap5")? {
                    continue;
                }
                let source = b.source.ok_or("missing Demetr mark owner")?;
                let u = &self.units[self.lookup(source)?];
                if u.active()
                    && u.skill
                        .as_ref()
                        .is_some_and(|sk| sk["active"] == true && sk["id"] == "skchr_demetr_2")
                {
                    continue;
                }
                let mut data = data.clone();
                data["stacks"] = data["cap5"].clone();
                pending.push((
                    b.key.clone(),
                    data,
                    source,
                    b.time_left.ok_or("missing Demetr mark duration")?,
                ));
            }
            if pending.is_empty() {
                continue;
            }
            for (key, data, source, left) in pending {
                self.replace(j, &key, left, Some(source), json!({"defMul":1}))?;
                let b = self.units[j]
                    .buffs
                    .iter_mut()
                    .find(|b| b.key == key)
                    .unwrap();
                b.data = Some(data);
                b.details.as_mut().ok_or("missing mark metadata")?["tags"] = json!(["talent"]);
                b.on_expire = Some(EXPIRY.into());
            }
            self.demetr_recount(j)?;
        }
        Ok(())
    }

    pub(super) fn demetr_recount(&mut self, j: usize) -> Result<()> {
        let u = &mut self.units[j];
        let mut best = None;
        let mut slow = None;
        for (index, b) in u.buffs.iter().enumerate().filter(|(_, b)| is_means(b)) {
            let d = b.data.as_ref().ok_or("missing mark data")?;
            let stacks = value(d, "stacks")?;
            let cut = value(d, "pct")? * stacks;
            if best.is_none_or(|(_, old)| cut > old) {
                best = Some((index, cut));
            }
            let left = b.time_left.ok_or("missing mark remaining time")?;
            if stacks >= value(d, "cap8")? && left > slow.map_or(0.0, |(t, _)| t) {
                slow = Some((left, b.source));
            }
        }
        if let Some((best, cut)) = best {
            let mut dirty = false;
            for (index, b) in u.buffs.iter_mut().enumerate().filter(|(_, b)| is_means(b)) {
                let want = if index == best {
                    (1.0 - cut).max(0.0)
                } else {
                    1.0
                };
                if b.mods["defMul"].as_f64() != Some(want) {
                    b.mods = json!({"defMul":want});
                    dirty = true;
                }
            }
            if dirty {
                u.invalidate_stats();
            }
        }
        let old = u.buffs.iter().position(|b| b.key == SLOW);
        let target = u.id;
        if let Some((duration, source)) = slow.filter(|(duration, _)| *duration > 1e-6) {
            let emit = old.is_none()
                && !u
                    .buffs
                    .iter()
                    .any(|b| b.status.as_deref().unwrap_or(&b.key) == "sluggish");
            self.replace(j, SLOW, duration, source, json!({"moveMul":0.2}))?;
            let b = self.units[j]
                .buffs
                .iter_mut()
                .find(|b| b.key == SLOW)
                .unwrap();
            b.status = Some("sluggish".into());
            b.visible = true;
            b.details.as_mut().ok_or("missing sluggish metadata")?["tags"] = json!(["talent"]);
            if emit {
                self.event(json!(["status", target, "sluggish", 1]));
            }
        } else if let Some(k) = old {
            u.buffs.remove(k);
            u.invalidate_stats();
            if !u
                .buffs
                .iter()
                .any(|b| b.status.as_deref().unwrap_or(&b.key) == "sluggish")
            {
                self.event(json!(["status", target, "sluggish", 0]));
            }
        }
        Ok(())
    }
}
