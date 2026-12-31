//! Delayed deathrattle and the regulation Reborn Creations produced by it.
use super::{EntityId, Field, Result, Rule, Timer};
use serde_json::{Value, json};

pub(crate) const REPLACEMENT_FACTORY: &str =
    "23894b12dfced30c68bab9e9ec8e323adc0a8cd2b6efb17fcc041daabcd8032d";
pub(super) const REPLACE: &str = "cb6c0a14e4cfca81a1371c499cfd272b4b5d7396800b791a40bbc00cf9e7a872";
pub(super) const CREATION: &str =
    "5157bf89188c111258526c4265728e2ecfd635f10b4aa560dbd13b54604d92fb";
pub(super) const TICK: &str = "595f5c688ad7e491d33cf36ff08fc7f0142f5e31357a51a244e496c6471d616f";
pub(super) const BLOCKED: &str = "fdb38c356d95aaaa06061b1d1ac20e8fa02933bc3b3d200e990cacc0e56d743a";
pub(super) const DEATH: &str = "c6b38f0648f6deee0eebb0bbdd669c9b96338b6b016d568fa910a5aafc64f4aa";
pub(super) const DEALT: &str = "01afa4bf5bda13438f4574d722fc64bb048babc5eb9f35b21b8e87a1143a3af9";
pub(super) fn handlers() -> Value {
    json!([{"spawn":{"$callback":"177820b7295a68ec428318e9978cd22dba4ac3cacabdf13c7de224a8ac12a760"},
        "dealt":{"$callback":DEALT},"blocked":{"$callback":BLOCKED},"tick":{"$callback":TICK},"death":{"$callback":DEATH},"blocker":null}])
}
impl Field {
    pub(super) fn schedule_replacement(&mut self, i: usize, brood: bool) -> Result<()> {
        let u = &self.units[i];
        if u.extras
            .as_ref()
            .is_none_or(|e| e["removedReason"] != "killed")
        {
            return Ok(());
        }
        let Some(key) = u.enemy_ability["tS"]["deathrattle.enemy_key"]
            .as_str()
            .filter(|s| !s.is_empty())
            .map(str::to_owned)
        else {
            return Ok(());
        };
        let count = if brood {
            let n = u.enemy_ability["t"]["deathrattle.cnt"]
                .as_f64()
                .unwrap_or(4.);
            if n <= 0. {
                return Ok(());
            }
            n.floor().min(20.) as usize
        } else {
            1
        };
        let delay = u.enemy_ability["t"]["deathrattle.delay"]
            .as_f64()
            .unwrap_or(if brood { 0.2 } else { 1. });
        let [x, y] = u.position;
        let pos = [y, x];
        let route = super::splits::remaining_route(u)?;
        if delay <= 0. {
            return self.split_children_at(i, &key, count, Some(pos), route);
        }
        let life = self.lifecycle.as_mut().ok_or("missing timer counters")?;
        let seq = life["schedulerSeq"]
            .as_u64()
            .and_then(|v| v.checked_add(1))
            .ok_or("invalid deathrattle timer sequence")?;
        life["schedulerSeq"] = json!(seq);
        self.timers.push(Timer {
            seq,
            owner: None,
            interval: 0.,
            count: None,
            members: None,
            cancelled: false,
            holds_battle: Some(true),
            due: self.time + delay,
            rule: Rule::DeathReplacement {
                parent: u.id,
                key,
                count,
                pos,
                route,
            },
        });
        Ok(())
    }
    pub(super) fn install_reborn(&mut self, i: usize) -> Result<()> {
        let u = &mut self.units[i];
        let t = &u.enemy_ability["t"];
        let mul = (1. - t["dmg_res.damage_resistance"].as_f64().unwrap_or(0.9)).max(0.);
        let m = &mut u.extras.as_mut().ok_or("missing Reborn Creation memory")?["memory"];
        m["rebornCreation"] = json!(true);
        m["rebornBlockStep"] = json!(t["buff_to_blocker.block_cnt"].as_f64().unwrap_or(1.));
        m["rebornBlockCap"] = json!(
            t["buff_to_blocker.max_valid_stack_cnt"]
                .as_f64()
                .unwrap_or(6.)
        );
        self.indefinite_buff(
            i,
            "reg:rebornCreation",
            json!({"physTakenMul":mul,"artsTakenMul":mul}),
            true,
        )
    }
    pub(super) fn sync_reborn_blocker(&mut self, i: usize, next: Option<EntityId>) -> Result<()> {
        let previous = self.units[i].enemy_ability["list"][0]["blocker"]["$entity"]
            .as_u64()
            .map(|id| id as EntityId);
        if previous == next {
            return Ok(());
        }
        self.units[i].enemy_ability["list"][0]["blocker"] =
            next.map(|id| json!({"$entity":id})).unwrap_or(Value::Null);
        for id in [previous, next].into_iter().flatten() {
            let j = self.lookup(id)?;
            let u = &self.units[j];
            if !u.alive {
                continue;
            }
            let mut count = 0.;
            let mut cap = 6f64;
            for &held in &u.act().blocking {
                let e = &self.units[self.lookup(held)?];
                let mem = &e.extras.as_ref().ok_or("missing blocked enemy")?["memory"];
                if e.alive
                    && e.act().blocked_by == Some(id)
                    && mem["rebornBlockStep"].as_f64().is_some_and(|n| n > 0.)
                {
                    count += mem["rebornBlockStep"].as_f64().unwrap();
                    if let Some(limit) = mem["rebornBlockCap"].as_f64().filter(|v| *v > 0.) {
                        cap = cap.min(limit);
                    }
                }
            }
            let n = count.min(cap);
            if n > 0. {
                self.indefinite_buff(j, "reg:rebornBlocker", json!({"blockCnt":n}), true)?;
            } else {
                self.remove_layer_buff(j, "reg:rebornBlocker")?;
            }
        }
        Ok(())
    }
    pub(super) fn reborn_dealt(&mut self, i: usize, j: usize) -> Result<()> {
        let shares: Vec<_> = self.units[i]
            .buffs
            .iter()
            .filter_map(|b| {
                b.data
                    .as_ref()?
                    .get("dsuplyEp")?
                    .as_f64()
                    .filter(|n| *n > 0.)
            })
            .collect();
        for scale in shares {
            self.units[i].read_stats()?;
            let amount = self.units[i].attack()? * scale;
            self.element_hit(i, j, "apoptosis", amount)?;
        }
        Ok(())
    }
}
