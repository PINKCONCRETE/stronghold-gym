//! The TIMES family's immediate death split and the two spawn callbacks of its hit-count children.
use super::{Field, Result, Unit, js_round};
use serde_json::{Value, json};

pub(crate) const DEATH_SPAWN_FACTORY: &str =
    "077184cb117e6fca93c27d404f2cf8c178e211f58cbdfffd6941864f8f272ee7";
pub(super) const TIMES_FACTORY: &str =
    "63dc3b6be5d1bb9d4e16091588b2cb827835cf1f033a877f9ff49e64241227d4";
pub(super) const DEATH: &str = "ccdd5d30af33e08bc4efa220d8682482c5a8265be78bdb463f59d782f3ba80fb";

pub(super) fn times_handlers() -> Value {
    json!([{"spawn":{"$callback":"3c4dcf340b23ea27faafa897167c895d8546955a263dc7d264a05751b2ab95f2"}},
        {"spawn":{"$callback":"4f6b4ed30627da21c5e6b7531181874671a8f5d2599161bd09818b0fe5c4b548"}}])
}

pub(super) fn remaining_route(parent: &Unit) -> Result<Value> {
    let [x, y] = parent.position;
    let here = json!([y, x]);
    let mut end = here.clone();
    let mut checkpoints = Vec::new();
    if let Some(legs) = parent.route["legs"].as_array().filter(|l| !l.is_empty()) {
        let idx = parent.route["legIdx"].as_i64().unwrap_or(0);
        let last = legs.last().unwrap();
        end = if last["r"].is_null() {
            json!([js_round(y), js_round(x)])
        } else {
            json!([last["r"], last["c"]])
        };
        for (n, leg) in legs.iter().enumerate().skip(idx.max(0) as usize) {
            let tile = json!([leg["r"], leg["c"]]);
            if leg["final"] == true {
                end = tile;
                break;
            }
            let checkpoint = match leg["t"].as_str() {
                Some("move") => json!({"type":"MOVE","pos":tile}),
                Some("appear") => json!({"type":"APPEAR","pos":tile}),
                Some("disappear") => json!({"type":"DISAPPEAR","pos":[0,0]}),
                Some("wait") => {
                    let left = &parent.route["waitLeft"];
                    let time = if n as i64 == idx && !left.is_null() {
                        left
                    } else {
                        &leg["time"]
                    };
                    json!({"type":"WAIT","pos":[0,0],"time":time})
                }
                _ => continue, // remainingRoute copies only the four travel/wait operations.
            };
            checkpoints.push(checkpoint);
        }
    }
    crate::raw_field::normalize_battle_route(
        &json!({"motion":if parent.act().fly {"FLY"}else{"WALK"},
        "start":here,"end":end,"checkpoints":checkpoints}),
    )
}

impl Field {
    /// Diagnostic entry at emit('death'), after the core has removed the unit.
    pub fn run_death_phase(&mut self, victim: u32, killer: Option<u32>) -> Result<()> {
        let i = self.lookup(victim)?;
        let k = killer.map(|id| self.lookup(id)).transpose()?;
        if self.units[i]
            .extras
            .as_ref()
            .is_none_or(|x| x["removedReason"].is_null())
        {
            return Err("death phase requires a removed unit".into());
        }
        self.death_handlers(k, i, &mut |_, _, _| Ok(()))
    }

    pub(super) fn on_split_death(&mut self, i: usize) -> Result<()> {
        let u = &self.units[i];
        if u.extras
            .as_ref()
            .is_none_or(|e| e["removedReason"] != "killed")
        {
            return Ok(());
        }
        let ab = &u.enemy_ability;
        let count = ab["t"]["DeadSpawn.cnt"]
            .as_f64()
            .unwrap_or(0.)
            .floor()
            .clamp(0., 20.) as usize;
        if let Some(key) = ab["tS"]["DeadSpawn.enemy_key"]
            .as_str()
            .filter(|s| !s.is_empty() && count > 0)
        {
            // Appending children can reallocate the unit array that owns the key.
            let child_key = key.to_owned();
            self.split_children(i, &child_key, count)?;
        }
        Ok(())
    }

    pub(super) fn install_times(&mut self, i: usize, arts_only: bool) -> Result<()> {
        let e = &mut self.units[i];
        let hp = e.base["maxHp"].as_f64().ok_or("missing kitTimes base HP")?;
        let supply = &e.spawn_meta["mods"]["supplyHpMul"];
        let multiplier = match supply {
            Value::Number(n) => n.as_f64(),
            Value::Bool(v) => Some(u8::from(*v) as f64),
            Value::String(v) => v.trim().parse::<f64>().ok(),
            Value::Null => None,
            _ => return Err("invalid kitTimes supply multiplier".into()),
        }
        .filter(|s| s.is_finite() && *s > 0.)
        .unwrap_or(1.);
        let hits = js_round(hp / multiplier).max(1.);
        e.base["maxHp"] = json!(hits);
        e.invalidate_stats();
        e.read_stats()?;
        e.hp = hits;
        for (key, flag) in [
            (
                "ab:hitCount",
                if arts_only {
                    "hitCountArts"
                } else {
                    "hitCount"
                },
            ),
            ("ab:unblockable", "unblockable"),
        ] {
            self.indefinite_buff(i, key, Value::Null, true)?;
            self.units[i]
                .buffs
                .iter_mut()
                .find(|b| b.key == key)
                .ok_or("missing kitTimes buff")?
                .flags = json!({(flag):true});
        }
        Ok(())
    }
}
