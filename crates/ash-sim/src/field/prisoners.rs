//! Prisoner charges are spent before damage. The first heavy prisoner to break free
//! liberates the prisoners already on the field, in enemy insertion order.
use super::{js_round, Field, Result};
use serde_json::{json, Value};

pub(super) const FACTORY: &str = "3b8aac20f12545fcc760b4f47e154788e8f2920ff652d3278f7a8594c9481c4c";
pub(super) const BEFORE: &str = "12e6eaf3b73479734d7f7b18d18da5b05fd6e2f7dc98ff3c343a7d0b806f19f5";
const LIBERATE: &str = "a8a0578893b144b5fee963aacd0ee5fbe904e51c58ff2eb6011a4b2ae5aad5c6";
pub(super) const SPAWN: &str = "3e1738dc5484559e76259a08b3021159d2f36e2bf2251fbac579801185e1b0a5";

pub(super) fn handlers() -> Value {
    json!([{"liberate":{"$callback":LIBERATE},"spawn":{"$callback":SPAWN},"before":{"$callback":BEFORE},"n":0,"free":false}])
}

fn heavy(key: &str) -> bool {
    // The two official kitPrisoner(true) registry rows in enemies/special.js.
    matches!(key, "enemy_1121_lifbos" | "enemy_1121_lifbos_2")
}
impl Field {
    pub(super) fn confine_prisoner(&mut self, i: usize) -> Result<()> {
        let talent = &self.units[i].enemy_ability["t"];
        let mods = json!({"aspd":talent["confinement.attack_speed"].as_f64().unwrap_or(0.),"defFlat":talent["confinement.def"].as_f64().unwrap_or(0.)});
        self.prisoner_buff(i, "ab:confined", mods)
    }
    fn prisoner_buff(&mut self, i: usize, key: &str, mods: Value) -> Result<()> {
        self.indefinite_buff(i, key, mods, true)?;
        let u = &mut self.units[i];
        u.buffs.iter_mut().find(|b| b.key == key).unwrap().visible = true;
        self.event(json!(["status", self.units[i].id, key, 1]));
        Ok(())
    }
    fn announce_form(&mut self, i: usize, form: &str) {
        let u = &self.units[i];
        let [x, y] = u.position;
        let (fx, extra) = if form == "warning" {
            ("phase", json!({"id":u.id,"kind":form,"form":form}))
        } else {
            ("liberate", json!({"id":u.id,"form":form}))
        };
        self.event(json!([
            "fx",
            fx,
            js_round(x * 100.) / 100.,
            js_round(y * 100.) / 100.,
            extra
        ]));
    }
    pub(super) fn prisoner_before(&mut self, i: usize) -> Result<()> {
        let u = &mut self.units[i];
        let times = js_round(
            u.enemy_ability["t"]["confinement.times"]
                .as_f64()
                .unwrap_or(4.),
        )
        .max(1.);
        let a = &mut u.enemy_ability["list"][0];
        if a["free"] == true {
            return Ok(());
        }
        let n = a["n"].as_u64().ok_or("invalid confinement counter")? + 1;
        a["n"] = json!(n);
        if n as f64 >= times {
            // Unit entries persist after removal, including their ability memory.
            let first_heavy = heavy(&u.def_id)
                && !self
                    .units
                    .iter()
                    .any(|e| heavy(&e.def_id) && e.enemy_ability["list"][0]["free"] == true);
            self.liberate_prisoner(i)?;
            if first_heavy {
                for n in 0..self.enemies.len() {
                    let j = self.lookup(self.enemies[n])?;
                    if self.units[j].alive
                        && self.units[j].enemy_ability["list"][0]["liberate"]["$callback"]
                            == LIBERATE
                    {
                        self.liberate_prisoner(j)?;
                    }
                }
            }
        } else if n as f64 == times - 1. {
            self.announce_form(i, "warning");
        }
        Ok(())
    }
    fn liberate_prisoner(&mut self, i: usize) -> Result<()> {
        let u = &mut self.units[i];
        if !u.alive || u.enemy_ability["list"][0]["free"] == true {
            return Ok(());
        }
        u.enemy_ability["list"][0]["free"] = json!(true);
        let t = &u.enemy_ability["t"];
        let mods = json!({"atkPct":t["liberty.atk"].as_f64().unwrap_or(0.),"defIgnorePct":t["liberty.def_penetrate"].as_f64().unwrap_or(0.),"resFlat":t["liberty.magic_resistance"].as_f64().unwrap_or(0.),"hpRegen":t["liberty.hp_recovery_per_sec"].as_f64().unwrap_or(0.)});
        if let Some(n) = u.buffs.iter().position(|b| b.key == "ab:confined") {
            let b = u.buffs.remove(n);
            u.invalidate_stats();
            if b.visible {
                self.event(json!(["status", self.units[i].id, "ab:confined", 0]));
            }
        }
        self.prisoner_buff(i, "ab:liberty", mods)?;
        self.announce_form(i, "liberty");
        Ok(())
    }
}
