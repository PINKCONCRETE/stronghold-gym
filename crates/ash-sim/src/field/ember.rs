//! The first knockout changes form in place. Only a knockout of the exposed
//! husk awards a kill. A warrior who revives can enter this cycle again.
use super::{Field, Result, Rule, js_round};
use serde_json::{Value, json};

pub(super) const FACTORY: &str = "2faab0e1e1103d20fd1b9795444632912453268ac13deb2a6342d170d29714ae";
pub(super) const KILLED: &str = "c492b3c4b529481bb8ecb581987aa2af5e29e52f575afd7e0ce32310388b562e";
const REBIRTH: f64 = 1.;
const EMBER: &str = "ab:ember";
const LOCK: &str = "ab:ember:reborn";
const HITS: &str = "ab:hitCount";

impl Field {
    fn cleanse_ember(&mut self, i: usize) -> Result<()> {
        let mut remove = Vec::new();
        for (n, b) in self.units[i].buffs.iter().enumerate() {
            if b.details.as_ref().is_some_and(|d| d["persist"] == true)
                || (if let Some(src) = b.source {
                    self.units[self.lookup(src)?].side == "enemy"
                } else {
                    b.status.is_none()
                        && !matches!(b.key.as_str(), "terrain:infection" | "terrain:speedup")
                })
            {
                continue;
            }
            if b.on_remove.is_some() {
                return Err(format!("unmapped rebirth cleanse callback on {}", b.key));
            }
            remove.push(n);
        }
        for (offset, n) in remove.into_iter().enumerate() {
            let u = &mut self.units[i];
            let b = u.buffs.remove(n - offset);
            u.invalidate_stats();
            let id = u.id;
            let key = b.status.as_ref().unwrap_or(&b.key);
            if (b.visible || b.status.is_some())
                && !u
                    .buffs
                    .iter()
                    .any(|x| x.status.as_ref().unwrap_or(&x.key) == key)
            {
                self.event(json!(["status", id, key, 0]));
            }
        }
        Ok(())
    }

    pub(super) fn ember_knockout(&mut self, i: usize) -> Result<bool> {
        let e = &mut self.units[i];
        let a = &e.enemy_ability["list"][0];
        if a["state"] == "husk" {
            if self.time
                >= a["rebornUntil"]
                    .as_f64()
                    .ok_or("missing rebirth deadline")?
            {
                return Ok(false);
            }
            // HP loss can bypass invulnerability but cannot shorten rebirth.
            e.read_stats()?;
            e.hp = e.cached_max.ok_or("missing ember HP cap")?;
            return Ok(true);
        }
        let bb = &e.enemy_ability["t"];
        let hits = bb["Revive[Trigger].prop_max_hp"]
            .as_f64()
            .ok_or("missing ember hit count")?;
        let delay = bb["Revive[Trigger].interval"]
            .as_f64()
            .ok_or("missing ember duration")?;
        if hits <= 0. || delay <= 0. {
            return Ok(false);
        }
        let id = e.id;
        let a = &mut e.enemy_ability["list"][0];
        a["state"] = json!("husk");
        a["rebornUntil"] = json!(self.time + REBIRTH);
        a["noAtk"] = json!(
            e.attack_profile
                .as_ref()
                .ok_or("missing ember profile")?
                .no_attack
        );
        if a["max"].is_null() {
            a["max"] = e.base["maxHp"].clone();
        }
        e.act_mut().unbalance = None;
        self.cleanse_ember(i)?;
        let e = &mut self.units[i];
        let ext = e.extras.as_mut().ok_or("missing ember metadata")?;
        ext["lastAttack"] = Value::Null;
        ext["enemyProfile"]["noAttack"] = json!(true);
        e.attack_profile.as_mut().unwrap().no_attack = true;
        let health = js_round(hits).max(1.);
        e.base["maxHp"] = json!(health);
        e.invalidate_stats();
        e.read_stats()?;
        e.hp = health;
        for (key, flags) in [
            (HITS, json!({"hitCount":true})),
            (EMBER, json!({"disarm":true,"stealth":true})),
        ] {
            self.indefinite_buff(i, key, Value::Null, true)?;
            let b = self.units[i]
                .buffs
                .iter_mut()
                .find(|b| b.key == key)
                .unwrap();
            b.flags = flags;
            b.visible = key == EMBER;
        }
        self.event(json!(["status", id, EMBER, 1]));
        self.replace(i, LOCK, REBIRTH, None, Value::Null)?;
        self.units[i]
            .buffs
            .iter_mut()
            .find(|b| b.key == LOCK)
            .unwrap()
            .flags = json!({"invulnerable":true,"untargetable":true,"unblockable":true,"noMove":true,"noDisplace":true});
        // Release *after* adding stealth so blocking starts its reveal timer.
        self.unblock_enemy(i)?;
        self.units[i].route["pts"] = Value::Null;
        self.schedule_after(Some(id), REBIRTH, Rule::EmberRebirth { revive: false })?;
        self.schedule_after(
            Some(id),
            REBIRTH + delay,
            Rule::EmberRebirth { revive: true },
        )?;
        Ok(true)
    }

    pub(super) fn ember_timer(&mut self, i: usize, revive: bool) -> Result<()> {
        let e = &mut self.units[i];
        if !e.alive || e.enemy_ability["list"][0]["state"] != "husk" {
            return Ok(());
        }
        if !revive {
            // The pinned ember has no cooldown-bearing secondary skill.
            if e.enemy_ability["list"]
                .as_array()
                .is_none_or(|list| list.len() != 1 || !list[0]["cd"].is_null())
            {
                return Err("unsupported ember cooldown".into());
            }
            return Ok(());
        }
        let a = &mut e.enemy_ability["list"][0];
        a["state"] = Value::Null;
        let max = a["max"].as_f64().ok_or("missing pre-ember HP cap")?;
        let no_attack = a["noAtk"]
            .as_bool()
            .ok_or("missing pre-ember attack profile")?;
        self.remove_layer_buff(i, HITS)?;
        let e = &mut self.units[i];
        e.base["maxHp"] = json!(max);
        e.invalidate_stats();
        e.read_stats()?;
        e.hp = e.cached_max.ok_or("missing revived HP")?;
        e.extras.as_mut().unwrap()["enemyProfile"]["noAttack"] = json!(no_attack);
        e.attack_profile.as_mut().unwrap().no_attack = no_attack;
        let id = e.id;
        self.remove_layer_buff(i, EMBER)?;
        self.remove_layer_buff(i, LOCK)?;
        self.event(json!(["status", id, EMBER, 0]));
        self.units[i].route["pts"] = Value::Null;
        self.units[i].attack_cd = 0.;
        Ok(())
    }
}
