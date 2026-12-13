//! Keep computed attributes in their numeric form. Imported cachedStats can be
//! stale or partial, so read the original wire map up to the first real refresh.
use super::{Result, Unit, js_round};
use serde::{Deserialize, Serialize, Serializer, ser::SerializeMap};
use serde_json::{Value, json};
use std::ops::{Index, IndexMut};
use std::sync::Arc;

// The importer can omit fields, carry unknown entries, or have explicit nulls.
// Move frequent keys into fixed slots but leave their keys in the wire object.
// This keeps missing entries distinct on round trip and avoids a second copy.
const N_HOT: usize = 11;
#[inline(always)]
fn slot(key: &str) -> Option<usize> {
    Some(match key {
        "rangeExtend" => 0,
        "snow" => 1,
        "elem" => 2,
        "dir" => 3,
        "emptyInit" => 4,
        "hadEnemies" => 5,
        "snowS2" => 6,
        "noInspire" => 7,
        "memory" => 8,
        "respawnAt" => 9,
        "immune" => 10,
        _ => return None,
    })
}

#[derive(Debug, Deserialize)]
#[serde(from = "Value")]
pub(super) struct Extras {
    raw: Value,
    hot: Box<[Option<Value>; N_HOT]>,
    combat: Option<Arc<Value>>,
    computed: Option<Box<ComputedStats>>,
}

impl From<Value> for Extras {
    fn from(mut raw: Value) -> Self {
        let mut hot: Box<[Option<Value>; N_HOT]> = Box::default();
        let mut combat = None;
        if let Some(object) = raw.as_object_mut() {
            for (key, v) in object.iter_mut() {
                if key == "combat" {
                    combat = Some(Arc::new(v.take()));
                } else if let Some(i) = slot(key) {
                    hot[i] = Some(v.take());
                }
            }
        }
        Self {
            raw,
            hot,
            combat,
            computed: None,
        }
    }
}

impl Index<&str> for Extras {
    type Output = Value;
    #[inline(always)]
    fn index(&self, key: &str) -> &Value {
        self.get(key).unwrap_or(&Value::Null)
    }
}

impl IndexMut<&str> for Extras {
    #[inline(always)]
    fn index_mut(&mut self, key: &str) -> &mut Value {
        assert_ne!(key, "cachedStats", "use store_stats");
        if key == "combat" {
            if self.combat.is_none() {
                self.raw[key] = Value::Null;
            }
            return Arc::make_mut(self.combat.get_or_insert_with(Arc::default));
        }
        if let Some(i) = slot(key) {
            if self.hot[i].is_none() {
                self.raw[key] = Value::Null;
            }
            return self.hot[i].get_or_insert(Value::Null);
        }
        &mut self.raw[key]
    }
}

impl Serialize for Extras {
    fn serialize<S: Serializer>(&self, serializer: S) -> std::result::Result<S::Ok, S::Error> {
        let Some(object) = self.raw.as_object() else {
            return self.raw.serialize(serializer);
        };
        let mut map = serializer.serialize_map(Some(object.len()))?;
        for (key, value) in object {
            if key == "cachedStats"
                && let Some(stats) = &self.computed
            {
                map.serialize_entry(key, stats)?;
            } else if key == "combat" {
                map.serialize_entry(
                    key,
                    self.combat.as_deref().expect("reserved combat profile"),
                )?;
            } else if let Some(i) = slot(key) {
                map.serialize_entry(key, self.hot[i].as_ref().expect("reserved attribute slot"))?;
            } else {
                map.serialize_entry(key, value)?;
            }
        }
        map.end()
    }
}

#[derive(Debug, Serialize)]
#[serde(rename_all = "camelCase")]
pub(super) struct ComputedStats {
    #[serde(skip)]
    has_attack: bool,
    #[serde(skip)]
    has_move_speed: bool,
    arts_attack_addition: f64,
    arts_dealt_mul: f64,
    arts_taken_mul: f64,
    aspd: f64,
    atk: f64,
    atk_scale_mul: f64,
    base_range_extend: f64,
    bat: f64,
    block_cnt: f64,
    block_radius_scale: f64,
    cost_mul: f64,
    def: f64,
    def_ignore_flat: f64,
    def_ignore_pct: f64,
    dmg_dealt_mul: f64,
    dmg_taken_mul: f64,
    dodge_arts: f64,
    dodge_phys: f64,
    elem_taken_mul: f64,
    elemental_taken_mul: f64,
    flags: Value,
    healing_dealt_mul: f64,
    healing_taken_mul: f64,
    hp_regen: f64,
    pub(super) interval: f64,
    mass_level: f64,
    max_hp: f64,
    max_targets: f64,
    move_speed: f64,
    phys_dealt_mul: f64,
    phys_taken_mul: f64,
    range_extend: f64,
    redeploy_mul: f64,
    res: f64,
    res_ignore_flat: f64,
    res_ignore_pct: f64,
    shield: f64,
    sp_cost_flat: f64,
    sp_recovery: f64,
    taunt: f64,
    true_taken_mul: f64,
}

impl ComputedStats {
    #[inline]
    pub(super) fn attack(&self) -> Option<f64> {
        self.has_attack.then_some(self.atk)
    }
}

impl Extras {
    // Snapshot the exact profile at launch. Nested edits later detach.
    pub(super) fn combat_profile(&self) -> Arc<Value> {
        self.combat.clone().unwrap_or_default()
    }

    pub(super) fn is_object(&self) -> bool {
        self.raw.is_object()
    }

    #[inline(always)]
    pub(super) fn get(&self, key: &str) -> Option<&Value> {
        assert_ne!(key, "cachedStats", "use a stat accessor");
        if key == "combat" {
            return self.combat.as_deref();
        }
        if let Some(i) = slot(key) {
            return self.hot[i].as_ref();
        }
        self.raw.get(key)
    }

    pub(super) fn get_mut(&mut self, key: &str) -> Option<&mut Value> {
        assert_ne!(key, "cachedStats", "use store_stats");
        if key == "combat" {
            return self.combat.as_mut().map(Arc::make_mut);
        }
        if let Some(i) = slot(key) {
            return self.hot[i].as_mut();
        }
        self.raw.get_mut(key)
    }

    #[inline]
    pub(super) fn set(&mut self, key: &str, value: impl Into<Value>) {
        assert_ne!(key, "cachedStats", "use store_stats");
        if key == "combat" || slot(key).is_some() {
            self[key] = value.into()
        } else {
            super::write_slot(&mut self.raw, key, value);
        }
    }

    #[inline(always)]
    pub(super) fn stat(&self, key: &str) -> Option<f64> {
        let Some(s) = &self.computed else {
            return self.raw["cachedStats"][key].as_f64();
        };
        let n = match key {
            "artsAttackAddition" => s.arts_attack_addition,
            "artsDealtMul" => s.arts_dealt_mul,
            "artsTakenMul" => s.arts_taken_mul,
            "aspd" => s.aspd,
            "atk" => s.atk,
            "atkScaleMul" => s.atk_scale_mul,
            "baseRangeExtend" => s.base_range_extend,
            "bat" => s.bat,
            "blockCnt" => s.block_cnt,
            "blockRadiusScale" => s.block_radius_scale,
            "costMul" => s.cost_mul,
            "def" => s.def,
            "defIgnoreFlat" => s.def_ignore_flat,
            "defIgnorePct" => s.def_ignore_pct,
            "dmgDealtMul" => s.dmg_dealt_mul,
            "dmgTakenMul" => s.dmg_taken_mul,
            "dodgeArts" => s.dodge_arts,
            "dodgePhys" => s.dodge_phys,
            "elemTakenMul" => s.elem_taken_mul,
            "elementalTakenMul" => s.elemental_taken_mul,
            "healingDealtMul" => s.healing_dealt_mul,
            "healingTakenMul" => s.healing_taken_mul,
            "hpRegen" => s.hp_regen,
            "interval" => s.interval,
            "massLevel" => s.mass_level,
            "maxHp" => s.max_hp,
            "maxTargets" => s.max_targets,
            "moveSpeed" => s.move_speed,
            "physDealtMul" => s.phys_dealt_mul,
            "physTakenMul" => s.phys_taken_mul,
            "rangeExtend" => s.range_extend,
            "redeployMul" => s.redeploy_mul,
            "res" => s.res,
            "resIgnoreFlat" => s.res_ignore_flat,
            "resIgnorePct" => s.res_ignore_pct,
            "shield" => s.shield,
            "spCostFlat" => s.sp_cost_flat,
            "spRecovery" => s.sp_recovery,
            "taunt" => s.taunt,
            "trueTakenMul" => s.true_taken_mul,
            _ => return None,
        };
        n.is_finite().then_some(n)
    }

    pub(super) fn stored_flags(&self) -> &Value {
        if let Some(s) = &self.computed {
            &s.flags
        } else {
            &self.raw["cachedStats"]["flags"]
        }
    }

    pub(super) fn base_range_extension(&self) -> Value {
        if let Some(s) = &self.computed {
            Value::from(s.base_range_extend)
        } else {
            self.raw["cachedStats"]["baseRangeExtend"].clone()
        }
    }
}

impl Unit {
    #[inline]
    pub(super) fn computed_stats(&self) -> Option<&ComputedStats> {
        self.extras.as_ref()?.computed.as_deref()
    }

    #[inline]
    pub(super) fn stored_taunt(&self) -> Option<f64> {
        self.extras.as_ref()?.stat("taunt")
    }

    #[inline]
    pub(super) fn skill_recovery(&self) -> Result<f64> {
        if !self.dirty
            && let Some(s) = self.computed_stats()
        {
            debug_assert_eq!(Ok(s.sp_recovery), self.raw_skill_recovery());
            return Ok(s.sp_recovery);
        }
        self.raw_skill_recovery()
    }

    fn raw_skill_recovery(&self) -> Result<f64> {
        Ok(
            ((self.base["spRecovery"].as_f64().unwrap_or(0.0) + self.add("spRecoveryFlat"))
                * self.mul("spRecoveryMul")?)
            .max(0.0),
        )
    }

    #[inline]
    pub(super) fn stored_regen(&self) -> Option<f64> {
        self.extras.as_ref()?.stat("hpRegen")
    }

    #[inline]
    pub(super) fn movement_speed(&self) -> Result<f64> {
        if !self.dirty
            && let Some(s) = self.computed_stats()
            && s.has_move_speed
        {
            debug_assert_eq!(Ok(s.move_speed), self.raw_move_speed());
            return Ok(s.move_speed);
        }
        self.raw_move_speed()
    }

    fn raw_move_speed(&self) -> Result<f64> {
        Ok(((self.base["moveSpeed"]
            .as_f64()
            .ok_or("missing move speed")?
            + self.add("moveFlat"))
            * self.mul("moveMul")?)
        .max(self.act().speed_floor))
    }

    #[inline]
    pub(super) fn stored_speed(&self) -> Option<f64> {
        self.extras.as_ref()?.stat("moveSpeed")
    }

    #[inline]
    pub(super) fn stored_capacity(&self) -> Result<f64> {
        self.extras
            .as_ref()
            .ok_or("missing block stats")?
            .stat("blockCnt")
            .ok_or_else(|| "missing block capacity".into())
    }

    pub(super) fn store_stats(&mut self, max_hp: f64, interval: f64) -> Result<()> {
        if self.extras.is_none() {
            return Ok(());
        }
        let base = |k: &str| self.base[k].as_f64().unwrap_or(0.0);
        let cultivation = |k: &str| self.cultivation[k].as_f64().unwrap_or(1.0);
        let add = |k: &str| self.add(k);
        let base_attack = self.base["atk"].as_f64();
        let atk = (((base_attack.unwrap_or(0.0) + add("atkFlat"))
            * (1.0 + add("atkPct")).max(0.0)
            + add("atkFinal"))
            * self.mul("atkMul")?
            * cultivation("atk"))
        .max(0.0);
        let def = ((base("def") + add("defFlat"))
            * (1.0 + add("defPct")).max(0.0)
            * self.mul("defMul")?
            * cultivation("def"))
        .max(0.0);
        let bat =
            if base("bat") > 0.0 { base("bat") } else { 1.0 } * (1.0 + add("batPct")).max(0.1);
        let mut flags = json!({});
        let mut shield = 0.0;
        let mut perm_range = 0.0;
        for b in self.buffs.iter() {
            if let Some(f) = b.flags.as_object() {
                for (name, v) in f {
                    if v == true {
                        flags[name] = json!(true)
                    }
                }
            }
            let d = b.details.as_ref().ok_or("missing buff injury state")?;
            shield += d["shield"].as_f64().unwrap_or(0.0).max(0.0);
            if d["persist"] == true && b.duration.is_none() {
                perm_range += b.mods["rangeExtend"].as_f64().unwrap_or(0.0) * b.stacks;
            }
        }
        flags["stun"] = json!(self.stunned());
        let taunt = base("tauntLevel") + add("taunt") + f64::from(self.flag("taunt"));
        let hp_regen = base("hpRecoveryPerSec") + add("hpRegen") + add("hpRegenRatio") * max_hp;
        let move_speed = ((base("moveSpeed") + add("moveFlat")) * self.mul("moveMul")?)
            .max(self.act().speed_floor);
        let block_cnt = js_round(base("blockCnt") + add("blockCnt")).max(0.0);
        let stats = ComputedStats {
            has_attack: base_attack.is_some(),
            has_move_speed: self.base["moveSpeed"].as_f64().is_some(),
            arts_attack_addition: add("artsAttackAddition"),
            arts_dealt_mul: self.mul("artsDealtMul")?,
            arts_taken_mul: self.mul("artsTakenMul")?,
            aspd: (base("aspd") + add("aspd")).clamp(20.0, 600.0),
            atk,
            atk_scale_mul: self.mul("atkScaleMul")?,
            base_range_extend: js_round(perm_range).max(0.0),
            bat,
            block_cnt,
            block_radius_scale: add("blockRadiusScale").max(0.0),
            cost_mul: self.mul("costMul")?,
            def,
            def_ignore_flat: add("defIgnoreFlat"),
            def_ignore_pct: add("defIgnorePct").clamp(0.0, 1.0),
            dmg_dealt_mul: self.mul("dmgDealtMul")?,
            dmg_taken_mul: self.mul("dmgTakenMul")?,
            dodge_arts: self.dodge_probability("dodgeArts")?,
            dodge_phys: self.dodge_probability("dodgePhys")?,
            elem_taken_mul: self.mul("elemTakenMul")?,
            elemental_taken_mul: self.mul("elementalTakenMul")?,
            flags,
            healing_dealt_mul: self.mul("healingDealtMul")?,
            healing_taken_mul: self.mul("healingTakenMul")?,
            hp_regen,
            interval,
            mass_level: (base("massLevel") + add("massFlat")).max(0.0),
            max_hp,
            max_targets: add("maxTargets"),
            move_speed,
            phys_dealt_mul: self.mul("physDealtMul")?,
            phys_taken_mul: self.mul("physTakenMul")?,
            range_extend: js_round(add("rangeExtend")).max(0.0),
            redeploy_mul: self.mul("redeployMul")?,
            res: ((base("res") + add("resFlat")) * self.mul("resMul")?).clamp(0.0, 100.0),
            res_ignore_flat: add("resIgnoreFlat"),
            res_ignore_pct: add("resIgnorePct").clamp(0.0, 1.0),
            shield,
            sp_cost_flat: add("spCostFlat"),
            sp_recovery: self.raw_skill_recovery()?,
            taunt,
            true_taken_mul: self.mul("trueTakenMul")?,
        };
        let extra = self.extras.as_mut().unwrap();
        if let Some(old) = &mut extra.computed {
            **old = stats;
        } else {
            extra.raw["cachedStats"] = Value::Null;
            extra.computed = Some(Box::new(stats));
        }
        Ok(())
    }

    fn dodge_probability(&self, k: &str) -> Result<f64> {
        let mut n = 0.0;
        let mut miss = 1.0;
        let mut single = 0.0;
        let mut negative = 0.0;
        for b in self.buffs.iter() {
            if let Some(p) = b.mods[k].as_f64() {
                if p > 0.0 {
                    if b.stacks != 1.0 {
                        return Err(format!("stacked dodge probability on {}", self.id));
                    }
                    n += 1.0;
                    single = p.min(1.0);
                    miss *= 1.0 - single;
                } else {
                    negative += p * b.stacks
                }
            }
        }
        Ok((negative + if n == 1.0 { single } else { 1.0 - miss }).clamp(0.0, 1.0))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hot_slots_preserve_missing_null_and_nested_updates() {
        let mut wire = json!({
            "rangeExtend": null, "combat": {"archetype":"example"}, "elem":{},
            "dir":"UP", "emptyInit":false, "hadEnemies":false, "snowS2":null,
            "noInspire": true, "memory":{"life":7}, "respawnAt":12.5,
            "immune":["frozen"], "snow":{"acc":0.0}, "custom":["v",1],
            "cachedStats":{"atk":42}
        });
        let mut extra: Extras = serde_json::from_value(wire.clone()).unwrap();
        assert_eq!(serde_json::to_value(&extra).unwrap(), wire);
        let mut slots = [false; N_HOT];
        for (k, v) in wire.as_object().unwrap() {
            if let Some(i) = slot(k) {
                assert!(!slots[i]);
                slots[i] = true;
                assert_eq!(extra.get(k), Some(v));
            }
        }
        assert!(slots.into_iter().all(|used| used));
        assert_eq!(extra.get("rangeExtend"), Some(&Value::Null));
        assert!(extra.get("other").is_none());
        assert_eq!(extra["other"], Value::Null);
        extra["memory"]["life"] = json!(8);
        wire["memory"]["life"] = json!(8);
        extra.get_mut("combat").unwrap()["tag"] = json!("cast");
        wire["combat"]["tag"] = json!("cast");
        extra.set("dir", "LEFT");
        wire["dir"] = json!("LEFT");
        extra.set("other", 7);
        wire["other"] = json!(7);
        assert_eq!(extra.stat("atk"), Some(42.0));
        assert_eq!(serde_json::to_value(&extra).unwrap(), wire);

        let mut missing = Extras::from(json!({"custom":1}));
        assert_eq!(missing["dir"], Value::Null);
        assert!(missing.get_mut("dir").is_none());
        assert_eq!(serde_json::to_value(&missing).unwrap(), json!({"custom":1}));
        missing["memory"]["new"] = json!(true);
        missing.set("dir", Value::Null);
        assert_eq!(missing.get("dir"), Some(&Value::Null));
        assert_eq!(
            serde_json::to_value(missing).unwrap(),
            json!({"custom":1,"memory":{"new":true},"dir":null})
        );
    }

    #[test]
    fn imported_stats_are_preserved_until_a_real_recalculation() {
        let wire = json!({
            "memory":{"keep":1},
            "cachedStats":{"atk":901,"moveSpeed":2.5,"flags":{"stealth":true},
                           "interval":13,"baseRangeExtend":3,"extra":42}
        });
        let mut u = Unit {
            extras: Some(serde_json::from_value(wire.clone()).unwrap()),
            base: json!({"atk":20,"maxHp":100,"bat":2,"moveSpeed":1.0,"aspd":100,"tauntLevel":3}),
            action: Some(Default::default()),
            ..Unit::default()
        };
        assert_eq!(u.attack().unwrap(), 20.0);
        assert_eq!(u.interval(), 2.0);
        assert_eq!(u.stored_speed(), Some(2.5));
        assert_eq!(u.stored_regen(), None);
        assert!(u.stored_capacity().is_err());
        let e = u.extras.as_ref().unwrap();
        assert_eq!(e.base_range_extension(), json!(3));
        assert_eq!(e.stored_flags()["stealth"], true);
        assert_eq!(serde_json::to_value(e).unwrap(), wire);
        u.invalidate_stats();
        assert_eq!(serde_json::to_value(&u.extras).unwrap(), wire);
        u.read_stats().unwrap();
        let e = u.extras.as_mut().unwrap();
        e["memory"]["keep"] = json!(2);
        assert_eq!(e.stat("moveSpeed"), Some(1.0));
        assert_eq!(e.stat("unknown"), None);
        let refreshed = serde_json::to_value(&*e).unwrap();
        assert_eq!(refreshed["memory"]["keep"], 2);
        let stats = refreshed["cachedStats"].as_object().unwrap();
        assert_eq!(stats.len(), 41);
        assert_eq!(stats["flags"], json!({"stun":false}));
        assert!(!stats.contains_key("extra"));
        let restored: Extras = serde_json::from_value(refreshed.clone()).unwrap();
        for (k, value) in stats {
            assert_eq!(e.stat(k), value.as_f64(), "{k}");
            assert_eq!(restored.stat(k), e.stat(k), "{k}");
        }
        assert_eq!(serde_json::to_value(restored).unwrap(), refreshed);
    }

    #[test]
    fn interval_tracks_dirty_modifiers_while_stored_values_wait_for_a_read() {
        let mut u = Unit {
            extras: Some(json!({}).into()),
            action: Some(Default::default()),
            base: json!({"atk":30,"maxHp":100,"bat":2,"aspd":100,"tauntLevel":1,
                "moveSpeed":1.25,"spRecovery":2.0}),
            cultivation: json!({"atk":1.5}),
            dirty: true,
            alive: true,
            hp: 50.0,
            ..Unit::default()
        };
        assert_eq!(u.attack().unwrap(), 45.0);
        assert_eq!(u.movement_speed().unwrap(), 1.25);
        assert_eq!(u.skill_recovery().unwrap(), 2.0);
        assert_eq!(u.stored_taunt(), Some(1.0));
        assert_eq!(u.interval(), 2.0);
        u.buffs = serde_json::from_value(json!([{
            "key":"boost","seq":7,"mods":{"aspd":100,"atkFlat":10,"atkMul":2,
            "hpFlat":100,"rangeExtend":2,"dmgTakenMul":0.875,
            "moveFlat":0.25,"moveMul":2.0,"spRecoveryFlat":1.0,"spRecoveryMul":0.5},
            "flags":{"taunt":true},"stacks":1,"visible":true,"interval":0,"acc":0,
            "details":{"persist":true,"shield":2.5}
        }]))
        .unwrap();
        u.invalidate_stats();
        assert_eq!(u.movement_speed().unwrap(), 3.0);
        assert_eq!(u.stored_speed(), Some(1.25));
        assert_eq!(u.skill_recovery().unwrap(), 1.5);
        assert_eq!(u.interval(), 1.0);
        assert_eq!(u.stored_taunt(), Some(1.0));
        assert_eq!(u.hp, 50.0);
        assert_eq!(u.attack().unwrap(), 120.0);
        assert_eq!(u.hp, 100.0);
        assert_eq!(u.movement_speed().unwrap(), 3.0);
        assert_eq!(u.stored_speed(), Some(3.0));
        assert_eq!(u.skill_recovery().unwrap(), 1.5);
        assert_eq!(u.interval(), 1.0);
        assert_eq!(u.stored_taunt(), Some(2.0));
        let e = u.extras.as_ref().unwrap();
        assert_eq!(e.stat("dmgTakenMul"), Some(0.875));
        assert_eq!(e.stat("shield"), Some(2.5));
        assert_eq!(e.base_range_extension(), json!(2.0));
        assert_eq!(e.stored_flags()["taunt"], true);
        assert_eq!(
            serde_json::to_value(e).unwrap()["cachedStats"]["atk"],
            120.0
        );
        u.refresh_same_modifiers();
        assert_eq!(u.attack().unwrap(), 120.0);
        u.base.as_object_mut().unwrap().remove("moveSpeed");
        u.invalidate_stats();
        u.read_stats().unwrap();
        assert_eq!(u.movement_speed().unwrap_err(), "missing move speed");
        u.base.as_object_mut().unwrap().remove("atk");
        u.invalidate_stats();
        assert_eq!(u.attack().unwrap_err(), "missing base.atk");
        assert_eq!(u.extras.as_ref().unwrap().stat("atk"), Some(30.0));
    }
}
