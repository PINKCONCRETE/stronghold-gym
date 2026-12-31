use serde::{Deserialize, Serialize, Serializer, ser::SerializeMap};
use serde_json::{Map, Value};
use std::{
    ops::{Index, IndexMut},
    sync::{Arc, OnceLock},
};

#[derive(Clone, Copy, Debug)]
pub(super) enum Activation {
    Range,
    Search,
    Full,
    External,
    Attack,
    Unsupported,
}

#[derive(Clone, Copy, Debug)]
pub(super) struct SkillClock {
    pub(super) activation: Activation,
    pub(super) on_tick: bool,
    pub(super) before_attack: bool,
    pub(super) attack_sp: bool,
    pub(super) special_attack: bool,
    pub(super) trigger_allies: bool,
    pub(super) duration: bool,
    pub(super) ammo: bool,
    pub(super) manual_ready: Option<f64>,
    pub(super) next_cast: Option<f64>,
    pub(super) disabled: bool,
    pub(super) active: bool,
    pub(super) passive: bool,
    pub(super) timed: bool,
    pub(super) time_sp: bool,
    pub(super) pending: bool,
    pub(super) conditional_stop: bool,
    pub(super) conditional_heal: bool,
    pub(super) base_cost: Option<f64>,
    pub(super) cost_scale: Option<f64>,
    pub(super) max_charges: Option<f64>,
}

#[derive(Clone, Debug)]
struct Trigger {
    tile: [i32; 2],
    dir: Value,
    extension: i64,
    keys: Vec<i32>,
}

#[derive(Clone, Debug)]
struct SkillFields {
    wire: Map<String, Value>,
    clock: OnceLock<SkillClock>,
    trigger: Option<Trigger>,
}

/// Active callbacks see the pre-callback skill while its clock advances. Share the
/// cold portion until a rule changes it. An imported absent key differs from null.
#[derive(Clone, Debug, Deserialize)]
#[serde(from = "Map<String, Value>")]
pub(super) struct SkillState {
    fields: Arc<SkillFields>,
    sp: Option<Value>,
    charges: Option<Value>,
    time_left: Option<Value>,
}
impl From<Map<String, Value>> for SkillState {
    fn from(mut fields: Map<String, Value>) -> Self {
        Self {
            sp: fields.remove("sp"),
            charges: fields.remove("charges"),
            time_left: fields.remove("timeLeft"),
            fields: Arc::new(SkillFields {
                wire: fields,
                clock: OnceLock::new(),
                trigger: None,
            }),
        }
    }
}

impl SkillState {
    // Clock updates to sp, charges and timeLeft do not change these rules.
    // Keep missing numeric fields distinguishable for the original error path.
    pub(super) fn clock(&self) -> SkillClock {
        *self.fields.clock.get_or_init(|| {
            let kind = self["kind"].as_str();
            let pending = self["pending"] == true;
            let disabled = self["noSkill"] == true;
            let active = self["active"] == true;
            let passive = kind == Some("passive");
            let timed = matches!(kind, Some("duration" | "ammo" | "toggle"));
            let trigger_allies = self["triggerAllies"] == true;
            let rule = self["rule"].as_str();
            let activation = match rule {
                Some("ACTIVE_RANGE" | "CUSTOM_RANGE") => Activation::Range,
                Some("SEARCH") if self["id"] == "skchr_indigo_2" => Activation::Search,
                Some("SP_FULL") => Activation::Full,
                Some("NEVER" | "TAKE_DAMAGE") => Activation::External,
                Some("DEFAULT")
                    if self["healSkill"] == true
                        || self["triggerRanges"].as_array().is_some_and(|ranges| {
                            ranges.is_empty()
                                || self["attackTriggerRanges"]["$set"].as_array().is_some_and(
                                    |only| {
                                        ranges.len() == only.len()
                                            && ranges.iter().all(|r| only.contains(r))
                                    },
                                )
                        }) =>
                {
                    Activation::Attack
                }
                _ => Activation::Unsupported,
            };
            SkillClock {
                activation,
                trigger_allies,
                before_attack: !(disabled || passive || pending || active && timed)
                    && !matches!(
                        rule,
                        Some(
                            "TAKE_DAMAGE"
                                | "NEVER"
                                | "SP_FULL"
                                | "SEARCH"
                                | "CUSTOM_RANGE"
                                | "SKILL_RANGE"
                                | "ACTIVE_RANGE"
                                | "GDGLOW_SKILL_2"
                        )
                    ),
                attack_sp: self["spType"] == "attack" && !(disabled || active && timed),
                special_attack: !disabled
                    && (pending
                        || active
                            && (!matches!(kind, Some("duration" | "passive"))
                                || !self["onHit"].is_null()
                                || !self["onAttack"].is_null())),
                on_tick: self["onTick"].is_string(),
                duration: kind == Some("duration"),
                ammo: kind == Some("ammo"),
                manual_ready: if self["manual"] == true {
                    self["opReadyAt"].as_f64()
                } else {
                    None
                },
                next_cast: if self["hasAttack"] != true {
                    self["nextCastAt"].as_f64()
                } else {
                    None
                },
                disabled,
                active,
                passive,
                timed,
                time_sp: self["spType"] == "time",
                pending,
                conditional_stop: rule == Some("AUTO_STOP") || pending && trigger_allies,
                conditional_heal: kind == Some("ammo") || self["spType"] == "attack",
                base_cost: self["baseSpCost"].as_f64(),
                cost_scale: self["_spCostMul"].as_f64(),
                max_charges: self["maxCharges"].as_f64(),
            }
        })
    }

    // Imported _trigKeys are observable state, not a trusted derived cache.
    pub(super) fn trigger_keys(
        &mut self,
        tile: [i32; 2],
        dir: &Value,
        extension: i64,
        derive: impl FnOnce(&Value) -> super::Result<Vec<i32>>,
    ) -> super::Result<()> {
        if self
            .fields
            .trigger
            .as_ref()
            .is_some_and(|t| t.tile == tile && t.dir == *dir && t.extension == extension)
        {
            return Ok(());
        }
        let keys = derive(&self["triggerGrid"])?;
        let fields = Arc::make_mut(&mut self.fields);
        let wire = &mut fields.wire;
        wire.insert("_trigTile".into(), (tile[0] * 21 + tile[1]).into());
        wire.insert("_trigDir".into(), dir.clone());
        wire.insert("_trigExt".into(), extension.into());
        wire.insert("_trigKeys".into(), serde_json::json!(keys));
        wire.insert("_trigSet".into(), serde_json::json!({"$set": keys}));
        fields.trigger = Some(Trigger {
            tile,
            dir: dir.clone(),
            extension,
            keys,
        });
        Ok(())
    }

    pub(super) fn range_keys(&self) -> &[i32] {
        &self
            .fields
            .trigger
            .as_ref()
            .expect("trigger grid initialized")
            .keys
    }

    #[inline]
    pub(super) fn get(&self, key: &str) -> Option<&Value> {
        match key {
            "sp" => self.sp.as_ref(),
            "charges" => self.charges.as_ref(),
            "timeLeft" => self.time_left.as_ref(),
            k => self.fields.wire.get(k),
        }
    }
}

impl Index<&str> for SkillState {
    type Output = Value;
    #[inline]
    fn index(&self, key: &str) -> &Value {
        self.get(key).unwrap_or(&Value::Null)
    }
}
impl IndexMut<&str> for SkillState {
    #[inline]
    fn index_mut(&mut self, key: &str) -> &mut Value {
        match key {
            "sp" => self.sp.get_or_insert(Value::Null),
            "charges" => self.charges.get_or_insert(Value::Null),
            "timeLeft" => self.time_left.get_or_insert(Value::Null),
            k => {
                let fields = Arc::make_mut(&mut self.fields);
                fields.clock.take();
                fields.trigger = None;
                fields.wire.entry(k).or_insert(Value::Null)
            }
        }
    }
}
impl Serialize for SkillState {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        let mut out = serializer.serialize_map(None)?;
        for (key, value) in &self.fields.wire {
            out.serialize_entry(key, value)?;
        }
        for (key, value) in [
            ("sp", &self.sp),
            ("charges", &self.charges),
            ("timeLeft", &self.time_left),
        ] {
            if let Some(v) = value {
                out.serialize_entry(key, v)?;
            }
        }
        out.end()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn clock_and_trigger_are_invalidated_without_changing_callback_view() {
        let raw = json!({"kind":"duration", "active":true, "baseSpCost":5, "_trigKeys":[81]});
        let mut state: SkillState = serde_json::from_value(raw).unwrap();
        let dir = json!("LEFT");
        assert!(state.clock().active);
        state
            .trigger_keys([1, 2], &dir, 0, |_| Ok(vec![23]))
            .unwrap();
        let callback = state.clone();
        state["sp"] = json!(2);
        state
            .trigger_keys([1, 2], &dir, 0, |_| unreachable!())
            .unwrap();
        assert!(Arc::ptr_eq(&state.fields, &callback.fields));
        state
            .trigger_keys([1, 2], &dir, 1, |_| Ok(vec![22]))
            .unwrap();
        assert_eq!(state.range_keys(), [22]);
        state
            .trigger_keys([2, 2], &dir, 1, |_| Ok(vec![43]))
            .unwrap();
        assert_eq!(state["_trigTile"], 44);
        state
            .trigger_keys([2, 2], &json!("RIGHT"), 1, |_| Ok(vec![45]))
            .unwrap();
        assert_eq!(state["_trigDir"], "RIGHT");
        assert_eq!(state.range_keys(), [45]);
        let mut restored: SkillState =
            serde_json::from_value(serde_json::to_value(&state).unwrap()).unwrap();
        assert!(restored.fields.trigger.is_none());
        restored
            .trigger_keys([2, 2], &json!("RIGHT"), 1, |_| Ok(vec![45]))
            .unwrap();
        assert_eq!(restored.range_keys(), state.range_keys());
        state["active"] = json!(false);
        assert!(!state.clock().active);
        assert!(callback.clock().active);
        assert_eq!(callback.range_keys(), [23]);
        assert_eq!(callback["_trigSet"], json!({"$set":[23]}));
        assert!(state.fields.trigger.is_none());
    }

    #[test]
    fn attack_rules_follow_activation_and_callback_edits() {
        let mut skill: SkillState = serde_json::from_value(json!({
            "kind": "duration", "rule": "DEFAULT", "spType": "attack", "triggerAllies": true
        }))
        .unwrap();
        let initial = skill.clock();
        assert!(initial.before_attack && initial.attack_sp && initial.trigger_allies);
        assert!(!initial.special_attack);
        let callback = skill.clone();
        skill["active"] = json!(true);
        let active = skill.clock();
        assert!(!active.before_attack && !active.attack_sp && !active.special_attack);
        skill["onHit"] = json!("callback");
        assert!(skill.clock().special_attack);
        skill["active"] = json!(false);
        skill["pending"] = json!(true);
        skill["triggerAllies"] = json!(false);
        let pending = skill.clock();
        assert!(pending.attack_sp && pending.special_attack);
        assert!(!pending.before_attack && !pending.trigger_allies);
        skill["noSkill"] = json!(true);
        let disabled = skill.clock();
        assert!(!disabled.special_attack && !disabled.attack_sp && !disabled.before_attack);
        assert!(callback.clock().before_attack && callback.clock().trigger_allies);
    }

    #[test]
    fn callback_edits_recompute_activation_and_timing() {
        let mut current: SkillState = serde_json::from_value(json!({
            "rule":"DEFAULT", "triggerRanges":[1,2], "attackTriggerRanges":{"$set":[1,2]},
            "kind":"duration", "onTick":"example", "manual":true, "opReadyAt":3, "nextCastAt":5
        }))
        .unwrap();
        let initial = current.clock();
        assert!(matches!(initial.activation, Activation::Attack));
        assert!(initial.duration && initial.on_tick && !initial.ammo);
        assert_eq!(initial.manual_ready, Some(3.0));
        assert_eq!(initial.next_cast, Some(5.0));
        let callback = current.clone();
        current["triggerRanges"][0] = json!(3);
        assert!(matches!(
            current.clock().activation,
            Activation::Unsupported
        ));
        current["kind"] = json!("ammo");
        current["onTick"] = Value::Null;
        current["manual"] = json!(false);
        current["hasAttack"] = json!(true);
        current["rule"] = json!("CUSTOM_RANGE");
        let changed = current.clock();
        assert!(matches!(changed.activation, Activation::Range));
        assert!(changed.ammo && !changed.duration && !changed.on_tick);
        assert_eq!(changed.manual_ready, None);
        assert_eq!(changed.next_cast, None);
        assert!(matches!(callback.clock().activation, Activation::Attack));
    }

    #[test]
    fn callback_view_preserves_nested_and_clock_values() {
        let raw = json!({"bb":{"x":3},"sp":null,"timeLeft":1.0,"other":false});
        let original: SkillState = serde_json::from_value(raw.clone()).unwrap();
        let mut next = original.clone();
        next["sp"] = json!(2.5);
        next["charges"] = json!(0);
        assert!(Arc::ptr_eq(&next.fields, &original.fields));
        next["bb"]["x"] = json!(7);
        assert_eq!(serde_json::to_value(original).unwrap(), raw);
        assert_eq!(next["bb"]["x"], 7);
        assert_eq!(next["sp"], 2.5);
    }
}
