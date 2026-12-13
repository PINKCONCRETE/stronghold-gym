use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::cell::OnceCell;
use std::ops::{Deref, DerefMut};

pub(super) const INFECTION_TICK: &str =
    "aeb6fcd662d9e1e6798b56e7d6486cef48589343f0b1f13b46826f8e0547122e";

#[derive(Debug, Clone, Copy)]
pub(super) enum Clock {
    Dormant,
    Infection { interval: f64, silenceable: bool },
    Swim { interval: f64 },
    General,
}

#[derive(Debug, Default, Deserialize, Serialize)]
#[serde(transparent)]
pub(super) struct EnemyAbility {
    state: Value,
    #[serde(skip)]
    clock: OnceCell<Clock>,
}

impl EnemyAbility {
    pub(super) fn clock(&self) -> Clock {
        *self.clock.get_or_init(|| {
            let Some(list) = self.state["list"].as_array() else {
                return Clock::General;
            };
            if let [a] = list.as_slice()
                && a["tick"]["$callback"] == super::deepsea::TICK
                && a["spawn"]["$callback"] != super::echo::SPAWN
                && let Some(interval) = a["iv"].as_f64()
            {
                return Clock::Swim { interval };
            }
            // Prisoners react to spawn and before-attack events only. Other
            // factories (including Echo) can own a clock even without tick.
            if self.state["ownTurn"] == true
                || list.iter().any(|a| {
                    (!a["spawn"].is_null()
                        && (a["spawn"]["$callback"] != super::prisoners::SPAWN
                            || !a["tick"].is_null()))
                        || (!a["fire"].is_null() && !a["cd"].is_null())
                })
            {
                return Clock::General;
            }
            if list.iter().all(|a| a["tick"].is_null()) {
                return Clock::Dormant;
            }
            if let [a] = list.as_slice()
                && a["tick"]["$callback"] == INFECTION_TICK
                && let Some(interval) = a["iv"].as_f64().filter(|v| *v > 0.0)
                && a["on"] != true
            {
                return Clock::Infection {
                    interval,
                    silenceable: a["sil"] == true,
                };
            }
            Clock::General
        })
    }

    // Changes to the phase accumulator and wet marker never change dispatch.
    pub(super) fn set_swim_phase(&mut self, key: &str, value: Value) {
        debug_assert!(matches!(key, "wet" | "_acc"));
        let ability = self.state.get_mut("list").unwrap().get_mut(0).unwrap();
        if let Some(slot) = ability.get_mut(key) {
            *slot = value;
        } else {
            ability[key] = value;
        }
    }

    // Writes only the public phase accumulator. Changes to every descriptor or
    // other piece of ability state invalidate the clock through DerefMut.
    pub(super) fn advance_infection(
        &mut self,
        dt: f64,
        interval: f64,
        due: impl FnMut() -> super::Result<()>,
    ) -> super::Result<()> {
        let ability = self.state.get_mut("list").unwrap().get_mut(0).unwrap();
        if let Some(slot) = ability.get_mut("_acc") {
            *slot = Value::from(advance(slot.as_f64().unwrap_or(0.0), dt, interval, due)?);
        } else {
            ability["_acc"] = Value::from(advance(0.0, dt, interval, due)?);
        }
        Ok(())
    }
}

pub(super) fn advance(
    previous: f64,
    dt: f64,
    interval: f64,
    mut due: impl FnMut() -> super::Result<()>,
) -> super::Result<f64> {
    let mut acc = previous + dt;
    for _ in 0..4 {
        if acc < interval - super::EPS {
            break;
        }
        acc -= interval;
        due()?;
    }
    Ok(acc)
}

impl From<Value> for EnemyAbility {
    fn from(state: Value) -> Self {
        Self {
            state,
            clock: OnceCell::new(),
        }
    }
}

impl Deref for EnemyAbility {
    type Target = Value;
    fn deref(&self) -> &Value {
        &self.state
    }
}

impl DerefMut for EnemyAbility {
    fn deref_mut(&mut self) -> &mut Value {
        self.clock.take();
        &mut self.state
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn prisoner_callbacks_do_not_advance_a_clock() {
        let mut a = EnemyAbility::from(json!({"list":super::super::prisoners::handlers()}));
        assert!(matches!(a.clock(), Clock::Dormant));
        a["list"][0]["free"] = json!(true);
        assert!(matches!(a.clock(), Clock::Dormant));
        a["ownTurn"] = json!(true);
        assert!(matches!(a.clock(), Clock::General));
        a["ownTurn"] = json!(false);
        a["list"][0]["tick"] = json!({"$callback":INFECTION_TICK});
        assert!(matches!(a.clock(), Clock::General));
    }

    #[test]
    fn swim_timer_updates_keep_dispatch_but_edits_to_the_kit_invalidate_it() {
        let mut ability = EnemyAbility::from(json!({"list":super::super::deepsea::handlers()}));
        assert!(matches!(ability.clock(), Clock::Swim { interval: 0.25 }));
        ability.set_swim_phase("_acc", json!(0.1875));
        ability.set_swim_phase("wet", json!(true));
        assert!(ability.clock.get().is_some());
        assert_eq!(ability["list"][0]["_acc"], 0.1875);
        ability["list"][0]["iv"] = json!(0.5);
        assert!(matches!(ability.clock(), Clock::Swim { interval: 0.5 }));
    }

    #[test]
    fn failed_infection_callback_does_not_publish_a_partial_tick() {
        for state in [json!({}), json!({"_acc":0.125})] {
            let mut ability = EnemyAbility::from(json!({"list":[state]}));
            let before = serde_json::to_value(&ability).unwrap();
            let result = ability.advance_infection(0.25, 0.25, || Err("failed".into()));
            assert!(result.is_err());
            assert_eq!(serde_json::to_value(&ability).unwrap(), before);
        }
    }

    #[test]
    fn descriptor_mutation_invalidates_the_clock() {
        let mut a = EnemyAbility::from(json!({"list":[{"death":true}]}));
        assert!(matches!(a.clock(), Clock::Dormant));
        a["list"][0]["tick"] = json!({"$callback":INFECTION_TICK});
        a["list"][0]["iv"] = json!(0.25);
        assert!(matches!(a.clock(), Clock::Infection { .. }));
        a.advance_infection(0.125, 0.25, || unreachable!()).unwrap();
        assert_eq!(a["list"][0]["_acc"], 0.125);
        let saved = serde_json::to_vec(&a).unwrap();
        let mut restored: EnemyAbility = serde_json::from_slice(&saved).unwrap();
        let mut calls = 0;
        restored
            .advance_infection(0.125, 0.25, || {
                calls += 1;
                Ok(())
            })
            .unwrap();
        assert_eq!(calls, 1);
        assert_eq!(restored["list"][0]["_acc"], 0.0);
        restored["list"][0]["on"] = json!(true);
        assert!(matches!(restored.clock(), Clock::General));
        restored["list"] = json!([{ "spawn": {"$callback":"unrecognized"} }]);
        assert!(matches!(restored.clock(), Clock::General));
    }
}
