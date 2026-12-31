//! Frozen enemy factories whose callbacks run on an attack or on removal.
use super::{Field, Result};
use crate::raw_field::FieldCatalog;
use serde::Deserialize;
use serde_json::{Value, json};

pub(super) const ICEBREAKER: &str =
    "f120a7f63f84ece349da379b38308a7f601bf8507073f9fa78c63729a07c6b13";
pub(super) const FROZEN_HIT: &str =
    "4ef78bb45e981a93825371a5a61584bfd56a574ac64f83ab3764fbf7f9396622";
pub(super) const ELEMENT: &str = "6ef4a6e8dccc25ca748c3a68212f1773860e941ecea34d83912bd5ee91daf4bb";
pub(super) const EP_DEALT: &str =
    "edb2fcbcd03fd5af73e2f1a15cc0cef7470fe537a20b4b96e5de00335cc73c5d";
pub(crate) const BROOD: &str = "673ecf409273e5235d75029bf006de57b04bcc1405fd439eff10e4a9a63e334e";
pub(super) const BROOD_DEATH: &str =
    "d4924376210776c75487ca9608ca0f03c9b071dc32f6473c78e80478238a0557";
pub(super) const RESET: &str = "ddd76a0884348d281291af37e80463196d0d35cc75f3ef47652b84c5edc26a44";

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
pub(crate) struct AllyBurn {
    duration: f64,
    damage: f64,
    res_down: f64,
    #[serde(rename = "type")]
    kind: String,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
pub(crate) struct EnemyNeural {
    duration: f64,
    elem_damage: f64,
    palsy: f64,
    pub(crate) cap: f64,
}

// The same factory fingerprint covers several elements, even with identical
// blackboard keys. Only bind the audited burn variants of the pinned season.
fn burn_variant(key: &str) -> bool {
    matches!(key, "enemy_1305_mhslim" | "enemy_1305_mhslim_2")
}

pub(super) fn handlers(key: &str, factory: &str, def: &Value, overrides: &Value) -> Result<Value> {
    match factory {
        ICEBREAKER => Ok(json!([{"hitOut":{"$callback":FROZEN_HIT}}])),
        ELEMENT if burn_variant(key) => Ok(json!([{"sil":false,"dealt":{"$callback":EP_DEALT}}])),
        BROOD => {
            // The other members of this family can also summon on a timer.
            let skills = overrides["skills"]
                .as_array()
                .or_else(|| def["skills"].as_array())
                .ok_or("missing enemy skills")?;
            if skills.iter().any(|sk| sk["prefabKey"] == "SummonToken") {
                return Err(format!("unmapped timed SummonToken on {key}"));
            }
            Ok(json!([{"sil":true,"death":{"$callback":BROOD_DEATH}}]))
        }
        _ => Err(format!("unmapped enemy kit \"{factory}\" on {key}")),
    }
}

impl Field {
    fn lock_gauges(&mut self, j: usize, element: &str, duration: f64, mods: Value) -> Result<()> {
        self.units[j].extras.as_mut().unwrap()["burstPending"][element] = json!(true);
        self.emit_burst(j, element)?;
        let key = format!("{element}Burst");
        self.replace(j, &key, duration, None, mods)?;
        let b = self.units[j]
            .buffs
            .iter_mut()
            .find(|b| b.key == key)
            .unwrap();
        b.flags = json!({"burstLock":true});
        b.visible = true;
        b.on_expire = Some(RESET.into());
        b.on_remove = Some(RESET.into());
        self.event(json!(["status", self.units[j].id, key, 1]));
        Ok(())
    }

    pub(super) fn start_enemy_neural(&mut self, i: usize, j: usize) -> Result<()> {
        let cfg = &FieldCatalog::pinned()?.enemy_neural;
        self.lock_gauges(j, "neural", cfg.duration, Value::Null)?;
        self.enemy_status_with_value(
            Some(i),
            j,
            "palsy",
            f64::INFINITY,
            false,
            super::statuses::StatusPayload::Strength(cfg.palsy),
        )?;
        if self.units[j].alive {
            self.neural_damage(j, cfg.elem_damage, i)?;
        }
        self.units[j].extras.as_mut().unwrap()["burstPending"]["neural"] = json!(false);
        Ok(())
    }

    pub(super) fn start_ally_burn(&mut self, i: usize, j: usize) -> Result<()> {
        let cfg = &FieldCatalog::pinned()?.ally_burn;
        if cfg.kind != "arts"
            || cfg.duration <= 0.
            || !matches!(self.units[j].kind.as_str(), "op" | "token")
        {
            return Err("unsupported ally burn burst".into());
        }
        self.lock_gauges(j, "burn", cfg.duration, json!({"resFlat":-cfg.res_down}))?;
        self.ally_burn_damage(j, cfg.damage, i)?;
        self.units[j].extras.as_mut().unwrap()["burstPending"]["burn"] = json!(false);
        Ok(())
    }

    pub(super) fn enemy_element_attack(&mut self, i: usize, j: usize) -> Result<()> {
        let u = &self.units[i];
        if !burn_variant(&u.def_id) {
            return Err(format!("unmapped element attack on {}", u.def_id));
        }
        let ratio = u.enemy_ability["t"]["EpDamage.attack@ep_damage_ratio"]
            .as_f64()
            .unwrap_or(0.);
        if ratio > 0. {
            self.units[i].read_stats()?;
            let raw = self.units[i].attack()? * ratio;
            self.element_hit(i, j, "burn", raw)?;
        }
        Ok(())
    }
}
