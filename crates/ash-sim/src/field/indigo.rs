//! Mystic storage is decided at the attack check. The released count belongs
//! to the first projectile, while the bind probability uses the skill at impact.
use super::{EntityId, Field, Result, SkillState, skill_windows::base_range};
use serde_json::{Map, Value, json};

pub(super) const DEPLOY: &str = "03e7b2a8d6aa1b50293d26115ab3448c98ebdac8a06dabea3430676c7a209998";
pub(super) const RETARGET: &str =
    "37c4596a64dbfd3b57fc5b59a19422a4d9735c334dff3e071a64edfca42d9a45";
pub(super) const CAN_ATTACK: &str =
    "21530bf2b36104b41ec7371a0d06ca030d79caf3780bf37839910ff23e8c3381";
pub(super) const START: &str = "40c455d1488ef6444ec66da7c6d78dda69d16831064274fc743d041195bbaf8b";
pub(super) const TICK: &str = "7af8bcd985afa08e49c81d8cda77a0241d46f24134102e822aa97ed068aa8a86";

pub(super) fn profile(p: &Map<String, Value>) -> bool {
    p.get("canAttack")
        .is_some_and(|v| v["$callback"] == CAN_ATTACK)
        && p.get("sub").is_some_and(|v| v == "mystic")
        && p.get("storeMax")
            .is_some_and(|v| v.as_u64().is_some_and(|n| (1..=4).contains(&n)))
        && [
            (
                "install",
                "582b2ecad946df2d38e793e41aaab874c2575b1ec533b457cbde79bbab6d1b0c",
            ),
            (
                "storeEnergy",
                "90dbc80f854ba2c9b445208dea3377da818b0aae79f480a50b734d1b5bdc3b58",
            ),
            (
                "releaseEnergy",
                "5f94b376a3c63c4c9364d9fc52b0a17cc4ed4891beb7b33a1a781bd6445003c0",
            ),
            (
                "hitsFn",
                "c0309a606b1a95397dcc4d59f2e8ae539943b3a9f5bdc4e11dba2749a58fd23a",
            ),
            (
                "afterHit",
                "90d0d7e1ec11c7b99f98b263577fad13c1768b830056985dc38a10a0c9843b09",
            ),
        ]
        .iter()
        .all(|(key, symbol)| p.get(*key).is_some_and(|v| v["$callback"] == *symbol))
}

pub(super) fn profile_key(k: &str) -> bool {
    matches!(
        k,
        "canAttack" | "storeEnergy" | "releaseEnergy" | "hitsFn" | "afterHit" | "storeMax"
    )
}

impl Field {
    pub(super) fn indigo_can_attack(&mut self, i: usize) -> Result<bool> {
        for id in self.ranked_targets(i, false)? {
            if !self.units[self.lookup(id)?].flag("bind") {
                return Ok(true);
            }
        }
        Ok(false)
    }

    pub(super) fn indigo_retarget(&mut self, i: usize, targets: &mut Vec<EntityId>) -> Result<()> {
        if !targets
            .iter()
            .any(|id| self.units[self.index[id]].flag("bind"))
        {
            return Ok(());
        }
        let mut candidates = self.ranked_targets(i, false)?;
        candidates.retain(|id| !self.units[self.index[id]].flag("bind"));
        candidates.truncate(targets.len());
        *targets = candidates;
        Ok(())
    }

    pub(super) fn store_energy(&mut self, i: usize) -> Result<()> {
        let u = &mut self.units[i];
        u.had_target = Some(false);
        let e = u.extras.as_mut().ok_or("missing mystic profile")?;
        let limit = e["combat"]["storeMax"]
            .as_u64()
            .ok_or("missing mystic limit")?;
        let n = e["trait"]["stored"]
            .as_u64()
            .ok_or("missing mystic store")?;
        if n < limit {
            e["trait"]["stored"] = json!(n + 1);
            u.attack_cd = u.attack_cd.max(u.interval());
        }
        Ok(())
    }

    pub(super) fn release_energy(&mut self, i: usize) -> Result<u64> {
        let e = self.units[i]
            .extras
            .as_mut()
            .ok_or("missing mystic profile")?;
        let n = e["trait"]["stored"]
            .as_u64()
            .ok_or("missing mystic store")?;
        if e["combat"]["storeMax"]
            .as_u64()
            .is_none_or(|limit| n > limit)
        {
            return Err("invalid mystic store".into());
        }
        e["trait"]["stored"] = json!(0);
        Ok(n)
    }

    pub(super) fn indigo_after_hit(&mut self, i: usize, j: usize) -> Result<()> {
        if !self.units[j].alive || self.units[j].side != "enemy" {
            return Ok(());
        }
        let talent = &self.operator_captures(i)?["talent"];
        let sk = self.units[i].skill.as_ref().ok_or("missing Indigo skill")?;
        let mut p = talent["prob"].as_f64().ok_or("missing bind probability")?;
        if sk["active"] == true {
            p *= sk["bb"]["talent_scale"].as_f64().unwrap_or(1.);
        }
        if p > 0. && self.draw() < p.min(1.) {
            self.enemy_status(
                Some(i),
                j,
                "bind",
                talent["duration"].as_f64().ok_or("missing bind duration")?,
                false,
            )?;
        }
        Ok(())
    }

    pub(super) fn indigo_search(
        &mut self,
        i: usize,
        sk: &mut SkillState,
        observe: &mut impl FnMut(&str, Option<u64>, &Self) -> Result<()>,
    ) -> Result<()> {
        // SEARCH checks the original range even when every enemy is bound.
        let u = &self.units[i];
        let extension = u.extras.as_ref().ok_or("missing Indigo state")?["baseExtend"]
            .as_f64()
            .ok_or("missing range extension")?;
        if sk["triggerAllies"] == true
            || sk["healSkill"] == true
            || !sk["triggerRanges"].as_array().is_some_and(Vec::is_empty)
            || base_range(u, &sk["endRules"], extension as i32)? != u.range
        {
            return Err("unmapped Indigo SEARCH condition".into());
        }
        if !self.ranked_targets(i, false)?.is_empty() {
            self.start_duration(i, sk, observe)?;
        }
        Ok(())
    }

    pub(super) fn indigo_tick(
        &mut self,
        i: usize,
        sk: &SkillState,
        observe: &mut impl FnMut(&str, Option<u64>, &Self) -> Result<()>,
    ) -> Result<()> {
        let bb = &sk["bb"];
        let interval = bb["indigo_s_2[damage].interval"]
            .as_f64()
            .filter(|v| *v >= self.dt)
            .ok_or("invalid Indigo damage period")?;
        let scale = bb["indigo_s_2[damage].atk_scale"]
            .as_f64()
            .ok_or("missing Indigo damage scale")?;
        let memory = &mut self.units[i].extras.as_mut().unwrap()["memory"];
        let acc = memory["indigoAcc"].as_f64().ok_or("missing Indigo clock")? + self.dt;
        if acc < interval - 1e-9 {
            memory["indigoAcc"] = json!(acc);
            return Ok(());
        }
        memory["indigoAcc"] = json!(acc - interval);
        let keys = self.units[i].range.clone();
        for id in self.range_candidates(&keys, &json!({"canHitFly":true}))? {
            let j = self.lookup(id)?;
            if self.units[j].flag("bind") {
                let raw = self.units[i].attack()? * scale;
                self.hit_damage(
                    i,
                    j,
                    "arts",
                    raw,
                    super::strike::HitOrigin::Periodic,
                    observe,
                )?;
            }
        }
        Ok(())
    }
}
