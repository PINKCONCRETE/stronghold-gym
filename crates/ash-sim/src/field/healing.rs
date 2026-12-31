use super::{Field, Result, Rule, Unit, js_round, strike::CombatGuard};
use serde_json::{Value, json};

// detmath.powi uses split products so all chain lengths round identically to the frozen engine.
pub(super) fn chain_falloff(base: f64, mut n: u64) -> f64 {
    fn product((a, al): (f64, f64), (b, bl): (f64, f64)) -> (f64, f64) {
        let split = |x: f64| {
            let t = 134217729.0 * x;
            let hi = t - (t - x);
            (hi, x - hi)
        };
        let (ah, ar) = split(a);
        let (bh, br) = split(b);
        let p = a * b;
        let e = ((ah * bh - p) + ah * br + ar * bh) + ar * br + (a * bl + al * b);
        let s = p + e;
        (s, e - (s - p))
    }
    if base == 0.0 {
        return if n % 2 == 1 { base } else { 0.0 };
    }
    let mut power = (base, 0.0);
    let mut result = (1.0, 0.0);
    while n > 0 {
        if n % 2 == 1 {
            result = product(result, power);
        }
        n /= 2;
        if n > 0 {
            power = product(power, power);
        }
    }
    result.0 + result.1
}

#[derive(Clone, Copy, Debug, serde::Serialize, serde::Deserialize)]
#[serde(tag = "effect", rename_all = "snake_case", deny_unknown_fields)]
pub(super) enum HealTalent {
    Shield {
        scale: f64,
        boost: f64,
        duration: f64,
    },
    SkillBoost {
        ratio: f64,
        boost: f64,
    },
    Sp {
        amount: f64,
    },
}

/// Static checks shared by repeated target scans. Replacing the combat
/// profile clears this plan, even if the replacement is for one skill only.
#[derive(Debug, Clone, Copy)]
pub(super) struct HealPlan {
    ratio: f64,
    min_hp: f64,
    chain: bool,
    multi: usize,
    conditional: bool,
}

impl HealPlan {
    fn new(p: &Value, gospel: bool) -> Self {
        let h = &p["heal"];
        let chain = h["mode"] == "chain";
        let extended =
            gospel && p["sub"] == "physician" && h["mode"] == "single" && p["maxTargets"] == 2;
        let multi = if extended {
            2
        } else if h["mode"] == "multi" && p["sub"] == "ringhealer" {
            h["count"].as_u64().unwrap_or(3).max(1) as usize
        } else {
            0
        };
        Self {
            ratio: h["elementHealRatio"].as_f64().unwrap_or(0.0),
            min_hp: h["hpAtMost"].as_f64().unwrap_or(0.0),
            chain,
            multi,
            conditional: !p["afterAttack"].is_null()
                || !p["canAttack"].is_null()
                || !p["targeting"].is_null()
                || !(h["mode"] == "single"
                    || multi > 0
                    || chain
                    || (h == true && h["mode"].is_null()))
                || (p["maxTargets"] != 1 && !extended)
                || !h["farMul"].is_null(),
        }
    }
}

impl Unit {
    fn blocks_ally_healing(&self) -> bool {
        self.flag("noHeal")
            || self
                .extras
                .as_ref()
                .is_some_and(|e| e["combat"]["noHeal"] == true)
    }
}

impl Field {
    /// The map medic checks her skill grid even while her ordinary heals
    /// still use the smaller base grid. Only the extra heal tests isolation.
    pub(super) fn has_injured_ally(&mut self, i: usize, keys: &[i32]) -> Result<bool> {
        for n in 0..self.allies.len() {
            let j = self.lookup(self.allies[n])?;
            let a = &mut self.units[j];
            if !a.active()
                || a.hidden
                || a.kind == "device"
                || !keys.contains(&(a.tile[0] * 21 + a.tile[1]))
            {
                continue;
            }
            a.read_stats()?;
            if (i == j || !a.blocks_ally_healing())
                && a.hp < a.cached_max.ok_or("missing max HP")? - 1e-6
            {
                return Ok(true);
            }
        }
        Ok(false)
    }

    fn touch_extra_heal(&mut self, i: usize, j: usize, amount: f64) -> Result<()> {
        if amount <= 0. {
            return Ok(());
        }
        let source = self.units[i].id;
        let a = &mut self.units[j];
        a.read_stats()?;
        let mut best = j;
        let mut lowest = a.hp / a.cached_max.ok_or("missing primary max HP")?;
        let pos = a.position;
        let tile = a.tile;
        for n in 0..self.allies.len() {
            let k = self.lookup(self.allies[n])?;
            let b = &mut self.units[k];
            if k == j
                || !b.active()
                || b.hidden
                || b.kind == "device"
                || (tile[0] - b.tile[0]).abs() + (tile[1] - b.tile[1]).abs() != 1
            {
                continue;
            }
            let dx = b.position[0] - pos[0];
            let dy = b.position[1] - pos[1];
            if dx * dx + dy * dy > 1. + super::EPS {
                continue;
            }
            b.read_stats()?;
            if (b.id != source && b.flag("isolated")) || b.blocks_ally_healing() {
                continue;
            }
            let ratio = b.hp / b.cached_max.ok_or("missing secondary max HP")?;
            if ratio < lowest - super::EPS {
                lowest = ratio;
                best = k;
            }
        }
        self.apply_direct_heal(i, best, amount)
    }

    pub(super) fn healing_attack(
        &mut self,
        i: usize,
        observe: &mut impl FnMut(&str, Option<u64>, &Self) -> Result<()>,
    ) -> Result<()> {
        let u = &mut self.units[i];
        let id = u.id;
        let sk = u.skill.as_ref().ok_or("missing healing skill state")?;
        let clock = sk.clock();
        let touch = sk["id"] == super::map_medics::GOSPEL
            && sk["onHit"] == super::map_medics::EXTRA
            && sk["rule"] == "ACTIVE_RANGE"
            && u.kind == "token";
        let gospel = u.skill_active && touch;
        let extra = if gospel {
            sk["bb"]["attack@addition_heal_scale"]
                .as_f64()
                .ok_or("missing extra heal ratio")?
        } else {
            0.
        };
        let HealPlan {
            ratio,
            min_hp,
            chain,
            multi,
            conditional,
        } = *u
            .heal_plan
            .get_or_insert_with(|| HealPlan::new(&u.extras.as_ref().unwrap()["combat"], gospel));
        let armed = sk["charges"].as_f64().is_some_and(|n| n >= 1.0);
        let may_cast = armed
            && !u.skill_active
            && !u.flag("silence")
            && sk["rule"] == "DEFAULT"
            && !(sk["manual"] == true
                && sk["opReadyAt"]
                    .as_f64()
                    .is_some_and(|t| self.time < t - super::EPS));
        let trigger_allies = may_cast && sk["triggerAllies"] == true;
        let charged_chain = clock.pending && chain && sk["id"] == "skchr_papyrs_1";
        if conditional
            || (clock.pending && !charged_chain)
            || clock.conditional_heal
            || u.custom_heal_through
            || (u.skill_active && !sk["onAttack"].is_null())
            || u.add("maxTargets") != 0.0
        {
            return Err("conditional/multi-target healing attack".into());
        }
        let medic = u.skill_active
            && self.hooks.get("beforeAttack").is_some_and(|hs| {
                hs.iter().any(|h| {
                    h.owner == Some(id)
                        && matches!(
                            h.rule,
                            Rule::CombatGuard {
                                guard: CombatGuard::MedicPriority
                            }
                        )
                })
            });
        let rider = if u.skill_active {
            sk["onHit"].as_str()
        } else {
            None
        };
        let quercus = rider == Some(super::tier_one::QUERCUS_HIT);
        if u.skill_active
            && !quercus
            && !gospel
            && rider.is_some_and(|r| {
                r != "2e3a965a29545d0120161ffdcb81d66049c7de60fb3e04552076729541fa0e1a"
            })
        {
            return Err("unknown healing skill onHit".into());
        }
        let bonus = if u.skill_active && rider.is_some() {
            sk["bb"]["trait_scale"].as_f64().unwrap_or(1.0)
        } else {
            1.0
        };
        let mut best: Option<(usize, f64, f64, u32, f64)> = None;
        let mut group = Vec::new();
        for n in 0..self.allies.len() {
            let j = self.lookup(self.allies[n])?;
            let a = &self.units[j];
            if !a.active()
                || a.kind == "device"
                || a.hidden
                || !self.units[i].range.contains(&(a.tile[0] * 21 + a.tile[1]))
            {
                continue;
            }
            let a = &mut self.units[j];
            a.read_stats()?;
            if i != j && a.blocks_ally_healing() {
                continue;
            }
            let max = a.cached_max.ok_or("missing max HP")?;
            let hp = a.hp / max;
            let gauges = a.extras.as_ref().unwrap()["elem"]
                .as_object()
                .ok_or("missing gauges")?;
            let gauge = if medic || ratio > 0.0 {
                gauges
                    .values()
                    .filter_map(Value::as_f64)
                    .fold(0.0, f64::max)
            } else {
                0.0
            };
            if (a.hp < max - 1e-6 || (ratio > 0.0 && gauge > 0.0))
                && (min_hp <= 0.0 || hp <= min_hp + 1e-9)
            {
                let rank = if medic { -gauge } else { 0.0 };
                if multi > 0 {
                    group.push((j, hp, a.deploy_seq));
                }
                // Keep the first equal entry, as in the stable target sort.
                if best.is_none_or(|(_, priority, health, seq, _)| {
                    rank.total_cmp(&priority)
                        .then(hp.total_cmp(&health))
                        .then(a.deploy_seq.cmp(&seq))
                        .is_lt()
                }) {
                    best = Some((j, rank, hp, a.deploy_seq, gauge));
                }
            }
        }
        let Some((j, _, _, _, gauge)) = best else {
            if trigger_allies {
                return Err("charged healing skill ally condition".into());
            }
            self.units[i].had_target = Some(false);
            return Ok(());
        };
        self.units[i].had_target = Some(true);
        if may_cast {
            self.activate_before_attack(i, observe)?;
            return self.healing_attack(i, observe);
        }
        if armed
            && !touch
            && self.units[i]
                .skill
                .as_ref()
                .is_some_and(|sk| sk["rule"] != "DEFAULT")
            && !self.units[i].skill_active
        {
            return Err("unmapped healing trigger rule".into());
        }
        let p = &self.units[i].extras.as_ref().unwrap()["combat"];
        let h = &p["heal"];
        let chain_count = h["count"]
            .as_f64()
            .filter(|v| *v != 0.0)
            .unwrap_or(3.0)
            .max(1.0);
        let falloff = h["falloff"].as_f64().unwrap_or(0.25);
        let scale = p["atkScale"].as_f64().unwrap_or(1.0) * p["healScale"].as_f64().unwrap_or(1.0);
        let vis = p["projectile"].as_str().unwrap_or("none").to_owned();
        let target = self.units[j].id;
        self.strike_hooks("beforeAttack", i, j)?;
        let ext = self.units[i].extras.as_mut().unwrap();
        if medic {
            ext["memory"]["haroldHalf"] = json!({"$set":if gauge>500.0{vec![target]}else{vec![]}});
        }
        ext["attacks"] = json!(ext["attacks"].as_u64().ok_or("missing attacks")? + 1);
        ext["lastAttack"] = json!(self.time);
        let life = self.lifecycle.as_mut().unwrap();
        life["attackSeq"] = json!(life["attackSeq"].as_u64().ok_or("missing sequence")? + 1);
        self.event(json!(["atk", id, target, vis]));
        if self.record_events {
            observe("allyTarget", Some(id.into()), self)?;
        }
        let atk = self.units[i].attack()?;
        let amount = atk * (scale * self.units[i].mul("atkScaleMul")?);
        self.heal_element(j, atk * ratio)?;
        self.apply_direct_heal(i, j, amount)?;
        if gospel && amount > 0. {
            // The extra target uses post-heal HP, while the amount uses
            // pre-boost ATK. This runs once, even with two patients.
            let memory = &mut self.units[i].extras.as_mut().unwrap();
            memory["memory"]["touchExtraAt"] = memory["attacks"].clone();
            self.touch_extra_heal(i, j, amount * extra)?;
        }
        // Selection is a snapshot taken before the first heal in the group.
        // All patients share one attack sequence, animation and SP gain.
        if multi > 0 {
            group.sort_by(|a, b| a.1.total_cmp(&b.1).then(a.2.cmp(&b.2)));
            for (k, _, _) in group.into_iter().take(multi).skip(1) {
                self.event(json!(["atk", id, self.units[k].id, vis]));
                if self.record_events {
                    observe("allyTarget", Some(id.into()), self)?;
                }
                let attack = self.units[i].attack()?;
                let amount = attack * (scale * self.units[i].mul("atkScaleMul")?);
                self.apply_direct_heal(i, k, amount)?;
            }
        }
        if quercus {
            self.quercus_hit(i, j)?;
        }
        if chain {
            let mut seen = vec![j];
            let mut previous = j;
            for bounce in 1..(chain_count.ceil() as u64) {
                let tile = self.units[previous].tile;
                let mut best: Option<usize> = None;
                for n in 0..self.allies.len() {
                    let k = self.lookup(self.allies[n])?;
                    let u = &mut self.units[k];
                    if !u.active()
                        || u.hidden
                        || u.kind == "device"
                        || seen.contains(&k)
                        || (u.tile[0] - tile[0]).abs() > 1
                        || (u.tile[1] - tile[1]).abs() > 1
                    {
                        continue;
                    }
                    if k != i {
                        u.read_stats()?;
                        if u.flag("isolated") || u.blocks_ally_healing() {
                            continue;
                        }
                    }
                    if let Some(old) = best {
                        self.units[k].read_stats()?;
                        self.units[old].read_stats()?;
                        let a = &self.units[k];
                        let b = &self.units[old];
                        let ratio = a.hp / a.cached_max.ok_or("missing chain target max HP")?;
                        let old_ratio = b.hp / b.cached_max.ok_or("missing chain target max HP")?;
                        if ratio >= old_ratio - 1e-12
                            && ((ratio - old_ratio).abs() > 1e-12
                                || a.aggro_order() <= b.aggro_order())
                        {
                            continue;
                        }
                    }
                    best = Some(k);
                }
                let Some(k) = best else {
                    break;
                };
                seen.push(k);
                self.event(json!([
                    "atk",
                    self.units[previous].id,
                    self.units[k].id,
                    "chainHeal"
                ]));
                if self.record_events {
                    observe("allyTarget", Some(self.units[previous].id.into()), self)?;
                }
                self.units[k].read_stats()?;
                self.apply_direct_heal(i, k, amount * chain_falloff(1.0 - falloff, bounce))?;
                previous = k;
            }
        }
        if medic && gauge > 500.0 && bonus > 1.0 {
            self.heal_element(j, atk * ratio * (bonus - 1.0))?;
        }
        self.strike_hooks("attack", i, j)?;
        // All bounces, including their shields, share the pending cast.
        if charged_chain {
            let mut sk = self.units[i].skill.take().ok_or("missing charged heal")?;
            self.end_skill_window(i, &mut sk, false, observe)?;
            self.units[i].skill = Some(sk);
            self.units[i].read_stats()?;
        }
        self.units[i].attack_cd = self.units[i].interval();
        Ok(())
    }
    pub(super) fn apply_direct_heal(&mut self, i: usize, j: usize, amount: f64) -> Result<()> {
        self.apply_heal_visibility(i, j, amount, false)
    }

    pub(super) fn apply_heal_visibility(
        &mut self,
        i: usize,
        j: usize,
        amount: f64,
        silent: bool,
    ) -> Result<()> {
        self.apply_heal(i, j, amount, silent, false)
    }

    pub(super) fn apply_heal(
        &mut self,
        i: usize,
        j: usize,
        amount: f64,
        silent: bool,
        ignore_heal_free: bool,
    ) -> Result<()> {
        // Direct skills bypass normal patient selection. A valid target
        // can receive elemental recovery while rejecting an ally's HP heal.
        let patient = &self.units[j];
        if !patient.active() || patient.removed {
            return Ok(());
        }
        if i != j {
            if self.units[i].custom_heal_through {
                return Err("unmapped healThrough on direct healing".into());
            }
            if patient.blocks_ally_healing() {
                return Ok(());
            }
        }
        let target = patient.id;
        if (ignore_heal_free || !self.units[j].flag("healFree")) && !self.units[j].boss_pool {
            let mut amt = amount
                * self.units[i].mul("healingDealtMul")?
                * self.units[j].mul("healingTakenMul")?;
            if amt > 0.0 {
                let count = self.hooks.get("heal").map_or(0, Vec::len);
                for n in 0..count {
                    let h = &self.hooks["heal"][n];
                    if !h.once
                        && h.owner.is_some()
                        && matches!(&h.rule,Rule::Unknown{symbol} if symbol==super::tier_one::CHESTNUT_HEAL)
                    {
                        if h.owner == Some(self.units[i].id) {
                            self.chestnut_heal(i, j)?;
                        }
                        continue;
                    }
                    let talent = match &h.rule {
                        Rule::HealTalent(t) => Some(*t),
                        Rule::Unknown { symbol } if h.owner == Some(self.units[i].id) => {
                            self.map_heal_talent(i, symbol)?
                        }
                        _ => None,
                    };
                    if let Some(talent) = talent {
                        if h.once {
                            return Err("one-shot heal talent".into());
                        }
                        if h.owner == Some(self.units[i].id) {
                            match talent {
                                HealTalent::Shield {
                                    scale,
                                    boost,
                                    duration,
                                } => {
                                    let skill = self.units[i].skill_active
                                        && self.units[i]
                                            .skill
                                            .as_ref()
                                            .is_some_and(|s| s["pending"] == true);
                                    self.units[i].read_stats()?;
                                    let shield = self.units[i].attack()?
                                        * scale
                                        * (if skill { boost } else { 1. });
                                    let key = "papyrs:shield";
                                    let prior = self.units[j]
                                        .buffs
                                        .iter()
                                        .any(|b| b.status.as_deref().unwrap_or(&b.key) == key);
                                    self.replace(
                                        j,
                                        key,
                                        duration,
                                        Some(self.units[i].id),
                                        Value::Null,
                                    )?;
                                    let buff = self.units[j]
                                        .buffs
                                        .iter_mut()
                                        .find(|b| b.key == key)
                                        .unwrap();
                                    buff.visible = true;
                                    let details = buff
                                        .details
                                        .as_mut()
                                        .ok_or("missing heal shield details")?;
                                    details["shield"] = json!(shield);
                                    details["tags"] = json!(["talent"]);
                                    if !prior {
                                        self.event(json!(["status", target, key, 1]));
                                    }
                                }
                                HealTalent::SkillBoost { ratio, boost } => {
                                    if self.units[i].skill_active && boost != 1. && ratio > 0. {
                                        let max = self.units[j]
                                            .cached_max
                                            .ok_or("missing max HP for skill heal")?;
                                        if self.units[j].hp / max < ratio - super::EPS {
                                            amt *= boost;
                                        }
                                    }
                                }
                                HealTalent::Sp { amount } => {
                                    if self.units[j].kind != "device"
                                        && self.units[j]
                                            .skill
                                            .as_ref()
                                            .is_some_and(|s| s["noSkill"] != true)
                                    {
                                        self.gain_sp(j, amount, "talent", false)?;
                                    }
                                }
                            }
                        }
                        continue;
                    }
                    if !h.once
                        && h.owner.is_some()
                        && h.owner != Some(self.units[i].id)
                        && matches!(&h.rule,Rule::Unknown{symbol}|Rule::ExceptRegen{symbol} if matches!(symbol.as_str(),
                                "fca31882b4f02d751542062096dbcaff28ae94792b07e2555a469759b6affee7" |
                                "b4eea2745549fc67a66e42cc46a8424b90cf305a3c204fe173f4806f8918ba91" |
                                super::map_medics::TOUCH_MULTIPLIER |
                                super::map_medics::MEDIC_HEAL_SP))
                    {
                        continue;
                    }
                    if !matches!(&h.rule,Rule::ExceptRegen{symbol} if symbol=="c61026be3fe8a3c5266d21ca7c003d143abc20ecfac54a4dcc704dce800cf479")
                        || h.once
                        || self.units[j].buffs.iter().any(|b| b.key == "ab:bleed")
                    {
                        return Err(format!("heal hook on {target}"));
                    }
                }
                self.units[j].read_stats()?;
                let a = &mut self.units[j];
                let max = a.cached_max.unwrap();
                let actual = amt.min(max - a.hp).max(0.0);
                a.hp = (a.hp + actual).min(max);
                self.units[i].heal += actual;
                if let Some(p) = self
                    .players
                    .iter_mut()
                    .find(|p| Some(&p.id) == self.units[i].owner.as_ref())
                {
                    p.healing += actual;
                }
                if (actual > 0.0 && !self.hooks.apply_hp_change(&mut self.units[j])?)
                    || self.hooks.contains_key("modifierApplied")
                {
                    return Err("post-healing event".into());
                }
                if actual >= 0.5 && !silent {
                    self.event(json!(["heal", target, js_round(actual)]));
                }
            }
        }
        Ok(())
    }

    pub(super) fn heal_element(&mut self, j: usize, amount: f64) -> Result<()> {
        if amount <= 0.0 {
            return Ok(());
        }
        let u = &mut self.units[j];
        if u.flag("burstLock") {
            return Ok(());
        }
        let e = u.extras.as_mut().unwrap();
        if e["burstPending"]
            .as_object()
            .is_some_and(|o| o.values().any(|v| v == true))
        {
            return Ok(());
        }
        for val in e["elem"]
            .as_object_mut()
            .ok_or("missing element gauges")?
            .values_mut()
        {
            let before = val.as_f64().ok_or("invalid element gauge")?;
            if before > 0.0 {
                *val = json!(before - before.min(amount))
            }
        }
        Ok(())
    }
}
