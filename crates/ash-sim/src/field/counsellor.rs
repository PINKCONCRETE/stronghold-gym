use super::SkillState;
use super::{Field, Result, Unit, skill_windows::base_range};
use serde_json::{Value, json};

fn grid_keys(u: &Unit, grid: &Value, extend: i32) -> Result<Vec<i32>> {
    base_range(u, &json!({"grid":grid,"extraKeys":[]}), extend)
}

impl Field {
    pub(super) fn range_candidates(&mut self, keys: &[i32], spec: &Value) -> Result<Vec<u32>> {
        let board = self.board.as_ref().ok_or("missing enemy index")?;
        let buckets = if spec["rangeTiles"] == true {
            &board.tile_buckets
        } else {
            &board.buckets
        };
        let mut candidates = Vec::new();
        for &key in keys {
            if let Some(ids) = buckets.get(key) {
                for &id in ids {
                    if !candidates.contains(&id) {
                        candidates.push(id)
                    }
                }
            }
        }
        let mut targets = Vec::new();
        for id in candidates {
            let j = self.lookup(id)?;
            if self.units[j].selectable(spec)? {
                targets.push(id)
            }
        }
        Ok(targets)
    }

    pub(super) fn active_range(
        &mut self,
        i: usize,
        sk: &mut SkillState,
        observe: &mut impl FnMut(&str, Option<u64>, &Self) -> Result<()>,
    ) -> Result<()> {
        let u = &self.units[i];
        let tg = &sk["startRules"]["window"]["targeting"];
        let gospel = sk["id"] == super::map_medics::GOSPEL
            && sk["rule"] == "ACTIVE_RANGE"
            && sk["healSkill"] == true
            && sk["triggerEnemies"] == false
            && sk["onHit"] == super::map_medics::EXTRA;
        if !tg.is_object()
            || !sk["triggerGrid"].is_array()
            || (sk["healSkill"] == true && !gospel)
            || sk["triggerAllies"] == true
        {
            return Err(format!("unsupported ACTIVE_RANGE predicate {}", sk["id"]));
        }
        let ext = u.extras.as_ref().unwrap();
        let custom = sk["rule"] == "CUSTOM_RANGE";
        let extend = if custom || tg["noRangeExtend"] == true {
            0
        } else {
            ext.stat("baseRangeExtend")
                .ok_or("missing trigger range extension")? as i64
        };
        sk.trigger_keys(u.tile, &ext["dir"], extend, |grid| {
            grid_keys(u, grid, extend as i32)
        })?;
        let keys = sk.range_keys();
        if gospel {
            if self.has_injured_ally(i, keys)? {
                self.start_duration(i, sk, observe)?;
            }
            return Ok(());
        }
        let custom_spec;
        let spec = if custom {
            custom_spec = json!({"canHitFly":true});
            &custom_spec
        } else {
            &sk["endRules"]["baseProfile"]
        };
        let hit = !self.range_candidates(keys, spec)?.is_empty();
        if !hit {
            if custom && self.board.as_ref().unwrap().ally_targets.is_empty() {
                return Ok(());
            }
            let u = &self.units[i];
            if !self.board.as_ref().unwrap().ally_targets.is_empty() || spec["fortress"] == true {
                return Err("additional ACTIVE_RANGE trigger targets".into());
            }
            for id in u.act().blocking.clone() {
                let j = self.lookup(id)?;
                if self.units[j].act().blocked_by == Some(self.units[i].id)
                    && self.units[j].selectable(spec)?
                {
                    return self.start_duration(i, sk, observe);
                }
            }
            let mut found = false;
            for rule in sk["triggerRanges"]
                .as_array()
                .ok_or("missing trigger ranges")?
            {
                if rule["$callback"]
                    != "5142372a68f9746a6ba408784d77b7b8b133001553216f21c099b4e5609055d3"
                {
                    return Err(format!("unmapped trigger range {rule}"));
                }
                if !self
                    .range_candidates(keys, &json!({"canHitFly":true}))?
                    .is_empty()
                {
                    found = true;
                    break;
                }
            }
            if !found {
                return Ok(());
            }
        }
        self.start_duration(i, sk, observe)
    }

    pub(super) fn apply_window(
        &mut self,
        i: usize,
        sk: &mut SkillState,
        window: &Value,
    ) -> Result<()> {
        let u = &mut self.units[i];
        let tg = &window["targeting"];
        let atk = &window["attack"];
        let profile = &sk["endRules"]["baseProfile"];
        let mut combat = profile.clone();
        combat["isSkill"] = json!(true);
        if let Some(ov) = atk.as_object().filter(|_| atk["$undefined"] != true) {
            for (k, v) in ov {
                let dest = match k.as_str() {
                    "onHit"
                        if matches!(
                            v["$callback"].as_str(),
                            Some(
                                super::sword::DIRECTIONAL_PUSH
                                    | super::varkis::HIT
                                    | super::tier_one::MOUSSE_HIT
                                    | super::tier_one::FROSTLEAF_HIT
                                    | super::skywalker::HIT
                                    | super::tier_one::AOSTA_HIT
                            )
                        ) =>
                    {
                        "skillOnHit"
                    }
                    "onEachHit" => "skillOnEachHit",
                    "atkScale" => "atkScale",
                    "dmgType" | "heal"
                        if sk["id"] == "skchr_quercu_2"
                            || (k == "dmgType" && sk["id"] == "skchr_whitew_2" && v == "arts") =>
                    {
                        let value = if k == "heal" { json!(true) } else { v.clone() };
                        u.attack_profile
                            .as_mut()
                            .unwrap()
                            .overrides
                            .insert(k.clone(), value);
                        k.as_str()
                    }
                    "healScale" | "projectile" if sk["id"] == "skchr_quercu_2" => k.as_str(),
                    "healScale" if sk["id"] == "skchr_papyrs_1" => "healScale",
                    "dmgMul"
                        if sk["id"] == "skchr_whitew_2"
                            && v["$callback"] == super::tier_one::LAPPLAND_DAMAGE =>
                    {
                        "dmgMul"
                    }
                    "splashRadius" if sk["id"] == "skchr_meteo_1" => "splashRadius",
                    "hits" if sk["id"] == "skchr_swllow_2" => "hits",
                    "chain" if sk["id"] == "skchr_halo_1" => "chain",
                    "canHitFly" | "groundOnly" | "hitAllBlocked" | "maxTargets" | "priority"
                    | "strictAttackRange" | "attackRangeRadius" | "rangeTiles" => {
                        let target = std::sync::Arc::make_mut(&mut u.act_mut().target_spec);
                        if v.is_null() {
                            target
                                .as_object_mut()
                                .ok_or("missing target profile")?
                                .remove(k);
                        } else {
                            target[k] = v.clone();
                        }
                        k.as_str()
                    }
                    "noAttack" => {
                        u.attack_profile
                            .as_mut()
                            .unwrap()
                            .overrides
                            .insert(k.clone(), v.clone());
                        "noAttack"
                    }
                    other => return Err(format!("unmapped skill attack override {other}")),
                };
                combat[dest] = v.clone();
            }
        }
        for key in ["maxTargets", "priority", "allInRange", "canHitFly"] {
            if let Some(v) = tg.get(key).filter(|v| !v.is_null()) {
                combat[key] = v.clone();
                if key == "allInRange" {
                    u.attack_profile
                        .as_mut()
                        .unwrap()
                        .overrides
                        .insert(key.into(), v.clone());
                } else {
                    std::sync::Arc::make_mut(&mut u.act_mut().target_spec)[key] = v.clone();
                }
            }
        }
        u.extras.as_mut().unwrap()["combat"] = combat;
        u.heal_plan = None;
        if sk["endRules"]["changesRange"] == true {
            u.read_stats()?;
            let stats = u.extras.as_ref().unwrap();
            let ext = stats.stat("rangeExtend").ok_or("missing range extension")?;
            let base = stats.base_range_extension();
            let custom = sk["rule"] == "CUSTOM_RANGE";
            let extend = if custom || tg["noRangeExtend"] == true {
                0.0
            } else {
                ext
            };
            let mut range = sk["endRules"].clone();
            if tg["rangeGrid"].is_array() {
                range["grid"] = tg["rangeGrid"].clone()
            }
            u.range = base_range(
                u,
                &range,
                (extend + tg["rangeExtend"].as_f64().unwrap_or(0.0)) as i32,
            )?;
            let e = u.extras.as_mut().unwrap();
            e["rangeExtend"] = json!(ext);
            e["baseExtend"] = base;
            sk["_trigKeys"] = Value::Null;
        }
        Ok(())
    }

    pub(super) fn counsellor_line(
        &mut self,
        i: usize,
        first: usize,
        targets: &mut Vec<u32>,
    ) -> Result<()> {
        let u = &self.units[i];
        let sideways = matches!(
            u.extras.as_ref().unwrap()["dir"].as_str(),
            Some("UP" | "DOWN")
        );
        let axis = if sideways { 0 } else { 1 };
        let main = super::js_round(self.units[first].position[axis]);
        let primary = self.units[first].id;
        let keys = u.range.clone();
        let mut spec = u.skill.as_ref().unwrap()["endRules"]["baseProfile"].clone();
        spec["canHitFly"] = json!(true);
        let mut line = Vec::new();
        for id in self.range_candidates(&keys, &spec)? {
            let e = &self.units[self.lookup(id)?];
            if id == primary {
                continue;
            }
            if e.has_body_rect {
                return Err(format!("line strike body rectangle {id}"));
            }
            if e.position[axis].round_ties_even() == main {
                line.push(id)
            }
        }
        if !line.is_empty() {
            targets.truncate(1);
            targets.extend(line)
        }
        Ok(())
    }
    pub(super) fn add_owner_dp(&mut self, i: usize, amount: f64) {
        self.credit_dp(i, amount, false);
    }

    pub(super) fn credit_dp(&mut self, i: usize, amount: f64, attributed: bool) {
        let unit = &self.units[i];
        let Some(p) = self
            .players
            .iter_mut()
            .find(|p| Some(&p.id) == unit.owner.as_ref())
        else {
            return;
        };
        let before = p.dp;
        p.dp = (p.dp + amount).clamp(0., self.dp_max);
        let delta = p.dp - before;
        if !attributed
            || delta == 0.
            || !unit.active()
            || unit.hidden
            || self
                .lifecycle
                .as_ref()
                .is_none_or(|l| l["resourceNumbers"] != true)
        {
            return;
        }
        let sub = unit
            .extras
            .as_ref()
            .and_then(|ex| ex["combat"]["sub"].as_str());
        if amount > 0. && matches!(sub, Some("agent" | "charger" | "pioneer"))
            || amount < 0. && sub == Some("merchant")
        {
            self.event(json!(["resource", unit.id, "cost", delta, sub]));
        }
    }

    pub(super) fn counsellor_start(&mut self, i: usize, sk: &SkillState) -> Result<()> {
        self.add_owner_dp(
            i,
            sk["bb"]["svash2_s_3[start_cost].cost"]
                .as_f64()
                .unwrap_or(0.0),
        );
        let mem = &mut self.units[i].extras.as_mut().unwrap()["memory"];
        mem["svashDpAcc"] = json!(0);
        mem["svashReveal"] = json!(0.25);
        if mem["svashSwapped"] == true {
            return Ok(());
        }
        mem["svashSwapped"] = json!(true);
        let owner = &self.units[i].owner;
        let cost = |u: &Unit| {
            u.extras.as_ref().unwrap()["memory"]["svashCostBase"]
                .as_f64()
                .or_else(|| u.base["cost"].as_f64())
                .ok_or("missing waiting cost".to_string())
        };
        let mut waiting = Vec::new();
        for &id in &self.allies {
            let j = self.lookup(id)?;
            let a = &self.units[j];
            if j != i && a.kind == "op" && !a.alive && !a.removed && &a.owner == owner {
                waiting.push((j, id, cost(a)?));
            }
        }
        if waiting.len() < 2 {
            return Ok(());
        }
        waiting.sort_by(|a, b| b.2.total_cmp(&a.2).then(a.1.cmp(&b.1)));
        let mut hi = waiting[0];
        for &(j, id, c) in &waiting {
            let profession = self.units[j]
                .deployment
                .as_ref()
                .and_then(|d| d.profession.as_deref())
                .ok_or("missing waiting profession")?;
            if matches!(profession, "WARRIOR" | "CASTER" | "SNIPER") {
                hi = (j, id, c);
                break;
            }
        }
        let lo = *waiting.iter().rev().find(|a| a.0 != hi.0).unwrap();
        if hi.2 != lo.2 {
            for (j, value) in [(hi.0, lo.2), (lo.0, hi.2)] {
                let a = &mut self.units[j];
                let mem = &mut a.extras.as_mut().unwrap()["memory"];
                if let Some(original) = mem["svashCostBase"].as_f64() {
                    a.base["cost"] = json!(
                        (value
                            - (original
                                - a.base["cost"].as_f64().ok_or("missing waiting cost")?))
                        .max(0.0)
                    );
                    mem["svashCostBase"] = json!(value);
                } else {
                    a.base["cost"] = json!(value)
                }
            }
        }
        Ok(())
    }

    pub(super) fn counsellor_tick(&mut self, i: usize, sk: &SkillState) -> Result<()> {
        let bb = &sk["bb"];
        let interval = bb["svash2_s_3[cost].interval"]
            .as_f64()
            .unwrap_or(2.0)
            .max(0.1);
        let mem = &self.units[i].extras.as_ref().unwrap()["memory"];
        let mut acc = mem["svashDpAcc"].as_f64().ok_or("missing DP timer")? + self.dt;
        let reveal = mem["svashReveal"].as_f64().ok_or("missing reveal timer")? + self.dt;
        while acc >= interval - super::EPS {
            acc -= interval;
            self.add_owner_dp(i, bb["svash2_s_3[cost].cost"].as_f64().unwrap_or(1.0));
        }
        let mem = &mut self.units[i].extras.as_mut().unwrap()["memory"];
        mem["svashDpAcc"] = json!(acc);
        mem["svashReveal"] = json!(reveal);
        if reveal < 0.25 - super::EPS {
            return Ok(());
        }
        mem["svashReveal"] = json!(0);
        let keys = grid_keys(
            &self.units[i],
            &sk["startRules"]["window"]["targeting"]["rangeGrid"],
            0,
        )?;
        let mut targets = Vec::new();
        for &id in &self.enemies {
            let j = self.lookup(id)?;
            let e = &mut self.units[j];
            if !e.active() || e.hidden {
                continue;
            }
            e.read_stats()?;
            if e.flag("untargetable") {
                continue;
            }
            if e.body_overlaps(&self.spawn_config.defs, &keys)? {
                targets.push(id);
            }
        }
        self.rank_enemies(i, &mut targets, None)?;
        for id in targets {
            let j = self.lookup(id)?;
            self.enemy_status(Some(i), j, "reveal", 0.5, false)?;
        }
        Ok(())
    }
}
