use super::SkillState;
use super::{Field, Result, Rule, Unit};
use serde_json::{Value, json};

pub(super) fn base_range(u: &Unit, rules: &Value, extension: i32) -> Result<Vec<i32>> {
    let mut cells: Vec<[i32; 2]> = serde_json::from_value(rules["grid"].clone())
        .map_err(|e| format!("invalid base range grid: {e}"))?;
    let mut row_ends = Vec::<[i32; 2]>::new();
    for &[row, col] in &cells {
        if let Some(end) = row_ends.iter_mut().find(|end| end[0] == row) {
            end[1] = end[1].max(col);
        } else {
            row_ends.push([row, col]);
        }
    }
    for [row, end] in row_ends {
        cells.extend((1..=extension.min(21)).map(|delta| [row, end + delta]));
    }
    let dir = &u.extras.as_ref().ok_or("missing facing")?["dir"];
    let mut keys = Vec::new();
    for [dr, dc] in cells {
        let (rr, cc) = match dir.as_str() {
            Some("RIGHT") => (dr, dc),
            Some("UP") => (dc, -dr),
            Some("LEFT") => (-dr, -dc),
            Some("DOWN") => (-dc, dr),
            _ => return Err(format!("unknown facing {dir}")),
        };
        let row = u.tile[0] + rr;
        let col = u.tile[1] + cc;
        let key = row * 21 + col;
        if (0..19).contains(&row) && (0..21).contains(&col) && !keys.contains(&key) {
            keys.push(key);
        }
    }
    let extra: Vec<i32> = serde_json::from_value(rules["extraKeys"].clone())
        .map_err(|e| format!("invalid extra range: {e}"))?;
    for key in extra {
        if !keys.contains(&key) {
            keys.push(key);
        }
    }
    Ok(keys)
}

impl Field {
    fn release_drones(&mut self, i: usize, sk: &mut SkillState, params: &Value) -> Result<()> {
        let u = &mut self.units[i];
        let id = u.id;
        let ext = u.extras.as_mut().ok_or("missing skill memory")?;
        let base = &mut sk["endRules"]["baseProfile"];
        let key = if base["funnelMul"]["$callback"].is_string() {
            "funnelMul"
        } else {
            "dmgMul"
        };
        let previous = base
            .get(key)
            .cloned()
            .unwrap_or_else(|| json!({"$undefined":true}));
        base[key] = Value::Null;
        ext["combat"] = base.clone();
        u.heal_plan = None;
        let restart = params["restart"]
            .as_bool()
            .ok_or("missing drone restart rule")?;
        let announce = params["announce"]
            .as_bool()
            .ok_or("missing drone FX rule")?;
        let count = params["n"].as_u64().ok_or("missing drone count")? as usize;
        let t = &ext["trait"];
        let ramp = if restart {
            Value::Null
        } else {
            t.get("funnelMap")
                .cloned()
                .unwrap_or_else(|| json!({"$map":[]}))
        };
        let scale = t
            .get("funnelScale")
            .cloned()
            .unwrap_or_else(|| json!({"$undefined":true}));
        ext["memory"]["kjeraRel"] = json!({"key":key,"mul":previous,"restart":restart,"ramp":ramp,
            "cd":0,"target":t["funnelTarget"],"scale":scale,"drones":vec![json!({"lock":null,"scale":null});count]});
        if announce {
            return Err(format!("drone release FX for entity {id}"));
        }
        Ok(())
    }

    fn instant_operator_cast(&self, i: usize, sk: &SkillState) -> bool {
        self.has_operator_captures(i)
            && (sk["kind"] == "instant"
                || (sk["kind"] == "charges"
                    && match sk["id"].as_str() {
                        Some("skchr_chnut_1") => {
                            sk["hasAttack"] == false
                                && sk["startRules"]["onStart"] == super::tier_one::CHESTNUT_START
                        }
                        Some("skchr_papyrs_1") => {
                            sk["hasAttack"] == true && sk["healSkill"] == true
                        }
                        Some("skchr_greyy2_2") => {
                            sk["hasAttack"] == false
                                && sk["startRules"]["onStart"] == super::bombarder::START
                        }
                        _ => false,
                    }))
    }

    pub(super) fn activate_before_attack(
        &mut self,
        i: usize,
        observe: &mut impl FnMut(&str, Option<u64>, &Self) -> Result<()>,
    ) -> Result<()> {
        let u = &self.units[i];
        let mut sk = u.skill.clone().ok_or("missing skill state")?;
        let rules = sk.get("startRules").cloned().ok_or("missing cast rules")?;
        let volley = rules["onStart"] == super::hunter::START
            && matches!(sk["kind"].as_str(), Some("charges" | "instant"));
        // S2 only changes the melee target count. Its declarative window
        // contains no attack callback or other captures to bind.
        let attack_window = self.has_operator_captures(i)
            || (sk["id"] == "skchr_astesi_2"
                && sk["kind"] == "duration"
                && rules["window"]["attack"] == json!({"hitAllBlocked":true})
                && rules["window"]["targeting"]["$undefined"] == true);
        let instant = self.instant_operator_cast(i, &sk);
        if sk["startRules"]["onStart"] == super::bombard::START && sk["kind"] == "ammo" {
            return self.begin_lock(i, &mut sk, observe);
        }
        if (!volley && !instant && sk["kind"] != "duration")
            || sk["rule"] != "DEFAULT"
            || sk["triggerAllies"] == true
            || (sk["healSkill"] == true
                && u.extras
                    .as_ref()
                    .is_none_or(|e| e["combat"]["heal"].is_null()))
            || (sk["hasAttack"] == true
                && !attack_window
                && rules["onStart"] != super::varkis::START)
            || sk["active"] == true
            || (rules["targeting"] != false
                && !(attack_window
                    && matches!(
                        sk["id"].as_str(),
                        Some(
                            "skchr_whitew_2"
                                | "skchr_leto_2"
                                | "skchr_pithst_1"
                                | "skchr_bluep_1"
                                | "skchr_kaitou_2"
                        )
                    )))
            || u.flag("silence")
            || (sk["manual"] == true
                && sk["opReadyAt"]
                    .as_f64()
                    .is_some_and(|t| self.time < t - super::EPS))
        {
            return Err("conditional attack skill activation".into());
        }
        // The selected enemy establishes the DEFAULT condition only when the live
        // range matches the initial trigger range. A changed range needs its own query.
        let end = &sk["endRules"];
        let e = u.extras.as_ref().ok_or("missing skill owner")?;
        let ext = e["baseExtend"]
            .as_f64()
            .ok_or("missing permanent range extension")?;
        if !end["extraKeys"].as_array().is_some_and(Vec::is_empty)
            || base_range(u, end, ext as i32)? != u.range
        {
            return Err("independent initial-range trigger query".into());
        }
        if volley {
            return self.hunter_volley(i, true, observe);
        }
        self.start_duration(i, &mut sk, observe)?;
        self.units[i].skill = Some(sk);
        Ok(())
    }

    fn apply_start_mods(&mut self, i: usize, sk: &SkillState, rules: &Value) -> Result<()> {
        let key = sk["_buffKey"].as_str().ok_or("missing skill buff key")?;
        if !rules["mods"].is_null() || !rules["flags"].is_null() {
            self.replace(i, key, f64::INFINITY, None, rules["mods"].clone())?;
            let b = self.units[i]
                .buffs
                .iter_mut()
                .find(|b| b.key == key)
                .unwrap();
            b.duration = None;
            b.time_left = None;
            b.flags = rules["flags"].clone();
            b.details.as_mut().ok_or("missing buff descriptor")?["tags"] = json!(["skill"]);
        }
        Ok(())
    }

    pub(super) fn start_deployment_passive(&mut self, i: usize, sk: &mut SkillState) -> Result<()> {
        let rules = sk["startRules"].clone();
        if !rules["onStart"].is_null() {
            return Err(format!("unmapped passive onStart {}", rules["onStart"]));
        }
        let id = self.units[i].id;
        sk["active"] = json!(true);
        self.apply_start_mods(i, sk, &rules)?;
        self.units[i]
            .attack_profile
            .as_mut()
            .ok_or("passive without combat profile")?
            .active = true;
        if sk["hasAttack"] == true || rules["targeting"] == true {
            if !rules["window"].is_object() {
                return Err("passive without attack/targeting descriptor".into());
            }
            self.apply_window(i, sk, &rules["window"])?;
        }
        if sk["duration"].as_f64().ok_or("missing passive duration")? <= 0.0 {
            self.event(json!(["skill", id, 1]));
            let due = self.time + 0.5;
            sk["skillAnimUntil"] = json!(due);
            let clock =
                &mut self.lifecycle.as_mut().ok_or("missing battle scheduler")?["schedulerSeq"];
            let seq = clock
                .as_u64()
                .and_then(|v| v.checked_add(1))
                .ok_or("invalid scheduler sequence")?;
            *clock = json!(seq);
            self.timers.push(super::Timer {
                seq,
                owner: Some(id),
                due,
                interval: 0.0,
                count: None,
                cancelled: false,
                holds_battle: None,
                members: None,
                rule: Rule::PassiveAnimationEnd,
            });
        }
        Ok(())
    }

    pub(super) fn start_duration(
        &mut self,
        i: usize,
        sk: &mut SkillState,
        observe: &mut impl FnMut(&str, Option<u64>, &Self) -> Result<()>,
    ) -> Result<()> {
        let u = &self.units[i];
        let id = u.id;
        let rules = sk["startRules"].clone();
        let locks = sk["kind"] == "ammo" && rules["onStart"] == super::bombard::START;
        let instant = self.instant_operator_cast(i, sk);
        if (!locks && !instant && sk["kind"] != "duration") || sk["active"] == true {
            return Err("unsupported cast window".into());
        }
        let charges = sk["charges"].as_f64().ok_or("missing charges")?;
        let max = sk["maxCharges"].as_f64().ok_or("missing max charges")?;
        if charges < 1.0 || !u.active() {
            return Err("cannot activate skill".into());
        }
        if max == 1.0 || charges >= max {
            sk["sp"] = json!(0);
        }
        sk["charges"] = json!(charges - 1.0);
        sk["activations"] = json!(sk["activations"].as_u64().ok_or("invalid cast count")? + 1);
        sk["lastStart"] = json!(self.time);
        if sk["manual"] == true {
            sk["opReadyAt"] = json!(self.time + 3.0);
        }
        sk["active"] = json!(true);
        if instant {
            sk["pending"] = sk["hasAttack"].clone();
        } else {
            sk["timeLeft"] = json!(sk["duration"].as_f64().ok_or("missing duration")?.max(0.01));
        }
        sk["ammoLeft"] = json!(0);
        sk["ammoMax"] = json!(0);
        if locks {
            let span = sk["duration"]
                .as_f64()
                .ok_or("missing ammo skill duration")?;
            sk["timeLeft"] = if span > 0.0 {
                json!(span)
            } else {
                json!({"$number":"Infinity"})
            };
            let ammo = sk["ammo"].as_f64().ok_or("missing ammo stock")?.max(1.0);
            sk["ammoLeft"] = json!(ammo);
            sk["ammoMax"] = json!(ammo);
        }
        self.apply_start_mods(i, sk, &rules)?;
        self.units[i].skill_active = true;
        self.units[i]
            .attack_profile
            .as_mut()
            .ok_or("missing attack profile")?
            .active = true;
        let attack = &rules["window"]["attack"];
        if instant && sk["pending"] == true {
            let captures = self.operator_captures(i)?;
            let attack = captures.get("attack").ok_or("missing instant attack")?;
            self.apply_window(
                i,
                sk,
                &json!({"attack":attack,"targeting":captures["targeting"]}),
            )?;
        } else if matches!(
            sk["id"].as_str(),
            Some("skchr_leto_2" | "skchr_pithst_1" | "skchr_kaitou_2")
        ) && rules["targeting"] == true
        {
            let targeting = self
                .operator_captures(i)?
                .get("targeting")
                .ok_or("missing captured skill targeting")?;
            self.apply_window(i, sk, &json!({"targeting":targeting}))?;
        } else if rules["targeting"] == true || (attack.is_object() && attack["$undefined"] != true)
        {
            self.apply_window(i, sk, &rules["window"])?;
        }
        self.event(json!(["skill", id, 1]));
        sk["skillAnimUntil"] = json!(self.time + 0.5);
        match rules["onStart"].as_str() {
            Some(super::gravel::START) if sk["id"] == super::gravel::SKILL => {
                self.gravel_shadow(i, sk)?;
            }
            Some(super::liesel::START) if sk["id"] == super::liesel::SKILL => {
                self.cast_liesel(i, sk)?;
            }
            Some(super::rosesa::START) if sk["id"] == super::rosesa::SKILL => {
                let [x, y] = self.units[i].position;
                self.event(json!(["fx","saltWard",x,y,{"id":id}]));
            }
            Some(super::bubble::START) if sk["id"] == super::bubble::SKILL => {
                self.start_counter(i)?;
            }
            Some(super::musha::START) if sk["id"] == super::musha::SKILL => {
                self.utage_breach(i, sk)?;
            }
            Some(super::skywalker::START) if sk["id"] == super::skywalker::SKILL => {
                self.release_blocked(i)?;
                let [x, y] = self.units[i].position;
                self.event(json!(["fx","takeoff",x,y,{"id":id}]));
            }
            Some(super::primcaster::START) if sk["id"] == "skchr_christ_2" => {
                self.cast_spirit(i, sk)?;
            }
            Some(super::podego::START) if sk["id"] == "skchr_podego_2" => {
                self.cast_spores(i, sk)?;
            }
            Some(super::tinman::START) if sk["id"] == super::tinman::SKILL => {
                self.cast_alchemy(i, sk)?;
            }
            Some(super::bombarder::START) if sk["id"] == "skchr_greyy2_2" => {
                self.cast_ball(i, sk)?;
            }
            Some(super::gifts::RAGE_START) if sk["id"] == super::gifts::RAGE => {
                self.acrbot_cleanse(i)?;
            }
            Some(super::indigo::START) if sk["id"] == "skchr_indigo_2" => {
                self.units[i].extras.as_mut().unwrap()["memory"]["indigoAcc"] = json!(0);
            }
            Some(super::tier_one::LETO_START) if sk["id"] == "skchr_leto_2" => {
                self.leto_start(i, sk, observe)?
            }
            Some(super::tier_one::BRANCH_START) if sk["id"] == "skchr_branch_2" => {
                self.branch_start(i, sk)?
            }
            Some(super::drones::CLICK_START) if sk["id"] == "skchr_cammou_2" => {
                self.click_start(i, sk)?;
            }
            Some(super::tier_one::CHESTNUT_START) if sk["id"] == "skchr_chnut_1" => {
                self.chestnut_start(i, sk)?;
            }
            Some(super::varkis::START) => self.set_varkis_decay(i, None)?,
            Some(super::caledo::START) if sk["id"] == super::caledo::SKILL => {
                self.caledo_mirror(i)?;
            }
            Some(super::vigil_dp::START) => {
                let memory = &mut self.units[i].extras.as_mut().unwrap()["memory"];
                memory["vigilAcc"] = json!(0);
                memory["vigilDp"] = json!(0);
            }
            Some("ed318fb32c3974e1164608fc5873443850b8b27d0407a6922564cacee9ca297a")
                if sk["id"] == "skchr_texas2_1" =>
            {
                let u = &mut self.units[i];
                let e = u.extras.as_mut().ok_or("missing Texas memory")?;
                e["memory"]["texasCasting"] = json!(true);
                let p = u.position;
                self.event(json!(["fx","swordRain",super::js_round(p[0]*100.0)/100.0,super::js_round(p[1]*100.0)/100.0,{"id":id}]));
                self.units[i].extras.as_mut().unwrap()["memory"]["texasCasting"] = json!(false);
            }
            Some(super::bombard::START) if locks => {
                let u = &mut self.units[i];
                let e = u.extras.as_mut().unwrap();
                e["memory"]["lemLocks"] = json!([]);
                e["memory"]["lemAcc"] = json!(
                    sk["bb"]["attack@aim_interval"]
                        .as_f64()
                        .unwrap_or(0.5)
                        .max(0.05)
                );
                e["combat"]["noAttack"] = json!(true);
                e["combat"]["isSkill"] = json!(true);
                u.attack_profile
                    .as_mut()
                    .unwrap()
                    .overrides
                    .insert("noAttack".to_owned(), json!(true));
            }
            None if rules["onStart"].is_null() => {}
            Some("6bf92ec8e717448dc87deb4ce5a998ab80264fea13c9fef7122eac4afe971d05") => {
                self.release_drones(i, sk, &rules["params"])?
            }
            Some("9e13f7b178c076605760da59ba096679c8ecc7417784736e23dbc915cc54e506") => {
                self.counsellor_start(i, sk)?
            }
            Some("e746b687f80c0f3d4a27b8c9f487ff225b8ab68fd73e26ae95e3d849980150ab") => {
                self.sword_start(i, sk, observe)?
            }
            Some("60e23d913f030e1ca26f9224b46fb6b715062ef68d36b526e4685749754174de") => {
                self.lure(i, sk)?
            }
            Some("3e850324482e00776cf8feeff33a19eafe286d870f01e357a8edf3cd0a0de7f0") => {
                self.shred_aura(i, sk, false)?
            }
            Some("9d8191991c11f976097e569920b3f8ac0ffcdc4747732d3d5126eec8dcbb07b0") => {
                let u = &mut self.units[i];
                let e = u.extras.as_mut().unwrap();
                if e["memory"]["bardBase"].is_null() {
                    e["memory"]["bardBase"] = json!(u.aura_ratio);
                }
                let ratio = sk["bb"]["attack@atk_to_hp_recovery_ratio"]
                    .as_f64()
                    .or(e["memory"]["bardBase"].as_f64())
                    .ok_or("missing bard ratio")?;
                u.aura_ratio = ratio;
                sk["endRules"]["baseProfile"]["auraRatio"] = json!(ratio);
                e["combat"]["auraRatio"] = json!(ratio);
                e["redist"] = json!(0);
                let [x, y] = u.position;
                self.event(json!(["fx","reweave",super::js_round(x*100.0)/100.0,super::js_round(y*100.0)/100.0,{"id":id}]));
            }
            _ => return Err(format!("unmapped skill onStart {}", rules["onStart"])),
        }
        self.dispatch_skill_start(i, sk, observe)?;
        if instant && sk["pending"] != true {
            self.end_skill_window(i, sk, false, observe)?;
        }
        Ok(())
    }

    fn grant_garrison_sp(&mut self, i: usize, payload: &Value) -> Result<()> {
        let source = &self.units[i];
        let mut keys = base_range(source, payload, 0)?;
        keys.retain(|&k| k != source.tile[0] * 21 + source.tile[1]);
        let amount = payload["sp"].as_f64().ok_or("missing skill garrison SP")?;
        for n in 0..self.allies.len() {
            let j = self.index[&self.allies[n]];
            let target = &self.units[j];
            if target.active()
                && target.kind == "op"
                && target.owner == self.units[i].owner
                && keys.contains(&(target.tile[0] * 21 + target.tile[1]))
            {
                self.gain_sp(j, amount, "garrison", false)?;
            }
        }
        Ok(())
    }

    pub(super) fn dispatch_skill_start(
        &mut self,
        i: usize,
        sk: &mut SkillState,
        observe: &mut impl FnMut(&str, Option<u64>, &Self) -> Result<()>,
    ) -> Result<()> {
        let id = self.units[i].id;
        let locks = sk["kind"] == "ammo" && sk["startRules"]["onStart"] == super::bombard::START;
        for h in self.hooks.get("skillStart").cloned().unwrap_or_default() {
            if let Rule::Librator { .. } = h.rule {
                if h.once {
                    return Err("one-shot librator skill hook".into());
                }
                if h.owner == Some(id) {
                    self.librator_stance(i, None)?;
                }
                continue;
            }
            if let Rule::DeployBond(rule @ super::deploy_bonds::DeployBond::KazWindow { .. }) =
                &h.rule
            {
                if h.once {
                    return Err("one-shot Kazimierz skill window".into());
                }
                self.deploy_bond(i, h.owner, false, rule)?;
                continue;
            }
            if !h.once {
                match &h.rule {
                    Rule::SkillGarrison { grants } => {
                        for row in grants.iter().filter(|g| g["id"] == id) {
                            let spec = &row["strings"];
                            if spec["garrison_type"] == "garrison_trigger_buff"
                                && row["spRange"].is_object()
                            {
                                self.grant_garrison_sp(i, &row["spRange"])?;
                                continue;
                            }
                            if spec["garrison_type"] != "garrison_add_bond"
                                || spec["bond_add_type"] != "by_count"
                                || !spec["conditionkey"].is_null()
                            {
                                return Err(format!("unmapped skill garrison {}", row["gid"]));
                            }
                            self.grant_holder_layers(i, row, true)?;
                        }
                        continue;
                    }
                    Rule::SandCast { player, members } => {
                        if members.contains(&id) {
                            self.lay_sand(i, player)?;
                        }
                        continue;
                    }
                    Rule::SargonSpeed {
                        members,
                        player,
                        no_stack,
                        base,
                        rate,
                        aspd,
                        cap,
                    } => {
                        if members.contains(&id) {
                            let p = self
                                .players
                                .iter()
                                .find(|p| p.id == *player)
                                .ok_or("missing Sargon player")?;
                            let layers = if *no_stack {
                                0.
                            } else {
                                p.counters.as_ref().ok_or("missing Sargon counters")?["bonds"]["sargonShip"]["layers"].as_f64().unwrap_or(0.).max(0.)
                                    +self.lifecycle.as_ref().unwrap()["layerState"]["temporary"][player]["sargonShip"].as_f64().unwrap_or(0.)
                            };
                            let duration = base + rate * layers;
                            if duration > 0.0 {
                                let key = "bond:sargon";
                                for &id in members {
                                    let j = self.lookup(id)?;
                                    if !self.units[j].active() || self.units[j].removed {
                                        continue;
                                    }
                                    let mut b = self.make_field_buff(
                                        key,
                                        duration,
                                        None,
                                        json!({"aspd":aspd}),
                                    )?;
                                    let d = b
                                        .details
                                        .as_mut()
                                        .ok_or("missing independent buff details")?;
                                    d["refresh"] = json!("independent");
                                    d["maxStacks"] = json!(cap);
                                    let u = &mut self.units[j];
                                    let mut prior =
                                        u.buffs.iter().enumerate().filter(|(_, b)| b.key == key);
                                    if prior.clone().count() >= *cap {
                                        let n = prior
                                            .by_ref()
                                            .min_by_key(|(_, b)| b.seq)
                                            .ok_or("invalid independent buff cap")?
                                            .0;
                                        let old = &u.buffs[n];
                                        if old.visible
                                            || old.on_remove.is_some()
                                            || old.status.is_some()
                                        {
                                            return Err(
                                                "unsupported independent buff removal".into()
                                            );
                                        }
                                        u.buffs.remove(n);
                                    }
                                    u.buffs.push(b);
                                    u.invalidate_stats();
                                }
                            }
                        }
                        continue;
                    }
                    Rule::SkillAudience { members, symbol } => {
                        if members.contains(&id) {
                            return Err(format!("skillStart subscriber {symbol} for member {id}"));
                        }
                        continue;
                    }
                    Rule::Unknown { symbol }
                        if h.owner != Some(id)
                            && matches!(
                                symbol.as_str(),
                                "e95de654114bc5841140414c2763939443efc1eb58d1f1ce6b2df2105726f371"
                                    | "7d27b0273c9d779d8d7ce68ce226adbae8facf04a174a941adbe1bd9ba1a3580"
                            ) =>
                    {
                        continue;
                    }
                    Rule::Unknown { symbol }
                        if symbol
                            == "2a655a57c8e9cf72c12490afffeffa58c7bb469b340b4859a72aa57609b6b233"
                            && (h.owner != Some(id)
                                || self.units[i].extras.as_ref().unwrap()["memory"]["texasRecastPending"]
                                    != true) =>
                    {
                        continue;
                    }
                    _ => {}
                }
            }
            if let Rule::InjuryAura(aura) = &h.rule {
                if h.once {
                    return Err("one-shot skillStart injury aura".into());
                }
                if h.owner == Some(id) {
                    self.sync_injury_aura(i, aura, None)?;
                }
                continue;
            }
            if !h.once
                && let Rule::AmmoTalent { delay, add, other } = h.rule
            {
                if locks {
                    let owner = self.lookup(h.owner.ok_or("missing ammo talent caster")?)?;
                    let t = &self.units[owner];
                    let u = &self.units[i];
                    if t.active()
                        && !t.hidden
                        && !t.removed
                        && t.deployed_at
                            .is_some_and(|since| self.time - since >= delay - 1e-6)
                    {
                        let n = if owner == i {
                            add
                        } else if u.kind == "op" && u.bonds.iter().any(|b| b == "lateranoShip") {
                            other
                        } else {
                            0.0
                        };
                        if n > 0.0 {
                            let current = sk["ammoLeft"].as_f64().ok_or("invalid ammo")? + n;
                            sk["ammoLeft"] = json!(current);
                            sk["ammoMax"] =
                                json!(current.max(sk["ammoMax"].as_f64().unwrap_or(0.0)));
                        }
                    }
                }
                continue;
            }
            if !h.once && matches!(&h.rule, Rule::Unknown{symbol} if symbol == super::hunter::BEAST)
            {
                if h.owner == Some(id) {
                    self.hunter_beast(i, sk, observe)?;
                }
                continue;
            }
            if !h.once
                && matches!(&h.rule,Rule::Unknown{symbol}
                if symbol=="e6a7433decc03f9979fba28ae432c85cac75c54e34bfd0a00863d0bd0f49ea60" && sk["kind"]!="ammo")
            {
                continue;
            }
            if !matches!(&h.rule,Rule::Unknown{symbol} if symbol=="f84943d176c45e634688aa326294888355b5c5fd39a3bf462e02814d4ffae7db" && !h.once)
            {
                return Err(format!("skillStart listener {:?}", h.rule));
            }
            if h.owner == Some(id) {
                let u = &mut self.units[i];
                if u.extras.as_ref().unwrap()["combat"]["sub"] != "phalanx" {
                    return Err("unmapped skillStart owner".into());
                }
                if let Some(n) = u.buffs.iter().position(|b| b.key == "trait:phalanxGuard") {
                    let b = &u.buffs[n];
                    if b.on_remove.is_some() || b.visible || b.status.is_some() {
                        return Err("custom guard removal".into());
                    }
                    u.buffs.remove(n);
                    u.invalidate_stats();
                }
            }
        }
        Ok(())
    }

    fn reset_profile(u: &mut Unit, profile: &Value) -> Result<()> {
        if !profile.is_object() {
            return Err("duration end without base combat profile".into());
        }
        let p = u.attack_profile.as_mut().ok_or("missing attack profile")?;
        p.active = false;
        p.overrides.clear();
        u.extras.as_mut().ok_or("missing combat profile")?["combat"] = profile.clone();
        u.heal_plan = None;
        u.act_mut().target_spec = Value::Object(
            [
                "hitSleep",
                "canHitFly",
                "dollHitsFly",
                "groundOnly",
                "skipEnemy",
                "fortress",
                "attackRangeRadius",
                "strictAttackRange",
                "priority",
                "hitAllBlocked",
                "maxTargets",
                "rangeTiles",
            ]
            .into_iter()
            .filter_map(|k| {
                profile
                    .get(k)
                    .filter(|v| !v.is_null())
                    .cloned()
                    .map(|v| (k.to_owned(), v))
            })
            .collect(),
        )
        .into();
        Ok(())
    }
    pub(super) fn end_duration(
        &mut self,
        i: usize,
        sk: &mut SkillState,
        observe: &mut impl FnMut(&str, Option<u64>, &Self) -> Result<()>,
    ) -> Result<()> {
        self.end_skill_window(i, sk, false, observe)
    }

    pub(super) fn end_skill_window(
        &mut self,
        i: usize,
        sk: &mut SkillState,
        duration_expired: bool,
        observe: &mut impl FnMut(&str, Option<u64>, &Self) -> Result<()>,
    ) -> Result<()> {
        let mut rules = sk
            .get("endRules")
            .ok_or("duration expiry needs base profile and onEnd rule")?
            .clone();
        let id = self.units[i].id;
        for key in ["active", "pending"] {
            sk[key] = json!(false);
        }
        for key in ["timeLeft", "ammoLeft", "ammoMax"] {
            sk[key] = json!(0);
        }
        self.units[i].skill_active = false;
        if rules["onEnd"] == "185a2ae03c725ec1bfe1e82800e51ce2c5b2954ca56c932baf9300923ac670d5" {
            Self::reset_profile(&mut self.units[i], &rules["baseProfile"])?;
            self.sword_end(i, sk, observe)?;
        }
        if rules["onEnd"] == "53a19ce6c9608c35bc699524fdc8e823c89e9fd2fb3a78008e5513e21495237f" {
            self.shred_aura(i, sk, true)?;
        }
        if rules["onEnd"] == super::vigil_dp::END {
            self.vigil_dp_end(i, sk, duration_expired)?;
        }
        if rules["onEnd"] == super::projectile_slow::END {
            self.change_enemy_shots(i, None)?;
        }
        if rules["onEnd"] == super::bombard::END {
            self.end_locks(i)?;
        }
        if rules["onEnd"] == super::caledo::END && sk["id"] == super::caledo::SKILL {
            self.remove_layer_buff(i, super::caledo::MIRROR)?;
        }
        if rules["onEnd"] == super::varkis::END {
            self.set_varkis_decay(
                i,
                Some(sk["bb"]["dynamic_dec_per_sec"].as_f64().unwrap_or(0.)),
            )?;
        }
        let landing =
            rules["onEnd"] == super::skywalker::END && sk["id"] == super::skywalker::SKILL;
        if landing {
            self.release_blocked(i)?;
        }
        let shadow = rules["onEnd"] == super::gravel::END && sk["id"] == super::gravel::SKILL;
        if shadow {
            self.remove_layer_buff(i, super::gravel::KEY)?;
        }
        let counter = rules["onEnd"] == super::bubble::END && sk["id"] == super::bubble::SKILL;
        if counter {
            self.remove_layer_buff(i, "bubble:counter")?;
        }
        let u = &mut self.units[i];
        match rules["onEnd"].as_str() {
            Some(_) if landing || counter || shadow => {}
            Some(super::tier_one::LETO_END) if sk["id"] == "skchr_leto_2" => {
                let profile = u.extras.as_mut().unwrap()["memory"]["letoProf"].take();
                if !profile.is_object() {
                    return Err("missing Leto base profile".into());
                }
                sk["endRules"]["baseProfile"] = profile.clone();
                rules["baseProfile"] = profile;
            }
            Some(super::drones::CLICK_END) if sk["id"] == "skchr_cammou_2" => {
                let rel = u.extras.as_mut().unwrap()["memory"]["cammou"].take();
                if rel["key"] != "funnelMul"
                    || rel["mul"]["$callback"] != super::drones::SINGLE_RAMP
                {
                    return Err("missing Click drone profile".into());
                }
                rules["baseProfile"]["funnelMul"] = rel["mul"].clone();
                sk["endRules"]["baseProfile"]["funnelMul"] = rel["mul"].clone();
            }
            Some(super::varkis::END) => {}
            Some(super::caledo::END) if sk["id"] == super::caledo::SKILL => {}
            Some("413ead5293194627f6627cda43552da2f03a02fbb3891624d1cb6278f01b3598")
                if sk["id"] == "skchr_texas2_1"
                    && u.extras.as_ref().unwrap()["memory"]["rainTimer"].is_null() => {}
            Some(super::bombard::END | super::vigil_dp::END | super::projectile_slow::END) => {}
            None if rules["onEnd"].is_null() => {}
            Some("53a19ce6c9608c35bc699524fdc8e823c89e9fd2fb3a78008e5513e21495237f") => {}
            Some("185a2ae03c725ec1bfe1e82800e51ce2c5b2954ca56c932baf9300923ac670d5") => {}
            Some("e8d0ddd191eaa1461c52d345bb00ddfb54f195a3b5a920768f41356394c7f712") => {
                if let Some(ratio) = u
                    .extras
                    .as_ref()
                    .and_then(|e| e["memory"]["bardBase"].as_f64())
                {
                    u.aura_ratio = ratio;
                    rules["baseProfile"]["auraRatio"] = json!(ratio);
                    sk["endRules"]["baseProfile"]["auraRatio"] = json!(ratio);
                }
            }
            Some("83a3163924a0f8fb106cbad5c2750c732571f7548365874bbaaa8ff06fa4d948") => {
                let ext = u.extras.as_mut().ok_or("missing drone state")?;
                let rel = ext["memory"]["kjeraRel"].take();
                if !rel.is_null() {
                    ext["trait"]["funnelTarget"] = rel["target"].clone();
                    ext["trait"]["funnelScale"] = rel["scale"].clone();
                    if !rel["ramp"].is_null() {
                        ext["trait"]["funnelMap"] = rel["ramp"].clone();
                    }
                    let key = rel["key"]
                        .as_str()
                        .ok_or("missing released drone modifier")?;
                    rules["baseProfile"][key] = rel["mul"].clone();
                    sk["endRules"]["baseProfile"][key] = rel["mul"].clone();
                }
            }
            _ => return Err(format!("unmapped skill onEnd {}", rules["onEnd"])),
        }
        Self::reset_profile(u, &rules["baseProfile"])?;
        let profile = &rules["baseProfile"];
        let key = sk["_buffKey"].as_str().ok_or("missing skill buff key")?;
        if let Some(pos) = u.buffs.iter().position(|b| b.key == key) {
            let buff = &u.buffs[pos];
            if buff.on_remove.is_some() || buff.visible || buff.status.is_some() {
                return Err(format!("custom skill buff removal {key}"));
            }
            u.buffs.remove(pos);
            u.invalidate_stats();
        }
        if rules["changesRange"] == true {
            u.read_stats()?;
            let stats = u.extras.as_ref().unwrap();
            let extension = stats.stat("rangeExtend").ok_or("missing range extension")?;
            let base_extension = stats.base_range_extension();
            u.range = base_range(u, &rules, extension as i32)?;
            let e = u.extras.as_mut().unwrap();
            e["rangeExtend"] = json!(extension);
            e["baseExtend"] = base_extension;
            sk["_trigKeys"] = Value::Null;
        }
        for hook in self.hooks.get("skillEnd").cloned().unwrap_or_default() {
            if let Rule::Librator { .. } = hook.rule {
                if hook.once {
                    return Err("one-shot librator skill hook".into());
                }
                if hook.owner == Some(id) {
                    self.librator_stance(i, Some(0.0))?;
                }
                continue;
            }
            if hook.once {
                return Err("one-shot skillEnd listener".into());
            }
            match &hook.rule {
                Rule::Unknown { symbol }
                    if symbol == super::tier_one::BRANCH_HEAL && hook.owner.is_some() =>
                {
                    if hook.owner == Some(id) && duration_expired && self.units[i].alive {
                        self.branch_recover(i)?;
                    }
                }
                Rule::InjuryAura(aura) => {
                    if hook.owner == Some(id) {
                        self.sync_injury_aura(i, aura, None)?;
                    }
                }
                Rule::Unknown { symbol }
                    if symbol
                        == "f84943d176c45e634688aa326294888355b5c5fd39a3bf462e02814d4ffae7db" =>
                {
                    if hook.owner != Some(id) || !self.units[i].alive {
                        continue;
                    }
                    if profile["sub"] != "phalanx" {
                        return Err("unknown owner skillEnd handler".into());
                    }
                    let mods = json!({"defPct":profile["guardDef"].as_f64().unwrap_or(2.0),"resFlat":profile["guardRes"].as_f64().unwrap_or(20.0)});
                    let key = "trait:phalanxGuard";
                    self.replace(i, key, f64::INFINITY, None, mods)?;
                    let b = self.units[i]
                        .buffs
                        .iter_mut()
                        .find(|b| b.key == key)
                        .unwrap();
                    b.duration = None;
                    b.time_left = None;
                }
                Rule::Unknown { symbol }
                    if symbol == super::skillful::SWIFT_END && hook.owner.is_none() =>
                {
                    self.units[i].skill = Some(sk.clone());
                    self.swift_skill_end(i)?;
                    *sk = self.units[i].skill.as_ref().unwrap().clone();
                }
                Rule::SandCast { player, members } if !hook.once => {
                    if members.contains(&id) {
                        self.scan_sand(player)?;
                    }
                }
                Rule::SkillAudience { members, .. } if !members.contains(&id) => {}
                Rule::Unknown { symbol }
                    if symbol
                        == "63ee06092e750ac25940dd4e6dbef586d8cf042fc644b22f6f11504454884d37" =>
                {
                    if hook.owner == Some(id) {
                        let u = &mut self.units[i];
                        if let Some(n) = u.buffs.iter().position(|b| b.key == "billro:keep") {
                            let buff = &u.buffs[n];
                            if buff.visible || buff.on_remove.is_some() || buff.status.is_some() {
                                return Err("unmapped visible Billro skill-end buff removal".into());
                            }
                            u.buffs.remove(n);
                            u.invalidate_stats();
                        }
                    }
                }
                other => return Err(format!("unmapped skillEnd listener {other:?}")),
            }
        }
        if sk["kind"] != "passive" {
            self.event(json!(["skill", id, 0]));
        }
        Ok(())
    }
}
