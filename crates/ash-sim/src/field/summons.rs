use super::{
    AttackProfile, DeployFilter, Field, Hook, Result, Rule, Timer, Unit, js_round, movement::Action,
};
use crate::rng::Rng;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

pub(super) enum SummonSource {
    Operator(u32),
    Pursuit,
}

// Both stage obstacles and temporary summons start with empty combat ledgers.
pub(super) fn ally_extras(
    dir: &str,
    immune: &Value,
    tags: &Value,
    owner: Option<u32>,
    pursuit: bool,
) -> super::stats::Extras {
    json!({
        "immune":immune,"defTags":tags,"enemyProfile":null,"removedReason":null,"cachedStats":null,"combat":null,
        "dmg":0,"kills":0,"attacks":0,"elem":{"burn":0,"neural":0,"necrosis":0,"apoptosis":0,"anger":0,"erosion":0},
        "burstPending":null,"trait":{},"memory":if pursuit{json!({"lethaniaPursuit":true})}else{json!({})},"ownerUnit":owner,"countdown":null,
        "deathAt":null,"dir":dir,"redist":null,"noInspire":false,"terrainImmune":false,
        "snow":null,"snowS2":null,"rangeExtend":null,"baseExtend":null,"respawnAt":null,"rateSent":null,
        "rateDirty":false,"cachedInterval":null,"lastAttack":null,"hadEnemies":null,"emptyInit":null
    }).into()
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub(super) struct Lethania {
    pid: String,
    dir: String,
    members: Vec<u32>,
    atk: f64,
    atk_per: f64,
    power: bool,
    note: String,
    chorus: String,
    has_note: bool,
    has_chorus: bool,
    no_stack: bool,
    temporary: f64,
    cap: f64,
    prob: f64,
    per: f64,
    max: f64,
    big_prob: f64,
    big_per: f64,
    big_max: f64,
}

impl Field {
    pub(super) fn death_handlers(
        &mut self,
        killer: Option<usize>,
        victim: usize,
        observe: &mut impl FnMut(&str, Option<u64>, &Self) -> Result<()>,
    ) -> Result<()> {
        let count = self.hooks.get("death").map_or(0, Vec::len);
        for n in 0..count {
            let hook = &self.hooks["death"][n];
            if let Rule::AcrbotExplosion {
                scale,
                radius,
                stun,
            } = hook.rule
            {
                if hook.once || hook.owner.is_none() {
                    return Err("invalid Acrbot death hook".into());
                }
                if hook.owner == Some(self.units[victim].id)
                    && self.units[victim]
                        .extras
                        .as_ref()
                        .is_some_and(|e| e["removedReason"] == "killed")
                {
                    self.acrbot_explosion(victim, scale, radius, stun, observe)?;
                }
                continue;
            }
            if hook.skillful_change() {
                self.refresh_skillful(Some(victim))?;
                continue;
            }
            if let Rule::AllyFallCommand {
                player,
                key,
                step,
                cap,
            } = &hook.rule
            {
                if hook.once || hook.owner.is_some() {
                    return Err("invalid command death listener".into());
                }
                if self.units[victim].kind == "op" {
                    self.ally_fall_command(victim, &player.clone(), &key.clone(), *step, *cap)?;
                }
                continue;
            }
            if hook.cannon_listener(super::salt_cannon::DEATH) {
                if self.units[victim].is_salt_cannon() {
                    self.salt_removed(victim)?;
                }
                continue;
            }
            if let Rule::IndomDeath { seats } = &hook.rule {
                if hook.once || hook.owner.is_some() {
                    return Err("invalid indomitable death listener".into());
                }
                self.indom_death(victim, &seats.clone(), observe)?;
                continue;
            }
            if let Rule::NearbyDeathHeal { grid, ratio } = &hook.rule {
                if hook.once {
                    return Err("one-shot nearby death heal".into());
                }
                if self.units[victim].side == "enemy"
                    && self.units[victim].extras.as_ref().unwrap()["removedReason"] == "killed"
                {
                    self.nearby_death_heal(
                        hook.owner.ok_or("missing death heal owner")?,
                        victim,
                        grid.clone(),
                        *ratio,
                    )?;
                }
                continue;
            }
            if !hook.once
                && matches!(&hook.rule, Rule::Unknown { symbol }
                if symbol == "840753512d5e24bb0b81f05dda0517755e39e2716d2b28e54c41e63920a5cce0")
            {
                let i = self.lookup(hook.owner.ok_or("missing Touch death listener owner")?)?;
                self.touch_ally_exit(i, victim)?;
                continue;
            }
            if !hook.once && self.inactive_death_hook(hook, victim)? {
                continue;
            }
            if let Rule::InjuryAura(aura) = &hook.rule {
                if hook.once {
                    return Err("one-shot injury aura".into());
                }
                self.sync_injury_aura(
                    self.lookup(hook.owner.ok_or("missing aura owner")?)?,
                    &aura.clone(),
                    None,
                )?;
                continue;
            }
            if matches!(&hook.rule,Rule::Unknown{symbol} if symbol=="43f40c651e334d6478734f626f5d406212fc059c1b16466fad33bfaa5fa43cd7")
            {
                if hook.once {
                    return Err("one-shot wanted cleanup".into());
                }
                self.wanted_death(victim)?;
            } else if matches!(
                hook.rule,
                Rule::CombatGuard {
                    guard: super::strike::CombatGuard::DeathWatch
                }
            ) && self.units[victim].enemy_ability["list"]
                .as_array()
                .is_some_and(|list| list.iter().any(|a| !a["death"].is_null()))
            {
                if hook.once
                    || !self.lifecycle.as_ref().unwrap()["deathWatch"]
                        .as_array()
                        .is_some_and(Vec::is_empty)
                {
                    return Err("death watch subscribers".into());
                }
                let abilities = self.units[victim].enemy_ability["list"]
                    .as_array()
                    .unwrap()
                    .clone();
                for ability in abilities {
                    if ability["death"].is_null() {
                        continue;
                    }
                    if ability["sil"] == true {
                        self.units[victim].read_stats()?;
                        if self.units[victim].flag("silence") {
                            continue;
                        }
                    }
                    match ability["death"]["$callback"].as_str() {
                        Some(super::effects::DEATH_BOOM) => self.death_blast(victim, observe)?,
                        Some(super::enemy_zones::POLLUTED_DEATH) => self.begin_pollution(victim)?,
                        Some(super::splits::DEATH) => self.on_split_death(victim)?,
                        Some(super::reborn::REPLACE) => self.schedule_replacement(victim, false)?,
                        Some(super::enemy_traits::BROOD_DEATH) => {
                            self.schedule_replacement(victim, true)?
                        }
                        Some(super::reborn::DEATH) => self.sync_reborn_blocker(victim, None)?,
                        other => return Err(format!("unmapped enemy death ability {other:?}")),
                    }
                }
            } else if let Rule::LethaniaDeath(spec) = &hook.rule {
                if hook.once {
                    return Err("one-shot death subscription".into());
                }
                self.lethania_death(victim, &spec.clone(), observe)?;
            } else if let Rule::RedeployTalent { mul } = hook.rule {
                if hook.once {
                    return Err("one-shot redeploy talent".into());
                }
                self.reduce_redeploy_time(hook.owner.ok_or("missing talent owner")?, victim, mul)?;
            } else if matches!(
                hook.rule,
                Rule::CombatGuard {
                    guard: super::strike::CombatGuard::OperatorDeath,
                    ..
                }
            ) && self.units[victim].kind == "op"
            {
                if hook.once {
                    return Err("one-shot item death listener".into());
                }
                self.lifecycle.as_mut().unwrap()["itemField"]["$map"]
                    .as_array_mut()
                    .ok_or("missing item field cache")?
                    .clear();
            } else {
                // Only victim-only guards can dispatch without a killer.
                let source = match killer {
                    Some(k) => k,
                    None if matches!(
                        hook.rule,
                        Rule::CombatGuard {
                            guard: super::strike::CombatGuard::DeathWatch
                                | super::strike::CombatGuard::OperatorDeath,
                            ..
                        }
                    ) =>
                    {
                        victim
                    }
                    None => return Err(format!("death without killer: {:?}", hook.rule)),
                };
                self.strike_hook_slice("death", source, victim, n..n + 1)?;
            }
        }
        Ok(())
    }

    fn lethania_death(
        &mut self,
        victim: usize,
        spec: &Lethania,
        observe: &mut impl FnMut(&str, Option<u64>, &Self) -> Result<()>,
    ) -> Result<()> {
        let u = &self.units[victim];
        let owned = u.owner.as_ref() == Some(&spec.pid);
        if owned && u.def_id == spec.chorus {
            return Err("refresh Lethania chorus aura on death".into());
        }
        if !matches!(
            u.extras.as_ref().and_then(|e| e["removedReason"].as_str()),
            Some("killed" | "falldown")
        ) {
            return Ok(());
        }
        if u.side != "enemy" && !(spec.power && owned && u.kind == "op") {
            return Ok(());
        }
        let pos = u.position;
        let alive = self
            .allies
            .iter()
            .filter(|id| {
                let a = &self.units[self.index[id]];
                a.alive
                    && a.kind == "token"
                    && a.owner.as_ref() == Some(&spec.pid)
                    && (a.def_id == spec.note || a.def_id == spec.chorus)
            })
            .count();
        if alive as f64 >= spec.cap {
            return Ok(());
        }
        let counters = self
            .players
            .iter()
            .find(|p| p.id == spec.pid)
            .and_then(|p| p.counters.as_ref())
            .ok_or("missing Lethania owner")?;
        let layers = if spec.no_stack {
            0.0
        } else {
            counters["bonds"]["lethaniaShip"]["layers"]
                .as_f64()
                .unwrap_or(0.0)
                .max(0.0)
                + spec.temporary
        };
        let mut rng = Rng::from_state(self.rng);
        let roll = rng.next_f64();
        self.rng = rng.state();
        if roll >= spec.max.min(spec.prob + spec.per * layers) {
            return Ok(());
        }
        let big =
            spec.power && rng.next_f64() < spec.big_max.min(spec.big_prob + spec.big_per * layers);
        self.rng = rng.state();
        let (key, exists) = if big {
            (&spec.chorus, spec.has_chorus)
        } else {
            (&spec.note, spec.has_note)
        };
        if !exists {
            return Ok(());
        }
        let Some([r, c]) = self
            .spawn_config
            .nearest_walk_tile(self.board.as_ref().unwrap(), pos)
        else {
            return Ok(());
        };
        observe(&format!("summon:{}:{key}@{r},{c}", spec.pid), None, self)?;
        self.spawn_pursuer(spec, key, [r, c], layers, observe)
    }

    pub(super) fn allocate_summon(
        &mut self,
        pid: &str,
        source: SummonSource,
        key: &str,
        [r, c]: [i32; 2],
        dir: &str,
        def: &Value,
    ) -> Result<usize> {
        let (owner, pursuit) = match source {
            SummonSource::Operator(id) => (Some(id), false),
            SummonSource::Pursuit => (None, true),
        };
        let mut base = def["stats"].clone();
        base.as_object_mut().ok_or("missing token stats")?.extend(
            def["overrides"]
                .as_object()
                .ok_or("missing token overrides")?
                .clone(),
        );
        let hp = base["maxHp"].as_f64().ok_or("missing token maximum HP")?;
        let damage = def["damage"].as_str().ok_or("missing token damage type")?;
        let pos = [f64::from(c), f64::from(r)];
        self.entity_seq = self.entity_seq.checked_add(1).ok_or("entity ID overflow")?;
        let id = self.entity_seq;
        let i = self.units.len();
        let u = Unit {
            id,
            kind: "token".into(),
            side: "ally".into(),
            def_id: key.into(),
            owner: Some(pid.into()),
            nation: def["nation"].as_str().map(str::to_owned),
            bonds: serde_json::from_value(def["bonds"].clone()).map_err(|e| e.to_string())?,
            base,
            hp,
            equivalent_refresh: false,
            dirty: true,
            aura_ratio: 0.1,
            tile: [r, c],
            position: pos,
            terrain_mem: json!({}).into(),
            action: Some(Action::summon(pos, damage.into(), pursuit)),
            extras: Some(ally_extras(
                dir,
                &def["immune"],
                &def["tags"],
                owner,
                pursuit,
            )),
            ..Unit::default()
        };
        self.units.push(u);
        self.index.insert(id, i);
        self.allies.push(id);
        if pursuit {
            self.pursuing_tokens.push(i);
        }
        if let Some(rosters) = self
            .lifecycle
            .as_mut()
            .and_then(|l| l.get_mut("settlement"))
            .and_then(|s| s.get_mut("rosters"))
        {
            rosters[pid]
                .as_array_mut()
                .ok_or("missing owner's unit roster")?
                .push(json!([id, null, def["name"]]));
        }
        Ok(i)
    }

    pub(super) fn install_inert_token(&mut self, i: usize, def: &Value) -> Result<()> {
        let id = self.units[i].id;
        let skill = &def["skill"];
        let damage = def["damage"].as_str().ok_or("missing token damage")?;
        let profile = &def["profile"];
        let u = &mut self.units[i];
        u.extras.as_mut().unwrap()["combat"] = profile.clone();
        u.heal_plan = None;
        u.act_mut().target_spec = Value::Object(
            [
                "canHitFly",
                "groundOnly",
                "attackRangeRadius",
                "hitAllBlocked",
                "maxTargets",
            ]
            .iter()
            .filter_map(|&k| profile.get(k).cloned().map(|v| (k.into(), v)))
            .collect(),
        )
        .into();
        u.attack_profile = Some(AttackProfile {
            no_attack: profile["noAttack"] == true,
            dmg_type: Some(damage.to_owned()),
            ..Default::default()
        });
        u.skill = Some(Self::inert_skill(id, skill)?);
        Ok(())
    }

    pub(super) fn inert_skill(id: u32, skill: &Value) -> Result<super::SkillState> {
        let never = json!({"$number":"-Infinity"});
        serde_json::from_value(
            json!({"id":skill["id"].as_str().unwrap_or("skill"),"kind":"instant","spType":skill["spType"].as_str().unwrap_or("time"),"rule":"DEFAULT","noSkill":true,
            "active":false,"pending":false,"sp":0,"charges":0,"maxCharges":1,"baseSpCost":0,"_spCostMul":1,
            "timeLeft":0,"duration":0,"ammoLeft":0,"ammoMax":0,"opReadyAt":never,"nextCastAt":never,"manual":skill["skillType"].as_str().unwrap_or("MANUAL").eq_ignore_ascii_case("manual"),
            "triggerAllies":false,"healSkill":false,"triggerRanges":[],"bb":{},"_trigKeys":null,"_trigSet":null,
            "activations":0,"lastStart":never,"ammo":0,"initSp":0,"triggerEnemies":false,"triggerHpAtMost":1,
            "triggerGrid":null,"attackTriggerRanges":{"$set":[]},"_buffKey":format!("skill:{id}"),
            "hasAttack":false,"onHit":null,"onAttack":null,"onTick":null})).map_err(|e|format!("invalid inert skill: {e}"))
    }

    fn spawn_pursuer(
        &mut self,
        spec: &Lethania,
        key: &str,
        [r, c]: [i32; 2],
        layers: f64,
        observe: &mut impl FnMut(&str, Option<u64>, &Self) -> Result<()>,
    ) -> Result<()> {
        let def = self
            .spawn_config
            .summons
            .as_ref()
            .and_then(|defs| defs.get(key))
            .cloned()
            .ok_or_else(|| format!("missing summon definition {key}"))?;
        let i = self.allocate_summon(
            &spec.pid,
            SummonSource::Pursuit,
            key,
            [r, c],
            &spec.dir,
            &def,
        )?;
        let id = self.units[i].id;
        let pos = self.units[i].position;
        observe("tokenAllocated", Some(id.into()), self)?;
        if key == spec.chorus
            || def["abnormal"] != json!(["healFree"])
            || def["untargetable"] != false
            || !def["skill"].is_null()
            || !def["profile"]["install"].is_null()
        {
            return Err(format!("token {id} ({key}) requires a different setup kit"));
        }
        self.install_inert_token(i, &def)?;
        // setupUnit installs noHeal first; the Lethania kit replaces it with healFree.
        for flags in [
            json!({"noHeal":true}),
            json!({"noHeal":true,"healFree":true}),
        ] {
            self.replace(i, "trait:abnormal", f64::INFINITY, None, Value::Null)?;
            let b = self.units[i]
                .buffs
                .iter_mut()
                .find(|b| b.key == "trait:abnormal")
                .unwrap();
            b.flags = flags;
            b.duration = None;
            b.time_left = None;
            *b.details.as_mut().unwrap() = super::buff_list::BuffDetails::persistent();
        }
        let hooks = self.hooks.entry("tick".to_string()).or_default();
        let index = hooks.partition_point(|h| h.priority.unwrap_or(0.0) >= 0.0);
        hooks.insert(
            index,
            Hook {
                owner: Some(id),
                once: false,
                priority: None,
                rule: Rule::PursuitTick,
            },
        );
        observe("tokenSetup", Some(id.into()), self)?;
        self.deploy_pursuer(i, &def, &spec.dir, observe)?;
        let target_spec = self.units[i].act().target_spec.clone();
        let radius = target_spec["attackRangeRadius"]
            .as_f64()
            .ok_or("missing birth radius")?;
        let targets = self.radial(pos, radius, true, &target_spec)?;
        let a = self.units[i].act_mut();
        a.birth_cell = json!({"row":r,"col":c});
        a.birth_ids = json!(targets);
        a.birth_local = !targets.is_empty();
        self.birth_block(i, &targets)?;
        let ratio = def["bleed"].as_f64().ok_or("missing self-loss ratio")?;
        let interval = def["interval"]
            .as_f64()
            .ok_or("missing self-loss interval")?;
        if ratio > 0.0 && interval > 0.0 {
            let interval = interval.max(1.0 / 30.0);
            let life = self.lifecycle.as_mut().unwrap();
            let seq = life["schedulerSeq"]
                .as_u64()
                .ok_or("missing scheduler sequence")?
                .checked_add(1)
                .ok_or("scheduler overflow")?;
            life["schedulerSeq"] = json!(seq);
            self.timers.push(Timer {
                holds_battle: None,
                members: None,
                seq,
                owner: Some(id),
                due: self.time + interval,
                count: Some(0),
                interval,
                cancelled: false,
                rule: Rule::SelfLoss { ratio },
            });
        }
        let atk = spec.atk + spec.atk_per * layers;
        let mods = if atk == 0.0 {
            json!({})
        } else {
            json!({"atkPct":atk})
        };
        let mut recipients = spec.members.clone();
        recipients.extend(self.allies.iter().copied().filter(|id| {
            let u = &self.units[self.index[id]];
            u.owner.as_ref() == Some(&spec.pid)
                && u.kind == "token"
                && (u.def_id == spec.note || u.def_id == spec.chorus)
        }));
        for recipient in recipients {
            let j = self.lookup(recipient)?;
            self.replace(j, "bond:lethania", f64::INFINITY, None, mods.clone())?;
            let b = self.units[j]
                .buffs
                .iter_mut()
                .find(|b| b.key == "bond:lethania")
                .unwrap();
            b.duration = None;
            b.time_left = None;
            *b.details.as_mut().unwrap() = super::buff_list::BuffDetails::persistent();
        }
        Ok(())
    }

    fn deploy_pursuer(
        &mut self,
        i: usize,
        def: &Value,
        dir: &str,
        observe: &mut impl FnMut(&str, Option<u64>, &Self) -> Result<()>,
    ) -> Result<()> {
        self.deploy_seq = self
            .deploy_seq
            .checked_add(1)
            .ok_or("deploy sequence overflow")?;
        let u = &mut self.units[i];
        let id = u.id;
        let [r, c] = u.tile;
        let k = r * 21 + c;
        let layer = self.board.as_ref().unwrap().layers[k as usize];
        u.alive = true;
        u.deployed = true;
        u.deployed_at = Some(self.time);
        u.deploy_seq = self.deploy_seq;
        u.act_mut().ground = layer & 32 != 0;
        u.read_stats()?;
        u.hp = u.cached_max.ok_or("missing summon max HP")?;
        u.range = vec![k];
        let rate = js_round(u.interval() * 1000.0) / 1000.0;
        let e = u.extras.as_mut().unwrap();
        e["rangeExtend"] = json!(0);
        e["baseExtend"] = json!(0);
        e["rateSent"] = json!(rate);
        let info = json!({"id":id,"kind":"token","side":"ally","ownerId":u.owner,"defId":u.def_id,"name":def["name"],
            "tier":def["tier"],"golden":false,"atkInterval":rate,"spine":def["spine"],"avatar":def["avatar"],
            "x":c,"y":r,"facing":if dir=="LEFT"{-1}else{1},"dir":dir,"maxHp":js_round(u.hp).max(1.0)});
        self.event(json!(["spawn", info]));
        self.event(json!(["deploy", id]));
        observe("tokenDeploy", Some(id.into()), self)?;
        for h in self.hooks.get("deploy").cloned().unwrap_or_default() {
            if h.once {
                return Err("one-shot token deploy listener".into());
            }
            if h.skillful_change()
                || (h.owner.is_none() && matches!(h.rule, Rule::RedeployCommand { .. }))
            {
                continue;
            }
            if let Rule::IndomDeploy = h.rule {
                self.spend_free_deploy(i)?;
                continue;
            }
            if let Rule::DeployBond(rule) = &h.rule {
                self.deploy_bond(i, h.owner, false, rule)?;
                continue;
            }
            if let Rule::DeployTalent(rule) = &h.rule {
                self.deploy_talent(
                    self.lookup(h.owner.ok_or("missing deployment talent owner")?)?,
                    i,
                    rule,
                )?;
                continue;
            }
            if let Rule::InjuryAura(aura) = &h.rule {
                self.sync_injury_aura(
                    self.lookup(h.owner.ok_or("missing aura owner")?)?,
                    aura,
                    None,
                )?;
                continue;
            }
            let u = &mut self.units[i];
            match &h.rule {
                Rule::Stylist { .. } if !h.once && h.owner != Some(id) => {}
                Rule::Librator { .. } if !h.once && h.owner != Some(id) => {}
                // Older imports store the styling-device closure before its parameters were exported.
                Rule::Unknown { symbol }
                    if !h.once
                        && h.owner.is_some()
                        && h.owner != Some(id)
                        && symbol
                            == "34e9976afdc65dc1133d80f06b8bdc4790794193fc3f81008b3706afb4f4adc8" =>
                    {}
                Rule::GloveReset { .. } if !h.once && h.owner.is_some_and(|owner| owner != id) => {}
                Rule::ConditionalStat(_) if h.owner != Some(id) && !h.once => {}
                Rule::Wildfire { .. } if h.owner != Some(id) => {}
                Rule::DeployFilter {
                    filter: DeployFilter::Ally,
                    ..
                } => {
                    let t = self.terrain.as_ref().ok_or("missing platform state")?;
                    if t.platform_on
                        .as_ref()
                        .ok_or("missing platform overrides")?
                        .contains(&k)
                    {
                        u.act_mut().ground = false;
                    } else if t
                        .platform_off
                        .as_ref()
                        .ok_or("missing platform overrides")?
                        .contains(&k)
                    {
                        u.act_mut().ground = layer & 64 != 0;
                    }
                }
                Rule::TerrainDeploy => {
                    let t = self.terrain.as_ref().ok_or("missing terrain")?;
                    if t.codes
                        .get(k as usize)
                        .is_some_and(|v| !matches!(*v, 0 | 3))
                    {
                        return Err(format!("token {id} deployment terrain at {k}"));
                    }
                    let atk =
                        super::subscribers::air_atk(u, t.cells.as_ref().and_then(|fs| fs.get(k)));
                    u.terrain_mem =
                        json!({"terrain":0,"airAtk":atk,"airMul":1,"airPx":null}).into();
                    if atk != 0.0 {
                        self.set_airflow_buff(i, Some(json!({"atkPct":atk})))?;
                    }
                }
                Rule::DeployFilter {
                    filter: DeployFilter::Owner,
                    ..
                } if h.owner.is_some() && h.owner != Some(id) => {}
                // Fresh, ownerless bond tokens have no operator, equipment or operator-summon membership.
                Rule::DeployFilter {
                    filter:
                        DeployFilter::Operator
                        | DeployFilter::BoardPiece
                        | DeployFilter::Equipped
                        | DeployFilter::Token,
                    ..
                } => {}
                other => return Err(format!("token {id} deploy listener {other:?}")),
            }
        }
        observe("tokenDeployed", Some(id.into()), self)
    }

    pub(super) fn birth_block(&mut self, i: usize, targets: &[u32]) -> Result<()> {
        let mut best = None;
        let mut distance = f64::INFINITY;
        for &id in targets {
            let j = self.lookup(id)?;
            let e = &self.units[j];
            if e.act().blocked_by.is_some() || e.buffs.ignores_contact() {
                continue;
            }
            if let Some(d) = self.block_distance(i, j, self.units[i].position)?
                && d < distance
            {
                best = Some(j);
                distance = d;
            }
        }
        if let Some(j) = best {
            self.assign_block(j, i)?;
        }
        Ok(())
    }
}
