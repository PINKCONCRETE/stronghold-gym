//! Construct scheduled enemies from static definitions and the live queue.
use super::{EntityId, Field, Result, Rule, Unit, js_round};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::collections::BTreeMap;

#[derive(Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct Terrain {
    #[serde(
        rename = "platformOn",
        default,
        skip_serializing_if = "Option::is_none"
    )]
    pub(super) platform_on: Option<Vec<i32>>,
    #[serde(
        rename = "platformOff",
        default,
        skip_serializing_if = "Option::is_none"
    )]
    pub(super) platform_off: Option<Vec<i32>>,
    pub(super) codes: Vec<u8>,
    pub(super) flow: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(super) cells: Option<super::airflow::FlowGrid>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(super) turrets: Option<usize>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub(super) enum DeployFilter {
    Ally,
    Owner,
    Operator,
    BoardPiece,
    Equipped,
    Token,
}

#[derive(Debug, Deserialize, Serialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub(super) struct Spawn {
    pub(super) at: f64,
    key: String,
    route_index: usize,
    explicit_route: Option<Route>,
    mods: Value,
    pos: Option<[f64; 2]>,
    source: Option<String>,
    owner: Option<String>,
    bounty: Value,
    tag: Option<String>,
    count: Option<bool>,
    in_total: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    precounted: Option<bool>,
}

#[derive(Debug, Deserialize, Serialize)]
struct Rect {
    r0: f64,
    r1: f64,
    c0: f64,
    c1: f64,
}

#[derive(Debug, Deserialize, Serialize, Clone)]
struct Route {
    motion: String,
    start: Option<[f64; 2]>,
    end: Option<[f64; 2]>,
    checkpoints: Vec<Value>,
}

#[derive(Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub(super) struct SpawnConfig {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(super) summons: Option<BTreeMap<String, Value>>,
    rect: Rect,
    routes: Vec<Route>,
    start: Option<[f64; 2]>,
    end: Option<[f64; 2]>,
    pub(super) defs: BTreeMap<String, Value>,
    exclusions: BTreeMap<String, Vec<String>>,
    overrides: Value,
}

impl Rect {
    fn valid(&self) -> bool {
        self.r0 <= self.r1 && self.c0 <= self.c1
    }
    fn clip(&self, [r, c]: [f64; 2]) -> [f64; 2] {
        [r.clamp(self.r0, self.r1), c.clamp(self.c0, self.c1)]
    }
}

impl SpawnConfig {
    pub(super) fn contains(&self, [r, c]: [i32; 2]) -> bool {
        self.rect.clip([f64::from(r), f64::from(c)]) == [f64::from(r), f64::from(c)]
    }
    pub(super) fn nearest_walk_tile(
        &self,
        board: &super::movement::Board,
        [x, y]: [f64; 2],
    ) -> Option<[i32; 2]> {
        let (r, c) = (y.round_ties_even(), x.round_ties_even());
        if !(0.0..19.0).contains(&r) || !(0.0..21.0).contains(&c) {
            return None;
        }
        let [r, c] = self.rect.clip([r, c]).map(|v| v as i32);
        board
            .layers
            .iter()
            .enumerate()
            .filter(|(_, mask)| **mask & 1 != 0)
            .map(|(k, _)| [(k / 21) as i32, (k % 21) as i32])
            .min_by_key(|[row, col]| (r - row).abs() + (c - col).abs())
    }
    pub(super) fn clamp_position(&self, position: &mut [f64; 2]) {
        let margin = 0.5 - 1.0 / 1048576.0;
        position[0] = position[0].clamp(self.rect.c0 - margin, self.rect.c1 + margin);
        position[1] = position[1].clamp(self.rect.r0 - margin, self.rect.r1 + margin);
    }
    pub(super) fn compile_unload_route(&self, data: &Value) -> Result<Value> {
        let route = serde_json::from_value(crate::raw_field::normalize_battle_route(data)?)
            .map_err(|e| format!("invalid unload route: {e}"))?;
        self.legs(Some(&route))
    }
    fn legs(&self, route: Option<&Route>) -> Result<Value> {
        let mut legs = Vec::new();
        if let Some(route) = route {
            for cp in &route.checkpoints {
                let t = cp["type"].as_str().ok_or("checkpoint without type")?;
                match t {
                    "MOVE" | "APPEAR" => {
                        let [r, c] = self.rect.clip(
                            serde_json::from_value(cp["pos"].clone())
                                .map_err(|e| format!("checkpoint.pos: {e}"))?,
                        );
                        legs.push(json!({"t":if t == "MOVE" {"move"} else {"appear"},"r":r,"c":c}));
                    }
                    "WAIT" => legs.push(
                        json!({"t":"wait","time":cp["time"].as_f64().unwrap_or(0.0).max(0.0)}),
                    ),
                    "DISAPPEAR" => legs.push(json!({"t":"disappear"})),
                    other => return Err(format!("unmapped route checkpoint {other}")),
                }
            }
            if let Some(end) = route.end {
                let [r, c] = self.rect.clip(end);
                legs.push(json!({"t":"move","r":r,"c":c,"final":true}));
            }
        }
        if legs.is_empty()
            && let Some([r, c]) = self.end
        {
            legs.push(json!({"t":"move","r":r,"c":c,"final":true}));
        }
        Ok(
            json!({"legs":legs,"legIdx":0,"pts":null,"ptIdx":0,"suffix":null,"version":-1,"waitLeft":null}),
        )
    }
}

impl Field {
    pub(super) fn install_enemy(&mut self, id: EntityId) -> Result<()> {
        let i = self.lookup(id)?;
        let hook_count = self
            .hooks
            .get("enemySpawn")
            .ok_or("missing enemySpawn")?
            .len();
        for n in 0..hook_count {
            let u = &mut self.units[i];
            let key = &u.def_id;
            let ability = &self.spawn_config.defs[key]["ability"];
            let overrides = &self.spawn_config.overrides[key];
            match &self.hooks["enemySpawn"][n].rule {
                Rule::EnemyKit => {
                    let factory = ability
                        .get("factory")
                        .ok_or_else(|| format!("missing enemy kit metadata for {key}"))?;
                    if !factory.is_null() {
                        u.enemy_ability =
                            build_ability(key, &u.base, ability, overrides, factory)?.into();
                        if factory == super::deepsea::SWIM {
                            u.extras.as_mut().ok_or("missing swimmer memory")?["memory"]["immuneDrown"] =
                                json!(true);
                        }
                        if factory == super::splits::TIMES_FACTORY {
                            let arts_only = ability["timesArtsOnly"]
                                .as_bool()
                                .ok_or("missing kitTimes artsOnly registration")?;
                            self.install_times(i, arts_only)?;
                            continue;
                        }
                        if factory == super::reborn::CREATION {
                            self.install_reborn(i)?;
                            continue;
                        }
                        if factory == super::prisoners::FACTORY {
                            self.confine_prisoner(i)?;
                            continue;
                        }
                        if factory
                            == "e9390776390a4def0e812f5ae00581c0de5c67ff5cb5be842869247512787dcd"
                        {
                            let value = u.enemy_ability["t"]["taunt.taunt_level"]
                                .as_f64()
                                .unwrap_or(0.0);
                            if value != 0.0 {
                                self.indefinite_buff(i, "ab:taunt", json!({"taunt":value}), true)?;
                            }
                        }
                    }
                }
                Rule::BossKit if ability["bossFactory"] == false => {}
                Rule::BossKit if super::pipe::instrument(key) && ability["bossFactory"] == true => {
                    let header = ability_header(key, &u.base, ability, overrides, json!([]))?;
                    self.install_instrument(i, header)?;
                }
                Rule::BossKit if key == super::echo::ECHO && ability["bossFactory"] == true => {
                    let exempt = ability["supplyExempt"]
                        .as_bool()
                        .ok_or("missing season echo HP policy")?;
                    let header = ability_header(key, &u.base, ability, overrides, json!([]))?;
                    self.install_echo(i, header, exempt)?;
                }
                Rule::BossKit if key == super::gun::GUN && ability["bossFactory"] == true => {
                    let rules = ability
                        .get("gun")
                        .ok_or("gun needs raw ASPD and template routes")?
                        .clone();
                    let ab = ability_header(key, &u.base, ability, overrides, json!([]))?;
                    self.install_gun(i, ab, &rules)?;
                }
                Rule::BossKit if key == super::bosses::DEER && ability["bossFactory"] == true => {
                    if self.players.len() > 1 {
                        return Err("boss mirror needs battle template branches".into());
                    }
                    if self
                        .spawn_config
                        .routes
                        .iter()
                        .any(|r| r.checkpoints.iter().any(|c| c["t"] == "patrol"))
                    {
                        return Err("boss patrol loop".into());
                    }
                    let ability = ability_header(key, &u.base, ability, overrides, json!([]))?;
                    self.install_deer(i, ability)?;
                }
                rule => return Err(format!("enemySpawn[{n}] entity {id} ({key}): {rule:?}")),
            }
        }
        let hooks = self.hooks.get_mut("enemySpawn").unwrap();
        hooks.retain(|h| !h.once);
        if hooks.is_empty() {
            self.hooks.remove("enemySpawn");
        }
        Ok(())
    }

    // Called only for the newly allocated enemy, before enemySpawn installs its content.
    pub(super) fn deploy_enemy(&mut self, id: EntityId) -> Result<()> {
        let i = self.lookup(id)?;
        let Some(list) = self.hooks.get("deploy").cloned() else {
            return Ok(());
        };
        for (h_index, h) in list.iter().enumerate() {
            if h.skillful_change() {
                continue;
            }
            match &h.rule {
                Rule::IndomDeploy if !h.once => self.spend_free_deploy(i)?,
                Rule::RedeployCommand { .. } if !h.once && h.owner.is_none() => {}
                Rule::Unknown { symbol }
                    if !h.once
                        && symbol == super::indigo::DEPLOY
                        && h.owner.is_some_and(|owner| owner != id) => {}
                Rule::DeployBond(rule) if !h.once => self.deploy_bond(i, h.owner, false, rule)?,
                Rule::DeployTalent(rule) if !h.once => self.deploy_talent(
                    self.lookup(h.owner.ok_or("missing deployment talent owner")?)?,
                    i,
                    rule,
                )?,
                Rule::Stylist { .. } if !h.once && h.owner != Some(id) => {}
                Rule::Librator { .. } if !h.once && h.owner != Some(id) => {}
                Rule::GloveReset { .. } if !h.once && h.owner.is_some_and(|owner| owner != id) => {}
                Rule::ConditionalStat(_) if h.owner != Some(id) && !h.once => {}
                Rule::Wildfire { .. } if h.owner != Some(id) => {}
                Rule::InjuryAura(aura) if !h.once => self.sync_injury_aura(
                    self.lookup(h.owner.ok_or("missing aura owner")?)?,
                    aura,
                    None,
                )?,
                Rule::DeployFilter {
                    filter: DeployFilter::Owner,
                    ..
                } if h.owner == Some(id) => {
                    return Err(format!("deploy[{h_index}] owner on new entity {id}"));
                }
                Rule::DeployFilter { .. } => {}
                Rule::TerrainDeploy => {
                    let t = self.terrain.as_ref().ok_or("missing terrain state")?;
                    let u = &mut self.units[i];
                    let [r, c] = u.tile;
                    let def = &self.spawn_config.defs[&u.def_id];
                    if !t.codes.is_empty()
                        && (0..19).contains(&r)
                        && (0..21).contains(&c)
                        && def["motion"] != "FLY"
                    {
                        let code = t
                            .codes
                            .get((r * 21 + c) as usize)
                            .ok_or("incomplete terrain grid")?;
                        if matches!(code, 1 | 4..=6) {
                            u.terrain_mem.deploy(0.);
                            self.refresh_terrain(id)?;
                            continue;
                        }
                        if !matches!(code, 0 | 2) {
                            return Err(format!("deploy[{h_index}] terrain {code} on entity {id}"));
                        }
                    }
                    u.terrain_mem = json!({"terrain":0,"airAtk":0,"airMul":1,"airPx":null}).into();
                    if t.flow {
                        u.terrain_mem.moved(u.position[0], u.position[1]);
                    }
                }
                rule => return Err(format!("deploy[{h_index}] on entity {id}: {rule:?}")),
            }
        }
        let list = self.hooks.get_mut("deploy").unwrap();
        list.retain(|h| !h.once);
        if list.is_empty() {
            self.hooks.remove("deploy");
        }
        Ok(())
    }

    pub(super) fn split_children(&mut self, i: usize, key: &str, count: usize) -> Result<()> {
        self.split_children_at(
            i,
            key,
            count,
            None,
            super::splits::remaining_route(&self.units[i])?,
        )
    }
    pub(super) fn split_children_at(
        &mut self,
        i: usize,
        key: &str,
        count: usize,
        pos: Option<[f64; 2]>,
        route: Value,
    ) -> Result<()> {
        let parent = &self.units[i];
        let [x, y] = parent.position;
        let id = parent.id;
        let route = serde_json::from_value(route).map_err(|e| e.to_string())?;
        let owner = parent.owner.clone();
        let source = parent.spawn_meta["sourcePlayerId"]
            .as_str()
            .map(str::to_owned);
        let mut mods = parent.spawn_meta["mods"].clone();
        if !mods["bountyId"].is_null() || !mods["bountyCoins"].is_null() {
            let mods = mods.as_object_mut().ok_or("invalid split modifiers")?;
            mods.remove("bountyId");
            mods.remove("bountyCoins");
        }
        let unite = self
            .lifecycle
            .as_ref()
            .is_some_and(|l| l["kind"] == "unite");
        for n in 0..count {
            let offset = (n as f64 - (count as f64 - 1.0) / 2.0) * 0.2;
            let child = self.spawn(Spawn {
                at: self.time,
                key: key.into(),
                route_index: 0,
                explicit_route: Some(Route::clone(&route)),
                mods: mods.clone(),
                pos: Some(pos.unwrap_or([y, x + offset])),
                source: source.clone(),
                owner: owner.clone(),
                bounty: Value::Null,
                tag: None,
                count: None,
                in_total: false,
                precounted: None,
            })?;
            if unite {
                let j = self.lookup(child)?;
                self.units[j].spawn_meta["uniteRuntime"] = json!(true);
            }
            if self.hooks.contains_key("deploy") {
                self.deploy_enemy(child)?;
            }
            if self.hooks.contains_key("enemySpawn") {
                self.install_enemy(child)?;
            }
        }
        if count > 0 {
            self.event(json!(["fx","summon",js_round(x*100.)/100.,js_round(y*100.)/100.,{"id":id,"key":key,"n":count}]));
        }
        Ok(())
    }

    pub(super) fn finish_timeout(&mut self) -> Result<()> {
        for id in self.enemies.clone() {
            let i = self.lookup(id)?;
            let e = &self.units[i];
            if e.alive && !e.leader && e.extras.as_ref().unwrap()["memory"]["noLeak"] != true {
                self.record_leak(i, true)?;
            }
        }
        let mut unspawned = Vec::new();
        for p in std::mem::take(&mut self.pending) {
            if p.precounted == Some(true) {
                self.total = self.total.checked_sub(1).ok_or("timeout total underflow")?;
                let route = p
                    .explicit_route
                    .as_ref()
                    .or_else(|| self.spawn_config.routes.get(p.route_index))
                    .or_else(|| self.spawn_config.routes.first());
                let pos = p.pos.or_else(|| route.and_then(|r| r.start));
                let player = p
                    .owner
                    .as_ref()
                    .and_then(|id| self.players.iter().position(|v| &v.id == id))
                    .or_else(|| {
                        if p.owner.is_some() {
                            return None;
                        }
                        let half = if pos.is_some_and(|v| v[1] >= 11.0) {
                            "R"
                        } else {
                            "L"
                        };
                        pos.and_then(|_| {
                            self.players
                                .iter()
                                .position(|v| v.half.as_deref() == Some(half))
                        })
                        .or_else(|| (!self.players.is_empty()).then_some(0))
                    });
                if let Some(i) = player {
                    self.players[i].total = self.players[i]
                        .total
                        .checked_sub(1)
                        .ok_or("timeout player total underflow")?
                }
            }
            unspawned
                .push(json!({"enemyKey":p.key,"time":p.at,"tag":p.tag,"sourcePlayerId":p.source}));
        }
        let life = self.lifecycle.as_mut().unwrap();
        life["settlement"]["unspawned"] = json!(unspawned);
        life["resolved"] = json!(
            (life["killedInTotal"].as_u64().ok_or("missing kills")?
                + life["leakedInTotal"].as_u64().ok_or("missing leaks")?)
            .min(self.total.into())
        );
        self.settle_field("timeout")
    }

    pub(super) fn spawn(&mut self, p: Spawn) -> Result<EntityId> {
        if self.enemies.len() >= 600
            && self
                .enemies
                .iter()
                .filter(|id| self.units[self.index[id]].alive)
                .count()
                >= 600
        {
            return Err("live enemy capacity".into());
        }
        let cfg = &self.spawn_config;
        if !cfg.rect.valid() {
            return Err("invalid field rectangle".into());
        }
        let d = cfg
            .defs
            .get(&p.key)
            .ok_or_else(|| format!("missing enemy definition {}", p.key))?;
        let overridden;
        let d = if let Some(stats) = cfg.overrides[&p.key]["stats"].as_object() {
            let mut def = d.clone();
            for (name, floor) in [
                ("maxHp", 1.0),
                ("atk", 0.0),
                ("def", 0.0),
                ("res", 0.0),
                ("moveSpeed", 0.0),
                ("bat", 0.1),
                ("aspd", f64::NEG_INFINITY),
                ("rangeRadius", 0.0),
                ("massLevel", f64::NEG_INFINITY),
                ("lpr", f64::NEG_INFINITY),
                ("blockCnt", 1.0),
            ] {
                let value = stats.get(name).filter(|v| !v.is_null()).or_else(|| {
                    if name == "maxHp" {
                        stats.get("hp")
                    } else {
                        None
                    }
                });
                let Some(value) = value else { continue };
                let n = match value {
                    Value::Number(n) => n.as_f64(),
                    Value::Bool(b) => Some(f64::from(u8::from(*b))),
                    Value::String(s) if !s.is_empty() => Some(finite_text(s)?),
                    Value::Null | Value::String(_) => None,
                    _ => return Err(format!("unsupported {name} override {value}")),
                };
                if let Some(n) = n.filter(|n| n.is_finite())
                    && (name != "aspd" || n != 0.0)
                {
                    def[name] = json!(n.max(floor));
                }
            }
            overridden = def;
            &overridden
        } else {
            d
        };
        let pool = if self.shared_boss && p.tag.as_deref() == Some("boss") {
            let pool = &self.lifecycle.as_ref().ok_or("missing shared pool")?["settlement"];
            Some((
                pool["bossMaxHp"]
                    .as_f64()
                    .ok_or("missing shared pool maximum")?,
                pool["bossHp"].as_f64().ok_or("missing shared HP")?,
            ))
        } else {
            None
        };
        let route = p
            .explicit_route
            .as_ref()
            .or_else(|| cfg.routes.get(p.route_index))
            .or_else(|| cfg.routes.first());
        let start = p
            .pos
            .or_else(|| route.and_then(|r| r.start))
            .or_else(|| {
                if cfg.start.is_some() && cfg.end.is_some() && route.is_none() {
                    cfg.start
                } else {
                    None
                }
            })
            .unwrap_or([cfg.rect.r0, cfg.rect.c1]);
        let y = start[0].clamp(cfg.rect.r0 - 0.5, cfg.rect.r1 + 0.5);
        let x = start[1].clamp(cfg.rect.c0 - 0.5, cfg.rect.c1 + 0.5);
        let owner = p.owner.or_else(|| {
            let half = if x >= 11.0 { "R" } else { "L" };
            self.players
                .iter()
                .find(|p| p.half.as_deref() == Some(half))
                .or_else(|| self.players.first())
                .map(|p| p.id.clone())
        });
        let excluded = p.mods["roundEnemyExcludeEffect"]
            .as_str()
            .and_then(|k| cfg.exclusions.get(k))
            .is_some_and(|list| list.contains(&p.key));
        let round = if excluded { &Value::Null } else { &p.mods };
        let multiplier = |m: &Value, k: &str, positive: bool| {
            m[k].as_f64()
                .filter(|v| *v >= 0.0 && (!positive || *v > 0.0))
                .unwrap_or(1.0)
        };
        let stat = |k: &str| {
            d[k].as_f64()
                .ok_or_else(|| format!("{}.{} missing", p.key, k))
        };
        let max = pool.filter(|(max, _)| *max > 0.0).map_or(
            stat("maxHp")? * multiplier(round, "hpMul", true),
            |(max, _)| max,
        );
        let aspd = stat("aspd")? + round["aspdAdd"].as_f64().unwrap_or(0.0);
        let base = json!({"maxHp":max, "atk":stat("atk")? * multiplier(round,"atkMul",false),
            "def":stat("def")? * multiplier(&p.mods,"defMul",false),"res":stat("res")? * multiplier(&p.mods,"resMul",false),
            "aspd":aspd,"bat":stat("bat")?,"blockCnt":0,"moveSpeed":stat("moveSpeed")? * multiplier(round,"speedMul",false),
            "spRecovery":0,"tauntLevel":stat("tauntLevel")?,"massLevel":stat("massLevel")?,
            "hpRecoveryPerSec":stat("hpRecoveryPerSec")?,"rangeRadius":stat("rangeRadius")?,"cost":0,"respawnTime":0});
        let actual_max = if max > 0.0 { max.max(1.0) } else { 1.0 };
        let id = self
            .entity_seq
            .checked_add(1)
            .ok_or("entity sequence overflow")?;
        if self.index.get(&id).is_some() {
            return Err(format!("entity {id} already exists"));
        }
        self.spawn_seq = self
            .spawn_seq
            .checked_add(1)
            .ok_or("spawn sequence overflow")?;
        self.deploy_seq = self
            .deploy_seq
            .checked_add(1)
            .ok_or("deploy sequence overflow")?;
        self.entity_seq = id;
        let leader = p.tag.as_deref() == Some("boss");
        let counted = p
            .count
            .unwrap_or(d["notCountInTotal"] != true && !leader && p.tag.as_deref() != Some("part"));
        let in_total = p.in_total && counted;
        if in_total && p.precounted != Some(true) {
            self.total = self.total.checked_add(1).ok_or("field total overflow")?;
            if let Some(ps) = self
                .players
                .iter_mut()
                .find(|ps| Some(&ps.id) == owner.as_ref())
            {
                ps.total = ps.total.checked_add(1).ok_or("player total overflow")?;
            }
        }
        let meta = json!({"blockWeight":d["blockCnt"].as_f64().unwrap_or(1.0),"lpr":stat("lpr")?,
            "counted":counted,"inTotal":in_total,"sourcePlayerId":p.source,"bounty":p.bounty,"mods":p.mods,"tag":p.tag});
        let tier = d["tier"].as_u64().unwrap_or(match d["rank"].as_str() {
            Some("BOSS") => 3,
            Some("ELITE") => 2,
            _ => 1,
        });
        let bat = stat("bat")?;
        let interval = (if bat > 0.0 { bat } else { 1.0 }) * 100.0 / aspd.clamp(20.0, 600.0);
        let mut info = json!({"id":id,"kind":"enemy","side":"enemy","defId":p.key,"ownerId":owner,
            "x":js_round(x*100.0)/100.0,"y":js_round(y*100.0)/100.0,"name":d["name"],"tier":tier,"golden":d["golden"]==true,
            "spine":d["spine"].as_str().unwrap_or(&p.key),"avatar":d["avatar"].as_str().unwrap_or(&p.key),
            "facing":1,"dir":"RIGHT","maxHp":js_round(actual_max),"atkInterval":js_round(interval*1000.0)/1000.0});
        if let Some(v) = d["voice"].as_str().filter(|v| !v.is_empty()) {
            info["voice"] = json!(v);
        }
        if leader {
            info["boss"] = json!(true);
        }
        if d["motion"] == "FLY" {
            info["motion"] = json!("FLY");
        }
        let mut unit = Unit {
            map_aggro: None,
            deployment:None,
            skill:None,
            extras:(self.format>=5).then(||json!({"dir":"RIGHT","redist":null,"noInspire":false,"terrainImmune":false,"snow":null,
               "snowS2":null,"rangeExtend":null,"baseExtend":null,"respawnAt":null,
               "rateSent":js_round(interval*1000.0)/1000.0,"rateDirty":true,"cachedInterval":interval,
               "lastAttack":null,"hadEnemies":null,"emptyInit":null,"combat":null,"dmg":0,"kills":0,"attacks":0,
               "elem":{"burn":0,"neural":0,"necrosis":0,"apoptosis":0,"anger":0,"erosion":0},"burstPending":null,
               "trait":{},"memory":{},"ownerUnit":null,"countdown":null,"deathAt":null}).into()),
            action: (self.format >= 5).then(|| super::movement::Action::new_enemy(d, [x, y])),
            id,
            kind: "enemy".into(),
            side: "enemy".into(),
            def_id: p.key,
            owner,
            route: cfg.legs(route)?.into(),
            spawn_seq: self.spawn_seq,
            deploy_seq: self.deploy_seq,
            spawn_meta: meta.into(),
            terrain_mem: json!({}).into(),
            alive: true,
            deployed: true,
            removed: false,
            hidden: false,
            deployed_at: Some(self.time),
            nation: None,
            bonds: vec![],
            tile: [js_round(y) as i32, js_round(x) as i32],
            position: [x, y],
            range: vec![],
            attack_cd: 0.0,
            had_target: None,
            attack_profile: Some(super::AttackProfile {
                no_attack: d["dmgType"] == "none",
                ..Default::default()
            }),
            aura_ratio: 0.1,
            has_body_rect: !d["hitArea"].is_null(),
            collider: Default::default(),
            practice: false,
            enemy_ability: Value::Null.into(),
            leader,
            taken: 0.0,
            last_hit: None,
            skill_active: false,
            charge_times: None,
            base,
            cultivation: Value::Null,
            hp: pool.map_or(actual_max,|(max,hp)| if max>0.0 {actual_max*(hp.max(0.0)/max).min(1.0)} else {0.0}),
            equivalent_refresh: false,
            heal_plan: None,
            rate_checked: false,
            dirty: false,
            cached_max: Some(actual_max),
            boss_pool: pool.is_some(),
            heal: 0.0,
            custom_heal_through: false,
            regen_acc: None,
            snow_cache: None,
            snow_epoch: 0,
            buffs: Default::default(),
        };
        if let Some(extra) = unit.extras.as_mut()
            && d.get("immune").is_some()
        {
            extra["immune"] = d["immune"].clone();
        }
        if self.format >= 5 {
            let extras = unit.extras.as_mut().unwrap();
            extras["defTags"] = d.get("tags").cloned().unwrap_or(json!([]));
            extras["removedReason"] = Value::Null;
            extras["enemyProfile"] = json!({"noAttack":d["dmgType"]=="none","maxTargets":1,"atkScale":1,"dmgType":null,"blockFree":false});
            unit.store_stats(actual_max, unit.interval())?
        }
        self.index.insert(id, self.units.len());
        self.units.push(unit);
        self.enemies.push(id);
        self.event(json!(["spawn", info]));
        Ok(id)
    }
}

fn finite_text(text: &str) -> Result<f64> {
    let s = text.trim();
    if s.is_empty() {
        return Ok(0.0);
    }
    if ["0x", "0X", "0b", "0B", "0o", "0O"]
        .iter()
        .any(|prefix| s.starts_with(prefix))
    {
        return Err(format!("non-decimal stat override {s}"));
    }
    Ok(s.parse().unwrap_or(f64::NAN))
}

fn build_ability(
    key: &str,
    base: &Value,
    def: &Value,
    overrides: &Value,
    factory: &Value,
) -> Result<Value> {
    let handlers = match factory.as_str() {
        Some(super::ember::FACTORY) => json!([{"killed":{"$callback":super::ember::KILLED}}]),
        Some(super::self_fear::FACTORY) => json!([{"taken":{"$callback":super::self_fear::TAKEN}}]),
        Some(
            f @ (super::enemy_traits::ICEBREAKER
            | super::enemy_traits::ELEMENT
            | super::enemy_traits::BROOD),
        ) => super::enemy_traits::handlers(key, f, def, overrides)?,
        Some(super::splits::DEATH_SPAWN_FACTORY) => {
            json!([{"death":{"$callback":super::splits::DEATH}}])
        }
        Some(super::reborn::REPLACEMENT_FACTORY) => {
            json!([{"death":{"$callback":super::reborn::REPLACE}}])
        }
        Some(super::reborn::CREATION) => super::reborn::handlers(),
        Some(super::enemy_zones::REFRACTION) => {
            json!([{"silAware":true,"tick":{"$callback":super::enemy_zones::REFRACTION_TICK}}])
        }
        Some(super::enemy_zones::POLLUTED) => {
            json!([{"sil":true,"death":{"$callback":super::enemy_zones::POLLUTED_DEATH}}])
        }
        Some(super::splits::TIMES_FACTORY) => super::splits::times_handlers(),
        Some(super::prisoners::FACTORY) => super::prisoners::handlers(),
        Some(super::deepsea::SWIM) => super::deepsea::handlers(),
        Some("ec99c80f86c0fe51e1e41790ac8af684934d48601e8d5a743a4f701466285416") => {
            json!([{"sil":true,"death":{"$callback":super::effects::DEATH_BOOM}}])
        }
        Some("e9390776390a4def0e812f5ae00581c0de5c67ff5cb5be842869247512787dcd") => {
            json!([{"spawn":{"$callback":"3f4fd5a16d4c2d58ab5bf9195933ab67eba97d877d763fddfa9665c02976c183"}}])
        }
        Some("21ee73a259c75bbfb2e76e37a89bee91c81e6e0a6742f029ab0d27ffd731a141") => json!([{
            "hitOut":{"$callback":"922f16680c072014b2a08126a3f2c19d9851dc1c0a3e7aece23ce8d023713398"}
        }]),
        Some("9e92955150643a54c840e9508b14e08d5338db881eed648b3600980db7e28c11") => json!([{
            "hitOut":{"$callback":"de05e96a4356770d69d6da46a600e7632c06bc60e7a946b8345d030ee70d4f39"},
            "iv":0.25,"tick":{"$callback":"aeb6fcd662d9e1e6798b56e7d6486cef48589343f0b1f13b46826f8e0547122e"}
        }]),
        _ => return Err(format!("unmapped enemy kit {factory} on {key}")),
    };
    ability_header(key, base, def, overrides, handlers)
}

fn ability_header(
    key: &str,
    base: &Value,
    def: &Value,
    overrides: &Value,
    handlers: Value,
) -> Result<Value> {
    let overlay = |field: &str, replace: &str| -> Result<Value> {
        let mut out = def[field]
            .as_object()
            .ok_or_else(|| format!("{key}.{field} missing"))?
            .clone();
        if let Some(extra) = overrides["talents"][replace].as_object() {
            out.extend(extra.clone());
        }
        Ok(Value::Object(out))
    };
    let skills = def["skills"]
        .as_array()
        .ok_or_else(|| format!("{key}.skills missing"))?;
    let mut slots = serde_json::Map::new();
    for (i, record) in overrides["skills"]
        .as_array()
        .unwrap_or(skills)
        .iter()
        .enumerate()
    {
        let Some(prefab) = record["prefabKey"].as_str() else {
            continue;
        };
        let slot = skills
            .iter()
            .position(|s| s["prefabKey"] == prefab)
            .unwrap_or(i);
        let number = |k: &str| record[k].as_f64().unwrap_or(0.0);
        let board = |k: &str| record[k].as_object().cloned().unwrap_or_default();
        slots.insert(
            prefab.to_string(),
            json!({
                "cd":number("cooldown"),"icd":number("initCooldown"),"sp":number("spCost"),
                "pr":number("priority"),"bb":board("bb"),"bs":board("bbStr"),"slot":slot
            }),
        );
    }
    Ok(json!({
        "key":key,"t":overlay("talents","bb")?,"tS":overlay("strings","bbStr")?,"sk":slots,
        "list":handlers,"times":null,"atkType":null,"immune":null,"origMaxHp":base["maxHp"]
    }))
}
