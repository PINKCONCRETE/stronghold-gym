use super::{DeployFilter, EPS, Field, Result, Rule, Unit};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

#[derive(Debug, Deserialize, Serialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub(super) struct Deployment {
    pub(super) home: [i32; 2],
    body: Option<[i32; 2]>,
    down_at_home: bool,
    persist: Value,
    pub(super) aggro: Option<u32>,
    pub(super) uid: Value,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(super) profession: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    quota: Option<TokenQuota>,
}

#[derive(Debug, Deserialize, Serialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
struct TokenQuota {
    from_tokens: bool,
    uncapped: bool,
    limit: Option<f64>,
}

impl Unit {
    pub(super) fn aggro_order(&self) -> i64 {
        self.map_aggro
            .or_else(|| {
                self.deployment
                    .as_ref()
                    .and_then(|d| d.aggro)
                    .filter(|v| *v != 0)
                    .map(i64::from)
            })
            .unwrap_or(i64::from(self.deploy_seq))
    }
    pub(super) fn down(&self) -> bool {
        self.side == "ally"
            && self.kind == "op"
            && !self.alive
            && !self.removed
            && self.deploy_seq > 0
            && self
                .extras
                .as_ref()
                .is_some_and(|e| e["removedReason"] != "raid" && e["respawnAt"].is_number())
    }

    pub(super) fn rest_tile(&self) -> Result<[i32; 2]> {
        let d = self
            .deployment
            .as_ref()
            .ok_or_else(|| format!("missing deployment state for {}", self.id))?;
        Ok(if self.down() {
            d.body.unwrap_or(self.tile)
        } else {
            d.home
        })
    }
}

impl Field {
    pub(super) fn refresh_wanted_range(&mut self, i: usize, force: bool) -> Result<()> {
        let mut keys = Vec::new();
        for &id in self
            .enemies
            .iter()
            .filter(|_| self.units[i].active() && !self.units[i].hidden)
        {
            let e = &self.units[self.index[&id]];
            if !e.alive || e.hidden || !e.buffs.iter().any(|b| b.key == "lemuen:wanted") {
                continue;
            }
            if e.has_body_rect {
                for k in super::selection::BodyRect::from_unit(e, &self.spawn_config.defs)?.keys() {
                    if !keys.contains(&i32::from(k)) {
                        keys.push(i32::from(k));
                    }
                }
                continue;
            }
            let col = e.position[0].round_ties_even() as i32;
            let row = e.position[1].round_ties_even() as i32;
            let key = row * 21 + col;
            if (0..19).contains(&row) && (0..21).contains(&col) && !keys.contains(&key) {
                keys.push(key);
            }
        }
        if !force
            && self.units[i]
                .skill
                .as_ref()
                .is_some_and(|sk| sk["endRules"]["extraKeys"] == json!(keys))
        {
            return Ok(());
        }
        let u = &mut self.units[i];
        u.read_stats()?;
        let skill = u.skill.as_mut().ok_or("missing wanted range skill")?;
        if skill["active"] == true && skill["endRules"]["changesRange"] == true {
            return Err("wanted range with active targeting override".into());
        }
        skill["endRules"]["extraKeys"] = json!(keys);
        let stats = u.extras.as_ref().unwrap();
        let ext = stats
            .stat("rangeExtend")
            .ok_or("missing wanted range extension")?;
        let base = stats.base_range_extension();
        u.range = super::skill_windows::base_range(
            u,
            &u.skill.as_ref().unwrap()["endRules"],
            ext as i32,
        )?;
        let e = u.extras.as_mut().unwrap();
        e["rangeExtend"] = json!(ext);
        e["baseExtend"] = base;
        u.skill.as_mut().unwrap()["_trigKeys"] = Value::Null;
        Ok(())
    }

    pub(super) fn occupied_by_other(&self, tile: [i32; 2], id: u32) -> Result<bool> {
        let k = tile[0] * 21 + tile[1];
        let occ = self
            .board
            .as_ref()
            .ok_or("missing occupancy")?
            .occupants
            .get(k as usize)
            .ok_or("invalid deployment tile")?;
        Ok(match occ {
            Some(other) if *other != id => self.units[self.lookup(*other)?].alive,
            _ => false,
        })
    }

    pub(super) fn lay_body(&mut self, i: usize) -> Result<()> {
        let u = &mut self.units[i];
        if !u.down() {
            return Ok(());
        }
        let tile = u.tile;
        let d = u.deployment.as_mut().ok_or("missing operator home")?;
        let home = d.home;
        d.body = Some(tile);
        if home == tile {
            return Ok(());
        }
        let displace = d.down_at_home
            || self.units.iter().enumerate().any(|(j, a)| {
                j != i
                    && a.side == "ally"
                    && a.deployment
                        .as_ref()
                        .is_some_and(|d| !d.uid.is_null() && d.home == tile)
            });
        if !displace
            || !self.spawn_config.contains(home)
            || self.occupied_by_other(home, self.units[i].id)?
        {
            return Ok(());
        }
        for a in &self.units {
            if a.side == "ally"
                && !a.alive
                && !a.removed
                && matches!(a.kind.as_str(), "op" | "token")
                && a.rest_tile()? == home
            {
                return Ok(());
            }
        }
        self.units[i].deployment.as_mut().unwrap().body = Some(home);
        Ok(())
    }

    pub(super) fn schedule_return(&mut self, i: usize, killed: bool) -> Result<()> {
        let u = &mut self.units[i];
        if killed
            && let Some(p) = self
                .players
                .iter_mut()
                .find(|p| Some(&p.id) == u.owner.as_ref())
        {
            let c = p.counters.as_mut().ok_or("missing player counters")?;
            c["deaths"] = json!(
                c["deaths"]
                    .as_u64()
                    .ok_or("missing operator death counter")?
                    + 1
            );
        }
        let persist = u
            .deployment
            .as_ref()
            .ok_or_else(|| format!("missing deployment state for operator {}", u.id))?
            .persist["redeployMul"]
            .as_f64()
            .ok_or("missing persistent redeploy multiplier")?;
        u.read_stats()?;
        let e = u.extras.as_mut().unwrap();
        let mul = persist * e.stat("redeployMul").ok_or("missing redeploy multiplier")?;
        let duration = u.base["respawnTime"]
            .as_f64()
            .ok_or("missing respawn time")?;
        e["respawnAt"] = json!(self.time + (duration * mul).max(0.0));
        self.lay_body(i)
    }

    pub(super) fn reduce_redeploy_time(&mut self, owner: u32, j: usize, mul: f64) -> Result<()> {
        let i = self.lookup(owner)?;
        let source = &self.units[i];
        let victim = &self.units[j];
        if victim.kind != "op"
            || victim.side != "ally"
            || victim.owner != source.owner
            || victim.removed
            || !(mul > 0.0 && mul < 1.0)
        {
            return Ok(());
        }
        if i != j
            && (!source.active()
                || victim.base["cost"]
                    .as_f64()
                    .ok_or("missing operator cost")?
                    >= source.extras.as_ref().unwrap()["memory"]["eyeCost"]
                        .as_f64()
                        .unwrap_or(0.0))
        {
            return Ok(());
        }
        let e = self.units[j].extras.as_mut().unwrap();
        if let Some(end) = e["respawnAt"].as_f64() {
            let death = e["deathAt"].as_f64().ok_or("missing operator death time")?;
            e["respawnAt"] = json!(death + (end - death) * mul);
        }
        Ok(())
    }

    pub fn check_redeploys(&mut self) -> Result<()> {
        for n in 0..self.allies.len() {
            let i = self.lookup(self.allies[n])?;
            let u = &mut self.units[i];
            if u.alive || u.removed || u.kind != "op" {
                continue;
            }
            if !u.extras.as_ref().unwrap()["respawnAt"]
                .as_f64()
                .is_some_and(|t| self.time + EPS >= t)
            {
                continue;
            }
            u.read_stats()?;
            let cost = u.base["cost"].as_f64().ok_or("missing deployment cost")?
                * u.extras
                    .as_ref()
                    .unwrap()
                    .stat("costMul")
                    .ok_or("missing deployment cost multiplier")?;
            let Some(p) = self
                .players
                .iter()
                .position(|p| Some(&p.id) == u.owner.as_ref())
            else {
                continue;
            };
            if self.players[p].dp + EPS < cost {
                continue;
            }
            let id = u.id;
            let tile = u.rest_tile()?;
            if self.occupied_by_other(tile, id)? {
                continue;
            }
            let mut blocked = false;
            for a in &self.units {
                if a.id != id && a.down() && a.rest_tile()? == tile {
                    blocked = true;
                    break;
                }
            }
            if blocked {
                continue;
            }
            self.players[p].dp = (self.players[p].dp - cost).max(0.0);
            self.deploy_operator(i, tile, None, false, &mut |_, _, _| Ok(()))?;
        }
        Ok(())
    }

    pub(super) fn start_field(
        &mut self,
        observe: &mut impl FnMut(&str, Option<u64>, &Self) -> Result<()>,
    ) -> Result<()> {
        if self.tick != 0 {
            return Err("unstarted field with nonzero clock".into());
        }
        let rules = self.opening.take().ok_or("missing initial field setup")?;
        self.bind_caledo_talents(&rules)?;
        self.bind_operator_captures(&rules)?;
        self.bind_skillful()?;
        self.lifecycle.as_mut().unwrap()["started"] = json!(true);
        self.spawn_stage_devices(&rules, observe)?;
        let initial_seq = self.deploy_seq;
        let mirrors = rules["mirrors"]
            .as_array()
            .ok_or("missing field orientations")?;

        // Battle.start snapshots each seat's board before either deployment pass.
        // Tokens created by an operator's deploy handler are already on the field.
        let opening_allies = self.allies.len();
        for kind in ["op", "token"] {
            let mut lists = Vec::new();
            for (n, p) in self.players.iter().enumerate() {
                let mut list = Vec::new();
                for &id in &self.allies[..opening_allies] {
                    let i = self.lookup(id)?;
                    let u = &self.units[i];
                    if u.kind == kind
                        && u.owner.as_ref() == Some(&p.id)
                        && rules["pieces"][id.to_string()]["defer"] != true
                    {
                        let home = u.deployment.as_ref().ok_or("missing initial home")?.home;
                        let col = if mirrors.get(n) == Some(&json!(true)) {
                            -home[1]
                        } else {
                            home[1]
                        };
                        let order = if rules["rowBottomUp"] == true {
                            [home[0], col]
                        } else {
                            [col, -home[0]]
                        };
                        list.push((order, id, i, home));
                    }
                }
                list.sort_by_key(|&(k, id, _, _)| (k, id));
                lists.push(list);
            }
            for n in 0..lists.iter().map(Vec::len).max().unwrap_or(0) {
                for l in &lists {
                    if let Some(&(_, id, i, home)) = l.get(n) {
                        if self.units[i].active() {
                            continue;
                        }
                        if self.spawn_config.contains(home) && self.occupied_by_other(home, id)? {
                            return Err("occupied initial deployment tile".into());
                        }
                        self.deploy_operator(i, home, Some(&rules), true, observe)
                            .map_err(|e| format!("initialDeploy {id}: {e}"))?;
                    }
                }
            }
        }
        let mut summons: Vec<_> = self
            .units
            .iter()
            .enumerate()
            .filter(|(_, u)| {
                u.kind == "token" && u.alive && u.deployed && u.deploy_seq > initial_seq
            })
            .map(|(i, u)| (u.deploy_seq, i))
            .collect();
        summons.sort_by_key(|&(seq, _)| seq);
        for (_, i) in summons {
            self.deploy_seq = self
                .deploy_seq
                .checked_add(1)
                .ok_or("summon aggro sequence overflow")?;
            if let Some(d) = self.units[i].deployment.as_mut() {
                d.aggro = Some(self.deploy_seq);
            } else {
                self.units[i].map_aggro = Some(i64::from(self.deploy_seq));
            }
        }
        // Unite deploys the whole roster before withdrawing operators who
        // finished the normal field down. A withdrawal is not another kill.
        let mut withdrawn = Vec::new();
        for n in 0..self.allies.len() {
            let id = self.allies[n];
            let i = self.lookup(id)?;
            let u = &self.units[i];
            if u.kind == "op" && u.alive && rules["pieces"][id.to_string()]["carry"]["down"] == true
            {
                self.units[i].hp = 0.;
                self.remove_ally_with_credit(None, i, "forcedExit", false, observe)?;
                withdrawn.push(id);
            }
        }
        for hook in self.hooks.get("battleStart").cloned().unwrap_or_default() {
            if let Rule::EliteCommand {
                player,
                key,
                atk,
                hp,
            } = &hook.rule
            {
                if hook.once || hook.owner.is_some() {
                    return Err("invalid elite command registration".into());
                }
                let elite: Vec<_> = self
                    .units
                    .iter()
                    .enumerate()
                    .filter(|(_, u)| {
                        u.kind == "op"
                            && u.owner.as_ref() == Some(player)
                            && u.active()
                            && !u.hidden
                            && rules["pieces"][u.id.to_string()]["visual"]["golden"] == true
                    })
                    .map(|(i, _)| i)
                    .collect();
                let n = elite.len() as f64;
                let mut mods = json!({});
                if *atk != 0. {
                    mods["atkPct"] = json!(atk * n);
                }
                if *hp != 0. {
                    mods["hpPct"] = json!(hp * n);
                }
                for i in elite {
                    self.indefinite_buff(i, key, mods.clone(), true)?;
                }
                continue;
            }
            if let Rule::MapMedics {
                holders,
                slots,
                defs,
                elites,
            } = &hook.rule
            {
                if hook.once {
                    return Err("one-shot map character listener".into());
                }
                self.deploy_map_medics(holders, slots, defs, elites, observe)?;
                continue;
            }
            if let Rule::ConditionalStat(rule) = &hook.rule {
                if hook.once {
                    return Err("one-shot conditional stat hook".into());
                }
                self.check_stat_condition(
                    self.lookup(hook.owner.ok_or("missing conditional talent owner")?)?,
                    rule,
                )?;
                continue;
            }
            let Rule::Unknown { symbol } = &hook.rule else {
                return Err("unknown opening registration".into());
            };
            if hook.once {
                return Err("one-shot battleStart hook".into());
            }
            match symbol.as_str() {
                super::skillful::POLL if hook.owner.is_none() => self.refresh_skillful(None)?,
                super::salt_cannon::START if hook.owner.is_none() => {
                    self.spawn_salt_cannons(&rules)?;
                }
                "71ba9a4fecc77ccb0854e609d2712637eb26f0c83cdadcd826d40ea7875164d2" => {
                    let terrain = self.terrain.as_ref().ok_or("missing terrain")?;
                    if terrain.platform_on.as_ref().is_some_and(|v| !v.is_empty())
                        || terrain.platform_off.as_ref().is_some_and(|v| !v.is_empty())
                        || terrain.turrets != Some(0)
                    {
                        return Err("battleStart terrain override".into());
                    }
                    if (terrain.flow || !terrain.codes.is_empty())
                        && !self.hooks.get("tick").is_some_and(|hs| {
                            hs.iter().any(|h| matches!(h.rule, Rule::TerrainTick))
                        })
                    {
                        self.hooks
                            .entry("tick".into())
                            .or_default()
                            .push(super::Hook {
                                priority: None,
                                owner: None,
                                once: false,
                                rule: Rule::TerrainTick,
                            });
                    }
                }
                "4cb1b914b9da7324e28cff2de0e174ddf56aa0a6f6a6a3a4ca067b01dd19eab7" => {
                    let owner = hook.owner.ok_or("missing opening talent owner")?;
                    let o = self.lookup(owner)?;
                    if !self.units[o].active() {
                        continue;
                    }
                    let d = self.hooks.get("deploy").into_iter().flatten().find_map(|h| {
                        let Rule::DeployFilter { descriptor: Some(v), .. } = &h.rule else {
                            return None;
                        };
                        (h.owner == Some(owner) && v["symbol"] == "7c87376fc448e01fc21eab8c90b2a198388127fd0f62e32993e9c0a64c078c1d")
                            .then(|| v.clone())
                    }).ok_or("missing opening talent parameters")?;
                    for id in self.allies.clone() {
                        let i = self.lookup(id)?;
                        if self.units[i].active() && self.units[i].kind == "op" {
                            self.eye_gift(i, o, &d)?
                        }
                    }
                }
                "4509cae54301dcd55e6f8c86e0f4e8c0838526888348c51e1745720bcebb7fa7"
                | "0f080c0fb70b873ad7c4fbd5ae9a48f530f49e9d317f7251deb5a07a026a7bf5" => {
                    self.opening_garrisons(&rules, symbol)?
                }
                _ => return Err(format!("battleStart {symbol}")),
            }
        }
        self.restore_opening_carry(&rules, initial_seq)?;
        for id in withdrawn {
            let u = &mut self.units[self.index[&id]];
            if u.alive || u.removed || u.extras.as_ref().unwrap()["removedReason"] != "forcedExit" {
                continue;
            }
            // Battle-start passives can also change the cooldown of a down unit.
            u.read_stats()?;
            let delay = u.base["respawnTime"]
                .as_f64()
                .ok_or("missing forced exit delay")?;
            let persist = u
                .deployment
                .as_ref()
                .ok_or("missing forced exit deployment")?
                .persist["redeployMul"]
                .as_f64()
                .ok_or("missing redeploy multiplier")?;
            let e = u.extras.as_mut().unwrap();
            let at = e["deathAt"].as_f64().ok_or("missing forced exit time")?;
            let factor = e
                .stat("redeployMul")
                .ok_or("missing forced exit modifier")?;
            e["respawnAt"] = json!(at + (delay * persist * factor).max(0.));
        }
        observe("start", None, self)?;
        Ok(())
    }

    fn opening_garrisons(&mut self, rules: &Value, symbol: &str) -> Result<()> {
        let instances = rules["garrisons"]
            .as_array()
            .ok_or("missing garrison definitions")?;
        for key in rules["openingLists"][symbol]
            .as_array()
            .ok_or("missing garrison opening registrations")?
        {
            let mut it = instances
                .iter()
                .find(|r| r["id"] == key[0] && r["gid"] == key[1])
                .ok_or("missing opening garrison")?;
            if it["payload"] == true {
                continue;
            }
            let direct =
                symbol == "0f080c0fb70b873ad7c4fbd5ae9a48f530f49e9d317f7251deb5a07a026a7bf5";
            if direct
                && self.lifecycle.as_ref().unwrap()["garrisonCaps"]
                    .as_array()
                    .ok_or("missing garrison caps")?
                    .iter()
                    .any(|c| c["id"] == key[0] && c["gid"] == key[1] && c["stack"] == true)
            {
                continue;
            }
            if !direct {
                if it["strings"]["garrison_type"] != "garrison_trigger_buff" {
                    if it["bb"]["bond_add_as_tmp"] == 1 {
                        // runBattleStart only grants temporary layers to active bonds.
                        if it["strings"]["garrison_type"] == "garrison_add_bond"
                            && it["strings"]["bond_type"] == "bond_by_id"
                        {
                            let owner = self.lookup(
                                serde_json::from_value(it["id"].clone())
                                    .map_err(|_| "invalid opening holder")?,
                            )?;
                            let player = self
                                .players
                                .iter()
                                .find(|p| Some(&p.id) == self.units[owner].owner.as_ref())
                                .and_then(|p| p.counters.as_ref())
                                .ok_or("missing opening holder bonds")?;
                            let ids = it["strings"]["bond_id"]
                                .as_str()
                                .ok_or("missing opening bond IDs")?;
                            if !ids
                                .split(',')
                                .any(|k| player["bonds"][k.trim()]["active"] == true)
                            {
                                continue;
                            }
                        }
                        return Err("opening temporary bond layers".into());
                    }
                    continue;
                }
                it = instances
                    .iter()
                    .find(|r| {
                        r["id"] == key[0]
                            && r["gid"] == it["strings"]["garrison_trigger_buff_garrison_key"]
                    })
                    .ok_or("unmapped opening child garrison")?;
            }
            if it["effect"] != "act3autochess_gar_effect_bondstackmax" {
                return Err(format!("unmapped opening payload {}", it["effect"]));
            }
            let owner = self.lookup(
                serde_json::from_value(it["id"].clone()).map_err(|_| "invalid garrison owner")?,
            )?;
            let src = &self.units[owner];
            let cell = src.tile[0] * 21 + src.tile[1];
            let range = match it["mode"].as_str() {
                Some("grid") => super::skill_windows::base_range(
                    src,
                    &json!({"grid":it["grid"],"extraKeys":[]}),
                    0,
                )?,
                Some("attack") => src.range.clone(),
                Some("global" | "none") => Vec::new(),
                _ => return Err("unknown opening garrison range".into()),
            };
            let need = it["strings"]["filter_bond_ids"]
                .as_str()
                .unwrap_or("")
                .split(',')
                .filter(|s| !s.is_empty())
                .collect::<Vec<_>>();
            if it["bb"]["filter_bond_by_self"] == 1 {
                return Err("garrison bond intersection".into());
            }
            for id in &self.allies {
                let t = &self.units[self.index[id]];
                let k = t.tile[0] * 21 + t.tile[1];
                if !t.active()
                    || t.kind != "op"
                    || t.owner != src.owner
                    || (it["mode"] != "global"
                        && (!range.contains(&k) || it["excludeSelf"] == true && k == cell))
                {
                    continue;
                }
                let bonds = rules["pieces"][id.to_string()]["bonds"]
                    .as_array()
                    .ok_or("missing garrison bonds")?;
                if !need.is_empty() && !need.iter().any(|b| bonds.contains(&json!(b))) {
                    if bonds.contains(&json!("maniShip")) {
                        return Err("opening harmonization bond membership".into());
                    }
                    continue;
                }
                let caps = self.lifecycle.as_mut().unwrap()["garrisonCaps"]
                    .as_array_mut()
                    .ok_or("missing garrison caps")?;
                for cap in caps.iter_mut().filter(|c| c["id"] == *id) {
                    let Some(v) = cap["cap"].as_f64() else {
                        continue;
                    };
                    if let Some(flat) = it["bb"]["max_add"].as_f64() {
                        cap["cap"] = json!(v + flat);
                    } else if let Some(factor) = it["bb"]["max_factor"].as_f64() {
                        cap["cap"] = json!((v * (1.0 + factor)).floor());
                    }
                }
            }
            if direct {
                let caps = self.lifecycle.as_mut().unwrap()["garrisonCaps"]
                    .as_array_mut()
                    .ok_or("missing garrison caps")?;
                let cap = caps
                    .iter_mut()
                    .find(|c| c["id"] == key[0] && c["gid"] == key[1])
                    .ok_or("missing stack cap")?;
                cap["stack"] = json!(true);
            }
        }
        Ok(())
    }
    fn restore_opening_carry(&mut self, rules: &Value, initial_seq: u32) -> Result<()> {
        if self.lifecycle.as_ref().unwrap()["kind"] != "unite" {
            return Ok(());
        }
        for i in 0..self.units.len() {
            let u = &mut self.units[i];
            let carry = &rules["pieces"][u.id.to_string()]["carry"];
            if !u.alive
                || !u.deployed
                || u.deploy_seq <= initial_seq
                || u.side != "ally"
                || carry.is_null()
                || carry["down"] == true
            {
                continue;
            }
            if let Some(p) = carry["hpPct"]
                .as_f64()
                .filter(|&v| v > 0.0 && u.kind == "op")
            {
                u.read_stats()?;
                u.hp = u.cached_max.ok_or("missing carry HP")? * p.min(1.0);
            }
            if let Some(sp) = carry["sp"].as_f64()
                && let Some(sk) = u.skill.as_mut()
            {
                let timed = matches!(sk["kind"].as_str(), Some("duration" | "ammo" | "toggle"));
                if !(timed && sk["active"] == true)
                    && sk["noSkill"] != true
                    && sk["kind"] != "passive"
                {
                    sk["sp"] = json!(0);
                    sk["charges"] = json!(0);
                    self.gain_sp(i, sp.max(0.0), "init", true)?;
                    self.set_free_charges(i)?;
                }
            }
        }
        Ok(())
    }

    fn sunt_token_cost(&mut self, i: usize, rule: &Value) -> Result<()> {
        let u = &self.units[i];
        if u.kind != "token" {
            return Ok(());
        }
        let Some(factor) = u.owner.as_ref().and_then(|p| rule["sunt"][p].as_f64()) else {
            return Ok(());
        };
        let e = u.extras.as_ref().ok_or("missing token memory")?;
        let Some(owner) = e["ownerUnit"].as_u64().and_then(|v| u32::try_from(v).ok()) else {
            return Ok(());
        };
        let owner = &self.units[self.lookup(owner)?];
        if !owner.def_id.ends_with("_b")
            && !rule["golden"]
                .as_array()
                .is_some_and(|v| v.iter().any(|d| d == owner.def_id.as_str()))
        {
            return Ok(());
        }
        if e["memory"]["bond:suntShip"] == true
            || u.skill.as_ref().is_none_or(|sk| sk["noSkill"] == true)
        {
            return Ok(());
        }
        let u = &mut self.units[i];
        u.extras.as_mut().unwrap()["memory"]["bond:suntShip"] = json!(true);
        let sk = u.skill.as_mut().unwrap();
        let mul = sk["_spCostMul"]
            .as_f64()
            .ok_or("missing token SP multiplier")?
            * factor;
        sk["_spCostMul"] = json!(if mul.is_finite() && mul >= 0.0 {
            mul
        } else {
            1.0
        });
        if sk["kind"] == "passive" {
            return Ok(());
        }
        u.read_stats()?;
        let flat = u.add("spCostFlat");
        let sk = u.skill.as_mut().unwrap();
        let cost = (sk["baseSpCost"].as_f64().ok_or("missing SP cost")?
            * sk["_spCostMul"].as_f64().unwrap()
            + flat)
            .floor()
            .max(0.0);
        let mut sp = sk["sp"].as_f64().ok_or("missing token SP")?;
        let mut charges = sk["charges"].as_f64().ok_or("missing token charges")?;
        let cap = sk["maxCharges"]
            .as_f64()
            .ok_or("missing token charge limit")?;
        if cost <= 0.0 {
            if sp > 0.0 {
                sp = 0.0;
                charges = cap;
            }
        } else {
            while sp > cost - super::EPS && charges < cap {
                charges += 1.0;
                sp = if charges < cap {
                    (sp - cost).max(0.0)
                } else {
                    cost
                };
            }
            sp = sp.min(cost);
        }
        sk["sp"] = json!(sp);
        sk["charges"] = json!(charges);
        Ok(())
    }

    fn set_free_charges(&mut self, i: usize) -> Result<()> {
        let u = &mut self.units[i];
        let flat = u.add("spCostFlat");
        let sk = u.skill.as_mut().ok_or("missing deployment skill")?;
        let cost = sk["baseSpCost"].as_f64().ok_or("missing skill cost")?
            * sk["_spCostMul"]
                .as_f64()
                .ok_or("missing skill cost multiplier")?
            + flat;
        if cost.floor() <= 0.0 {
            sk["charges"] = sk["maxCharges"].clone();
        }
        Ok(())
    }

    pub(super) fn apply_street_dodge(&mut self, i: usize, key: &str, prob: f64) -> Result<()> {
        self.indefinite_buff(i, key, json!({"dodgePhys":prob,"dodgeArts":prob}), false)?;
        let b = self.units[i]
            .buffs
            .iter_mut()
            .find(|b| b.key == key)
            .unwrap();
        b.data = Some(json!({"p":prob}));
        b.details.as_mut().ok_or("missing dodge details")?["tags"] = json!(["talent"]);
        Ok(())
    }

    fn street_on_deploy(&mut self, i: usize, spec: &Value) -> Result<()> {
        let key = spec["key"].as_str().ok_or("missing dodge key")?;
        let prob = spec["prob"].as_f64().ok_or("missing initial dodge")?;
        let dec = spec["dec"].as_f64().ok_or("missing dodge decay")?;
        let limit = spec["limit"]
            .as_u64()
            .and_then(|n| u32::try_from(n).ok())
            .ok_or("missing dodge limit")?;
        self.apply_street_dodge(i, key, prob)?;
        if dec > 0.0 && limit > 0 {
            let life = self.lifecycle.as_mut().ok_or("missing scheduler")?;
            let seq = life["schedulerSeq"]
                .as_u64()
                .and_then(|n| n.checked_add(1))
                .ok_or("invalid scheduler sequence")?;
            life["schedulerSeq"] = json!(seq);
            let u = &self.units[i];
            self.timers.push(super::Timer {
                seq,
                owner: Some(u.id),
                interval: 1.0,
                count: Some(0),
                due: self.time + 1.0,
                holds_battle: None,
                members: None,
                cancelled: false,
                rule: Rule::StreetDodge {
                    deploy_seq: u.deploy_seq,
                    key: key.into(),
                    prob,
                    dec,
                    steps: 0,
                    limit,
                },
            });
        }
        Ok(())
    }

    pub(super) fn update_valor(
        &mut self,
        i: usize,
        ratio: f64,
        scale: f64,
        protect: f64,
        hold: f64,
    ) -> Result<()> {
        const KEY: &str = "talent:zumama:valor";
        let u = &mut self.units[i];
        let up = u.active() && !u.hidden;
        let high = if up {
            u.read_stats()?;
            u.hp / u.cached_max.ok_or("missing valor max HP")? > ratio + super::EPS
        } else {
            false
        };
        let prev = u.buffs.iter().position(|b| b.key == KEY);
        if high && prev.is_none() && scale != 1.0 {
            self.indefinite_buff(i, KEY, json!({"atkScaleMul":scale}), false)?;
            let b = self.units[i]
                .buffs
                .iter_mut()
                .find(|b| b.key == KEY)
                .unwrap();
            b.details.as_mut().ok_or("missing valor buff")?["tags"] = json!(["talent"]);
        } else if !high && let Some(k) = prev {
            u.buffs.remove(k);
            u.invalidate_stats();
        }
        if up && !high && protect > 0.0 {
            self.hold_protect(i, protect, hold)?;
        }
        Ok(())
    }

    pub(super) fn hold_protect(&mut self, i: usize, value: f64, duration: f64) -> Result<()> {
        self.hold_protect_from(i, self.units[i].id, value, duration)
    }
    pub(super) fn hold_protect_from(
        &mut self,
        i: usize,
        owner: u32,
        value: f64,
        duration: f64,
    ) -> Result<()> {
        let u = &mut self.units[i];
        if let Some(old) = u.buffs.iter_mut().find(|b| b.key == "protect") {
            let data = old.data.as_mut().ok_or("missing protect buff data")?;
            let old_value = data["value"].as_f64().unwrap_or(value).abs();
            let old_left = old.time_left.unwrap_or(f64::INFINITY);
            if (old_value - value).abs() <= 1e-12 {
                if old_left < duration {
                    old.time_left = Some(duration);
                    old.duration = old.duration.map(|d| d.max(duration));
                    let mut tail = data["tail"].take();
                    while tail["until"]
                        .as_f64()
                        .is_some_and(|t| t <= self.time + duration)
                    {
                        tail = tail["tail"].take();
                    }
                    data["tail"] = tail;
                }
                return Ok(());
            }
            if old_value > value && duration <= old_left {
                return Ok(());
            }
            if duration < old_left || !data["tail"].is_null() || old_value > value {
                return Err("overlapping strongest protect effects".into());
            }
        }
        self.replace(
            i,
            "protect",
            duration,
            Some(owner),
            json!({"physTakenMul":1.0-value,"artsTakenMul":1.0-value}),
        )?;
        let b = self.units[i]
            .buffs
            .iter_mut()
            .find(|b| b.key == "protect")
            .unwrap();
        b.data = Some(json!({"value":value,"tail":null}));
        b.on_expire = Some(super::statuses::VALUED_EXPIRE.into());
        Ok(())
    }

    fn gain_judge_barrier(&mut self, i: usize, rule: &Value) -> Result<()> {
        const KEY: &str = "talent:judge:barrier";
        let u = &mut self.units[i];
        if !u.active() || u.hidden {
            return Ok(());
        }
        u.read_stats()?;
        let hp = u.cached_max.ok_or("missing maximum HP for barrier")?;
        let scale =
            if u.skill_active && u.skill.as_ref().is_some_and(|s| s["id"] == "skchr_judge_2") {
                1.0 + rule["s2"]
                    .as_f64()
                    .ok_or("missing barrier skill multiplier")?
            } else {
                1.0
            };
        let amount = hp
            * rule["ratio"]
                .as_f64()
                .ok_or("missing barrier HP multiplier")?
            * scale;
        if amount <= 0.0 {
            return Ok(());
        }
        let cap = hp * rule["cap"].as_f64().ok_or("missing barrier cap")?;
        let slot = u.buffs.iter().position(|b| b.key == KEY);
        let have = slot.map_or(0.0, |n| {
            u.buffs[n]
                .details
                .as_ref()
                .and_then(|d| d["shield"].as_f64())
                .unwrap_or(0.0)
        });
        if cap <= have + super::EPS {
            return Ok(());
        }
        let next = cap.min(have + amount);
        let id = u.id;
        let pos = u.position;
        if let Some(j) = slot {
            u.buffs[j].details.as_mut().ok_or("missing live barrier")?["shield"] = json!(next);
            u.invalidate_stats();
        } else {
            self.indefinite_buff(i, KEY, Value::Null, false)?;
            let b = self.units[i]
                .buffs
                .iter_mut()
                .find(|b| b.key == KEY)
                .unwrap();
            b.visible = true;
            let details = b.details.as_mut().ok_or("missing barrier properties")?;
            details["shield"] = json!(next);
            details["keepEmptyShield"] = json!(true);
            details["injuryPriority"] = json!(-1000);
            details["tags"] = json!(["talent"]);
            self.event(json!(["status", id, KEY, 1]));
        }
        self.event(json!(["fx","shield",super::js_round(pos[0]*100.0)/100.0,super::js_round(pos[1]*100.0)/100.0,{"id":id}]));
        Ok(())
    }

    pub(super) fn deploy_operator(
        &mut self,
        i: usize,
        tile: [i32; 2],
        opening: Option<&Value>,
        initial: bool,
        observe: &mut super::FieldObserver<'_>,
    ) -> Result<()> {
        let u = &mut self.units[i];
        let stationary_summon = u.kind == "token"
            && u.extras
                .as_ref()
                .is_some_and(|e| e["ownerUnit"].is_number())
            && opening.is_some_and(|o| o["pieces"][u.id.to_string()]["grid"].is_array());
        if u.deployment.is_none() && u.map_aggro.is_none() && !stationary_summon {
            return Err("missing operator deployment".into());
        }
        let d = u.deployment.as_mut();
        if !self.spawn_config.contains(tile) {
            if d.as_ref().is_some_and(|v| tile == v.home) {
                u.removed = true
            }
            return Ok(());
        }
        let first = u.deploy_seq == 0;
        if first && opening.is_none() {
            return Err(format!("opening deployment of {}", u.id));
        }
        u.alive = true;
        u.deployed = true;
        u.removed = false;
        u.hidden = false;
        self.deploy_seq = self
            .deploy_seq
            .checked_add(1)
            .ok_or("deployment counter overflow")?;
        u.deploy_seq = self.deploy_seq;
        if let Some(d) = d {
            d.body = None;
            d.down_at_home = false;
            d.aggro = Some(u.deploy_seq);
        }
        u.tile = tile;
        u.position = [f64::from(tile[1]), f64::from(tile[0])];
        u.act_mut().blocking.clear();
        u.deployed_at = Some(self.time);
        u.attack_cd = 0.0;
        let e = u.extras.as_mut().unwrap();
        e["countdown"] = Value::Null;
        e["lastAttack"] = Value::Null;
        for key in [
            "burn",
            "neural",
            "necrosis",
            "apoptosis",
            "anger",
            "erosion",
        ] {
            e["elem"][key] = json!(0)
        }
        let cell = (tile[0] * 21 + tile[1]) as usize;
        let board = self.board.as_mut().unwrap();
        u.act_mut().ground = board.layers[cell] & 32 != 0;
        u.invalidate_stats();
        u.read_stats()?;
        u.hp = u.cached_max.ok_or("missing redeployed max HP")?;
        board.occupants[cell] = Some(u.id);
        let sk = u.skill.as_ref().ok_or("missing skill on redeploy")?;
        let e = u.extras.as_ref().unwrap();
        let ext = e.stat("rangeExtend").ok_or("missing range extension")?;
        let summoned_grid;
        let range_rules = if stationary_summon {
            summoned_grid =
                json!({"grid":opening.unwrap()["pieces"][u.id.to_string()]["grid"],"extraKeys":[]});
            &summoned_grid
        } else {
            &sk["endRules"]
        };
        u.range = super::skill_windows::base_range(u, range_rules, ext as i32)?;
        let e = u.extras.as_mut().unwrap();
        e["rangeExtend"] = json!(ext);
        e["baseExtend"] = e.base_range_extension();
        let sk = u.skill.as_mut().unwrap();
        for key in ["active", "pending"] {
            sk[key] = json!(false)
        }
        for key in ["timeLeft", "ammoLeft", "ammoMax", "charges", "sp"] {
            sk[key] = json!(0)
        }
        for key in ["_trigKeys", "_trigSet"] {
            sk[key] = Value::Null
        }
        for key in ["opReadyAt", "nextCastAt"] {
            sk[key] = json!({"$number":"-Infinity"})
        }
        if sk["noSkill"] != true {
            if sk["kind"] == "passive" {
                let mut skill = sk.clone();
                self.start_deployment_passive(i, &mut skill)?;
                self.units[i].skill = Some(skill);
            } else {
                let sp = sk["initSp"].as_f64().ok_or("missing initial SP")?;
                self.gain_sp(i, sp, "init", true)?;
                self.set_free_charges(i)?;
                let sk = self.units[i].skill.as_ref().unwrap();
                if sk["activateOnDeploy"] == true
                    && sk["charges"].as_f64().is_some_and(|n| n >= 1.0)
                {
                    let mut skill = sk.clone();
                    self.start_duration(i, &mut skill, &mut |name, seq, f| observe(name, seq, f))?;
                    self.units[i].skill = Some(skill);
                }
            }
        }
        let id = self.units[i].id;
        if let Some(rules) = opening.filter(|_| first) {
            let piece = &rules["pieces"][id.to_string()];
            let u = &mut self.units[i];
            if initial {
                let cooldown = rules["startCooldown"]
                    .as_f64()
                    .ok_or("missing opening cooldown")?;
                u.skill.as_mut().unwrap()["opReadyAt"] = json!(self.time + cooldown);
            }
            u.read_stats()?;
            let e = u.extras.as_mut().unwrap();
            let mut spawn = piece["visual"].clone();
            spawn["x"] = json!(tile[1]);
            spawn["y"] = json!(tile[0]);
            spawn["maxHp"] =
                json!(super::js_round(u.cached_max.ok_or("missing initial HP")?).max(1.0));
            let interval = e.stat("interval").ok_or("missing initial interval")?;
            if interval > 0.0 {
                let v = json!(super::js_round(interval * 1000.0) / 1000.0);
                spawn["atkInterval"] = v.clone();
                if e["rateSent"].is_null() {
                    e["rateSent"] = v
                }
            }
            self.event(json!(["spawn", spawn]));
        }
        self.event(json!(["deploy", id]));
        self.operator_deploy_hooks(i, initial, opening, observe)?;
        if opening.is_some() {
            observe("initialDeploy", Some(id.into()), self)?;
        }
        Ok(())
    }

    fn eye_gift(&mut self, i: usize, o: usize, d: &Value) -> Result<()> {
        let source = &self.units[o];
        let a = &self.units[i];
        if a.owner != source.owner
            || i != o
                && (!source.active()
                    || a.base["cost"].as_f64().ok_or("missing cost")?
                        >= source.extras.as_ref().unwrap()["memory"]["eyeCost"]
                            .as_f64()
                            .unwrap_or(0.0))
        {
            return Ok(());
        }
        self.gain_sp(
            i,
            d["sp"].as_f64().ok_or("missing talent gift")?,
            "talent",
            false,
        )?;
        let atk = d["atk"].as_f64().ok_or("missing opening attack bonus")?;
        if atk != 0.0 {
            self.replace(
                i,
                "svash2:open",
                f64::INFINITY,
                Some(self.units[o].id),
                json!({"atkPct":atk}),
            )?;
            let b = self.units[i]
                .buffs
                .iter_mut()
                .find(|b| b.key == "svash2:open")
                .unwrap();
            b.duration = None;
            b.time_left = None;
            b.details.as_mut().unwrap()["tags"] = json!(["talent"]);
        }
        Ok(())
    }
    fn apply_forever(&mut self, i: usize, key: &str, mods: Value) -> Result<()> {
        self.replace(i, key, f64::INFINITY, None, mods)?;
        let b = self.units[i]
            .buffs
            .iter_mut()
            .find(|b| b.key == key)
            .ok_or("missing applied buff")?;
        b.duration = None;
        b.time_left = None;
        Ok(())
    }
    pub(super) fn operator_deploy_hooks(
        &mut self,
        i: usize,
        initial: bool,
        opening: Option<&Value>,
        observe: &mut super::FieldObserver<'_>,
    ) -> Result<()> {
        let id = self.units[i].id;
        let tile = self.units[i].tile;
        let cell = tile[0] * 21 + tile[1];
        for h in self.hooks.get("deploy").cloned().unwrap_or_default() {
            if h.once {
                return Err("one-shot deployment hook".into());
            }
            if h.skillful_change() {
                self.refresh_skillful(Some(i))?;
                continue;
            }
            match h.rule {
                Rule::Unknown { ref symbol }
                    if symbol == super::indigo::DEPLOY && h.owner.is_some() =>
                {
                    if h.owner == Some(id) {
                        self.units[i].extras.as_mut().unwrap()["trait"]["stored"] = json!(0);
                    }
                }
                Rule::GloveReset { seq } => {
                    if h.owner == Some(id) {
                        self.reset_glove(i, seq, false)?;
                    }
                }
                Rule::IndomDeploy => self.spend_free_deploy(i)?,
                Rule::RedeployCommand { player, key, mul } if h.owner.is_none() => {
                    self.redeploy_command(i, &player, &key, mul)?;
                }
                Rule::Stylist { stock, ref token } => {
                    if h.owner == Some(id) {
                        self.stylist_deploy(i, stock, token.as_ref(), opening.is_some(), observe)?;
                    }
                }
                Rule::DeployBond(ref rule) => self.deploy_bond(i, h.owner, initial, rule)?,
                Rule::Librator { initial } => {
                    if h.owner == Some(id) {
                        self.librator_stance(i, Some(initial))?;
                    }
                }
                Rule::ConditionalStat(ref rule) => self.conditional_deploy(
                    self.lookup(h.owner.ok_or("missing conditional talent owner")?)?,
                    i,
                    rule,
                )?,
                Rule::DeployTalent(ref rule) => self.deploy_talent(
                    self.lookup(h.owner.ok_or("missing deployment talent owner")?)?,
                    i,
                    rule,
                )?,
                Rule::Wildfire { sp, aspd, max_rule } => self.wildfire(
                    self.lookup(h.owner.ok_or("missing wildfire owner")?)?,
                    i,
                    sp,
                    aspd,
                    max_rule,
                )?,
                Rule::InjuryAura(ref aura) => self.sync_injury_aura(
                    self.lookup(h.owner.ok_or("missing aura owner")?)?,
                    aura,
                    None,
                )?,
                Rule::TerrainDeploy if self.units[i].kind == "device" => {}
                Rule::TerrainDeploy => {
                    let t = self.terrain.as_ref().ok_or("missing terrain state")?;
                    if t.codes
                        .get(cell as usize)
                        .is_some_and(|v| matches!(*v, 1 | 4..=6))
                    {
                        self.units[i].terrain_mem.deploy(0.);
                        self.refresh_terrain(id)?;
                        continue;
                    }
                    if t.codes
                        .get(cell as usize)
                        .is_some_and(|v| !matches!(*v, 0 | 3))
                    {
                        return Err(format!("deployment terrain at {cell}"));
                    }
                    let u = &mut self.units[i];
                    let atk = super::subscribers::air_atk(
                        u,
                        t.cells.as_ref().and_then(|cells| cells.get(cell)),
                    );
                    u.terrain_mem.deploy(atk);
                    if atk != 0.0 {
                        self.set_airflow_buff(i, Some(json!({"atkPct":atk})))?;
                    }
                }
                Rule::DeployFilter {
                    filter: DeployFilter::Ally,
                    ..
                } => {
                    let t = self.terrain.as_ref().ok_or("missing platform state")?;
                    if t.platform_on
                        .as_ref()
                        .ok_or("missing raised platforms")?
                        .contains(&cell)
                    {
                        self.units[i].act_mut().ground = false
                    } else if t
                        .platform_off
                        .as_ref()
                        .ok_or("missing lowered platforms")?
                        .contains(&cell)
                    {
                        self.units[i].act_mut().ground =
                            self.board.as_ref().unwrap().layers[cell as usize] & 64 != 0
                    }
                }
                Rule::DeployFilter {
                    filter: DeployFilter::Owner,
                    ..
                } if h.owner != Some(id) => {}
                Rule::DeployFilter {
                    filter: DeployFilter::Operator,
                    ..
                } if self.units[i].kind != "op" => {}
                Rule::DeployFilter {
                    filter: DeployFilter::Token,
                    ..
                } => {
                    if self.units[i].kind == "token" {
                        let token = &self.units[i];
                        if !token.extras.as_ref().is_some_and(|e| {
                            e["ownerUnit"].is_null() || e["memory"]["isClone"] == true
                        }) {
                            // machineKit is passed directly to spawnToken and lacks fromTokens. The
                            // global quota excludes those devices both as the trigger and as live siblings.
                            let custom = |tid| {
                                self.hooks["deploy"].iter().any(|h| {
                                    h.owner == Some(tid)
                                        && matches!(
                                            h.rule,
                                            Rule::DeployTalent(
                                                super::coverage::DeployTalent::StylingDevice { .. }
                                            )
                                        )
                                })
                            };
                            let quota = token.deployment.as_ref().and_then(|d| d.quota.as_ref());
                            if !custom(id) && quota.is_none_or(|q| q.from_tokens && !q.uncapped) {
                                let mut siblings: Vec<_> = self
                                    .allies
                                    .iter()
                                    .map(|id| self.index[id])
                                    .filter(|&j| {
                                        let u = &self.units[j];
                                        u.alive
                                            && u.kind == "token"
                                            && u.def_id == token.def_id
                                            && !custom(u.id)
                                            && u.deployment
                                                .as_ref()
                                                .and_then(|d| d.quota.as_ref())
                                                .is_none_or(|q| q.from_tokens)
                                            && u.extras.as_ref().is_some_and(|e| {
                                                e["ownerUnit"]
                                                    == token.extras.as_ref().unwrap()["ownerUnit"]
                                                    && e["memory"]["isClone"] != true
                                            })
                                    })
                                    .collect();
                                if siblings.len() > 1 {
                                    let quota = quota.ok_or_else(|| {
                                        format!("missing deployment limit for {}", token.def_id)
                                    })?;
                                    if let Some(limit) = quota
                                        .limit
                                        .filter(|v| *v >= 1.0 && *v < siblings.len() as f64)
                                    {
                                        let retire = (siblings.len() as f64 - limit) as usize;
                                        siblings.sort_by_key(|&j| self.units[j].deploy_seq);
                                        for j in
                                            siblings.into_iter().take(retire).filter(|&j| j != i)
                                        {
                                            self.units[j].extras.as_mut().unwrap()["memory"]["replaced"] =
                                                json!(true);
                                            self.remove_ally(
                                                i,
                                                j,
                                                "expired",
                                                true,
                                                &mut |at, seq, f| observe(at, seq, f),
                                            )?;
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
                Rule::DeployFilter {
                    descriptor: Some(d),
                    ..
                } => {
                    let owner = h.owner.map(|owner| self.lookup(owner)).transpose()?;
                    if d["symbol"]
                        == "45bf62a2ede8bd70ce206cb32dcdfbbf327ccc5f76ce8a90f7314b28439e4026"
                        && owner == Some(i)
                    {
                        let memory = &mut self.units[i].extras.as_mut().unwrap()["memory"];
                        memory["haloT"] = json!(0);
                        memory["haloN"] = json!(0);
                        self.remove_layer_buff(i, "halo:stack")?;
                        continue;
                    }
                    if let Some(assignment) = d.get("assignment") {
                        let object = assignment["object"]
                            .as_str()
                            .ok_or("missing deployment object")?;
                        let key = assignment["key"]
                            .as_str()
                            .ok_or("missing deployment property")?;
                        if !matches!(object, "memory" | "trait") || h.owner != Some(id) {
                            return Err("invalid owner deployment assignment".into());
                        }
                        self.units[i].extras.as_mut().unwrap()[object][key] =
                            assignment["value"].clone();
                        continue;
                    }
                    if let Some(second) = d.get("extraLife").and_then(Value::as_bool) {
                        let st =
                            &mut self.units[i].extras.as_mut().unwrap()["memory"]["huangDefib"];
                        if !st.is_object() {
                            return Err("missing deployed defibrillator state".into());
                        }
                        st["undeadA"] = json!(true);
                        st["undeadB"] = json!(second);
                        st["lockA"] = json!({"$number":"-Infinity"});
                        st["lockB"] = st["lockA"].clone();
                        continue;
                    }
                    if let Some(training) = d.get("training").and_then(Value::as_array) {
                        for item in training {
                            let life = self.lifecycle.as_mut().unwrap();
                            let seq = life["schedulerSeq"]
                                .as_u64()
                                .ok_or("missing scheduler sequence")?
                                .checked_add(1)
                                .ok_or("scheduler overflow")?;
                            life["schedulerSeq"] = json!(seq);
                            self.timers.push(super::Timer {
                                seq,
                                owner: Some(id),
                                due: self.time
                                    + item["delay"]
                                        .as_f64()
                                        .ok_or("missing training delay")?
                                        .max(0.),
                                interval: 0.,
                                count: None,
                                cancelled: false,
                                holds_battle: None,
                                members: None,
                                rule: Rule::DeploymentTraining {
                                    deploy_seq: self.units[i].deploy_seq,
                                    attribute: item["attribute"]
                                        .as_str()
                                        .ok_or("missing training attribute")?
                                        .into(),
                                    value: item["value"]
                                        .as_f64()
                                        .ok_or("missing training value")?,
                                },
                            });
                        }
                        continue;
                    }
                    match d["symbol"].as_str() {
                        Some(
                            "1e88d7e50220a59f3b6cec97d13b57d79f9e52b7722b9b5317c020c87288fb27",
                        ) => {
                            if self.units[i].extras.as_ref().unwrap()["memory"]["texasKilled"]
                                != true
                            {
                                self.indefinite_buff(
                                    i,
                                    "texas2:swordplay",
                                    d["mods"].clone(),
                                    false,
                                )?;
                            }
                        }
                        Some(
                            "6310cddb6c1a2c66c7098e883bd172cab75e04e408bba719a14304c8d407d5db",
                        ) => {
                            let life = self.lifecycle.as_mut().unwrap();
                            let seq = life["schedulerSeq"]
                                .as_u64()
                                .ok_or("missing scheduler sequence")?
                                .checked_add(1)
                                .ok_or("scheduler overflow")?;
                            life["schedulerSeq"] = json!(seq);
                            self.timers.push(super::Timer {
                                seq,
                                owner: Some(id),
                                due: self.time
                                    + d["delay"]
                                        .as_f64()
                                        .ok_or("missing extradition delay")?
                                        .max(0.0),
                                interval: 0.0,
                                count: None,
                                cancelled: false,
                                holds_battle: None,
                                members: None,
                                rule: Rule::Extradition {
                                    deploy_seq: self.units[i].deploy_seq,
                                    atk: d["atk"].as_f64().ok_or("missing extradition ATK")?,
                                },
                            });
                        }
                        Some(
                            "e0d13e523ca6df58b03e6c1ab2297e84de0dc4d702eec73b16e57d554e009ee0",
                        ) => {
                            self.refresh_wanted_range(i, true)?;
                        }
                        Some(
                            "b1f654dd1f6d8b7ee0ffbd3cf3a21562c212fd3b8f47cea024b1b0e3f49e442f",
                        ) => {
                            let e = self.units[i].extras.as_mut().unwrap();
                            e["trait"]["funnelTarget"] = Value::Null;
                            e["trait"]["funnelScale"] =
                                json!(e["combat"]["funnel"]["init"].as_f64().unwrap_or(0.2));
                            if let Some(v) = e["trait"]
                                .get_mut("funnelMap")
                                .and_then(|m| m["$map"].as_array_mut())
                            {
                                v.clear()
                            }
                        }
                        Some(
                            "ef9c3ab01b7437a67fd341c09a1856c5c8d591412d3b2504a7e4d307eb49a2b0",
                        ) => {
                            let u = &self.units[i];
                            let ext = u.extras.as_ref().unwrap()["baseExtend"]
                                .as_f64()
                                .ok_or("missing base extension")?;
                            let keys = super::skill_windows::base_range(
                                u,
                                &u.skill.as_ref().unwrap()["endRules"],
                                ext as i32,
                            )?;
                            let low = keys
                                .iter()
                                .filter(|&&k| {
                                    self.board.as_ref().unwrap().layers[k as usize] & 64 != 0
                                        && self.spawn_config.contains([k / 21, k % 21])
                                })
                                .count();
                            let val = &d[if low as f64
                                >= d["threshold"]
                                    .as_f64()
                                    .ok_or("missing low tile threshold")?
                            {
                                "high"
                            } else {
                                "atk"
                            }];
                            self.apply_forever(i, "talent:kjera_brow", json!({"atkPct":val}))?;
                        }
                        Some(
                            "f84943d176c45e634688aa326294888355b5c5fd39a3bf462e02814d4ffae7db",
                        ) => {
                            let p = &self.units[i].extras.as_ref().unwrap()["combat"];
                            if p["sub"] != "phalanx" {
                                return Err("unmapped deployment stance".into());
                            }
                            let mods = json!({"defPct":p["guardDef"].as_f64().unwrap_or(2.0),"resFlat":p["guardRes"].as_f64().unwrap_or(20.0)});
                            self.apply_forever(i, "trait:phalanxGuard", mods)?;
                        }
                        Some(
                            "03ad537ee3600ea7624611e1b25e7e811152aca09f1b73012c534320c0185f18",
                        ) => {
                            self.units[i].extras.as_mut().unwrap()["memory"]["blessUsed"] =
                                json!(false)
                        }
                        Some(
                            "79cbfd170e997966f2421e4b3c80af47b8e524b49b94b4679a7b5c901da26fe8",
                        ) => {
                            let mut state = self.units[i].extras.as_ref().unwrap()["snow"].clone();
                            state["acc"] = json!(0);
                            let mut layers = Vec::new();
                            if d["firstSnow"]
                                .as_f64()
                                .ok_or("missing first snow parameter")?
                                > 0.0
                            {
                                self.lay_snow(i, &mut layers)?
                            }
                            state["snow"] = json!(layers);
                            self.units[i].extras.as_mut().unwrap()["snow"] = state;
                            self.units[i].snow_cache = None;
                            self.units[i].snow_epoch = self.units[i].snow_epoch.wrapping_add(1);
                        }
                        Some(
                            "7c87376fc448e01fc21eab8c90b2a198388127fd0f62e32993e9c0a64c078c1d",
                        ) => {
                            if initial {
                                continue;
                            }
                            let o = owner.ok_or("missing opening talent owner")?;
                            self.eye_gift(i, o, &d)?;
                        }
                        Some(
                            "9bcbfd0cbc6954d79e24a09236be86626cbe1d37b33bd3d54b8b05ae3a7c3c00",
                        ) => {
                            if self.units[i].owner
                                != self.units[owner.ok_or("missing talent owner")?].owner
                            {
                                continue;
                            }
                            let u = &mut self.units[i];
                            let mem = &mut u.extras.as_mut().unwrap()["memory"];
                            if !mem["svashCostBase"].is_null() {
                                u.base["cost"] = mem["svashCostBase"].take()
                            }
                            if mem["svashShield"].as_f64().unwrap_or(0.0) > 0.0
                                || mem["svashCasts"].as_f64().unwrap_or(0.0) > 0.0
                            {
                                return Err(format!("stored barrier or slash on deployment {id}"));
                            }
                        }
                        Some(
                            "86c181b1aa70346aa4fa20ba0dcc5cd1d16d27a7439fc5eac35ebbb2242b466e",
                        ) => {
                            self.sunt_token_cost(i, &d)?;
                            for row in d["rows"].as_array().ok_or("missing bond membership")? {
                                if row["id"] == id {
                                    self.gain_sp(
                                        i,
                                        row["sp"].as_f64().ok_or("missing bond SP")?,
                                        "init",
                                        false,
                                    )?;
                                }
                            }
                        }
                        Some(
                            "7cebe15c21a6deacdd0f0b576b5ab41d5272614c510164c2eccf851851486e53",
                        ) => {
                            for row in d["rows"]
                                .as_array()
                                .ok_or("missing deploy garrison membership")?
                            {
                                if row["id"] != id {
                                    continue;
                                }
                                let rules = &row["strings"];
                                if rules["garrison_type"] == "garrison_add_bond"
                                    && matches!(
                                        rules["bond_type"].as_str(),
                                        Some("bond_self" | "bond_by_id")
                                    )
                                    && rules["bond_add_type"] == "by_count"
                                    && rules["conditionkey"].is_null()
                                {
                                    self.grant_holder_layers(i, row, true)?;
                                    continue;
                                }
                                return Err(format!("deployment garrison {}", row["gid"]));
                            }
                        }
                        Some(
                            "738faa527f5adc69e79ac54f374bc0f0e20299e6d361f5b5f83a4aea90c61803",
                        ) => {
                            self.lifecycle.as_mut().unwrap()["itemField"]["$map"]
                                .as_array_mut()
                                .ok_or("missing item field cache")?
                                .clear();
                        }
                        Some(
                            "19b863e672b0e75872823e01e9b644cae873f51851555d525b95bcde32b81476",
                        ) => {
                            let owner = self.units[i]
                                .owner
                                .as_ref()
                                .ok_or("missing redeployed owner")?;
                            self.lifecycle.as_mut().unwrap()["lastOperator"]
                                .as_object_mut()
                                .ok_or("missing last deployed operators")?
                                .insert(owner.clone(), json!(id));
                        }
                        Some(
                            "b016342c48f99a14ba5aef2bad5853f6c2cb894c245e5f62812eb37edc4851d0",
                        ) if d["wolf"].is_object() => {
                            observe("wolfDeployStart", Some(id.into()), self)?;
                            self.deploy_wolf(i, &d["wolf"])?;
                            observe("wolfDeployEnd", Some(id.into()), self)?;
                        }
                        Some(
                            "86ab1b99c0874fb9304bdff540d04f2faa5c1c826bbdf37b688fa44cea225d94",
                        ) if d["street"].is_object() => {
                            self.street_on_deploy(i, &d["street"])?;
                        }
                        Some(
                            "50737b54baf3a9a96e6e5c03102ef2cd824ac07fe7bb8c00af1f31ca12142e05",
                        ) if d["valor"].is_object() => {
                            let Rule::Valor {
                                ratio,
                                scale,
                                protect,
                                hold,
                            } = serde_json::from_value(d["valor"].clone())
                                .map_err(|e| e.to_string())?
                            else {
                                return Err("invalid owner valor descriptor".into());
                            };
                            self.update_valor(i, ratio, scale, protect, hold)?;
                        }
                        Some(
                            "b419dc557ff439120ed53ca7f0c8c5816e715c5e8cdf4f02af64e62fb6fec3c3",
                        ) if d["barrier"].is_object() => {
                            self.gain_judge_barrier(i, &d["barrier"])?;
                        }
                        Some(
                            "742416e5965a8d07b456db6a9ae2f8a151f6473eae086745cef44bf2355b6546",
                        ) if d["pack"].is_string() => {
                            self.vigil_pack(i, d["pack"].as_str().unwrap(), opening, observe)?;
                        }
                        Some(
                            "b30fceae6ccdb88b7087a0c34b5e0fdc567d233242dd61e7f585ec33f4bdb196",
                        ) => {
                            self.tactician_deploy(i, &d, initial, opening, observe)?;
                        }
                        _ => return Err(format!("operator {id} deploy callback {}", d["symbol"])),
                    }
                }
                other => return Err(format!("operator {id} deploy listener {other:?}")),
            }
        }
        Ok(())
    }
}
