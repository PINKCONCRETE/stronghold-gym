//! Native rules from the frozen content/bosses.js registration.
use super::{EPS, Field, Result, js_round};
use serde_json::{Value, json};

pub(super) const DEER: &str = "enemy_9033_acdeer";
const SPAWN: &str = "51963d9beb58f7f7a7b8b3a9dd068a1aada04a9ded2b98ef03e59ebb3ba60d9b";
pub(super) const DEER_TICK: &str =
    "1190f19457ac6364963ea8afb76a9ab43c8e58ebe7cda68dc26ad400b0489dd2";
const HAS_TARGET: &str = "aa180ec74ec933cb5f8aadb0941dfa7d54ec948d7650f706412849824edfff10";
const LASSO: &str = "4dc11e780e4a8a1db1661d0ef8fdf19956d8a1d24b01e82dd55cd23d41877344";
pub(super) const SURGE_TICK: &str =
    "d886a1b351da913965c04cc91c7b13b3f501506e25194a638667e376e84a5dcf";
const DOOM: &str = "b92f097a5ed78f8c2e310183fe770414bbff2679313ba783d3723a40156c070d";

impl Field {
    pub(super) fn damage_shared_pool(
        &mut self,
        source: Option<usize>,
        target: usize,
        amount: f64,
    ) -> Result<f64> {
        let pool = &mut self.lifecycle.as_mut().ok_or("missing lifecycle")?["settlement"];
        let before = pool["bossHp"].as_f64().ok_or("missing pool HP")?;
        let max = pool["bossMaxHp"]
            .as_f64()
            .ok_or("missing pool maximum HP")?;
        let portion = if amount <= 0.0 || before <= 0.0 {
            0.0
        } else if before - amount < 1.0 {
            before
        } else {
            amount
        };
        let hp = before - portion;
        let removed = (before - hp).max(0.0);
        pool["bossHp"] = json!(hp);
        if let Some(source) = source
            && self.units[source].side == "ally"
            && let Some(pid) = self.units[source].owner.as_ref()
        {
            if portion > 0.0 {
                if let Some(players) = self.match_players.as_mut()
                    && let Some(player) = players.iter_mut().find(|p| &p.player_id == pid)
                {
                    player.boss_damage += portion;
                }
                let shares = pool["bossShares"]
                    .as_array_mut()
                    .ok_or("missing shared damage ownership")?;
                if let Some(row) = shares.iter_mut().find(|r| r[0] == pid.as_str()) {
                    row[1] = json!(row[1].as_f64().ok_or("invalid pool damage share")? + portion);
                } else {
                    shares.push(json!([pid, portion]));
                }
            }
            if let Some(p) = self.players.iter_mut().find(|p| &p.id == pid) {
                let c = p.counters.as_mut().ok_or("missing damage statistics")?;
                c["bossDamage"] =
                    json!(c["bossDamage"].as_f64().ok_or("missing bossDamage")? + removed);
            }
        }
        self.sync_boss_entity(target, max, hp)?;
        Ok(removed)
    }
    pub fn boss_sync(&mut self) -> Result<()> {
        let pool = &self.lifecycle.as_ref().ok_or("missing lifecycle")?["settlement"];
        let max = pool["bossMaxHp"]
            .as_f64()
            .ok_or("missing shared maximum HP")?;
        let hp = pool["bossHp"].as_f64().ok_or("missing shared HP")?;
        for n in 0..self.enemies.len() {
            let i = self.index[&self.enemies[n]];
            if self.units[i].alive && self.units[i].boss_pool {
                self.sync_boss_entity(i, max, hp)?;
                if hp <= 0.0 {
                    self.kill_enemy(None, i, &mut |_, _, _| Ok(()))?;
                }
            }
        }
        Ok(())
    }
    pub(super) fn sync_boss_entity(&mut self, i: usize, max: f64, hp: f64) -> Result<()> {
        let u = &mut self.units[i];
        if max > 0.0 && u.base["maxHp"].as_f64() != Some(max) {
            u.base["maxHp"] = json!(max);
            u.invalidate_stats();
        }
        u.read_stats()?;
        let ratio = if max > 0.0 {
            (hp.max(0.0) / max).min(1.0)
        } else {
            0.0
        };
        u.hp = u.cached_max.ok_or("missing computed boss maximum HP")? * ratio;
        Ok(())
    }

    pub(super) fn boss_targets(
        &mut self,
        i: usize,
        area: bool,
        column: Option<i32>,
        radius: Option<f64>,
    ) -> Result<Vec<usize>> {
        let u = &self.units[i];
        let flies =
            u.flag("levitate") || (!u.flag("groundbind") && (u.act().fly || u.flag("float")));
        let blocker = u.act().blocked_by;
        let [x, y] = u.position;
        let mut candidates = Vec::new();
        for &id in &self.allies {
            let j = self.index[&id];
            let a = &mut self.units[j];
            if !a.active()
                || a.hidden
                || a.kind == "device"
                || radius.is_some_and(|r| {
                    (a.position[0] - x).powi(2) + (a.position[1] - y).powi(2) > r * r + super::EPS
                })
                || column.is_some_and(|c| a.tile[1] != c)
            {
                continue;
            }
            a.read_stats()?;
            let flags = a.extras.as_ref().unwrap().stored_flags();
            if flags["untargetable"] == true
                || flags["sleep"] == true
                || (flags["liftoff"] == true && !flies)
            {
                continue;
            }
            if if area {
                flags["stealth"] == true
            } else {
                (flags["stealth"] == true || flags["camou"] == true) && Some(id) != blocker
            } {
                continue;
            }
            candidates.push(j);
        }
        Ok(candidates)
    }
    fn deer_targets(&mut self, i: usize, area: bool, column: Option<i32>) -> Result<Vec<usize>> {
        let mut candidates = self.boss_targets(i, area, column, None)?;
        let blocker = self.units[i].act().blocked_by;
        if !area {
            let priority = |j: usize| {
                let a = &self.units[j];
                let taunt = a.stored_taunt().unwrap_or(0.0);
                let seq = a.aggro_order();
                (Some(a.id) != blocker, taunt, seq)
            };
            candidates.sort_by(|a, b| {
                let (ab, at, asq) = priority(*a);
                let (bb, bt, bsq) = priority(*b);
                ab.cmp(&bb)
                    .then_with(|| bt.total_cmp(&at))
                    .then_with(|| bsq.cmp(&asq))
            });
            if self.players.len() > 1 && candidates.len() > 1 {
                let top = priority(candidates[0]);
                let end = candidates
                    .iter()
                    .position(|&j| {
                        let p = priority(j);
                        p.0 != top.0 || p.1 != top.1
                    })
                    .unwrap_or(candidates.len());
                let players = self.players.len();
                let turn = self.units[i].extras.as_ref().unwrap()["deerState"]["turn"]
                    .as_u64()
                    .map_or(0, |v| (v as usize + 1) % players);
                let tier = &candidates[..end];
                let mut queues: Vec<_> = self
                    .players
                    .iter()
                    .map(|p| {
                        tier.iter()
                            .copied()
                            .filter(|&j| self.units[j].owner.as_ref() == Some(&p.id))
                    })
                    .collect();
                let mut out = Vec::with_capacity(candidates.len());
                for k in 0..(end * players + players) {
                    if let Some(j) = queues[(turn + k) % players].next() {
                        out.push(j);
                    }
                    if out.len() == end {
                        break;
                    }
                }
                for &j in tier {
                    if !out.contains(&j) {
                        out.push(j);
                    }
                }
                out.extend_from_slice(&candidates[end..]);
                candidates = out;
                self.units[i].extras.as_mut().unwrap()["deerState"]["turn"] = json!(turn);
            }
        }
        Ok(candidates)
    }
    pub(super) fn deer_tick(&mut self, i: usize) -> Result<()> {
        let u = &mut self.units[i];
        u.read_stats()?;
        let low = u.hp / u.cached_max.ok_or("missing boss max HP")? < 0.5;
        let extra = u.extras.as_ref().unwrap();
        if low && extra["deerState"]["low"] == false {
            self.units[i].extras.as_mut().unwrap()["deerState"]["low"] = json!(true);
            let dr = self.units[i].enemy_ability["t"]["Madness.damage_resistance"]
                .as_f64()
                .unwrap_or(0.0);
            self.indefinite_buff(
                i,
                "boss:madness",
                json!({"physTakenMul":1.0-dr,"artsTakenMul":1.0-dr}),
                true,
            )?;
            let u = &mut self.units[i];
            u.buffs
                .iter_mut()
                .find(|b| b.key == "boss:madness")
                .unwrap()
                .visible = true;
            let (id, [x, y]) = (u.id, u.position);
            self.event(json!(["status", id, "boss:madness", 1]));
            self.event(json!(["fx","phase",js_round(x*100.0)/100.0,js_round(y*100.0)/100.0,{"id":id,"kind":"deerMadness"}]));
        }
        let u = &mut self.units[i];
        if !u.hidden {
            u.read_stats()?;
            if !u.stunned()
                && !u
                    .act()
                    .unbalance
                    .is_some_and(|until| self.time < until - EPS)
            {
                let interval = u.interval();
                let p = &mut u.extras.as_mut().unwrap()["deerState"];
                let acc = if let Some(prev) = p["acc"].as_f64() {
                    let next = prev + self.dt;
                    p["acc"] = json!(next);
                    next
                } else if p["acc"]["$number"] == "Infinity" {
                    f64::INFINITY
                } else {
                    return Err("missing deer attack accumulator".into());
                };
                if acc >= interval
                    && self.time >= p["heldUntil"].as_f64().ok_or("missing deer clip state")?
                {
                    self.deer_attack(i)?;
                }
            }
        }
        let list = self.units[i].enemy_ability["list"]
            .as_array_mut()
            .ok_or("missing boss skills")?;
        for ab in list.iter_mut().skip(1) {
            if !matches!(ab["fire"]["$callback"].as_str(), Some(LASSO | DOOM)) || ab["atk"] != true
            {
                return Err("unmapped deer skill".into());
            }
            ab["left"] = json!(
                ab["left"]
                    .as_f64()
                    .ok_or("missing remaining boss skill cooldown")?
                    - self.dt
            );
        }
        Ok(())
    }
    fn deer_attack(&mut self, i: usize) -> Result<()> {
        let candidates = self.deer_targets(i, false, None)?;
        if candidates.is_empty() {
            return Ok(());
        }
        self.units[i].extras.as_mut().unwrap()["deerState"]["acc"] = json!(0);
        if self.deer_attack_skill(i)? {
            return Ok(());
        }
        let u = &self.units[i];
        let p = &u.extras.as_ref().unwrap()["deerState"];
        let max = if p["low"] == true {
            u.enemy_ability["t"]["Madness.enemy_smdeer_mad[attack].max_cnt"]
                .as_f64()
                .unwrap_or(1.0)
        } else {
            1.0
        };
        let (id, y) = (u.id, u.position[1]);
        let mut columns = Vec::new();
        for j in candidates {
            let c = self.units[j].tile[1];
            if !columns.contains(&c) {
                columns.push(c);
            }
            if columns.len() as f64 >= max {
                break;
            }
        }
        for c in columns {
            let hits = self.deer_targets(i, true, Some(c))?;
            self.event(json!(["fx","column",c,js_round(y*100.0)/100.0,{"c":c,"id":id}]));
            for j in hits {
                self.units[i].read_stats()?;
                let raw = self.units[i].attack()?;
                self.direct_hit(i, j, "phys", raw)?;
            }
        }
        let extra = self.units[i].extras.as_mut().unwrap();
        extra["lastAttack"] = json!(self.time);
        extra["attacks"] = json!(extra["attacks"].as_u64().ok_or("missing attacks")? + 1);
        Ok(())
    }
    // The kit calls the attack-turn selector only after canCast and a non-empty
    // allTargets result. Lasso's condition asks for that same unrotated list.
    fn deer_attack_skill(&mut self, i: usize) -> Result<bool> {
        let u = &self.units[i];
        let skills = u.enemy_ability["list"]
            .as_array()
            .ok_or("missing attack skills")?;
        let mut ready = Vec::new();
        let mut top = f64::NEG_INFINITY;
        for (idx, a) in skills.iter().enumerate() {
            if a["atk"] != true
                || a["cd"].is_null()
                || a["left"].as_f64().ok_or("missing attack cooldown")? > EPS
            {
                continue;
            }
            let pr = a["pr"]
                .as_f64()
                .or_else(|| a["sk"]["pr"].as_f64())
                .unwrap_or(0.0);
            if pr > top {
                top = pr;
                ready.clear();
            }
            if pr == top {
                ready.push(idx);
            }
        }
        if ready.is_empty() {
            return Ok(false);
        }
        let idx = if ready.len() > 1 {
            ready[(self.draw() * ready.len() as f64) as usize]
        } else {
            ready[0]
        };
        let u = &mut self.units[i];
        let a = &mut u.enemy_ability["list"][idx];
        let clip = a["clip"].as_f64().unwrap_or(0.0).max(0.0);
        a["left"] =
            json!((a["cd"].as_f64().ok_or("missing cast cooldown")? + clip).max(1.0 / 30.0));
        a["casts"] = json!(a["casts"].as_u64().unwrap_or(0) + 1);
        let fire = a["fire"]["$callback"]
            .as_str()
            .ok_or("missing attack callback")?
            .to_owned();
        let sk = a["sk"].clone();
        let extra = u.extras.as_mut().unwrap();
        extra["enemySkillAnimUntil"] = json!(self.time + 0.5);
        let (id, [x, y]) = (u.id, u.position.map(|v| js_round(v * 100.0) / 100.0));
        if let Some(slot) = sk["slot"].as_i64() {
            let dur = sk["bb"]["duration"].as_f64().unwrap_or(0.0).max(0.0);
            self.event(json!([
                "cast",
                id,
                slot,
                js_round(dur * 100.0) / 100.0,
                js_round(clip * 1000.0) / 1000.0
            ]));
        }
        let bb = &sk["bb"];
        match fire.as_str() {
            LASSO => {
                let u = &self.units[i];
                let count = if u.extras.as_ref().unwrap()["deerState"]["low"] == true {
                    u.enemy_ability["t"]["Madness.enemy_smdeer_mad[skill].max_target"].as_u64()
                } else {
                    bb["max_target"].as_u64()
                }
                .unwrap_or(1);
                let duration = bb["projectile_life_time"].as_f64().unwrap_or(0.0);
                for j in self
                    .deer_targets(i, false, None)?
                    .into_iter()
                    .take(count as usize)
                {
                    let target = self.units[j].id;
                    self.event(json!(["fx","beam",x,y,{"from":id,"to":target,"kind":"naturalSurge","dur":duration}]));
                    self.enemy_status(Some(i), j, "stun", duration, false)?;
                    if !self.units[j].alive {
                        continue;
                    }
                    let entered = !self.units[j].buffs.iter().any(|b| b.key == "boss:surge");
                    self.replace(j, "boss:surge", duration, None, Value::Null)?;
                    let b = self.units[j]
                        .buffs
                        .iter_mut()
                        .find(|b| b.key == "boss:surge")
                        .unwrap();
                    b.interval = 1.0;
                    b.visible = true;
                    b.on_tick = Some(SURGE_TICK.into());
                    b.tick_owner = Some(id);
                    if entered {
                        self.event(json!(["status", target, "boss:surge", 1]));
                    }
                }
            }
            DOOM => {
                self.event(json!(["fx","telegraph",x,y,{"r":99,"kind":"samiDoom","id":id}]));
                for j in self.deer_targets(i, true, None)? {
                    self.units[i].read_stats()?;
                    let raw = self.units[i].attack()? * bb["atk_scale"].as_f64().unwrap_or(0.0);
                    if raw > 0.0 {
                        self.direct_hit_observed(i, j, "arts", raw, false, &mut |_, _, _| Ok(()))?;
                    }
                }
                let lp = bb["value"].as_f64().unwrap_or(0.0).abs();
                if lp > 0.0 {
                    let s = &mut self.lifecycle.as_mut().unwrap()["settlement"];
                    s["lpLoss"] = json!(s["lpLoss"].as_f64().ok_or("missing boss LP losses")? + lp);
                    self.event(json!(["fx","lpLoss",x,y,{"value":lp,"reason":"samiDoom"}]));
                    self.debit_match_lp(lp);
                    if self.hooks.get("lpLoss").is_some_and(|h| !h.is_empty()) {
                        return Err("shared lpLoss listener".into());
                    }
                }
            }
            other => return Err(format!("unmapped deer attack-turn callback {other}")),
        }
        self.units[i].extras.as_mut().unwrap()["deerState"]["heldUntil"] = json!(self.time + clip);
        Ok(true)
    }

    pub(super) fn surge_tick(&mut self, owner: super::EntityId, target: usize) -> Result<()> {
        let src = self.lookup(owner)?;
        let u = &mut self.units[src];
        u.read_stats()?;
        let power = u.attack()?
            * u.enemy_ability["sk"]["Lasso"]["bb"]["atk_scale"]
                .as_f64()
                .unwrap_or(0.0);
        self.direct_hit_observed(src, target, "arts", power, false, &mut |_, _, _| Ok(()))
    }
    pub(super) fn install_deer(&mut self, i: usize, mut ability: Value) -> Result<()> {
        self.indefinite_buff(i, "boss:selfBound", Value::Null, true)?;
        let u = &mut self.units[i];
        let buff = u
            .buffs
            .iter_mut()
            .find(|b| b.key == "boss:selfBound")
            .unwrap();
        buff.flags = json!({"noMove":true,"selfBound":true,"unblockable":true});
        buff.plain = false;
        let mut list = vec![json!({"spawn":{"$callback":SPAWN},"tick":{"$callback":DEER_TICK}})];
        for (key, clip, fire) in [("Lasso", 0.0, LASSO), ("Doom", 2.667, DOOM)] {
            let sk = &ability["sk"][key];
            if sk.is_null() {
                continue;
            }
            let mut entry = json!({"cd":sk["cd"],"icd":sk["icd"],"sk":sk,"atk":true,"clip":clip,
                "fire":{"$callback":fire},"left":sk["icd"]});
            if key == "Lasso" {
                entry["cond"] = json!({"$callback":HAS_TARGET});
            }
            list.push(entry);
        }
        ability["list"] = Value::Array(list);
        u.enemy_ability = ability.into();
        let extra = u.extras.as_mut().ok_or("missing boss closure state")?;
        extra["deerState"] = json!({"low":false,"acc":{"$number":"Infinity"},"heldUntil":0});
        extra["enemyProfile"]["noAttack"] = json!(true);
        u.attack_profile
            .as_mut()
            .ok_or("missing boss profile")?
            .no_attack = true;
        Ok(())
    }
}
