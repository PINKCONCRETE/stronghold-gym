use super::{EPS, EntityId, Field, Result, Rule, Unit, js_round};
use crate::grid::{AREA, GroundGrid};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

/// The blocking loop visits the same metadata many times between edits.
#[derive(Debug, Default, Serialize, Deserialize)]
#[serde(transparent)]
pub(super) struct SpawnMeta {
    value: Value,
    #[serde(skip)]
    weight: std::cell::OnceCell<f64>,
}

impl SpawnMeta {
    #[inline]
    pub(super) fn block_weight(&self) -> f64 {
        *self
            .weight
            .get_or_init(|| self.value["blockWeight"].as_f64().unwrap_or(1.0))
    }
}

impl From<Value> for SpawnMeta {
    fn from(value: Value) -> Self {
        Self {
            value,
            weight: Default::default(),
        }
    }
}

impl std::ops::Deref for SpawnMeta {
    type Target = Value;

    fn deref(&self) -> &Value {
        &self.value
    }
}

impl std::ops::DerefMut for SpawnMeta {
    fn deref_mut(&mut self) -> &mut Value {
        self.weight.take();
        &mut self.value
    }
}

#[derive(Debug, Serialize, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub(super) struct Board {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    portals: Option<PortalTiles>,
    pub(super) buckets: super::spatial::Buckets,
    pub(super) tile_buckets: super::spatial::Buckets,
    pub(super) version: u64,
    pub(super) layers: Vec<u8>,
    pub(super) obstacles: Vec<u8>,
    pub(super) occupants: super::spatial::Occupants,
    pub(super) enemies_dirty: bool,
    end_requested: bool,
    pub(super) ally_targets: Vec<EntityId>,
}

#[derive(Debug, Serialize, Deserialize)]
struct PortalTiles {
    entrances: Vec<[i32; 2]>,
    exits: Vec<[i32; 2]>,
    ends: Vec<[i32; 2]>,
}

impl Board {
    pub(super) fn ground_passable(&self, [r, c]: [i32; 2]) -> bool {
        if !(0..19).contains(&r) || !(0..21).contains(&c) {
            return false;
        }
        let k = (r * 21 + c) as usize;
        self.layers[k] & 1 != 0 && self.obstacles[k] == 0
    }
    fn straight_clear(&self, [x, y]: [f64; 2], goal: [i32; 2]) -> bool {
        let mut c = js_round(x) as i32;
        let mut r = js_round(y) as i32;
        let dx = f64::from(goal[1]) - x;
        let dy = f64::from(goal[0]) - y;
        let sc = if dx > 0.0 { 1 } else { -1 };
        let sr = if dy > 0.0 { 1 } else { -1 };
        let mut tx = if dx != 0.0 {
            (f64::from(c) + 0.5 * f64::from(sc) - x) / dx
        } else {
            f64::INFINITY
        };
        let mut ty = if dy != 0.0 {
            (f64::from(r) + 0.5 * f64::from(sr) - y) / dy
        } else {
            f64::INFINITY
        };
        let clear = |r, c| [r, c] == goal || self.ground_passable([r, c]);
        for _ in 0..4 * 21 {
            if [r, c] == goal || tx >= 1.0 && ty >= 1.0 {
                break;
            }
            if (tx - ty).abs() < EPS {
                if !clear(r, c + sc) || !clear(r + sr, c) {
                    return false;
                }
                c += sc;
                r += sr;
                tx += dx.recip().abs();
                ty += dy.recip().abs();
            } else if tx < ty {
                c += sc;
                tx += dx.recip().abs()
            } else {
                r += sr;
                ty += dy.recip().abs()
            }
            if !clear(r, c) {
                return false;
            }
        }
        true
    }
    pub(super) fn ground_path(
        &self,
        start: [i32; 2],
        goal: [i32; 2],
    ) -> Result<Option<Vec<[i32; 2]>>> {
        let grid = GroundGrid::from_layers(
            self.layers
                .as_slice()
                .try_into()
                .map_err(|_| "invalid terrain")?,
            self.obstacles
                .as_slice()
                .try_into()
                .map_err(|_| "invalid obstacles")?,
        );
        Ok(grid
            .field(goal, true, false)
            .waypoints(start)
            .or_else(|| grid.field(goal, true, true).waypoints(start)))
    }
    pub(super) fn valid(&self) -> bool {
        self.layers.len() == AREA && self.obstacles.len() == AREA && self.occupants.len() == AREA
    }
}

#[derive(Debug, Default, Serialize, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub(super) struct Action {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(super) static_body: Option<bool>,
    pub(super) target_spec: std::sync::Arc<Value>,
    pub(super) birth_local: bool,
    pub(super) birth_cell: Value,
    pub(super) birth_ids: Value,
    pub(super) blocked_by: Option<EntityId>,
    pub(super) blocking: Vec<EntityId>,
    pub(super) moving: bool,
    swing: bool,
    swing_targets: Option<Vec<EntityId>>,
    stand: Option<f64>,
    cut: Option<f64>,
    pause: Option<f64>,
    pub(super) unbalance: Option<f64>,
    pub(super) carried: bool,
    pub(super) fly: bool,
    pub(super) ground: bool,
    pub(super) pursuit: bool,
    block_fly: bool,
    melee: bool,
    pub(super) damage: Option<String>,
    anim: Value,
    #[serde(skip)]
    times: std::cell::OnceCell<(f64, f64)>,
    attack_moves: bool,
    can_target: Option<String>,
    block_free: bool,
    pub(super) speed_floor: f64,
    pub(super) fear_move: bool,
    #[serde(skip)]
    pub(super) flutter: Option<super::self_fear::Flutter>,
    pub(super) origin: [f64; 2],
}
impl Action {
    // Animation data is immutable. Only the interval-dependent scale changes.
    fn swing_timing(&self) -> (f64, f64) {
        *self.times.get_or_init(|| {
            let dur = self.anim["dur"].as_f64().unwrap_or(0.0);
            let hit = if dur > 0.0 {
                self.anim["hit"]
                    .as_f64()
                    .unwrap_or(dur * 0.5)
                    .clamp(0.0, dur)
            } else {
                0.0
            };
            (dur, hit)
        })
    }

    pub(super) fn summon(position: [f64; 2], damage: String, pursuit: bool) -> Self {
        Self {
            origin: position,
            pursuit,
            damage: Some(damage),
            ..Self::default()
        }
    }
    pub(super) fn set_carried(&mut self, carried: bool, now: f64) {
        self.carried = carried;
        self.swing = false;
        if !carried {
            self.unbalance = None;
        }
        self.cut_stand(now);
    }
    pub(super) fn cut_stand(&mut self, now: f64) {
        if self.stand.is_some_and(|end| end > now) {
            self.cut = Some(now);
        }
    }
    pub(super) fn unbalance(&mut self, time: f64, hold: f64) {
        self.unbalance = Some(self.unbalance.unwrap_or(f64::NEG_INFINITY).max(time + hold));
        self.cut_stand(time);
        self.stand = None;
    }
    pub(super) fn new_enemy(def: &Value, origin: [f64; 2]) -> Self {
        Self {
            static_body: def["staticBody"].as_bool(),
            melee: def["applyWay"] == "MELEE",
            damage: def["dmgType"].as_str().map(str::to_owned),
            anim: def["attackAnim"].clone(),
            attack_moves: def["attackMoves"] == true,
            fly: def["motion"] == "FLY",
            origin,
            ..Self::default()
        }
    }
}

pub(super) fn countdown(cd: f64, dt: f64) -> f64 {
    let left = cd - dt;
    if left > EPS { left } else { 0.0 }
}

impl Unit {
    #[inline(always)]
    pub(super) fn flag(&self, k: &str) -> bool {
        self.buffs.flag(k)
    }
    #[inline]
    pub(super) fn stunned(&self) -> bool {
        self.buffs.stunned()
    }
    #[inline]
    pub(super) fn act(&self) -> &Action {
        self.action.as_ref().expect("validated action state")
    }
    pub(super) fn act_mut(&mut self) -> &mut Action {
        self.action.as_mut().expect("validated action state")
    }
    #[inline]
    pub(super) fn interval(&self) -> f64 {
        if !self.dirty
            && let Some(stats) = self.computed_stats()
        {
            debug_assert_eq!(stats.interval, self.uncached_interval());
            return stats.interval;
        }
        self.uncached_interval()
    }

    fn uncached_interval(&self) -> f64 {
        let bat = self.base["bat"]
            .as_f64()
            .filter(|v| *v > 0.0)
            .unwrap_or(1.0);
        bat * (1.0 + self.add("batPct")).max(0.1) * 100.0
            / (self.base["aspd"].as_f64().unwrap_or(100.0) + self.add("aspd")).clamp(20.0, 600.0)
    }
}
impl Field {
    /// A fresh field has no occupants or obstacles. Avoid encoding and
    /// decoding three AREA-sized JSON arrays before the first tick.
    pub(crate) fn with_empty_board(
        state: Value,
        layers: Vec<u8>,
        entrances: Vec<[i32; 2]>,
        exits: Vec<[i32; 2]>,
        ends: Vec<[i32; 2]>,
    ) -> Result<Self> {
        let mut field: Self = serde_json::from_value(state).map_err(|e| e.to_string())?;
        field.board = Some(Board {
            portals: (!entrances.is_empty()).then_some(PortalTiles {
                entrances,
                exits,
                ends,
            }),
            buckets: Vec::new().into(),
            tile_buckets: Vec::new().into(),
            version: 0,
            layers,
            obstacles: vec![0; AREA],
            occupants: super::spatial::Occupants::empty(),
            enemies_dirty: false,
            end_requested: false,
            ally_targets: Vec::new(),
        });
        Self::from_state(field)
    }

    pub fn enemy_trace(&self, seq: u64) -> Result<Value> {
        let u = &self.units[self.lookup(seq.try_into().map_err(|_| "invalid entity ID")?)?];
        Ok(
            json!({"attackCd":u.attack_cd,"position":u.position,"hp":u.hp,"dirty":u.dirty,
            "route":u.route,"action":u.action,"rng":self.rng,"events":self.events.len()}),
        )
    }
    pub(super) fn enemy_phase(
        &mut self,
        observe: &mut impl FnMut(&str, Option<u64>, &Self) -> Result<()>,
    ) -> Result<()> {
        let n = self.enemies.len();
        for j in 0..n {
            if self.board.as_ref().unwrap().end_requested {
                return Err("deferred end request".into());
            }
            let id = self.enemies[j];
            let i = self.lookup(id)?;
            if !self.units[i].alive || self.units[i].kind == "device" {
                continue;
            }
            observe("enemyBegin", Some(id.into()), self)?;
            if self.units[i].act().carried {
                self.units[i].act_mut().moving = false;
            } else {
                let u = &mut self.units[i];
                u.read_stats()?;
                let stunned = u.stunned();
                if (stunned || u.hidden || u.flag("fear"))
                    && u.act().stand.is_some_and(|v| v > self.time)
                {
                    u.act_mut().cut = Some(self.time);
                }
                if u.flag("levitate") && u.act().unbalance.is_some_and(|v| v > self.time) {
                    u.act_mut().unbalance = None;
                }
                let unbalanced = u.act().unbalance.is_some_and(|v| self.time < v - EPS);
                let prev = u.attack_cd;
                if prev > 0.0 && !stunned && !u.hidden {
                    u.attack_cd = countdown(prev, self.dt);
                }
                observe("enemyCooldown", Some(id.into()), self)?;
                let u = &mut self.units[i];
                if u.act().swing && (stunned || u.hidden || unbalanced) {
                    u.act_mut().swing = false;
                    u.act_mut().swing_targets = None;
                }
                let winding = !u.hidden && !stunned && !unbalanced && self.enemy_attack(i, prev)?;
                observe("enemyAttack", Some(id.into()), self)?;
                self.enemy_motion(i, stunned, unbalanced, winding)
                    .map_err(|e| format!("enemy {id}: {e}"))?;
            }
            self.spawn_config
                .clamp_position(&mut self.units[i].position);
            observe("enemyEnd", Some(id.into()), self)?;
        }
        Ok(())
    }
    fn enemy_attack(&mut self, i: usize, prev: f64) -> Result<bool> {
        let u = &mut self.units[i];
        if u.attack_profile.as_ref().is_some_and(|p| p.no_attack)
            || u.act().damage.as_deref() == Some("none")
            || u.attack()? <= 0.0
        {
            u.act_mut().swing = false;
            return Ok(false);
        }
        if u.flag("fear") || u.flag("disarm") || (u.flag("tremble") && u.act().blocked_by.is_some())
        {
            u.act_mut().swing = false;
            u.act_mut().swing_targets = None;
            return Ok(false);
        }
        if u.act().damage.as_deref() == Some("heal") {
            if u.attack_cd <= 0.0 {
                return Err(format!("enemyHeal entity {}", u.id));
            }
            return Ok(false);
        }
        let (dur, hit) = u.act().swing_timing();
        let wind = if dur > 0.0 {
            let interval = u.interval();
            let speed = if interval > 0.0 && interval < dur {
                dur / interval
            } else {
                1.0
            };
            hit / speed
        } else {
            0.0
        };
        if u.attack_cd > wind + EPS {
            u.act_mut().swing = false;
            u.act_mut().swing_targets = None;
            return Ok(false);
        }
        let radius = if u.act().melee {
            0.0
        } else {
            u.base["rangeRadius"].as_f64().unwrap_or(0.0)
        };
        if !u.act().swing {
            let held = u.act().blocked_by;
            let mut targets = Vec::new();
            if radius > 0.0 {
                let [x, y] = u.position;
                let reach = (radius + 0.25) * (radius + 0.25) + EPS;
                let free = u.act().block_free;
                let airborne = u.flag("levitate")
                    || (!u.flag("groundbind") && (u.act().fly || u.flag("float")));
                for n in 0..self.allies.len() {
                    let j = self.lookup(self.allies[n])?;
                    let ally = &mut self.units[j];
                    let dx = ally.position[0] - x;
                    let dy = ally.position[1] - y;
                    if !ally.active()
                        || ally.hidden
                        || ally.kind == "device"
                        || dx * dx + dy * dy > reach
                    {
                        continue;
                    }
                    if held != Some(ally.id) || free {
                        ally.read_stats()?;
                        if ally.flag("untargetable")
                            || ally.flag("sleep")
                            || ally.flag("stealth")
                            || ally.flag("camou")
                            || ally.flag("liftoff") && !airborne
                        {
                            continue;
                        }
                    }
                    targets.push(ally.id);
                }
                if let Some(id) = held
                    && !free
                    && !targets.contains(&id)
                    && self.units[self.lookup(id)?].alive
                {
                    targets.push(id);
                }
            } else if let Some(id) =
                held.filter(|id| self.index.get(id).is_some_and(|&j| self.units[j].active()))
            {
                targets.push(id);
            }
            let u = &mut self.units[i];
            if targets.is_empty() {
                u.act_mut().swing_targets = None;
                return Ok(false);
            }
            if u.act().can_target.is_some() {
                return Err(format!("enemy {}: canTarget predicate", u.id));
            }
            u.act_mut().swing = true;
            u.act_mut().swing_targets = Some(targets);
            if prev < wind {
                u.attack_cd = wind;
            }
        }
        let u = &self.units[i];
        if u.attack_cd > 0.0 {
            return Ok(u.act().blocked_by.is_none() && radius > 0.0 && !u.act().attack_moves);
        }
        let held = u.act().blocked_by;
        let p = &u.extras.as_ref().ok_or("missing enemy profile")?["enemyProfile"];
        if p["deferHit"] == true || self.hooks.contains_key("enemyAttackStart") {
            return Err(format!(
                "enemy {}: ranged/deferred/interrupted strike",
                u.id
            ));
        }
        if u.act().swing_targets.as_ref().is_none_or(Vec::is_empty) {
            return Err(format!("enemy {} has no locked target", u.id));
        }
        let count = p["maxTargets"].as_f64().unwrap_or(1.).floor()
            + u.extras
                .as_ref()
                .unwrap()
                .stat("maxTargets")
                .unwrap_or(0.)
                .floor();
        let ty = u.act().damage.clone().ok_or("missing enemy damage type")?;
        let sc = p["atkScale"].as_f64().unwrap_or(1.0);
        let id = u.id;
        self.units[i].act_mut().swing = false;
        let locked = self.units[i].act_mut().swing_targets.take().unwrap();
        // A released block keeps its locked target through the hit frame, even out of reach.
        let block_free = self.units[i].act().block_free;
        let airborne = self.units[i].flag("levitate")
            || (!self.units[i].flag("groundbind")
                && (self.units[i].act().fly || self.units[i].flag("float")));
        let still = |t: &mut Unit| -> Result<bool> {
            if !t.active() {
                return Ok(false);
            }
            if held == Some(t.id) && !(radius > 0. && block_free) {
                return Ok(true);
            }
            if t.hidden || t.kind == "device" {
                return Ok(false);
            }
            t.read_stats()?;
            if t.flag("liftoff") && !airborne
                || radius > 0. && (t.flag("stealth") || t.flag("camou"))
            {
                return Ok(false);
            }
            Ok(!t.flag("untargetable") && !t.flag("sleep"))
        };
        let mut first = locked[0];
        if locked.len() > 1 {
            if count > 1. {
                return Err(format!("enemy {id}: multi-target ranged volley"));
            }
            let mut best = None;
            for &candidate in &locked {
                let j = self.lookup(candidate)?;
                let t = &mut self.units[j];
                if !still(t)? {
                    continue;
                }
                t.read_stats()?;
                let taunt = t.stored_taunt().unwrap_or(0.);
                let aggro = t.aggro_order();
                let priority = (held == Some(candidate) && !block_free, taunt, aggro);
                if best.is_none_or(|prev| priority > prev) {
                    best = Some(priority);
                    first = candidate;
                }
            }
        }
        let gun = self.units[i].enemy_ability["list"][0]["tick"]["$callback"] == super::gun::TICK;
        let mut j = self.lookup(first)?;
        let mut valid = still(&mut self.units[j])?;
        if self.units[i].buffs.iter().any(|b| b.key == "palsy") {
            if self.hooks.contains_key("palsyTrigger") {
                return Err("unmapped palsy interrupt listener".into());
            }
            self.resist_decay(i)?;
            let e = &mut self.units[i];
            e.read_stats()?;
            e.attack_cd = e.interval();
            if held.is_none() && radius > 0. && !e.act().attack_moves {
                e.act_mut().stand = Some(self.time + 0.35);
            }
            let [x, y] = e.position.map(|v| super::js_round(v * 100.) / 100.);
            self.event(json!(["fx","palsy",x,y,{"id":id}]));
            return Ok(false);
        }
        if self.hooks.contains_key("beforeAttack") {
            for n in 0..self.hooks["beforeAttack"].len() {
                let h = &self.hooks["beforeAttack"][n];
                if gun
                    && !h.once
                    && matches!(
                        h.rule,
                        Rule::CombatGuard {
                            guard: super::strike::CombatGuard::EnemySource
                        }
                    )
                {
                    if let Some(target) = self.gun_before(i)? {
                        j = target;
                        first = self.units[j].id;
                    }
                } else if !h.once
                    && matches!(
                        h.rule,
                        Rule::CombatGuard {
                            guard: super::strike::CombatGuard::EnemySource
                        }
                    )
                    && self.units[i].enemy_ability["list"][0]["before"]["$callback"]
                        == super::prisoners::BEFORE
                {
                    self.prisoner_before(i)?;
                } else {
                    self.strike_hook_slice("beforeAttack", i, j, n..n + 1)?;
                }
            }
            valid = still(&mut self.units[j])?;
        }
        let life = self.lifecycle.as_mut().unwrap();
        life["attackSeq"] = json!(
            life["attackSeq"]
                .as_u64()
                .ok_or("missing attack sequence")?
                + 1
        );
        let ext = self.units[i].extras.as_mut().unwrap();
        ext["lastAttack"] = json!(self.time);
        ext["attacks"] = json!(ext["attacks"].as_u64().ok_or("missing attack count")? + 1);
        if valid {
            let ranged = radius > 0. && !(held == Some(first) && radius < 1.);
            self.event(json!([
                "atk",
                id,
                first,
                if ranged { "enemy" } else { "none" }
            ]));
            let [x, y] = self.units[i].position;
            let [tx, ty_pos] = self.units[j].position;
            if ranged && ((tx - x).powi(2) + (ty_pos - y).powi(2)).sqrt() > 0.75 {
                self.launch_shot(i, j, 0, "enemy")?;
            } else {
                let amount = self.units[i].attack()? * sc;
                self.direct_hit(i, j, &ty, amount)?;
            }
        }
        for n in 0..self.hooks.get("attack").map_or(0, Vec::len) {
            let h = &self.hooks["attack"][n];
            if gun
                && !h.once
                && matches!(
                    h.rule,
                    Rule::CombatGuard {
                        guard: super::strike::CombatGuard::EnemySource
                    }
                )
            {
                self.gun_attack(i, valid.then_some(first))?;
            } else {
                self.strike_hook_slice("attack", i, j, n..n + 1)?;
            }
        }
        let u = &mut self.units[i];
        u.read_stats()?;
        let interval = u.interval();
        u.attack_cd = interval;
        let rest = if u.act().attack_moves {
            0.0
        } else if dur <= 0.0 {
            0.35
        } else {
            (dur - hit)
                / if interval > 0.0 && interval < dur {
                    dur / interval
                } else {
                    1.0
                }
        };
        u.act_mut().stand = Some(self.time + rest);
        Ok(false)
    }
    fn enemy_motion(
        &mut self,
        i: usize,
        stunned: bool,
        unbalanced: bool,
        winding: bool,
    ) -> Result<()> {
        let u = &self.units[i];
        if !u.alive {
            return Ok(());
        }
        if stunned && !u.hidden {
            if u.act().blocked_by.is_some() && u.flag("sleep") {
                return Err("release sleeping enemy".into());
            }
            self.units[i].act_mut().stand = None;
            self.check_contact(i)?;
            return Ok(());
        }
        if let Some(id) = u.act().blocked_by {
            let bl = &self.units[self.lookup(id)?];
            if !bl.active()
                || bl.hidden
                || bl.flag("noBlock")
                || bl.flag("sleep")
                || u.flag("unblockable")
                || u.flag("levitate")
                || u.flag("fear")
            {
                return Err("release block and run stealth transition".into());
            }
            return Ok(());
        }
        if !u.hidden && self.check_contact(i)? {
            return Ok(());
        }
        let u = &mut self.units[i];
        if u.act().pause.is_some_and(|v| self.time < v) {
            return Ok(());
        }
        let standing = winding
            || unbalanced
            || (!u.flag("fear")
                && (u.act().stand.is_some_and(|v| self.time < v)
                    || u.buffs.iter().any(|b| b.key == "ab:channel")));
        if u.flag("noMove") {
            u.act_mut().moving = false;
            return Ok(());
        }
        if u.flag("fear") && !u.hidden {
            if unbalanced {
                u.act_mut().moving = false;
                return Ok(());
            }
            return self.move_self_feared(i);
        }
        if u.act().fear_move {
            if u.act().flutter.is_none() {
                return Err("missing fear movement state".into());
            }
            u.act_mut().fear_move = false;
            u.act_mut().flutter = None;
            u.route["pts"] = Value::Null;
        }
        if u.flag("attract") {
            if standing {
                u.act_mut().moving = false;
                return Ok(());
            }
            return self.move_attracted(i);
        }
        self.advance_route(i, standing)
    }

    fn check_contact(&mut self, i: usize) -> Result<bool> {
        let u = &self.units[i];
        if u.act().blocked_by.is_some() || u.hidden || !u.alive {
            return Ok(u.act().blocked_by.is_some());
        }
        let Some(fly) = u.buffs.contact_flight(u.act().fly) else {
            return Ok(false);
        };
        let [x, y] = u.position;
        let [r0, c0] = [js_round(y) as i32, js_round(x) as i32];
        let mut best = None;
        let mut dist = f64::INFINITY;
        let mut nearby = self
            .board
            .as_ref()
            .unwrap()
            .occupants
            .neighbors(r0, c0, fly);
        while nearby != 0 {
            let bit = nearby.trailing_zeros() as i32;
            nearby &= nearby - 1;
            let (r, c) = (r0 + bit / 3 - 1, c0 + bit % 3 - 1);
            let id = self.board.as_ref().unwrap().occupants[(r * 21 + c) as usize]
                .ok_or("invalid occupied tile")?;
            let j = self.lookup(id)?;
            if !self.units[j].act().pursuit
                && let Some(d) = self.block_distance_for(j, i, [c as f64, r as f64], fly)?
                && d < dist
            {
                best = Some(j);
                dist = d;
            }
        }
        for n in 0..self.pursuing_tokens.len() {
            let j = self.pursuing_tokens[n];
            if let Some(d) = self.block_distance_for(j, i, self.units[j].position, fly)?
                && d < dist
            {
                best = Some(j);
                dist = d;
            }
        }
        if let Some(j) = best {
            self.assign_block(i, j)?;
            return Ok(true);
        }
        Ok(false)
    }
    pub(super) fn block_distance(
        &mut self,
        j: usize,
        i: usize,
        center: [f64; 2],
    ) -> Result<Option<f64>> {
        let e = &self.units[i];
        let fly = e.flag("levitate") || !e.flag("groundbind") && (e.act().fly || e.flag("float"));
        self.block_distance_for(j, i, center, fly)
    }

    fn block_distance_for(
        &mut self,
        j: usize,
        i: usize,
        center: [f64; 2],
        fly: bool,
    ) -> Result<Option<f64>> {
        let [x, y] = self.units[i].position;
        let u = &mut self.units[j];
        if !u.active() || u.hidden {
            return Ok(None);
        }
        // Refresh before the distance test: the frozen engine exposes changes
        // to cached stats and HP even when this candidate is out of reach.
        u.read_stats()?;
        let radius = if u.kind == "device" {
            0.4472 * 0.4472
        } else if fly {
            let scale = 1.0 + u.add("blockRadiusScale").max(0.0);
            0.79995137 * scale * scale
        } else {
            0.49999037
        };
        let dx = x - center[0];
        let dy = y - center[1];
        let d = dx * dx + dy * dy;
        if d >= radius {
            return Ok(None);
        }
        let [r, c] = u.tile;
        if u.buffs.cannot_block()
            || fly && !(u.act().block_fly || u.flag("blockFly"))
            || !fly
                && (!u.act().ground
                    || u.flag("liftoff")
                    || self.board.as_ref().unwrap().layers[(r * 21 + c) as usize] & 1 == 0)
        {
            return Ok(None);
        }
        let cap = u.stored_capacity()?;
        if cap <= 0.0 {
            return Ok(None);
        }
        let weight = self.units[i].spawn_meta.block_weight();
        let used: f64 = self.units[j]
            .act()
            .blocking
            .iter()
            .map(|id| self.units[self.index[id]].spawn_meta.block_weight())
            .sum();
        Ok((used + weight <= cap).then_some(d))
    }
    pub(super) fn assign_block(&mut self, i: usize, j: usize) -> Result<()> {
        let id = self.units[i].id;
        let blocker = self.units[j].id;
        self.units[i].act_mut().blocked_by = Some(blocker);
        self.units[j].act_mut().blocking.push(id);
        self.units[i].act_mut().moving = false;
        let count = self.hooks.get("blocked").map_or(0, Vec::len);
        if count > 0 {
            for k in 0..count {
                let h = &self.hooks["blocked"][k];
                match &h.rule {
                    Rule::Unknown { symbol }
                        if symbol
                            == "61b685269138ecf0571537afb70d53283d1f6407d0b57bc65420fa986dc4d4e8"
                            && !h.once =>
                    {
                        let owner = h.owner.ok_or("missing owner of pack blocked listener")?;
                        self.on_pack_block(owner, j, i)?;
                    }
                    Rule::CrateBlocked if !h.once && h.owner.is_none() => {
                        if self.units[j].is_stage_crate() {
                            self.schedule_crate_break(i, j)?;
                        }
                    }
                    Rule::EnemyBlocked
                        if self.units[i].enemy_ability["list"][0]["blocked"]["$callback"]
                            == super::reborn::BLOCKED
                            && !h.once =>
                    {
                        self.sync_reborn_blocker(i, Some(blocker))?;
                    }
                    Rule::EnemyBlocked
                        if self.units[i].enemy_ability["list"]
                            .as_array()
                            .is_none_or(|list| list.iter().all(|a| a["blocked"].is_null())) => {}
                    _ => return Err(format!("blocked event {blocker} -> {id}: {:?}", h.rule)),
                }
            }
            let hooks = self.hooks.get_mut("blocked").unwrap();
            hooks.retain(|h| !h.once);
            if hooks.is_empty() {
                self.hooks.remove("blocked");
            }
        }
        Ok(())
    }
    fn plan_leg(&mut self, i: usize, goal: [i32; 2]) -> Result<()> {
        let b = self.board.as_ref().unwrap();
        let u = &mut self.units[i];
        let [x, y] = u.position;
        let start = [js_round(y) as i32, js_round(x) as i32];
        let mut points = Vec::new();
        if !u.act().fly {
            let path = b.ground_path(start, goal)?;
            if let Some(p) = path {
                points.extend(p.into_iter().skip(1));
                if (f64::from(start[0]) != y || f64::from(start[1]) != x)
                    && !b.straight_clear([x, y], points.first().copied().unwrap_or(goal))
                {
                    points.insert(0, start);
                }
            }
        }
        if points.last() != Some(&goal) {
            points.push(goal)
        }
        let mut lengths = vec![0.0; points.len()];
        for j in (0..points.len() - 1).rev() {
            let dx = (points[j + 1][1] - points[j][1]) as f64;
            let dy = (points[j + 1][0] - points[j][0]) as f64;
            lengths[j] = lengths[j + 1] + (dx * dx + dy * dy).sqrt();
        }
        let suffix: serde_json::Map<_, _> = lengths
            .into_iter()
            .enumerate()
            .map(|(j, v)| (j.to_string(), json!(v)))
            .collect();
        u.route["pts"] = json!(
            points
                .iter()
                .map(|[r, c]| json!({"x":c,"y":r}))
                .collect::<Vec<_>>()
        );
        u.route["suffix"] = Value::Object(suffix);
        u.route["version"] = json!(b.version);
        u.route["ptIdx"] = json!(0);
        Ok(())
    }
    fn portal_pickup(&mut self, i: usize, leg: usize) -> Result<bool> {
        let Some(p) = &self.board.as_ref().ok_or("missing board")?.portals else {
            return Ok(false);
        };
        let u = &mut self.units[i];
        let pos = [
            js_round(u.position[1]) as i32,
            js_round(u.position[0]) as i32,
        ];
        if !p.entrances.contains(&pos) {
            return Ok(false);
        }
        let dist = |tile: &[i32; 2]| (tile[0] - pos[0]).pow(2) + (tile[1] - pos[1]).pow(2);
        let Some(exit) = p.exits.iter().min_by_key(|t| -dist(t)) else {
            return Ok(false);
        };
        let legs = u.route["legs"]
            .as_array_mut()
            .ok_or("missing portal route")?;
        let idx = (leg + 1).min(legs.len());
        legs.splice(
            idx..idx,
            [
                json!({"t":"disappear"}),
                json!({"t":"wait","time":3}),
                json!({"t":"appear","r":exit[0],"c":exit[1]}),
            ],
        );
        if let Some(door) = p.ends.iter().min_by_key(|t| dist(t)) {
            legs.push(json!({"t":"move","r":door[0],"c":door[1],"final":true}))
        }
        u.route["pts"] = Value::Null;
        u.route["tailVersion"] = json!(-1);
        Ok(true)
    }
    fn advance_route(&mut self, i: usize, mut standing: bool) -> Result<()> {
        let mut budget = self.dt;
        for _ in 0..16 {
            if budget <= EPS || !self.units[i].alive {
                break;
            }
            let version = self.board.as_ref().unwrap().version;
            let mut cached = self.units[i].route.cached_waypoint(version);
            let leg_index = if let Some(point) = cached {
                if standing {
                    self.units[i].act_mut().moving = false;
                    return Ok(());
                }
                point.leg
            } else {
                let u = &mut self.units[i];
                let leg_index = u.route["legIdx"].as_u64().ok_or("invalid leg index")? as usize;
                let leg = &u.route["legs"][leg_index];
                if leg.is_null() {
                    if self.portal_pickup(i, leg_index)? {
                        continue;
                    }
                    return self.leak_enemy(i);
                }
                match leg["t"].as_str() {
                    Some("wait") => {
                        let left = u.route["waitLeft"]
                            .as_f64()
                            .or_else(|| leg["time"].as_f64())
                            .ok_or("invalid wait")?;
                        let used = left.min(budget);
                        budget -= used;
                        u.act_mut().moving = false;
                        if left - used <= EPS {
                            u.route["waitLeft"] = Value::Null;
                            u.route["legIdx"] = json!(leg_index + 1);
                            u.route["pts"] = Value::Null
                        } else {
                            u.route["waitLeft"] = json!(left - used)
                        }
                        continue;
                    }
                    Some("appear" | "disappear") => {
                        let hide = leg["t"] == "disappear";
                        if hide {
                            u.act_mut().cut_stand(self.time);
                            u.act_mut().stand = None;
                            standing = false;
                        } else {
                            u.position =
                                [coordinate(&leg["c"])? as f64, coordinate(&leg["r"])? as f64];
                            u.act_mut().unbalance = None;
                        }
                        u.route["legIdx"] = json!(leg_index + 1);
                        u.route["pts"] = Value::Null;
                        if u.hidden != hide {
                            u.hidden = hide;
                            let id = u.id;
                            let [x, y] = u.position;
                            if hide {
                                self.unblock_enemy(i)?
                            }
                            self.event(json!(["fx",if hide{"disappear"}else{"appear"},js_round(x*100.0)/100.0,js_round(y*100.0)/100.0,{"id":id}]));
                        }
                        continue;
                    }
                    Some("move") => {}
                    other => return Err(format!("route leg {leg_index} {other:?}")),
                }
                if standing {
                    u.act_mut().moving = false;
                    return Ok(());
                }
                if u.route["pts"].is_null() || u.route["version"].as_u64() != Some(version) {
                    let goal = [coordinate(&leg["r"])?, coordinate(&leg["c"])?];
                    self.plan_leg(i, goal)?;
                }
                leg_index
            };
            let u = &mut self.units[i];
            let speed = u.movement_speed()? * 0.5;
            u.act_mut().moving = speed > 0.0;
            if speed <= 0.0 {
                return Ok(());
            }
            let mut distance = speed * budget;
            for _ in 0..64 {
                if distance <= EPS {
                    break;
                }
                let u = &mut self.units[i];
                let point = match cached.take() {
                    Some(point) => point,
                    None => match u.route.read_waypoint(version, leg_index)? {
                        Some(point) => point,
                        None => break,
                    },
                };
                let [x, y] = point.target;
                let dx = x - u.position[0];
                let dy = y - u.position[1];
                let d = (dx * dx + dy * dy).sqrt();
                if d <= distance {
                    u.position = [x, y];
                    distance -= d;
                    u.route["ptIdx"] = json!(point.index + 1)
                } else {
                    u.position[0] += (dx / d) * distance;
                    u.position[1] += (dy / d) * distance;
                    self.check_contact(i)?;
                    return Ok(());
                }
                if self.check_contact(i)? {
                    return Ok(());
                }
            }
            let u = &mut self.units[i];
            budget = distance / speed;
            if u.route["ptIdx"].as_u64().unwrap() as usize
                >= u.route["pts"].as_array().unwrap().len()
            {
                if u.route["legs"][leg_index]["final"] == true
                    && !self.portal_pickup(i, leg_index)?
                {
                    return self.leak_enemy(i);
                }
                let u = &mut self.units[i];
                u.route["legIdx"] = json!(leg_index + 1);
                u.route["pts"] = Value::Null;
            }
        }
        Ok(())
    }
}
fn coordinate(v: &Value) -> Result<i32> {
    v.as_f64()
        .filter(|v| v.fract() == 0.0 && (0.0..=20.0).contains(v))
        .map(|v| v as i32)
        .ok_or_else(|| format!("invalid route coordinate {v}"))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn spawn_weight_follows_metadata_edits_without_altering_the_snapshot() {
        let raw = json!({"sourcePlayerId":"seat_1","mods":{"supplyHpMul":1.5}});
        let mut meta = SpawnMeta::from(raw.clone());
        assert_eq!(meta.block_weight(), 1.0);
        assert_eq!(serde_json::to_value(&meta).unwrap(), raw);
        meta["blockWeight"] = json!(2);
        assert_eq!(meta.block_weight(), 2.0);
        let snapshot = serde_json::to_value(&meta).unwrap();
        let mut restored: SpawnMeta = serde_json::from_value(snapshot.clone()).unwrap();
        assert!(restored.weight.get().is_none());
        assert_eq!(restored.block_weight(), 2.0);
        assert_eq!(serde_json::to_value(&restored).unwrap(), snapshot);
        *restored.get_mut("blockWeight").unwrap() = json!(0.5);
        assert_eq!(restored.block_weight(), 0.5);
        restored.as_object_mut().unwrap().remove("blockWeight");
        assert_eq!(restored.block_weight(), 1.0);
        assert_eq!(serde_json::to_value(restored).unwrap(), raw);
    }

    #[test]
    fn swing_timing_keeps_the_original_animation_in_snapshots() {
        for (anim, expected) in [
            (Value::Null, (0.0, 0.0)),
            (json!({"dur":3}), (3.0, 1.5)),
            (json!({"dur":3,"hit":4}), (3.0, 3.0)),
            (json!({"dur":2,"hit":-1}), (2.0, 0.0)),
        ] {
            let action = Action {
                anim,
                ..Action::default()
            };
            let before = serde_json::to_value(&action).unwrap();
            assert_eq!(action.swing_timing(), expected);
            assert_eq!(serde_json::to_value(&action).unwrap(), before);
            let restored: Action = serde_json::from_value(before).unwrap();
            assert!(restored.times.get().is_none());
            assert_eq!(restored.swing_timing(), expected);
        }
    }
}
