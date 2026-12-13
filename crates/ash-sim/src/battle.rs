//! Fixed 30 Hz normal-field lifecycle. Static tables live in Case. A battle owns
//! its timers and a preallocated, insertion-ordered pool; steps never allocate.
use crate::data::{Case, ENEMIES, EnemyDef, POSITION};
use crate::rng::Rng;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::ops::Deref;

const DT: f64 = 1.0 / 30.0;
const NEVER: f64 = f64::NEG_INFINITY;
fn countdown(v: f64) -> f64 {
    let left = v - DT;
    if left > 1e-9 { left } else { 0.0 }
}
fn bits(x: f64) -> String {
    format!("{:016x}", x.to_bits())
}

#[derive(Clone, Serialize, Deserialize)]
struct Fighter {
    hp: f64,
    cd: f64,
    damage: f64,
    taken: f64,
    attacks: u32,
    #[serde(with = "timestamp")]
    last_hit: f64,
    #[serde(with = "timestamp")]
    last_atk: f64,
}
impl Fighter {
    fn new(hp: f64) -> Self {
        Self {
            hp,
            cd: 0.0,
            damage: 0.0,
            taken: 0.0,
            attacks: 0,
            last_hit: NEVER,
            last_atk: NEVER,
        }
    }
    fn strike(&mut self, target: &mut Fighter, atk: f64, def: f64, time: f64) {
        self.last_atk = time;
        self.attacks += 1;
        let before = target.hp;
        target.hp = (before - (atk - def).max(atk * 0.05)).max(0.0);
        let dealt = before - target.hp;
        target.taken += dealt;
        target.last_hit = time;
        self.damage += dealt;
    }
    fn trace(&self) -> Value {
        json!({"hp":bits(self.hp),"cd":bits(self.cd),"dmg":bits(self.damage),
        "taken":bits(self.taken),"attacks":self.attacks,"lastHit":bits(self.last_hit),"lastAttack":bits(self.last_atk)})
    }
}

#[derive(Clone, Serialize, Deserialize)]
struct Enemy {
    kind: usize,
    body: Fighter,
    x: f64,
    y: f64,
    waypoint: usize,
    air_leg: usize,
    alive: bool,
    blocked: bool,
    swing: bool,
    moving: bool,
    speedup: bool,
    #[serde(with = "timestamp")]
    stand_until: f64,
}
impl Enemy {
    fn contact(&self) -> bool {
        let dx = self.x - f64::from(POSITION[1]);
        let dy = self.y - f64::from(POSITION[0]);
        dx * dx + dy * dy < 0.49999037
    }
    fn in_range(&self) -> bool {
        let dx = ((self.x - f64::from(POSITION[1])).abs() - 0.5).max(0.0);
        let dy = ((self.y - f64::from(POSITION[0])).abs() - 0.5).max(0.0);
        dx < 0.1 - 1e-9 && dy < 0.1 - 1e-9 && dx * dx + dy * dy < 0.1 * 0.1
    }
    fn remaining(&self, case: &Case) -> f64 {
        let [r, c] = case.path[self.waypoint];
        let dx = f64::from(c) - self.x;
        let dy = f64::from(r) - self.y;
        (dx * dx + dy * dy).sqrt() + case.suffix[self.waypoint]
    }
    fn walk(&mut self, case: &Case, def: EnemyDef, can_block: bool) -> bool {
        if def.flying {
            return self.fly(case, def);
        }
        let mul = if self.speedup { case.speed_mul } else { 1.0 };
        let mut dist = ((def.stats.move_speed * mul) * 0.5) * DT;
        self.moving = true;
        while dist > 1e-9 && self.waypoint < case.path.len() {
            let [r, c] = case.path[self.waypoint];
            let dx = f64::from(c) - self.x;
            let dy = f64::from(r) - self.y;
            let length = (dx * dx + dy * dy).sqrt();
            if length <= dist {
                self.x = f64::from(c);
                self.y = f64::from(r);
                dist -= length;
                self.waypoint += 1;
            } else {
                self.x += (dx / length) * dist;
                self.y += (dy / length) * dist;
                dist = 0.0;
            }
            if can_block && self.contact() {
                self.blocked = true;
                self.moving = false;
                break;
            }
        }
        self.waypoint == case.path.len()
    }

    fn fly(&mut self, case: &Case, def: EnemyDef) -> bool {
        let speed = def.stats.move_speed * 0.5;
        let mut budget = DT;
        self.moving = true;
        while budget > 1e-9 {
            let [row, col] = case.air_path[self.air_leg];
            let dx = f64::from(col) - self.x;
            let dy = f64::from(row) - self.y;
            let length = (dx * dx + dy * dy).sqrt();
            let dist = speed * budget;
            self.waypoint = 0;
            if length > dist {
                self.x += (dx / length) * dist;
                self.y += (dy / length) * dist;
                break;
            }
            self.x = f64::from(col);
            self.y = f64::from(row);
            self.waypoint = 1;
            if self.air_leg + 1 == case.air_path.len() {
                return true;
            }
            self.air_leg += 1;
            budget = (dist - length) / speed;
        }
        false
    }
}

#[derive(Clone)]
pub struct Battle<C> {
    case: C,
    state: FieldState,
}

impl<C> Deref for Battle<C> {
    type Target = FieldState;
    fn deref(&self) -> &Self::Target {
        &self.state
    }
}

// Persist exact binary64 sentinels as bits. JSON numbers cannot represent -infinity.
mod timestamp {
    use serde::{Deserialize, Deserializer, Serializer};
    pub fn serialize<S: Serializer>(v: &f64, s: S) -> Result<S::Ok, S::Error> {
        s.serialize_u64(v.to_bits())
    }
    pub fn deserialize<'de, D: Deserializer<'de>>(d: D) -> Result<f64, D::Error> {
        let v = f64::from_bits(u64::deserialize(d)?);
        if v.is_finite() || v == f64::NEG_INFINITY {
            Ok(v)
        } else {
            Err(serde::de::Error::custom("invalid field timestamp"))
        }
    }
}
type Settlement = Option<&'static str>;
fn end_reason<'de, D: serde::Deserializer<'de>>(d: D) -> Result<Option<&'static str>, D::Error> {
    match Option::<String>::deserialize(d)?.as_deref() {
        None => Ok(None),
        Some("cleared") => Ok(Some("cleared")),
        Some("timeout") => Ok(Some("timeout")),
        _ => Err(serde::de::Error::custom("unknown field settlement")),
    }
}

#[derive(Clone, Serialize, Deserialize)]
pub struct FieldState {
    pub ticks: u32,
    pub killed: u32,
    pub leaked: u32,
    #[serde(deserialize_with = "end_reason")]
    pub reason: Settlement,
    rng: Rng,
    dp: f64,
    ally: Fighter,
    sp: f64,
    left: f64,
    activations: u32,
    #[serde(with = "timestamp")]
    last_start: f64,
    enemies: Vec<Enemy>,
    leak_order: Vec<usize>,
    blocked: u32,
}

impl FieldState {
    fn initial(case: &Case, enemies: Vec<Enemy>, leak_order: Vec<usize>) -> Self {
        Self {
            ticks: 0,
            killed: 0,
            leaked: 0,
            reason: None,
            rng: Rng::new(case.seed),
            dp: case.dp_init,
            ally: Fighter::new(case.yak.stats.max_hp),
            sp: 0.0,
            left: 0.0,
            activations: 0,
            last_start: NEVER,
            enemies,
            leak_order,
            blocked: 0,
        }
    }
}

impl<C: Deref<Target = Case>> Battle<C> {
    pub fn new(case: C) -> Self {
        let n = case.spawns.len();
        let state = FieldState::initial(&case, Vec::with_capacity(n), Vec::with_capacity(n));
        Self { case, state }
    }
    pub fn reset(&mut self) {
        let mut enemies = std::mem::take(&mut self.state.enemies);
        let mut leaks = std::mem::take(&mut self.state.leak_order);
        enemies.clear();
        leaks.clear();
        enemies.reserve(self.case.spawns.len());
        leaks.reserve(self.case.spawns.len());
        self.state = FieldState::initial(&self.case, enemies, leaks);
    }
    fn time(&self) -> f64 {
        f64::from(self.ticks) * DT
    }
    fn target(&self) -> Option<usize> {
        self.enemies
            .iter()
            .enumerate()
            .filter(|(_, e)| {
                e.alive && !self.case.enemies[e.kind].flying && (e.blocked || e.in_range())
            })
            .min_by(|(_, a), (_, b)| {
                b.blocked
                    .cmp(&a.blocked)
                    .then_with(|| a.remaining(&self.case).total_cmp(&b.remaining(&self.case)))
            })
            .map(|(i, _)| i)
    }
    pub fn step(&mut self) {
        if self.state.reason.is_some() {
            return;
        }
        let case = &*self.case;
        let time = self.time();
        let yak = &case.yak;
        while let Some(spawn) = case.spawns.get(self.state.enemies.len()) {
            if spawn.time > time + 1e-9 {
                break;
            }
            self.state.enemies.push(Enemy {
                kind: spawn.kind,
                body: Fighter::new(case.enemies[spawn.kind].stats.max_hp),
                x: f64::from(case.start[1]),
                y: f64::from(case.start[0]),
                waypoint: 0,
                air_leg: 0,
                alive: true,
                blocked: false,
                swing: false,
                moving: false,
                speedup: false,
                stand_until: NEVER,
            });
        }
        self.state.dp = (self.state.dp + case.dp_rate * DT).min(case.dp_max);
        let committed = if self.state.ally.cd <= DT + 1e-9 {
            self.target()
        } else {
            None
        };
        for e in &mut self.state.enemies {
            if !e.alive {
                continue;
            }
            let def = case.enemies[e.kind];
            let prev = e.body.cd;
            e.body.cd = countdown(prev);
            if e.body.cd <= def.wind + 1e-9 && e.blocked {
                if !e.swing {
                    e.swing = true;
                    if prev < def.wind {
                        e.body.cd = def.wind;
                    }
                }
                if e.body.cd <= 0.0 {
                    e.swing = false;
                    let defense = yak.stats.def
                        * if self.state.left > 0.0 {
                            1.0 + yak.def_pct
                        } else {
                            1.0
                        };
                    e.body
                        .strike(&mut self.state.ally, def.stats.atk, defense, time);
                    if self.state.sp == yak.cost && self.state.left == 0.0 {
                        self.state.left = yak.duration;
                        self.state.sp = 0.0;
                        self.state.activations += 1;
                        self.state.last_start = time;
                        let max = yak.stats.max_hp * (1.0 + yak.hp_pct);
                        self.state.ally.hp =
                            (self.state.ally.hp * (max / yak.stats.max_hp)).min(max);
                    }
                    e.body.cd = def.stats.interval();
                    e.stand_until = time + def.rest;
                }
            }
            if e.blocked {
                continue;
            }
            let can_block =
                !def.flying && self.state.blocked + def.stats.block_cnt <= yak.stats.block_cnt;
            if can_block && e.contact() {
                e.blocked = true;
                e.moving = false;
            } else if e.walk(case, def, can_block) {
                e.alive = false;
                self.state.leaked += 1;
                self.state.leak_order.push(e.kind);
            }
            if e.blocked {
                self.state.blocked += def.stats.block_cnt;
            }
        }
        if self.state.left > 0.0 {
            self.state.left -= DT;
            if self.state.left <= 1e-9 {
                self.state.left = 0.0;
                let max = yak.stats.max_hp * (1.0 + yak.hp_pct);
                self.state.ally.hp =
                    (self.state.ally.hp * (yak.stats.max_hp / max)).min(yak.stats.max_hp);
            }
        }
        if self.state.left == 0.0 {
            self.state.sp += yak.recovery * DT;
            if self.state.sp > yak.cost - 1e-9 {
                self.state.sp = yak.cost;
            }
        }
        self.state.ally.cd = countdown(self.state.ally.cd);
        if self.state.ally.cd == 0.0
            && let Some(i) = self
                .target()
                .or_else(|| committed.filter(|i| self.state.enemies[*i].alive))
        {
            let e = &mut self.state.enemies[i];
            let def = case.enemies[e.kind];
            self.state
                .ally
                .strike(&mut e.body, yak.stats.atk, def.stats.def, time);
            self.state.ally.cd = yak.stats.interval();
            if e.body.hp == 0.0 {
                self.state.killed += 1;
                e.alive = false;
                if e.blocked {
                    self.state.blocked -= def.stats.block_cnt;
                    e.blocked = false;
                }
            }
        }
        // content/devices.js refreshes terrain from the final position in the tick hook.
        for enemy in &mut self.state.enemies {
            if enemy.alive && !case.enemies[enemy.kind].flying && !enemy.speedup {
                enemy.speedup =
                    case.speed_tiles[enemy.y.round() as usize - 9][enemy.x.round() as usize];
            }
        }
        self.state.ticks += 1;
        if self.state.enemies.len() == case.spawns.len()
            && self.state.enemies.iter().all(|e| !e.alive)
        {
            self.state.reason = Some("cleared");
        } else if self.time() >= case.limit - 1e-9 {
            for e in self.state.enemies.iter().filter(|e| e.alive) {
                self.state.leaked += 1;
                self.state.leak_order.push(e.kind);
            }
            self.state.reason = Some("timeout");
        }
    }

    /// Diagnostic projection. All floating values retain their IEEE-754 bit patterns.
    pub fn trace(&self) -> Value {
        let yak = &self.case.yak;
        let active = self.left > 0.0;
        let max = if active {
            yak.stats.max_hp * (1.0 + yak.hp_pct)
        } else {
            yak.stats.max_hp
        };
        let defense = yak.stats.def * if active { 1.0 + yak.def_pct } else { 1.0 };
        let res = (yak.stats.res + yak.bonus_res) * if active { 1.0 + yak.skill_res } else { 1.0 };
        let enemies: Vec<_> = self
            .enemies
            .iter()
            .enumerate()
            .map(|(i, e)| {
                let mut record = json!({
                    "id": i + 2, "def": ENEMIES[e.kind], "alive": e.alive,
                    "moving": e.moving, "blocked": e.blocked, "x": bits(e.x), "y": bits(e.y),
                    "waypoint": e.waypoint, "speedup": e.speedup, "swing": e.swing,
                    "stand": bits(e.stand_until), "body": e.body.trace()
                });
                if self.case.enemies[e.kind].flying {
                    record["airLeg"] = json!(e.air_leg);
                }
                record
            })
            .collect();
        let pending: Vec<_> = self.case.spawns[self.enemies.len()..]
            .iter()
            .map(|spawn| (bits(spawn.time), ENEMIES[spawn.kind]))
            .collect();
        let leaks: Vec<_> = self.leak_order.iter().map(|&k| ENEMIES[k]).collect();
        let terminal = self.reason.map(|_| {
            json!({
                "time": bits((self.time() * 1000.0).round() / 1000.0),
                "total": self.enemies.len(), "resolved": self.killed + self.leaked,
                "creditedKills": self.killed, "perfect": self.leaked == 0,
                "hpPct": bits((self.ally.hp / max).clamp(0.0, 1.0)),
                "sp": bits((self.sp * 100.0).round() / 100.0), "skillActive": active,
                "damageDealt": bits(self.ally.damage), "taken": self.ally.taken.round() as u64
            })
        });
        json!({"tick":self.ticks,"time":bits(self.time()),"rng":self.rng.state(),"dp":bits(self.dp),
            "pending":pending,"killed":self.killed,"leaked":self.leaked,"reason":self.reason,
            "leakOrder":leaks,"result":terminal,"charges":u32::from(self.sp == yak.cost),
            "ally":self.ally.trace(),"maxHp":bits(max),"defense":bits(defense),"res":bits(res),
            "sp":bits(self.sp),"skillLeft":bits(self.left),"activations":self.activations,"lastStart":bits(self.last_start),
            "buffs":if active{vec!["talent:yak","skill:1"]}else{vec!["talent:yak"]},
            "enemies":enemies})
    }
    pub fn run(&mut self) {
        while self.reason.is_none() {
            self.step();
        }
    }

    /// Advance to the next spawn (or perform one normal tick). Only the verified
    /// normal-field model has this closed set of timers and no arbitrary hooks.
    pub fn advance_to_event(&mut self) {
        let before = self.state.ticks;
        if self.state.reason.is_none()
            && self.state.left == 0.0
            && (self.state.killed + self.state.leaked) as usize == self.state.enemies.len()
            && let Some(next) = self.case.spawns.get(self.state.enemies.len())
        {
            let yak = &self.case.yak;
            while self.time() + 1e-9 < next.time
                && f64::from(self.state.ticks + 1) * DT < self.case.limit - 1e-9
            {
                self.state.dp = (self.state.dp + self.case.dp_rate * DT).min(self.case.dp_max);
                self.state.sp += yak.recovery * DT;
                if self.state.sp > yak.cost - 1e-9 {
                    self.state.sp = yak.cost;
                }
                self.state.ally.cd = countdown(self.state.ally.cd);
                self.state.ticks += 1;
            }
        }
        if self.state.ticks == before {
            self.step();
        }
    }
}

// Durable checkpoints contain just the mutable fields. A compatible pool already owns
// verified immutable case tables. Validate every row before replacing any live state.
pub fn encode_batch<C: Deref<Target = Case>>(
    fields: &[Battle<C>],
) -> Result<Vec<u8>, crate::data::Error> {
    let states: Vec<_> = fields.iter().map(|f| (f.case.scenario, &f.state)).collect();
    Ok(serde_json::to_vec(&(1u32, crate::data::REVISION, states))?)
}

pub fn restore_batch<C: Deref<Target = Case>>(
    fields: &mut [Battle<C>],
    bytes: &[u8],
) -> Result<(), crate::data::Error> {
    type SavedRow = ((usize, u32), FieldState);
    let (version, revision, states): (u32, String, Vec<SavedRow>) = serde_json::from_slice(bytes)?;
    if version != 1 || revision != crate::data::REVISION || fields.len() != states.len() {
        return Err("incompatible battle checkpoint version, rules or batch size".into());
    }
    for (f, (id, s)) in fields.iter().zip(&states) {
        if f.case.scenario != *id || !s.valid_for(&f.case) {
            return Err("incompatible scenario or invalid battle state".into());
        }
    }
    for (field, (_, state)) in fields.iter_mut().zip(states) {
        field.state = state;
    }
    Ok(())
}

impl FieldState {
    fn valid_for(&self, c: &Case) -> bool {
        if self.ticks > (c.limit / DT).ceil() as u32 + 1
            || self.enemies.len() > c.spawns.len()
            || self.killed as usize + self.leaked as usize > self.enemies.len()
            || self.leak_order.len() != self.leaked as usize
            || self.leak_order.iter().any(|k| *k >= c.enemies.len())
            || self.sp < 0.
            || self.sp > c.yak.cost
            || self.dp < 0.
            || self.dp > c.dp_max
            || self.left < 0.
            || self.left > c.yak.duration
        {
            return false;
        }
        let mut blocked = 0;
        for (e, spawn) in self.enemies.iter().zip(&c.spawns) {
            if e.kind != spawn.kind {
                return false;
            }
            let def = c.enemies[e.kind];
            if def.flying {
                if e.air_leg >= c.air_path.len() || e.blocked || e.waypoint > 1 {
                    return false;
                }
            } else if e.waypoint > c.path.len()
                || (e.alive && e.waypoint == c.path.len())
                || !(0.0..=10.0).contains(&e.x)
                || !(9.0..=12.0).contains(&e.y)
            {
                return false;
            }
            if e.blocked {
                if !e.alive {
                    return false;
                }
                blocked += def.stats.block_cnt;
            }
        }
        blocked == self.blocked && blocked <= c.yak.stats.block_cnt
    }
}
