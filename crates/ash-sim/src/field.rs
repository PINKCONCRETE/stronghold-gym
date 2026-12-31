//! Diagnostic live-field import. Unsupported callbacks stop at their dispatch boundary.
#![forbid(unsafe_code)]
use crate::data::REVISION;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::collections::{BTreeMap, HashMap};
mod ability_clock;
mod actors;
mod airflow;
mod attraction;
mod bands;
mod bombard;
mod bombarder;
pub mod boss_group;
mod boss_settlement;
mod bosses;
pub(crate) mod bubble;
mod buff_list;
pub(crate) mod caledo;
mod counsellor;
mod coverage;
mod death;
mod deepsea;
mod demetr;
mod deploy_bonds;
mod deployment;
mod drones;
mod echo;
mod effects;
mod ember;
pub(crate) mod enemy_traits;
mod enemy_zones;
mod environment_damage;
mod flight;
mod gifts;
pub(crate) mod gravel;
mod gun;
mod healing;
mod hit_rules;
mod hunter;
mod indigo;
mod indom;
mod injury_runtime;
mod items;
mod layers;
pub(crate) mod liesel;
mod logos;
mod map_medics;
mod modifiers;
mod movement;
pub(crate) mod musha;
mod obstacles;
mod pipe;
mod podego;
mod primcaster;
mod prisoners;
mod projectile_slow;
mod projectiles;
mod pursuit;
mod raid;
mod reborn;
mod reinforcements;
pub(crate) mod rosesa;
mod route_state;
pub(crate) mod salt_cannon;
mod sand;
mod selection;
mod self_fear;
mod settlement;
mod skill_state;
mod skill_windows;
pub(crate) mod skillful;
pub(crate) mod skywalker;
mod spatial;
mod styling;
pub(crate) mod tier_one;
pub(crate) mod tinman;
mod varkis;
mod vigil_dp;
use skill_state::SkillState;
mod spawn;
mod splits;
pub(crate) mod stage_terrain;
pub(crate) use reborn::REPLACEMENT_FACTORY;
pub(crate) use splits::DEATH_SPAWN_FACTORY;
mod stats;
mod statuses;
mod strike;
mod subscribers;
mod summons;
mod sword;
mod wanted;
use effects::{DamageFilter, RadiusMark};
use spawn::{DeployFilter, Terrain};
use spawn::{Spawn, SpawnConfig};

type Result<T> = std::result::Result<T, String>;
const EPS: f64 = 1e-9;
type EntityId = u32;
type FieldObserver<'a> = dyn FnMut(&str, Option<u64>, &Field) -> Result<()> + 'a;

// Live fields normally allocate IDs starting at one, monotonically. Imported
// checkpoints may contain gaps or large IDs; keep those in a sparse table.
#[derive(Debug)]
struct EntityIndex {
    dense: Vec<usize>,
    sparse: HashMap<EntityId, usize>,
}
impl Default for EntityIndex {
    fn default() -> Self {
        Self {
            dense: vec![usize::MAX],
            sparse: HashMap::new(),
        }
    }
}
impl EntityIndex {
    fn insert(&mut self, id: EntityId, index: usize) -> Option<usize> {
        let key = id as usize;
        if let Some(slot) = self.dense.get_mut(key) {
            let old = std::mem::replace(slot, index);
            return (old != usize::MAX).then_some(old);
        }
        if key == self.dense.len() {
            self.dense.push(index);
            return self.sparse.remove(&id);
        }
        self.sparse.insert(id, index)
    }
    fn get(&self, id: &EntityId) -> Option<&usize> {
        if let Some(index) = self.dense.get(*id as usize) {
            return (*index != usize::MAX).then_some(index);
        }
        self.sparse.get(id)
    }
}
impl std::ops::Index<&EntityId> for EntityIndex {
    type Output = usize;
    fn index(&self, id: &EntityId) -> &usize {
        self.get(id).expect("missing registered entity")
    }
}

// IndexMut allocates an owned key even if a JSON field already exists.
#[inline]
fn write_slot(object: &mut Value, key: &str, value: impl Into<Value>) {
    if let Some(slot) = object.get_mut(key) {
        *slot = value.into();
    } else {
        object[key] = value.into();
    }
}

#[inline]
fn js_round(v: f64) -> f64 {
    let lower = v.floor();
    if v - lower < 0.5 { lower } else { lower + 1.0 }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "snake_case", deny_unknown_fields)]
enum Rule {
    PithstElements {
        normal: f64,
        elite: f64,
    },
    AcrbotImmunity {
        statuses: Vec<String>,
    },
    AcrbotRage,
    AcrbotExplosion {
        scale: f64,
        radius: f64,
        stun: f64,
    },
    HealTalent(healing::HealTalent),
    BlockingElementScale {
        scale: f64,
    },
    HaroldGuard {
        cut: f64,
    },
    SandAuraPulse(sand::SandPulse),
    SporePulse(podego::Spores),
    AlchemyCoverage(tinman::Zone),
    AlchemyExpire(tinman::Zone),
    AlchemyPulse(tinman::Zone),
    Aftershock {
        source: EntityId,
        center: [f64; 2],
    },
    LightningBall(bombarder::Ball),
    SpiritPulse(primcaster::Spirit),
    PalsyFeast {
        scale: f64,
    },
    AstesiaGrowth {
        interval: f64,
        step: f64,
        max: u64,
    },
    HaloGrowth {
        interval: f64,
        step: f64,
        max: u64,
    },
    SwallowGround {
        aspd: f64,
    },
    BlockingProtect {
        resistance: f64,
    },
    RangerCount {
        radius: f64,
        minimum: f64,
        resistance: f64,
    },
    WeightlessAura {
        key: String,
        ratio: f64,
    },
    SandScan {
        player: String,
    },
    SandCast {
        player: String,
        members: Vec<u32>,
    },
    SkillGarrison {
        grants: Vec<Value>,
    },
    KillTalent(death::KillTalent),
    StoredChargeRegen {
        key: String,
        sp: f64,
    },
    ArcaneReveal {
        members: Vec<u32>,
    },
    TeamPulse {
        key: String,
        mods: Value,
        duration: f64,
        idle: bool,
    },
    LonePulse {
        key: String,
        mods: Value,
        duration: f64,
        grid: Vec<[i32; 2]>,
    },
    RaidPoll {
        rows: Vec<raid::RaidMembers>,
    },
    YanBurstRecovery {
        layers: deploy_bonds::Layers,
        base: f64,
        per: f64,
        cap: f64,
    },
    BlockedPulse {
        burn: f64,
        arts: f64,
    },
    CityRest {
        count: f64,
        hp: f64,
        element: f64,
        interval: f64,
        shared: bool,
    },
    AshAura {
        hp: f64,
        resist: f64,
        active: f64,
    },
    LogosLexicon {
        prob: f64,
        scale: f64,
        sluggish: f64,
        elem: f64,
        emit: u32,
    },
    PianistStacks {
        skill: String,
        key: String,
        per: f64,
        cap: f64,
    },
    MinosPeak {
        sources: Vec<(EntityId, f64)>,
    },
    DeferredRider {
        target: EntityId,
        damage: String,
        amount: f64,
    },
    LieselPulses {
        hit: Vec<EntityId>,
        amount: f64,
        ticks: u64,
    },
    LieselBlast {
        minimum: f64,
    },
    AirborneAura {
        key: String,
        resist: f64,
        block: f64,
    },
    BurnTiles {
        interval: f64,
        duration: f64,
        slow: f64,
    },
    AbyssalAura {
        aspd: f64,
    },
    ProfessionAura {
        key: String,
        profession: String,
        mods: Value,
        strength: f64,
        interval: f64,
    },
    GridAura {
        key: String,
        grid: Value,
        professions: Vec<String>,
        skill: Option<String>,
        mods: Value,
        strength: f64,
        interval: f64,
    },
    BossMirror {
        source: EntityId,
        key: String,
        route: Value,
    },
    DeploymentTraining {
        deploy_seq: u32,
        attribute: String,
        value: f64,
    },
    AfterHit {
        effect: Value,
    },
    WeaknessDamage {
        members: Vec<EntityId>,
    },
    LordArts {
        scale: f64,
    },
    MushaRecovery {
        amount: f64,
    },
    Herbalist {
        multiplier: f64,
    },
    SaltWard(rosesa::Ward),
    SeriousMode {
        max: f64,
        threshold: f64,
    },
    DocRecovery {
        pid: String,
        base: f64,
        per: f64,
        element: bool,
    },
    SoulRend {
        key: String,
        duration: f64,
        addition: f64,
        res: f64,
    },
    CommandShield {
        target: EntityId,
        key: String,
        probability: f64,
    },
    GuardedHit {
        guard: String,
        effect: Value,
    },
    PackMarks {
        levels: BTreeMap<String, f64>,
    },
    MapMedics {
        holders: Vec<map_medics::BandHolder>,
        slots: Vec<map_medics::MapSlot>,
        defs: Value,
        elites: Vec<u32>,
    },
    EliteCommand {
        player: String,
        key: String,
        atk: f64,
        hp: f64,
    },
    RedeployCommand {
        player: String,
        key: String,
        mul: f64,
    },
    AllyFallCommand {
        player: String,
        key: String,
        step: f64,
        cap: f64,
    },
    IndomDeath {
        seats: Vec<indom::Seat>,
    },
    IndomSwap {
        seats: Vec<indom::Seat>,
    },
    IndomDeploy,
    Pollution {
        source: EntityId,
        center: [f64; 2],
        radius: f64,
        amount: [f64; 2],
        life: f64,
    },
    EmberRebirth {
        revive: bool,
    },
    DeathReplacement {
        parent: EntityId,
        key: String,
        count: usize,
        pos: [f64; 2],
        route: Value,
    },
    StreetDodge {
        deploy_seq: u32,
        key: String,
        prob: f64,
        dec: f64,
        steps: u32,
        limit: u32,
    },
    Valor {
        ratio: f64,
        scale: f64,
        protect: f64,
        hold: f64,
    },
    SargonSpeed {
        members: Vec<u32>,
        player: String,
        no_stack: bool,
        rate: f64,
        base: f64,
        aspd: f64,
        cap: usize,
    },
    SkillAudience {
        members: Vec<u32>,
        symbol: String,
    },
    WolfGrowth {
        deploy_seq: u32,
        capacity: u32,
        per_block: f64,
    },
    AmmoTalent {
        delay: f64,
        add: f64,
        other: f64,
    },
    LemShell {
        power: f64,
        x: f64,
        y: f64,
    },
    LemFire {
        power: f64,
        deploy_seq: u32,
        next: usize,
        locks: Value,
    },
    LayerListener {
        scope: String,
        targets: Vec<String>,
        readers: Vec<Value>,
    },
    LayerRefresh {
        scope: String,
        key: String,
    },
    Extradition {
        deploy_seq: u32,
        atk: f64,
    },
    ColdWind {
        #[serde(default, skip_serializing_if = "Option::is_none")]
        first_period: Option<f64>,
        player: Option<String>,
        owner_only: bool,
        base: f64,
        per: f64,
        bond: Option<String>,
        temporary: f64,
        no_stack: bool,
        center: [f64; 2],
        cancelled: bool,
        gusts: u32,
    },
    RedeployTalent {
        mul: f64,
    },
    FactionAura(std::sync::Arc<effects::FactionAura>),
    RangeRegen {
        duration: f64,
    },
    RadiusMark(std::sync::Arc<RadiusMark>),
    SelfLoss {
        ratio: f64,
    },
    TerrainDeploy,
    EnemyKit,
    AbilityClock,
    TrembleHit {
        prob: f64,
        active_prob: f64,
        penetration: f64,
        scale: f64,
        duration: f64,
    },
    SarkazWard {
        resistance: f64,
    },
    CombatGuard {
        guard: strike::CombatGuard,
    },
    GarrisonKill {
        rows: Vec<strike::GarrisonKillRow>,
    },
    LethaniaDeath(summons::Lethania),
    DamagedCold {
        prob: f64,
        duration: f64,
    },
    Glove {
        key: String,
        step: f64,
        cap: u32,
        layers: u32,
        broken: bool,
    },
    GloveReset {
        seq: u64,
    },
    GarrisonStatus {
        rows: std::sync::Arc<[Value]>,
    },
    AreaLayers,
    TerrainTick,
    PursuitTick,
    EnemyBlocked,
    CrateBlocked,
    BossKit,
    DeployFilter {
        filter: DeployFilter,
        #[serde(default, skip_serializing_if = "Option::is_none")]
        descriptor: Option<Value>,
    },
    EnemyAura(std::sync::Arc<effects::EnemyAura>),
    DamageFilter {
        filter: DamageFilter,
        symbol: String,
    },
    ScaleMarked {
        key: String,
        factor: f64,
    },
    ExceptRegen {
        symbol: String,
    },
    Wildfire {
        sp: [f64; 2],
        aspd: [f64; 2],
        max_rule: bool,
    },
    PassiveAnimationEnd,
    Librator {
        initial: f64,
    },
    LibratorTick {
        maximum: f64,
        period: f64,
    },
    ConditionalStat(coverage::ConditionalStat),
    NearbyDeathHeal {
        grid: Value,
        ratio: f64,
    },
    Stylist {
        stock: u32,
        token: Option<Value>,
    },
    DeployTalent(coverage::DeployTalent),
    DeployBond(deploy_bonds::DeployBond),
    InjuryAura(coverage::InjuryAura),
    Unknown {
        symbol: String,
    },
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
struct Buff {
    // Set only by refresh_plain. Import and generic replacement use the full path.
    #[serde(skip)]
    plain: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    details: Option<buff_list::BuffDetails>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    data: Option<Value>,
    key: String,
    source: Option<EntityId>,
    duration: Option<f64>,
    time_left: Option<f64>,
    mods: Value,
    flags: Value,
    stacks: f64,
    seq: u64,
    visible: bool,
    status: Option<String>,
    interval: f64,
    acc: f64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    tick_owner: Option<EntityId>,
    on_tick: Option<String>,
    on_expire: Option<String>,
    on_remove: Option<String>,
}

#[derive(Debug, Default, Serialize, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
struct AttackProfile {
    no_attack: bool,
    no_attack_unless_skill: bool,
    heal: bool,
    dmg_type: Option<String>,
    all_in_range: bool,
    range_aoe: bool,
    can_attack: Option<String>,
    active: bool,
    overrides: BTreeMap<String, Value>,
}

impl AttackProfile {
    fn reselects_or_skips(&self) -> bool {
        let flag = |key: &str, base| {
            self.overrides
                .get(key)
                .and_then(Value::as_bool)
                .unwrap_or(base)
        };
        let dmg = self.overrides.get("dmgType").and_then(Value::as_str);
        let heals = dmg == Some("heal")
            || (dmg.is_none()
                && self.dmg_type.as_deref() == Some("heal")
                && flag("heal", self.heal));
        flag("noAttack", self.no_attack)
            || (flag("noAttackUnlessSkill", self.no_attack_unless_skill) && !self.active)
            || heals
            || flag("allInRange", self.all_in_range)
            || flag("rangeAoe", self.range_aoe)
    }
}

#[derive(Debug, Default, Serialize, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
struct Unit {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    deployment: Option<Box<deployment::Deployment>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    skill: Option<SkillState>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    map_aggro: Option<i64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    extras: Option<stats::Extras>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    action: Option<movement::Action>,
    id: EntityId,
    def_id: String,
    route: route_state::RouteState,
    spawn_seq: u32,
    deploy_seq: u32,
    spawn_meta: movement::SpawnMeta,
    terrain_mem: airflow::TerrainMemory,
    kind: String,
    side: String,
    owner: Option<String>,
    alive: bool,
    deployed: bool,
    removed: bool,
    hidden: bool,
    deployed_at: Option<f64>,
    nation: Option<String>,
    bonds: Vec<String>,
    tile: [i32; 2],
    position: [f64; 2],
    range: Vec<i32>,
    attack_cd: f64,
    had_target: Option<bool>,
    attack_profile: Option<AttackProfile>,
    #[serde(skip)]
    heal_plan: Option<healing::HealPlan>,
    aura_ratio: f64,
    has_body_rect: bool,
    #[serde(skip)]
    collider: selection::ColliderCache,
    practice: bool,
    enemy_ability: ability_clock::EnemyAbility,
    leader: bool,
    taken: f64,
    last_hit: Option<f64>,
    skill_active: bool,
    charge_times: Option<Vec<Option<f64>>>,
    base: Value,
    cultivation: Value,
    hp: f64,
    dirty: bool,
    // Preserve the observable dirty flag when an identical buff refreshes its duration.
    #[serde(skip)]
    equivalent_refresh: bool,
    // A new or restored unit must inspect its wire flag once. After that only
    // read_stats can mark an interval change, even during rate dispatch itself.
    #[serde(skip)]
    rate_checked: bool,
    cached_max: Option<f64>,
    boss_pool: bool,
    heal: f64,
    custom_heal_through: bool,
    regen_acc: Option<f64>,
    #[serde(skip)]
    snow_cache: Option<subscribers::SnowTiles>,
    #[serde(skip)]
    snow_epoch: u64,
    buffs: buff_list::BuffList,
}

impl Unit {
    #[inline]
    fn active(&self) -> bool {
        self.alive && self.deployed
    }

    #[inline(always)]
    fn add(&self, key: &str) -> f64 {
        if self.buffs.is_empty() {
            return 0.0;
        }
        if let Some(n) = self.buffs.modifiers().additive(key) {
            return n;
        }
        self.uncached_add(key)
    }

    fn uncached_add(&self, key: &str) -> f64 {
        self.buffs
            .iter()
            .filter_map(|b| Some(b.mods.get(key)?.as_f64()? * b.stacks))
            .fold(0.0, |sum, value| sum + value)
    }

    #[inline(always)]
    fn mul(&self, key: &str) -> Result<f64> {
        if self.buffs.is_empty() {
            return Ok(1.0);
        }
        if let Some(result) = self.buffs.modifiers().multiplier(key, self.id) {
            return result;
        }
        self.uncached_mul(key)
    }

    fn uncached_mul(&self, key: &str) -> Result<f64> {
        let mut product = 1.0;
        for b in self.buffs.iter() {
            if let Some(v) = b.mods[key].as_f64() {
                if b.stacks != 1.0 {
                    return Err(format!(
                        "units[{}].buffs[{}].mods.{key}: stacked multiplier",
                        self.id, b.seq
                    ));
                }
                product *= v;
            }
        }
        Ok(product)
    }

    fn invalidate_stats(&mut self) {
        self.dirty = true;
        self.equivalent_refresh = false;
    }

    // Identical modifiers retain their cached values, but the dirty flag is
    // observable until the next stat read. A previous real mutation wins.
    fn refresh_same_modifiers(&mut self) {
        self.equivalent_refresh |= !self.dirty;
        self.dirty = true;
    }
    // Reading a dirty stat in the oracle can preserve the HP fraction across a max-HP change.
    #[inline]
    fn read_stats(&mut self) -> Result<()> {
        if !self.dirty {
            return Ok(());
        }
        if self.equivalent_refresh {
            self.equivalent_refresh = false;
            self.dirty = false;
            return Ok(());
        }
        self.recalculate_stats()
    }

    fn recalculate_stats(&mut self) -> Result<()> {
        let base = self.base["maxHp"]
            .as_f64()
            .filter(|v| *v > 0.0)
            .unwrap_or(1.0);
        let max = ((base + self.add("hpFlat"))
            * (1.0 + self.add("hpPct")).max(0.0)
            * self.mul("hpMul")?
            * self.cultivation["hp"].as_f64().unwrap_or(1.0))
        .max(1.0);
        let prev = self.cached_max.unwrap_or(base);
        if self.alive && prev > 0.0 && (prev - max).abs() > EPS {
            self.hp = (self.hp * (max / prev)).clamp(0.0, max);
        }
        let interval = self.interval();
        self.store_stats(max, interval)?;
        if let Some(extras) = self.extras.as_mut() {
            if extras["cachedInterval"]
                .as_f64()
                .is_none_or(|v| (v - interval).abs() > EPS)
            {
                extras.set("rateDirty", true);
                self.rate_checked = false;
            }
            extras.set("cachedInterval", interval);
        }
        self.cached_max = Some(max);
        self.dirty = false;
        Ok(())
    }

    #[inline]
    fn attack(&mut self) -> Result<f64> {
        self.read_stats()?;
        if let Some(stats) = self.computed_stats() {
            debug_assert_eq!(stats.attack(), self.uncached_attack().ok());
            return stats.attack().ok_or_else(|| "missing base.atk".into());
        }
        self.uncached_attack()
    }

    fn uncached_attack(&self) -> Result<f64> {
        let atk = self.base["atk"].as_f64().ok_or("missing base.atk")?;
        Ok(
            (((atk + self.add("atkFlat")) * (1.0 + self.add("atkPct")).max(0.0)
                + self.add("atkFinal"))
                * self.mul("atkMul")?
                * self.cultivation["atk"].as_f64().unwrap_or(1.0))
            .max(0.0),
        )
    }
}

#[derive(Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Timer {
    #[serde(
        default,
        rename = "holdsBattle",
        skip_serializing_if = "Option::is_none"
    )]
    holds_battle: Option<bool>,
    members: Option<Vec<EntityId>>,
    seq: u64,
    owner: Option<EntityId>,
    due: f64,
    count: Option<u64>,
    interval: f64,
    cancelled: bool,
    rule: Rule,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Hook {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    priority: Option<f64>,
    owner: Option<EntityId>,
    once: bool,
    rule: Rule,
}

/// A tick sees the handler order at dispatch start, including when a handler
/// registers another one. Edits to other events leave the tick snapshot valid.
#[derive(Debug, Default, Serialize, Deserialize)]
#[serde(transparent)]
struct Hooks {
    events: BTreeMap<String, Vec<Hook>>,
    #[serde(skip)]
    tick: std::cell::OnceCell<Option<std::sync::Arc<[Hook]>>>,
}

impl Hooks {
    fn tick_snapshot(&self) -> Option<std::sync::Arc<[Hook]>> {
        self.tick
            .get_or_init(|| self.events.get("tick").map(|hs| hs.as_slice().into()))
            .clone()
    }

    fn get_mut(&mut self, event: &str) -> Option<&mut Vec<Hook>> {
        if event == "tick" {
            self.tick.take();
        }
        self.events.get_mut(event)
    }

    fn entry(
        &mut self,
        event: String,
    ) -> std::collections::btree_map::Entry<'_, String, Vec<Hook>> {
        if event == "tick" {
            self.tick.take();
        }
        self.events.entry(event)
    }

    fn remove(&mut self, event: &str) -> Option<Vec<Hook>> {
        if event == "tick" {
            self.tick.take();
        }
        self.events.remove(event)
    }

    fn release_owners(&mut self, removed: &std::collections::HashSet<EntityId>) {
        self.events.retain(|event, hooks| {
            let before = hooks.len();
            hooks.retain(|h| h.owner.is_none_or(|id| !removed.contains(&id)));
            if event == "tick" && (before != hooks.len() || hooks.is_empty()) {
                self.tick.take();
            }
            !hooks.is_empty()
        });
    }
}

impl std::ops::Deref for Hooks {
    type Target = BTreeMap<String, Vec<Hook>>;

    fn deref(&self) -> &Self::Target {
        &self.events
    }
}

#[cfg(test)]
mod hook_tests {
    use super::*;

    #[test]
    fn handler_edits_affect_only_new_dispatches() {
        let mut hooks = Hooks::default();
        assert!(hooks.tick_snapshot().is_none());
        hooks.entry("tick".into()).or_default().push(Hook {
            priority: None,
            owner: None,
            once: false,
            rule: Rule::AbilityClock,
        });
        let running = hooks.tick_snapshot().unwrap();
        hooks.entry("heal".into()).or_default();
        hooks.get_mut("heal").unwrap().clear();
        hooks.release_owners(&Default::default());
        assert!(std::sync::Arc::ptr_eq(
            &running,
            &hooks.tick_snapshot().unwrap()
        ));
        hooks.get_mut("tick").unwrap().clear();
        assert_eq!(running.len(), 1);
        assert!(hooks.tick_snapshot().unwrap().is_empty());
        assert_eq!(serde_json::to_value(&hooks).unwrap(), json!({"tick":[]}));
        hooks.release_owners(&Default::default());
        assert!(hooks.tick_snapshot().is_none());
    }
}

#[derive(Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Player {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    counters: Option<Value>,
    id: String,
    half: Option<String>,
    total: u32,
    dp: f64,
    healing: f64,
}
#[derive(Debug, Serialize, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub struct Field {
    #[serde(skip)]
    caledo: caledo::Runtime,
    #[serde(skip)]
    tier_one: tier_one::Runtime,
    #[serde(skip)]
    skillful: Vec<skillful::Aura>,
    #[serde(skip)]
    fear_seq: u64,
    #[serde(skip)]
    crate_breaks: BTreeMap<u64, (EntityId, EntityId)>,
    #[serde(skip)]
    pub(crate) obstacle_terrain: stage_terrain::Parameters,
    #[serde(skip)]
    audit_pool_hit: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    opening: Option<Value>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    lifecycle: Option<flight::Lifecycle>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    board: Option<movement::Board>,
    format: u32,
    revision: String,
    spawn_config: SpawnConfig,
    terrain: Option<Terrain>,
    entity_seq: u32,
    deploy_seq: u32,
    spawn_seq: u32,
    shared_boss: bool,
    total: u32,
    tick: u32,
    time: f64,
    dt: f64,
    rng: u32,
    next_buff_seq: u64,
    dp_max: f64,
    dp_per_sec: f64,
    record_events: bool,
    pending: Vec<Spawn>,
    events: Vec<Value>,
    attack_commit: Option<Vec<(EntityId, Vec<EntityId>)>>,
    units: Vec<Unit>,
    allies: Vec<EntityId>,
    enemies: Vec<EntityId>,
    players: Vec<Player>,
    timers: Vec<Timer>,
    hooks: Hooks,
    #[serde(skip)]
    index: EntityIndex,
    // Same order as the ally roster. Entity storage is append-only.
    #[serde(skip)]
    pursuing_tokens: Vec<usize>,
    #[serde(skip)]
    ranks: Vec<selection::EnemyRank>,
    #[serde(skip)]
    pursuit_targets: Vec<EntityId>,
    #[serde(skip)]
    match_lp: Option<f64>,
    #[serde(skip)]
    match_players: Option<Vec<boss_settlement::MatchPlayer>>,
}

impl Unit {
    fn can_attack_using(&self, symbol: &str) -> Result<bool> {
        match symbol {
            "a55e7d32b4ca3bf47acea30f2a2785d2db01d39aba7ab1fa14919e9749426c3a" => Ok(self
                .extras
                .as_ref()
                .ok_or("missing magazine")?["trait"]["ammo"]
                .as_f64()
                .unwrap_or(8.0)
                > 0.0),
            _ => Err(format!(
                "entity {} ({}): unmapped profile.canAttack {symbol}",
                self.id, self.def_id
            )),
        }
    }
}

impl Field {
    pub fn load(reader: impl std::io::Read, expected_entry: &str) -> Result<Self> {
        #[derive(Deserialize)]
        #[serde(deny_unknown_fields)]
        struct Checkpoint {
            entry: String,
            state: Field,
        }
        let snapshot: Checkpoint = serde_json::from_reader(reader).map_err(|e| e.to_string())?;
        if snapshot.entry != expected_entry {
            return Err(format!(
                "checkpoint is for {}, requested {expected_entry}",
                snapshot.entry
            ));
        }
        Self::from_state(snapshot.state)
    }

    pub(crate) fn from_state(mut s: Self) -> Result<Self> {
        crate::data::require_combat()?;
        if !matches!(s.format, 4 | 5)
            || s.revision != REVISION
            || s.dt <= 0.0
            || s.time != f64::from(s.tick) * s.dt
        {
            return Err("unsupported field schema, revision or clock".into());
        }
        if s.format == 5
            && (s.board.as_ref().is_none_or(|b| !b.valid())
                || s.lifecycle.as_ref().is_none_or(|l| {
                    !l.is_object() || !l["projectiles"].is_array() || !l["finished"].is_boolean()
                })
                || s.units.iter().any(|u| {
                    u.action.is_none() || u.extras.as_ref().is_none_or(|e| !e.is_object())
                }))
        {
            return Err("incomplete movement state".into());
        }
        for (i, unit) in s.units.iter().enumerate() {
            if s.index.insert(unit.id, i).is_some() {
                return Err(format!("duplicate entity {}", unit.id));
            }
            if unit.buffs.iter().any(|b| b.seq > s.next_buff_seq) {
                return Err("invalid buff sequence".into());
            }
        }
        for u in &s.units {
            if let Some(a) = &u.action {
                for &id in &a.blocking {
                    s.lookup(id)?;
                }
                if let Some(id) = a.blocked_by {
                    s.lookup(id)?;
                }
            }
        }
        let mut seen = std::collections::HashSet::new();
        for id in &s.allies {
            let i = s.lookup(*id)?;
            let ally = &s.units[i];
            if ally.kind == "token"
                && (!ally.removed || ally.active())
                && ally.action.as_ref().is_some_and(|a| a.pursuit)
            {
                s.pursuing_tokens.push(i);
            }
            if !seen.insert(*id) || ally.side != "ally" {
                return Err("invalid ally roster".into());
            }
        }
        if seen.len() != s.units.iter().filter(|u| u.side == "ally").count() {
            return Err("incomplete ally roster".into());
        }
        let mut seqs = std::collections::HashSet::new();
        seen.clear();
        for &id in &s.enemies {
            if !seen.insert(id) || s.units[s.lookup(id)?].side != "enemy" {
                return Err("invalid enemy roster".into());
            }
        }
        for t in &s.timers {
            if let Some(id) = t.owner {
                s.lookup(id)?;
            }
            if !seqs.insert(t.seq) || t.interval < 0.0 || (t.interval > 0.0) != t.count.is_some() {
                return Err("invalid timer".into());
            }
        }
        for hooks in s.hooks.values() {
            for h in hooks {
                if let Some(id) = h.owner {
                    s.lookup(id)?;
                }
            }
        }
        Ok(s)
    }

    fn lookup(&self, id: EntityId) -> Result<usize> {
        self.index
            .get(&id)
            .copied()
            .ok_or_else(|| format!("missing entity {id}"))
    }

    fn make_field_buff(
        &mut self,
        key: &str,
        duration: f64,
        source: Option<EntityId>,
        mods: Value,
    ) -> Result<Buff> {
        self.next_buff_seq = self
            .next_buff_seq
            .checked_add(1)
            .ok_or("buff sequence overflow")?;
        Ok(Buff {
            plain: false,
            details: (self.format >= 5).then(buff_list::BuffDetails::default),
            data: (self.format >= 5).then(|| json!({})),
            key: key.into(),
            duration: Some(duration),
            time_left: Some(duration),
            source,
            mods,
            flags: Value::Null,
            stacks: 1.0,
            seq: self.next_buff_seq,
            visible: false,
            status: None,
            interval: 0.0,
            acc: 0.0,
            tick_owner: None,
            on_tick: None,
            on_expire: None,
            on_remove: None,
        })
    }

    fn replace(
        &mut self,
        i: usize,
        key: &str,
        duration: f64,
        source: Option<EntityId>,
        mods: Value,
    ) -> Result<()> {
        let b = self.make_field_buff(key, duration, source, mods)?;
        let u = &mut self.units[i];
        if let Some(slot) = u.buffs.iter_mut().find(|b| b.key == key) {
            *slot = b;
        } else {
            u.buffs.push(b);
        }
        u.invalidate_stats();
        Ok(())
    }

    fn indefinite_buff(&mut self, i: usize, key: &str, mods: Value, persist: bool) -> Result<()> {
        self.replace(i, key, f64::INFINITY, None, mods)?;
        let b = self.units[i]
            .buffs
            .iter_mut()
            .find(|b| b.key == key)
            .unwrap();
        b.duration = None;
        b.time_left = None;
        let details = b.details.as_mut().ok_or("missing persistence metadata")?;
        if persist {
            *details = buff_list::BuffDetails::persistent();
        }
        Ok(())
    }

    /// Persistent auras refresh in place. Only timer, sequence and source change on
    /// an identical refresh. Any other stat invalidation still forces a full rebuild.
    fn refresh_plain<'a>(
        &mut self,
        i: usize,
        key: &str,
        duration: f64,
        source: Option<EntityId>,
        mods: impl Into<buff_list::PlainMods<'a>>,
    ) -> Result<()> {
        let u = &mut self.units[i];
        let seq = self
            .next_buff_seq
            .checked_add(1)
            .ok_or("buff sequence overflow")?;
        match u
            .buffs
            .refresh_plain(key, duration, source, seq, mods.into())
        {
            Ok(changed) => {
                self.next_buff_seq = seq;
                if changed {
                    u.invalidate_stats();
                } else {
                    u.refresh_same_modifiers();
                }
            }
            Err(mods) => {
                self.replace(i, key, duration, source, mods)?;
                self.units[i]
                    .buffs
                    .iter_mut()
                    .find(|b| b.key == key)
                    .unwrap()
                    .plain = true;
            }
        }
        Ok(())
    }

    // Hooks consume a shared, mutable event value, in frozen registration/priority order.
    fn regen_amount(&mut self, source: EntityId, target: usize, mut amount: f64) -> Result<f64> {
        if let Some(list) = self.hooks.get_mut("bardRegen") {
            let mut i = 0;
            while i < list.len() {
                let h = &list[i];
                match &h.rule {
                    Rule::ScaleMarked { key, factor } => {
                        if h.owner == Some(source)
                            && self.units[target].buffs.iter().any(|b| &b.key == key)
                        {
                            amount *= factor;
                        }
                    }
                    r => return Err(format!("hooks.bardRegen[{i}] {r:?}")),
                }
                if h.once {
                    list.remove(i);
                } else {
                    i += 1;
                }
            }
            if list.is_empty() {
                self.hooks.remove("bardRegen");
            }
        }
        Ok(amount)
    }

    /// Resume a frozen diagnostic observation taken immediately on callback entry.
    pub fn callback_boundary(&mut self, seq: u64) -> Result<()> {
        let i = self
            .timers
            .iter()
            .position(|t| t.seq == seq)
            .ok_or_else(|| format!("missing scheduled callback {seq}"))?;
        if self.timers[i].due > self.time + EPS {
            return Err(format!("callback {seq} is not due"));
        }
        self.dispatch_timer(i)
    }

    fn dispatch_timer(&mut self, timer: usize) -> Result<()> {
        let t = &self.timers[timer];
        if let Rule::LieselPulses {
            ref hit,
            amount,
            ticks,
        } = t.rule
        {
            return self.liesel_pulse(timer, &hit.clone(), amount, ticks);
        }
        if let Rule::Herbalist { multiplier } = t.rule {
            let i = self.lookup(t.owner.ok_or("missing herbalist")?)?;
            return self.herbalist_aura(i, multiplier);
        }
        if let Rule::DocRecovery {
            ref pid,
            base,
            per,
            element,
        } = t.rule
        {
            let ratio = base + per * self.effective_layers(pid, "docShip")?;
            let members = t
                .members
                .as_ref()
                .ok_or("missing Doc coverage members")?
                .clone();
            return self.doc_recovery(&pid.clone(), &members, ratio, element);
        }
        if matches!(t.rule, Rule::Glove { .. }) {
            return self.glove_tick(timer);
        }
        if let Rule::EmberRebirth { revive } = t.rule {
            let i = self.lookup(t.owner.ok_or("missing ember owner")?)?;
            return self.ember_timer(i, revive);
        }
        if matches!(t.rule, Rule::Pollution { .. }) {
            return self.pollution_pulse(timer);
        }
        if matches!(&t.rule, Rule::Unknown { symbol } if symbol == obstacles::BREAK) {
            return self.break_blocking_crate(t.seq);
        }
        if let Rule::DeathReplacement {
            parent,
            key,
            count,
            pos,
            route,
        } = &t.rule
        {
            return self.split_children_at(
                self.lookup(*parent)?,
                &key.clone(),
                *count,
                Some(*pos),
                route.clone(),
            );
        }
        if let Rule::DeploymentTraining {
            deploy_seq,
            ref attribute,
            value,
        } = t.rule
        {
            let owner = self.lookup(t.owner.ok_or("missing training recipient")?)?;
            if self.units[owner].active() && self.units[owner].deploy_seq == deploy_seq {
                let id = self.units[owner].id;
                return match attribute.as_str() {
                    "resist" => self
                        .enemy_status_with_value(
                            Some(owner),
                            owner,
                            "resist",
                            f64::INFINITY,
                            false,
                            statuses::StatusPayload::Strength(value),
                        )
                        .map(|_| ()),
                    "atk" | "aspd" => {
                        let key = format!("talent:huang:{attribute}");
                        let mods = if attribute == "atk" {
                            json!({"atkPct":value})
                        } else {
                            json!({"aspd":value})
                        };
                        self.indefinite_buff(owner, &key, mods, false)?;
                        self.units[owner]
                            .buffs
                            .iter_mut()
                            .find(|b| b.key == key)
                            .unwrap()
                            .details
                            .as_mut()
                            .unwrap()["tags"] = json!(["talent"]);
                        Ok(())
                    }
                    other => Err(format!("unknown deployment training on {id}: {other}")),
                };
            }
            return Ok(());
        }
        if let Rule::SandAuraPulse(ref pulse) = t.rule {
            return self.sand_aura_pulse(pulse.clone());
        }
        if let Rule::SporePulse(cloud) = t.rule {
            return self.spore_pulse(timer, cloud);
        }
        if let Rule::AlchemyExpire(zone) = t.rule {
            return self.expire_alchemy(timer, zone);
        }
        if let Rule::AlchemyPulse(zone) = t.rule {
            return self.alchemy_pulse(timer, zone);
        }
        if let Rule::Aftershock { source, center } = t.rule {
            return self.aftershock(source, center);
        }
        if let Rule::LightningBall(ball) = t.rule {
            return self.ball_timer(timer, ball);
        }
        if let Rule::SpiritPulse(spirit) = t.rule {
            return self.spirit_pulse(timer, spirit);
        }
        if let Rule::SwallowGround { aspd } = t.rule {
            let i = self.lookup(t.owner.ok_or("missing ground speed owner")?)?;
            return self.swallow_ground(i, aspd);
        }
        if let Rule::BlockingProtect { resistance } = t.rule {
            let i = self.lookup(t.owner.ok_or("missing blocking protection owner")?)?;
            let u = &self.units[i];
            if resistance > 0.0
                && u.active()
                && !u.removed
                && !u.hidden
                && !u.act().blocking.is_empty()
            {
                self.hold_protect(i, resistance, 0.2)?;
            }
            return Ok(());
        }
        if let Rule::RangerCount {
            radius,
            minimum,
            resistance,
        } = t.rule
        {
            let owner = self.lookup(t.owner.ok_or("missing ranger observer")?)?;
            return self.ranger_count(owner, radius, minimum, resistance);
        }
        if let Rule::StoredChargeRegen { ref key, sp } = t.rule {
            let i = self.lookup(t.owner.ok_or("missing charged SP recovery owner")?)?;
            let key = key.clone();
            let u = &self.units[i];
            if !u.active() {
                return Ok(());
            }
            let charged = u.skill.as_ref().is_some_and(|sk| {
                sk["charges"].as_f64().is_some_and(|n| n >= 1.0)
                    && (sk["active"] != true || sk["kind"] == "passive")
            });
            if charged {
                let mods = json!({"spRecoveryFlat":sp});
                if !u.buffs.iter().any(|b| b.key == key && b.mods == mods) {
                    self.indefinite_buff(i, &key, mods, false)?;
                }
            } else {
                self.remove_layer_buff(i, &key)?;
            }
            return Ok(());
        }
        if let Rule::ArcaneReveal { ref members } = t.rule {
            return self.arcane_reveal(&members.clone());
        }
        if let Rule::TeamPulse {
            ref key,
            ref mods,
            duration,
            idle,
        } = t.rule
        {
            let i = self.lookup(t.owner.ok_or("missing team aura source")?)?;
            if !self.units[i].active()
                || self.units[i].removed
                || (idle
                    && self.units[i]
                        .skill
                        .as_ref()
                        .is_some_and(|sk| sk["active"] == true))
            {
                return Ok(());
            }
            return self.team_pulse(i, &key.clone(), duration, mods.clone());
        }
        if let Rule::LonePulse {
            ref key,
            ref mods,
            duration,
            ref grid,
        } = t.rule
        {
            let i = self.lookup(t.owner.ok_or("missing lone aura source")?)?;
            let u = &self.units[i];
            if !u.active() || u.removed || u.hidden {
                return Ok(());
            }
            let cells: Vec<_> = grid
                .iter()
                .filter_map(|[dr, dc]| {
                    let r = u.tile[0] + dr;
                    let c = u.tile[1] + dc;
                    ((0..19).contains(&r) && (0..21).contains(&c)).then_some(r * 21 + c)
                })
                .collect();
            for id in &self.enemies {
                let e = &self.units[self.lookup(*id)?];
                if e.alive && !e.hidden && e.body_overlaps(&self.spawn_config.defs, &cells)? {
                    return Ok(());
                }
            }
            return self.refresh_plain(i, &key.clone(), duration, None, &mods.clone());
        }
        if let Rule::DeferredRider {
            target,
            ref damage,
            amount,
        } = t.rule
        {
            let i = self.lookup(t.owner.ok_or("missing deferred rider owner")?)?;
            let j = self.lookup(target)?;
            if self.units[j].alive && !self.units[j].removed {
                let ty = match damage.as_str() {
                    "arts" => "arts",
                    "true" => "true",
                    _ => return Err("invalid deferred rider damage".into()),
                };
                return self.hit_damage(
                    i,
                    j,
                    ty,
                    amount,
                    strike::HitOrigin::Addition,
                    &mut |_, _, _| Ok(()),
                );
            }
            return Ok(());
        }
        if let Rule::RaidPoll { ref rows } = t.rule {
            return self.raid_poll(&rows.clone());
        }
        if let Rule::YanBurstRecovery {
            ref layers,
            base,
            per,
            cap,
        } = t.rule
        {
            let mut rate = base + per * self.deploy_bond_layers(layers, "yanShip")?;
            if cap != 0.0 {
                rate = rate.min(cap);
            }
            if rate > 0.0 {
                for id in &self.enemies {
                    let e = &mut self.units[self.index[id]];
                    if !e.alive {
                        continue;
                    }
                    for b in e.buffs.iter_mut() {
                        if b.flags["burstLock"] == true
                            && let Some(left) = &mut b.time_left
                        {
                            *left -= 0.5 * rate;
                        }
                    }
                }
            }
            return Ok(());
        }
        if let Rule::BlockedPulse { burn, arts } = t.rule {
            let i = self.lookup(t.owner.ok_or("missing blocked pulse owner")?)?;
            return self.blocked_pulse(i, burn, arts);
        }
        if let Rule::CityRest {
            count,
            hp,
            element,
            interval,
            shared,
        } = t.rule
        {
            let i = self.lookup(t.owner.ok_or("missing city aura owner")?)?;
            return self.city_rest(i, count, hp, element, interval, shared);
        }
        if let Rule::AshAura { hp, resist, active } = t.rule {
            let i = self.lookup(t.owner.ok_or("missing ash aura caster")?)?;
            return self.ash_aura(i, hp, resist, active);
        }
        if let Rule::AirborneAura {
            ref key,
            resist,
            block,
        } = t.rule
        {
            let i = self.lookup(t.owner.ok_or("missing airborne aura source")?)?;
            return self.airborne_aura(i, &key.clone(), resist, block);
        }
        if let Rule::BurnTiles {
            interval,
            duration,
            slow,
        } = t.rule
        {
            let i = self.lookup(t.owner.ok_or("missing burn tile source")?)?;
            return self.burn_tiles(i, interval, duration, slow);
        }
        if let Rule::AbyssalAura { aspd } = t.rule {
            let owner = self.lookup(t.owner.ok_or("missing Abyssal Hunter aura source")?)?;
            let members = t
                .members
                .clone()
                .ok_or("missing Abyssal Hunter membership")?;
            return self.allied_aura(
                owner,
                coverage::AlliedAura {
                    key: "cuttle:abyss",
                    members: Some(&members),
                    professions: &[],
                    grid: None,
                    skill: None,
                    mods: &json!({"aspd":aspd}),
                    strength: aspd,
                    interval: t.interval,
                },
            );
        }
        if let Rule::ProfessionAura {
            ref key,
            ref profession,
            ref mods,
            strength,
            interval,
        } = t.rule
        {
            let owner = self.lookup(t.owner.ok_or("missing profession aura source")?)?;
            return self.allied_aura(
                owner,
                coverage::AlliedAura {
                    key: &key.clone(),
                    members: None,
                    professions: std::slice::from_ref(&profession.clone()),
                    grid: None,
                    skill: None,
                    mods: &mods.clone(),
                    strength,
                    interval,
                },
            );
        }
        if let Rule::GridAura {
            ref key,
            ref grid,
            ref professions,
            ref skill,
            ref mods,
            strength,
            interval,
        } = t.rule
        {
            let owner = self.lookup(t.owner.ok_or("missing aura owner")?)?;
            return self.allied_aura(
                owner,
                coverage::AlliedAura {
                    key: &key.clone(),
                    members: None,
                    professions: &professions.clone(),
                    grid: Some(&grid.clone()),
                    skill: skill.clone().as_deref(),
                    mods: &mods.clone(),
                    strength,
                    interval,
                },
            );
        }
        if let Rule::BossMirror {
            source,
            ref key,
            ref route,
        } = t.rule
        {
            return self.spawn_boss_mirror(source, key.clone(), route.clone());
        }
        if matches!(t.rule, Rule::PackMarks { .. }) {
            return self.refresh_pack_marks(timer);
        }
        if let Rule::StreetDodge {
            deploy_seq,
            ref key,
            prob,
            dec,
            steps,
            limit,
        } = t.rule
        {
            let i = self.lookup(t.owner.ok_or("missing street dodge owner")?)?;
            if !self.units[i].alive || self.units[i].deploy_seq != deploy_seq {
                self.timers[timer].cancelled = true;
                return Ok(());
            }
            let key = key.clone();
            let next = (prob - dec).abs();
            self.apply_street_dodge(i, &key, next)?;
            if let Rule::StreetDodge { prob, steps: n, .. } = &mut self.timers[timer].rule {
                *prob = next;
                *n = steps + 1;
            }
            if steps + 1 >= limit {
                self.timers[timer].cancelled = true;
            }
            return Ok(());
        }
        if let Rule::Valor {
            ratio,
            scale,
            protect,
            hold,
        } = t.rule
        {
            let i = self.lookup(t.owner.ok_or("missing valor owner")?)?;
            return self.update_valor(i, ratio, scale, protect, hold);
        }
        if let Rule::WolfGrowth {
            deploy_seq,
            capacity,
            per_block,
        } = t.rule
        {
            let i = self.lookup(t.owner.ok_or("missing wolf timer owner")?)?;
            if !self.units[i].alive || self.units[i].deploy_seq != deploy_seq {
                self.timers[timer].cancelled = true;
            } else {
                let n = self.units[i].extras.as_ref().unwrap()["memory"]["shadows"]
                    .as_u64()
                    .unwrap_or(0);
                if n < u64::from(capacity) {
                    self.wolf_shadows(i, n + 1, per_block, true)?;
                }
            }
            return Ok(());
        }
        if matches!(t.rule, Rule::PassiveAnimationEnd) {
            let id = t.owner.ok_or("passive timer without owner")?;
            if self.units[self.lookup(id)?].alive {
                self.event(json!(["skill", id, 0]));
            }
            return Ok(());
        }
        if let Rule::LibratorTick { maximum, period } = t.rule {
            let i = self.lookup(t.owner.ok_or("missing librator timer owner")?)?;
            if self.units[i].active() && !self.units[i].skill_active {
                let extra = self.units[i]
                    .extras
                    .as_mut()
                    .ok_or("missing librator stats")?;
                let ramp = extra["trait"]["ramp"]
                    .as_f64()
                    .ok_or("missing librator ramp")?;
                let next = (ramp + maximum / period).min(maximum);
                extra["trait"]["ramp"] = json!(next);
                self.indefinite_buff(i, "trait:libratorRamp", json!({"atkPct":next}), false)?;
            }
            return Ok(());
        }
        if matches!(t.rule, Rule::LemShell { .. } | Rule::LemFire { .. }) {
            return self.bombard_timer(timer);
        }
        if let Rule::LayerRefresh { scope, key } = &t.rule {
            return self.refresh_layers(&scope.clone(), &key.clone());
        }
        if let Rule::Extradition { deploy_seq, atk } = t.rule {
            let id = t
                .owner
                .ok_or("extradition requires the deployed operator")?;
            let i = self.lookup(id)?;
            let u = &self.units[i];
            if !u.active() || u.removed || u.hidden || u.deploy_seq != deploy_seq {
                return Ok(());
            }
            let [x, y] = u.position;
            if atk != 0.0 {
                self.indefinite_buff(i, "lemuen:extradition", json!({"atkPct":atk}), false)?;
            }
            self.event(json!(["fx","talent",js_round(x*100.0)/100.0,js_round(y*100.0)/100.0,{"id":id,"name":"extradition"}]));
            return Ok(());
        }
        if let Rule::Unknown { symbol } = &t.rule {
            if symbol == skillful::POLL && t.owner.is_none() && t.interval == skillful::INTERVAL {
                return self.refresh_skillful(None);
            }
            if symbol == tier_one::LETO_TICK {
                return self.leto_tick(t.owner.ok_or("missing Leto aura owner")?);
            }
            if symbol == tier_one::QUERCUS_TICK {
                return self.quercus_tick(t.owner.ok_or("missing Quercus aura owner")?);
            }
            if symbol == "36d92ccc053010a8d958a2fca5c3c781d78c83f6bea0cdebe463507440c60303" {
                return self.wanted_timer();
            }
            if symbol == demetr::TIMER {
                return self.demetr_caps();
            }
            return Err(format!("unmapped callback {symbol}"));
        }
        if matches!(t.rule, Rule::ColdWind { .. })
            && let Rule::ColdWind {
                player,
                owner_only,
                base,
                per,
                bond,
                temporary,
                no_stack,
                center,
                cancelled,
                ..
            } = t.rule.clone()
        {
            if cancelled || self.lifecycle.as_ref().unwrap()["finished"] == true {
                return Ok(());
            }
            let first = if let Rule::ColdWind { first_period, .. } = t.rule {
                first_period
            } else {
                None
            };
            let layers = if no_stack {
                0.0
            } else {
                self.players
                    .iter()
                    .find(|p| Some(&p.id) == player.as_ref())
                    .and_then(|p| p.counters.as_ref())
                    .and_then(|c| c["bonds"][bond.as_deref().unwrap_or("")]["layers"].as_f64())
                    .unwrap_or(0.0)
                    .max(0.0)
                    + temporary
            };
            let duration = base + per * layers;
            if duration > 0.0 {
                let mut n = 0;
                for k in 0..self.enemies.len() {
                    let j = self.lookup(self.enemies[k])?;
                    let e = &self.units[j];
                    if e.alive
                        && !e.hidden
                        && !(owner_only && player.is_some() && e.owner != player)
                        && self.enemy_status(None, j, "cold", duration, false)?
                    {
                        n += 1
                    }
                }
                if let Rule::ColdWind { gusts, .. } = &mut self.timers[timer].rule {
                    *gusts += 1;
                }
                self.event(json!(["fx","coldWind",js_round(center[0]*100.0)/100.0,js_round(center[1]*100.0)/100.0,{"playerId":player,"n":n,"duration":duration}]));
            }
            if let Some(iv) = first {
                let interval = iv.max(self.dt);
                let mut rule = self.timers[timer].rule.clone();
                if let Rule::ColdWind { first_period, .. } = &mut rule {
                    *first_period = None
                }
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
                    owner: None,
                    seq,
                    due: self.time + interval,
                    count: Some(0),
                    interval,
                    cancelled: false,
                    rule,
                });
            }
            return Ok(());
        }
        let id = t.owner.ok_or("missing timer owner")?;
        let src = self.lookup(id)?;
        match t.rule.clone() {
            Rule::RadiusMark(spec) => self.radius_mark(src, &spec)?,
            Rule::SelfLoss { ratio } => self.self_loss(src, ratio)?,
            Rule::EnemyAura(spec) => self.enemy_aura(timer, src, &spec)?,
            Rule::FactionAura(spec) => self.faction_aura(src, &spec)?,
            Rule::RangeRegen { duration } => {
                if !self.units[src].active() || self.units[src].hidden {
                    return Ok(());
                }
                let amount = self.units[src].attack()? * self.units[src].aura_ratio;
                let key = format!("trait:bard:{id}");
                // Freeze membership before the first modifier is applied.
                let mut targets = Vec::new();
                for &target in &self.allies {
                    let i = self.lookup(target)?;
                    let u = &self.units[i];
                    if !u.active()
                        || u.hidden
                        || u.kind == "device"
                        || !self.units[src]
                            .range
                            .contains(&(u.tile[0] * 21 + u.tile[1]))
                    {
                        continue;
                    }
                    if i != src {
                        self.units[i].read_stats()?;
                        if self.units[i].flag("isolated") {
                            continue;
                        }
                    }
                    targets.push(i);
                }
                if amount > 0.0 {
                    for i in targets {
                        let value = self.regen_amount(id, i, amount)?;
                        if value > 0.0 {
                            self.refresh_plain(i, &key, duration, Some(id), ("hpRegen", value))?;
                        }
                    }
                }
            }
            r => return Err(format!("invalid timer rule {r:?}")),
        }
        Ok(())
    }

    pub fn audit_pool_tick(
        mut self,
        observe: impl FnMut(&str, Option<u64>, &Self) -> Result<()>,
    ) -> Result<()> {
        self.audit_pool_hit = true;
        self.advance_in_place(observe)
    }

    pub fn advance(
        mut self,
        observe: impl FnMut(&str, Option<u64>, &Self) -> Result<()>,
    ) -> Result<()> {
        self.advance_in_place(observe)
    }

    /// Run from a single import. Export each successful frame after the consumer's event drain.
    pub fn progress(&self) -> (u32, u32, bool) {
        (
            self.tick,
            self.rng,
            self.lifecycle
                .as_ref()
                .is_some_and(|l| l["finished"] == true),
        )
    }
    /// Execute one prepared field in-process, exporting only its natural settlement.
    pub fn run_battle(mut self) -> Result<Vec<u8>> {
        self.advance_to_settlement()?;
        self.terminal_receipt()
    }

    pub(crate) fn run_battle_value(mut self) -> Result<Value> {
        self.advance_to_settlement()?;
        self.terminal_value()
    }

    fn advance_to_settlement(&mut self) -> Result<()> {
        self.run_frames(None, |s| s.advance_in_place(|_, _, _| Ok(())), |_| Ok(()))
    }

    #[cfg(feature = "profile-field")]
    pub fn timed_battle(mut self) -> Result<(Vec<u8>, u64, u64)> {
        let start = std::time::Instant::now();
        self.advance_to_settlement()?;
        let terminal = std::time::Instant::now();
        let receipt = self.terminal_receipt()?;
        Ok((
            receipt,
            terminal.duration_since(start).as_nanos() as u64,
            terminal.elapsed().as_nanos() as u64,
        ))
    }

    fn terminal_receipt(self) -> Result<Vec<u8>> {
        serde_json::to_vec(&self.terminal_value()?).map_err(|e| e.to_string())
    }

    fn terminal_value(mut self) -> Result<Value> {
        let result =
            self.lifecycle.as_mut().ok_or("missing lifecycle")?["settlement"]["result"].take();
        if !result.is_object() {
            return Err("missing terminal battle result".into());
        }
        fn wire_value(v: &mut Value) {
            match v {
                Value::Object(o) => {
                    o.retain(|_, x| {
                        !x.is_object() || x.get("$undefined") != Some(&Value::Bool(true))
                    });
                    for val in o.values_mut() {
                        wire_value(val)
                    }
                }
                Value::Array(a) => {
                    for val in a {
                        if val.get("$undefined") == Some(&Value::Bool(true)) {
                            *val = Value::Null
                        } else {
                            wire_value(val)
                        }
                    }
                }
                _ => {}
            }
        }
        let mut receipt = json!({"ticks":self.tick,"rng":self.rng});
        receipt["result"] = result;
        wire_value(&mut receipt);
        Ok(receipt)
    }

    pub fn rollout(
        mut self,
        count: Option<u32>,
        report: impl FnMut(&Self) -> Result<()>,
    ) -> Result<()> {
        self.run_frames(
            count,
            |s| {
                let mut last = (String::from("input"), None);
                s.advance_in_place(|at, seq, _| {
                    last.0.clear();
                    last.0.push_str(at);
                    last.1 = seq;
                    Ok(())
                })
                .map_err(|e| format!("after {} {:?}: {e}", last.0, last.1))
            },
            report,
        )
    }

    /// Diagnostic time per top-level phase. The settlement-only entry never reads a timer.
    pub fn profile_battle(mut self) -> Result<Value> {
        use std::time::Instant;
        let mut nanos = BTreeMap::<String, u64>::new();
        self.run_frames(
            None,
            |s| {
                let mut last = Instant::now();
                s.advance_in_place(|at, seq, _| {
                    if seq.is_none()
                        && matches!(
                            at,
                            "start"
                                | "scheduled"
                                | "spawns"
                                | "dp"
                                | "buffs"
                                | "attackCommit"
                                | "enemies"
                                | "enemyIndex"
                                | "allies"
                                | "rate"
                                | "projectiles"
                                | "redeploy"
                                | "boss"
                                | "tickHook"
                                | "endCheck"
                        )
                    {
                        let now = Instant::now();
                        let ns = (now - last).as_nanos() as u64;
                        if let Some(total) = nanos.get_mut(at) {
                            *total += ns;
                        } else {
                            nanos.insert(at.to_string(), ns);
                        }
                        last = now;
                    }
                    Ok(())
                })
            },
            |_| Ok(()),
        )?;
        Ok(json!({"ticks": self.tick, "rng": self.rng, "phaseNanoseconds": nanos}))
    }

    fn run_frames(
        &mut self,
        count: Option<u32>,
        mut step: impl FnMut(&mut Self) -> Result<()>,
        mut report: impl FnMut(&Self) -> Result<()>,
    ) -> Result<()> {
        let life = self.lifecycle.as_ref().ok_or("missing lifecycle state")?;
        if (life["started"] != true && (self.tick != 0 || self.opening.is_none()))
            || life["finished"] != false
        {
            return Err("rollout requires a live checkpoint".into());
        }
        let every = life["drainEvery"]
            .as_u64()
            .and_then(|n| u32::try_from(n).ok())
            .filter(|&n| n > 0)
            .ok_or("missing event drain cadence")?;
        let mut completed = 0;
        while count.is_none_or(|n| completed < n)
            && self.lifecycle.as_ref().unwrap()["finished"] == false
        {
            let start = self.tick;
            step(self).map_err(|e| format!("tick {start}: {e}"))?;
            if self.tick != start + 1 {
                return Err("tick did not advance".into());
            }
            if self.tick.is_multiple_of(every)
                || self.lifecycle.as_ref().unwrap()["finished"] == true
            {
                self.events.clear();
            }
            report(self)?;
            completed += 1;
        }
        Ok(())
    }

    fn advance_in_place(
        &mut self,
        mut observe: impl FnMut(&str, Option<u64>, &Self) -> Result<()>,
    ) -> Result<()> {
        if self
            .lifecycle
            .as_ref()
            .is_some_and(|l| l["started"] == false)
        {
            self.start_field(&mut observe)?;
        }
        let now = self.time + EPS;
        let mut due: Vec<usize> = (0..self.timers.len())
            .filter(|&i| {
                let t = &self.timers[i];
                !t.cancelled && t.due <= now
            })
            .collect();
        due.sort_by(|&a, &b| {
            let (a, b) = (&self.timers[a], &self.timers[b]);
            a.due.total_cmp(&b.due).then(a.seq.cmp(&b.seq))
        });
        for i in due {
            for _ in 0..8 {
                let t = &mut self.timers[i];
                if t.cancelled || t.due > now {
                    break;
                }
                let seq = t.seq;
                let owner = t.owner;
                if let Some(n) = &mut t.count {
                    *n = n.checked_add(1).ok_or("timer count overflow")?;
                } else {
                    t.cancelled = true;
                }
                observe("enter", Some(seq), self)?;
                self.dispatch_timer(i)
                    .map_err(|e| format!("scheduled[{seq}] owner={owner:?}: {e}"))?;
                observe("return", Some(seq), self)?;
                self.timers[i].due += self.timers[i].interval;
            }
            let t = &mut self.timers[i];
            if t.interval > 0.0 && t.due <= now {
                t.due = self.time + t.interval;
            }
        }
        self.timers.retain(|t| !t.cancelled);
        observe("scheduled", None, self)?;
        while self.pending.first().is_some_and(|p| p.at <= now) {
            let pending = self.pending.remove(0);
            let id = self.spawn(pending)?;
            observe("spawnAllocated", Some(id.into()), self)?;
            if self.hooks.contains_key("deploy") {
                self.deploy_enemy(id)?;
                observe("deploy", Some(id.into()), self)?;
            }
            if self.hooks.contains_key("enemySpawn") {
                self.install_enemy(id)?;
                observe("enemySpawn", Some(id.into()), self)?;
            }
        }
        observe("spawns", None, self)?;
        for p in &mut self.players {
            p.dp = (p.dp + self.dp_per_sec * self.dt).min(self.dp_max);
        }
        observe("dp", None, self)?;
        self.update_buffs()?;
        observe("buffs", None, self)?;
        self.note_attack_commit()?;
        observe("attackCommit", None, self)?;
        if self.format < 5 {
            return Err("enemies: format 4 lacks action and board state".into());
        }
        self.enemy_phase(&mut observe)?;
        observe("enemies", None, self)?;
        self.rebuild_enemy_index()?;
        observe("enemyIndex", None, self)?;
        self.ally_phase(&mut observe)?;
        observe("allies", None, self)?;
        self.post_actions(&mut observe)
    }

    fn note_attack_commit(&mut self) -> Result<()> {
        self.attack_commit = None;
        for n in 0..self.allies.len() {
            let id = self.allies[n];
            let i = self.index[&id];
            let u = &mut self.units[i];
            if !u.active() || u.hidden {
                continue;
            }
            u.read_stats()?;
            let Some(profile) = &u.attack_profile else {
                continue;
            };
            if u.attack_cd > self.dt + EPS || (u.attack_cd <= 0.0 && u.had_target == Some(false)) {
                continue;
            }
            let mut disabled = false;
            for buff in u.buffs.iter() {
                for k in ["stun", "freeze", "sleep", "levitate", "exile", "disarm"] {
                    match &buff.flags[k] {
                        Value::Null | Value::Bool(false) => {}
                        Value::Bool(true) => disabled = true,
                        _ => return Err(format!("attackCommit entity {id}: non-boolean flag {k}")),
                    }
                }
            }
            if disabled || profile.reselects_or_skips() {
                continue;
            }
            let predicate = match profile.overrides.get("canAttack") {
                Some(value) => value.as_str(),
                None => profile.can_attack.as_deref(),
            };
            match predicate {
                Some(indigo::CAN_ATTACK) => {
                    if !self.indigo_can_attack(i)? {
                        continue;
                    }
                }
                Some(symbol) if !u.can_attack_using(symbol)? => continue,
                _ => {}
            }
            if self.format < 5 {
                return Err(format!("attackCommit entity {id}: missing targeting state"));
            }
            let targets = self.select_targets(i)?;
            if !targets.is_empty() {
                self.attack_commit
                    .get_or_insert_with(Vec::new)
                    .push((id, targets));
            }
        }
        Ok(())
    }

    fn event(&mut self, e: Value) {
        if self.record_events {
            self.events.push(e);
            if self.events.len() > 50000 {
                self.events.drain(..self.events.len() - 25000);
            }
        }
    }

    fn regenerate(&mut self, i: usize) -> Result<()> {
        let u = &mut self.units[i];
        if !u.active() || u.boss_pool {
            return Ok(());
        }
        u.read_stats()?;
        let max = u.cached_max.ok_or("missing cached max HP")?;
        if u.hp >= max {
            return Ok(());
        }
        let rate = u.stored_regen().unwrap_or_else(|| {
            u.base["hpRecoveryPerSec"].as_f64().unwrap_or(0.0)
                + u.add("hpRegen")
                + u.add("hpRegenRatio") * max
        });
        if rate <= 0.0 {
            return Ok(());
        }
        let gain = u.regen_acc.unwrap_or(0.0) + rate * self.dt;
        u.regen_acc = Some(gain);
        if gain < 1.0 && u.hp + gain < max {
            return Ok(());
        }
        if u.custom_heal_through {
            return Err(format!("units[{}].profile.healThrough", u.id));
        }
        if let Some(list) = self.hooks.get_mut("heal") {
            for h in list.iter() {
                // Touch's heal multiplier and SP gift reject regen. Papyrus's
                // shield also excludes self-targeted regeneration.
                let inactive_on_regen = matches!(&h.rule, Rule::Unknown { symbol } if matches!(symbol.as_str(),
                    tier_one::CHESTNUT_HEAL |
                    "0337f6c05850b240381ae72f03c78b8a796c058b196f36b1a5e649aa14ba4545"
                    | "9a1f8386f7127be7210c421256bbecb7bd926cd575d7f71a10bc6a60e79af51e"
                    | "fca31882b4f02d751542062096dbcaff28ae94792b07e2555a469759b6affee7"
                    | "b4eea2745549fc67a66e42cc46a8424b90cf305a3c204fe173f4806f8918ba91"
                    | "0548fe1ca5873ec1644a147f980fdb5d9231eff83942c45e7e0d4d8d2a2de190"));
                if !matches!(h.rule, Rule::ExceptRegen { .. } | Rule::HealTalent(_))
                    && !inactive_on_regen
                {
                    return Err(format!("hooks.heal owner={:?} {:?}", h.owner, h.rule));
                }
            }
            list.retain(|h| !h.once);
            if list.is_empty() {
                self.hooks.remove("heal");
            }
        }
        let actual = gain.min(max - u.hp).max(0.0);
        u.hp = max.min(u.hp + actual);
        u.heal += actual;
        if u.side == "ally"
            && let Some(p) = self
                .players
                .iter_mut()
                .find(|p| Some(&p.id) == u.owner.as_ref())
        {
            p.healing += actual;
        }
        if actual > 0.0 && !self.hooks.apply_hp_change(u)? {
            return Err(format!("hooks.hpChanged after regen of {}", u.id));
        }
        u.regen_acc = Some(0.0);
        Ok(())
    }

    pub fn buff_phase(mut self) -> Result<Self> {
        self.update_buffs()?;
        Ok(self)
    }

    fn advance_buff_expiry(&mut self, i: usize, j: usize) -> Result<bool> {
        let u = &mut self.units[i];
        if !u.buffs.elapse(j, self.dt) {
            return Ok(false);
        }
        let b = u.buffs.remove(j);
        u.invalidate_stats();
        let key = b.status.as_ref().unwrap_or(&b.key);
        let visible = (b.visible || b.status.is_some())
            && !u
                .buffs
                .iter()
                .any(|b| b.status.as_ref().unwrap_or(&b.key) == key);
        let id = u.id;
        if visible {
            self.event(json!(["status", id, key, 0]));
        }
        if b.on_expire.as_deref() == Some(demetr::EXPIRY) {
            self.demetr_recount(i)?;
            return Ok(true);
        }
        if b.on_expire.as_deref() == Some(caledo::ANGER_END) && b.key == "angerBurst" {
            self.end_enemy_anger(i, b.seq)?;
            return Ok(true);
        }
        if b.on_expire.as_deref() == Some(enemy_traits::RESET)
            && matches!(b.key.as_str(), "burnBurst" | "neuralBurst")
        {
            self.reset_element_gauges(i)?;
            return Ok(true);
        }
        if b.on_expire.as_deref() == Some(deploy_bonds::SIRACUSA_END) {
            self.units[i]
                .extras
                .as_mut()
                .ok_or("missing Siracusa memory")?["memory"]["siraStealthEnd"] = json!(self.time);
            return Ok(true);
        }
        if let Some(symbol) = b.on_expire
            && !(symbol == statuses::VALUED_EXPIRE
                && b.data.as_ref().is_some_and(|d| d["tail"].is_null()))
        {
            return Err(format!("units[{id}].buffs[{key}].onExpire {symbol}"));
        }
        Ok(true)
    }
    fn update_buffs(&mut self) -> Result<()> {
        for i in 0..self.units.len() {
            if !self.units[i].alive || self.units[i].removed {
                continue;
            }
            if self.units[i].buffs.iter().any(|b| b.on_tick.is_some()) {
                // A callback can kill the unit, remove an earlier buff, or add a new
                // one. Only objects present at the beginning of this unit's pass run.
                let seqs: Vec<_> = self.units[i].buffs.iter().map(|b| b.seq).collect();
                for seq in seqs {
                    if !self.units[i].alive {
                        break;
                    }
                    let Some(j) = self.units[i].buffs.iter().position(|b| b.seq == seq) else {
                        continue;
                    };
                    let b = &mut self.units[i].buffs[j];
                    if let Some(symbol) = &b.on_tick {
                        let count = if b.interval > 0.0 {
                            b.acc += self.dt;
                            let mut count = 0;
                            while b.acc >= b.interval - EPS && count < 8 {
                                b.acc -= b.interval;
                                count += 1;
                            }
                            count
                        } else {
                            1
                        };
                        if count > 0 {
                            if matches!(symbol.as_str(), varkis::DECAY | varkis::LIVE_DECAY) {
                                self.decay_barrier(i, seq)?;
                            } else if symbol == caledo::ANGER_TICK && b.key == "angerBurst" {
                                for _ in 0..count {
                                    self.enemy_anger_tick(i, seq)?;
                                }
                            } else if symbol == stage_terrain::INFECTION_TICK
                                && b.key == "terrain:infection"
                            {
                                for _ in 0..count {
                                    self.infection_tick(i)?;
                                }
                            } else if symbol == statuses::RESIST_DECAY {
                                for _ in 0..count {
                                    self.resist_decay(i)?;
                                }
                            } else if symbol == gravel::TICK && b.key == gravel::KEY {
                                self.decay_shadow(i, j, count)?;
                            } else if symbol == rosesa::TICK && b.key == "rosesa:dot" {
                                let data = b.data.as_ref().ok_or("missing ward debt")?;
                                let amount = data["per"].as_f64().ok_or("missing ward loss")?;
                                let source = data["credit"]
                                    .as_u64()
                                    .map(|v| self.lookup(v as EntityId))
                                    .transpose()?;
                                for _ in 0..count {
                                    self.direct_loss(i, amount, source)?;
                                }
                            } else if symbol == tier_one::BLEED_TICK {
                                let source = b.source.ok_or("missing bleed caster")?;
                                let scale = b
                                    .data
                                    .as_ref()
                                    .and_then(|d| d["scale"].as_f64())
                                    .ok_or("missing bleed scale")?;
                                for _ in 0..count {
                                    self.bleed_tick(source, i, scale)?;
                                }
                            } else if symbol == hit_rules::BLUE_POISON {
                                let source = b.source.ok_or("missing poison caster")?;
                                let amount = b
                                    .data
                                    .as_ref()
                                    .and_then(|v| v["dmg"].as_f64())
                                    .ok_or("missing poison amount")?;
                                let caster = self.lookup(source)?;
                                for _ in 0..count {
                                    if !self.units[i].alive || self.units[i].hp <= 0. {
                                        break;
                                    }
                                    self.hit_damage(
                                        caster,
                                        i,
                                        "arts",
                                        amount,
                                        strike::HitOrigin::Precomputed,
                                        &mut |_, _, _| Ok(()),
                                    )?;
                                }
                            } else if symbol == hit_rules::DRIZZLE {
                                let id = b.source.ok_or("missing drizzle caster")?;
                                let caster = self.lookup(id)?;
                                let damage = self
                                    .hooks
                                    .get("damaged")
                                    .and_then(|hooks| {
                                        hooks.iter().find_map(|h| {
                                            if h.owner == Some(id)
                                                && let Rule::AfterHit { effect } = &h.rule
                                                && effect["name"] == "texas_drizzle"
                                            {
                                                effect["damage"].as_f64()
                                            } else {
                                                None
                                            }
                                        })
                                    })
                                    .ok_or("missing registered drizzle damage")?;
                                for _ in 0..count {
                                    self.hit_damage(
                                        caster,
                                        i,
                                        "arts",
                                        damage,
                                        strike::HitOrigin::Periodic,
                                        &mut |_, _, _| Ok(()),
                                    )?;
                                }
                            } else if symbol == bosses::SURGE_TICK {
                                let owner =
                                    b.tick_owner.ok_or("surge callback lacks original caster")?;
                                for _ in 0..count {
                                    self.surge_tick(owner, i)?;
                                }
                            } else {
                                return Err(format!("unmapped periodic buff {symbol}"));
                            }
                        }
                    }
                    if let Some(j) = self.units[i].buffs.iter().position(|b| b.seq == seq) {
                        self.advance_buff_expiry(i, j)?;
                    }
                }
            } else {
                let mut j = 0;
                while j < self.units[i].buffs.len() {
                    if !self.advance_buff_expiry(i, j)? {
                        j += 1;
                    }
                }
            }
            self.regenerate(i)?;
        }
        Ok(())
    }
}
