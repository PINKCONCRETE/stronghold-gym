//! Ordinary direct attacks. A matching content hook must run or stop this frame.
use super::{DamageFilter, EPS, Field, Result, Rule, js_round};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

pub(super) fn no_enemy_callback(u: &super::Unit, name: &str) -> bool {
    u.enemy_ability.is_null()
        || u.enemy_ability["list"].as_array().is_some_and(|list| {
            list.iter()
                .all(|a| a[name].is_null() || (a["sil"] == true && u.flag("silence")))
        })
}

// Swimming cancels only damage carrying the deepsea or drown tag. Neither
// ordinary strikes nor sand, anger bursts and active Originium have those tags.
pub(super) fn no_non_water_hit_callback(u: &super::Unit) -> bool {
    u.side != "enemy"
        || no_enemy_callback(u, "hitIn")
        || u.enemy_ability["list"].as_array().is_some_and(|l| {
            l.iter()
                .all(|a| a["hitIn"].is_null() || a["hitIn"]["$callback"] == super::deepsea::HIT)
        })
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub(super) enum CombatGuard {
    MedicPriority,
    FatalOwner,
    EnemyVictim,
    EnemyKilledAbility,
    SummonKill,
    DeathWatch,
    Redeploy,
    LethaniaDeath,
    OperatorDeath,
    EnemySource,
    SourceOwner,
    CounsellorLine,
    FunnelTarget,
    AllyTarget,
    SourceBonds,
    Chalice,
    EnemyTargetAbility,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub(super) struct GarrisonKillRow {
    owner: u32,
    gid: String,
    mode: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    grid: Option<Value>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    exclude_self: Option<bool>,
    payload: bool,
    count: u64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    threshold: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    effect: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    bond: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    grant: Option<Value>,
}

const DUSK_FIRST_ATTACK: &str = "681aaa6bfecd055247cb33d22225e1143cf1e292ac6490224d74a81dbd756f78";

#[derive(Clone, Copy, PartialEq, Eq)]
pub(super) enum HitOrigin {
    Normal,
    SkillAttack,
    Splash,
    // Untagged ability damage is neither an attack nor an ADDITION.
    Ability,
    Counter,
    Addition,
    Precomputed,
    EnemyAbility,
    Periodic,
    Reflection,
    Element,
    Mark(bool),
    Unclassified,
}

pub(super) struct DamageKind<'a> {
    pub ty: &'a str,
    pub origin: HitOrigin,
}

impl HitOrigin {
    pub(super) fn is_ordinary(self) -> bool {
        matches!(self, Self::Normal | Self::SkillAttack | Self::Splash)
    }
    fn ignores_selection(self, source: &super::Unit, ty: &str) -> bool {
        // The pinned PollutedDie kit has just one ability. Its cloud sets
        // ignoreSelect even though the dead ground unit retains damage credit.
        // Ordinary attacks from the very same unit still miss airborne allies.
        self == Self::EnemyAbility
            && ty == "true"
            && source.enemy_ability["list"].as_array().is_some_and(|list| {
                matches!(list.as_slice(), [a] if a["death"]["$callback"] == super::enemy_zones::POLLUTED_DEATH)
            })
    }
    fn attack(self) -> Option<bool> {
        match self {
            Self::Normal | Self::SkillAttack | Self::Splash => Some(true),
            Self::Addition
            | Self::Ability
            | Self::Counter
            | Self::Precomputed
            | Self::EnemyAbility
            | Self::Periodic
            | Self::Reflection
            | Self::Element
            | Self::Mark(_) => Some(false),
            Self::Unclassified => None,
        }
    }
}

pub(super) struct HitModifiers {
    wards: Vec<super::rosesa::Ward>,
    multiplier: f64,
    scale: f64,
    penetration: f64,
    def_flat: f64,
    retyped: Option<&'static str>,
}

impl Field {
    fn dusk_first_target(&mut self, i: usize, j: usize) -> Result<()> {
        let [x, y] = self.units[j].position;
        let tile = [super::js_round(y) as i32, super::js_round(x) as i32];
        let id = self.units[i].id;
        self.units[i].extras.as_mut().unwrap()["memory"]["duskSummoned"] = json!(true);
        // An existing dragon on this tile is refreshed even on otherwise reserved ground.
        if self
            .allies
            .iter()
            .map(|id| &self.units[self.index[id]])
            .any(|u| {
                u.kind == "token"
                    && u.active()
                    && u.tile == tile
                    && u.extras.as_ref().is_some_and(|e| e["ownerUnit"] == id)
            })
        {
            return Err("Dusk owned token refresh on target tile".into());
        }
        if !self.spawn_config.contains(tile) {
            return Ok(());
        }
        let board = self.board.as_ref().ok_or("missing board for Dusk summon")?;
        let k = (tile[0] * 21 + tile[1]) as usize;
        let layer = board.layers[k];
        // grid.unblockable is set on ALL-pass terrain that rejects melee placement.
        if board.obstacles[k] != 0
            || layer & 64 == 0
            || layer & 2 != 0
            || self.occupied_by_other(tile, 0)?
        {
            return Ok(());
        }
        for id in &self.allies {
            let a = &self.units[self.lookup(*id)?];
            if !a.alive
                && !a.removed
                && matches!(a.kind.as_str(), "op" | "token")
                && a.rest_tile()? == tile
            {
                return Ok(());
            }
        }
        Err("Dusk dragon placement, relocation and expiry on free ground".into())
    }

    fn kill_hooks(&mut self, killer: Option<usize>, j: usize) -> Result<()> {
        let len = self.hooks.get("kill").map_or(0, Vec::len);
        for n in 0..len {
            let hook = &self.hooks["kill"][n];
            if !hook.once
                && matches!(
                    hook.rule,
                    Rule::CombatGuard {
                        guard: CombatGuard::EnemyKilledAbility
                    }
                )
                && self.units[j].enemy_ability["list"][0]["killed"]["$callback"]
                    == super::ember::KILLED
            {
                // A successful rebirth stops propagation before any kill-credit hook.
                if self.ember_knockout(j)? {
                    return Ok(());
                }
                continue;
            }
            if let Rule::KillTalent(rule) = &hook.rule {
                if hook.once {
                    return Err("one-shot kill talent".into());
                }
                if let Some(k) = killer {
                    let owner = self.lookup(hook.owner.ok_or("missing kill talent owner")?)?;
                    self.apply_kill_talent(owner, k, j, &rule.clone())?;
                }
                continue;
            }
            if !hook.once
                && matches!(&hook.rule, Rule::Unknown { symbol }
                if symbol == "777b3bd7df5abdb357239044dc644482b3e0cb7801bc2e64b457132840360a76")
            {
                if let Some(i) = killer
                    && hook.owner == Some(self.units[i].id)
                    && self.units[j].side == "enemy"
                {
                    let u = &self.units[i];
                    let base = u
                        .skill
                        .as_ref()
                        .map(|s| &s["endRules"]["baseProfile"])
                        .filter(|p| p.is_object())
                        .unwrap_or(&u.extras.as_ref().unwrap()["combat"]);
                    self.credit_dp(i, base["dpOnKill"].as_f64().unwrap_or(1.0), true);
                }
                continue;
            }
            if !hook.once
                && matches!(&hook.rule,Rule::Unknown{symbol} if symbol==super::injury_runtime::CREDIT_KILL)
            {
                if let Some(i) = killer
                    && hook.owner == Some(self.units[i].id)
                {
                    self.settle_carried_kill(i, j)?;
                }
                continue;
            }
            let Rule::GarrisonKill { rows } = &hook.rule else {
                if let Some(i) = killer {
                    if !hook.once
                        && let Rule::Unknown { symbol } = &hook.rule
                    {
                        let source = &self.units[i];
                        let victim = &self.units[j];
                        match symbol.as_str() {
                            // Texas and Penance only react to their own kills of enemies.
                            "f921975bb1f02938c0bd1dba47b7f22a463cf3b6845fa6e66134e53851b82f87"
                            | "33e1b7b6e835f2fdcc8b570ab7fc36619002af46cdba3c631b1e1c7b667264d0"
                                if hook.owner.is_some()
                                    && (hook.owner != Some(source.id)
                                        || victim.side != "enemy") =>
                            {
                                continue;
                            }
                            // The garrison dispatches only to instances keyed by this killer.
                            "bd933b0c980939eb61f48730af77a8d8c285ca10b6c6af313e74a7bc46c95361"
                                if self
                                    .lifecycle
                                    .as_ref()
                                    .and_then(|l| l["garrisonCaps"].as_array())
                                    .is_some_and(|rows| {
                                        rows.iter().all(|r| r["id"] != source.id)
                                    }) =>
                            {
                                continue;
                            }
                            _ => {}
                        }
                    }
                    self.strike_hook_slice("kill", i, j, n..n + 1)?;
                } else if hook.once
                    || !super::death::inactive_sourceless_kill(&hook.rule, &self.units[j])
                {
                    return Err(format!("sourceless kill[{n}]: {:?}", hook.rule));
                }
                continue;
            };
            if hook.once {
                return Err("one-shot garrison kill hook".into());
            }
            let mut rows = rows.clone();
            for row in &mut rows {
                let carrier = &self.units[self.lookup(row.owner)?];
                let t = &self.units[j];
                // Personal kill credit also applies to a projectile that lands
                // after its owner leaves. Range observers require a live holder.
                let personal = matches!(row.mode.as_str(), "killer" | "killer_or_ally");
                if row.payload || (!personal && (!carrier.active() || t.side != "enemy")) {
                    continue;
                }
                let in_range = match row.mode.as_str() {
                    "killer" | "killer_or_ally" => {
                        killer.is_some_and(|k| self.units[k].id == row.owner)
                            && (t.side == "enemy"
                                || (row.mode == "killer_or_ally"
                                    && t.side == "ally"
                                    && t.kind == "op"))
                    }
                    "global" => true,
                    "none" => false,
                    "grid" => {
                        let grid = row.grid.as_ref().ok_or("missing garrison range grid")?;
                        let mut keys = super::skill_windows::base_range(
                            carrier,
                            &json!({"grid":grid,"extraKeys":[]}),
                            0,
                        )?;
                        if row.exclude_self.unwrap_or(false) {
                            keys.retain(|&k| k != carrier.tile[0] * 21 + carrier.tile[1]);
                        }
                        t.body_overlaps(&self.spawn_config.defs, &keys)?
                    }
                    "unmapped"
                        if row.grant.as_ref().is_some_and(|g| {
                            g["bb"]["at_root"].as_f64() == Some(1.0)
                                && g["strings"]["range_id"].as_str().is_none_or(str::is_empty)
                        }) =>
                    {
                        t.body_overlaps(&self.spawn_config.defs, &carrier.range)?
                    }
                    "attack" => t.body_overlaps(&self.spawn_config.defs, &carrier.range)?,
                    _ => return Err(format!("garrison {} kill range {}", row.gid, row.mode)),
                };
                if !in_range {
                    continue;
                }
                row.count = row.count.checked_add(1).ok_or("kill counter overflow")?;
                if let Some(caps) = self.lifecycle.as_mut().unwrap().get_mut("garrisonCaps") {
                    let item = caps
                        .as_array_mut()
                        .ok_or("invalid garrison counters")?
                        .iter_mut()
                        .find(|v| v["id"] == row.owner && v["gid"] == row.gid)
                        .ok_or("missing garrison kill counter")?;
                    item["cnt"] = json!(row.count);
                }
                let threshold = row.threshold.ok_or("missing garrison kill threshold")?;
                if row.count as f64 % threshold != 0.0 {
                    continue;
                }
                if row.effect.as_deref() != Some("garrison_add_bond")
                    || row.bond.as_deref() != Some("bond_by_id")
                {
                    return Err(format!(
                        "garrison {} kill effect {:?} at count {}",
                        row.gid, row.effect, row.count
                    ));
                }
                if self.lifecycle.as_ref().ok_or("missing layer state")?["layerGains"] != false {
                    let grant = row
                        .grant
                        .as_ref()
                        .ok_or("missing kill-triggered layer registration")?;
                    if grant["strings"]["bond_add_type"] != "by_count"
                        || !grant["strings"]["conditionkey"].is_null()
                    {
                        return Err(format!("unsupported kill grant {}", row.gid));
                    }
                    self.grant_holder_layers(self.lookup(row.owner)?, grant, personal)?;
                }
            }
            self.hooks.get_mut("kill").unwrap()[n].rule = Rule::GarrisonKill { rows };
        }
        Ok(())
    }
    pub(super) fn strike_hooks(&mut self, name: &str, i: usize, j: usize) -> Result<HitModifiers> {
        self.strike_hook_slice(name, i, j, 0..usize::MAX)
    }

    pub(super) fn strike_hook_slice(
        &mut self,
        name: &str,
        i: usize,
        j: usize,
        range: std::ops::Range<usize>,
    ) -> Result<HitModifiers> {
        self.hit_context(name, i, j, range, HitOrigin::Unclassified, None)
    }

    fn hit_context(
        &mut self,
        name: &str,
        i: usize,
        j: usize,
        range: std::ops::Range<usize>,
        origin: HitOrigin,
        damage: Option<(&str, f64)>,
    ) -> Result<HitModifiers> {
        let attack = origin.attack();
        let mut ty = damage.map(|(ty, _)| ty);
        let mut retyped = None;
        let mut wards = Vec::new();
        let Some(hooks) = self.hooks.get(name) else {
            return Ok(HitModifiers {
                wards,
                multiplier: 1.0,
                scale: 1.0,
                penetration: 0.0,
                def_flat: 0.0,
                retyped,
            });
        };
        let mut multiplier = 1.0;
        let mut amount_scale = 1.0;
        let mut ignore = 0.0;
        let mut def_flat = 0.0;
        let count = hooks.len();
        for n in range.start..range.end.min(count) {
            let h = &self.hooks[name][n];
            if name == "hit"
                && !h.once
                && let Rule::SaltWard(ward) = h.rule
            {
                if matches!(ty, Some("phys" | "arts")) && self.ward_covers(h.owner, j)? {
                    multiplier *= ward.scale;
                    wards.push(ward);
                }
                continue;
            }
            if name == "hit"
                && !h.once
                && h.owner.is_none()
                && let Rule::AlchemyCoverage(zone) = h.rule
            {
                self.sync_alchemy(zone)?;
                continue;
            }
            // The band acts during hit at priority 5. Subsequent listeners see
            // the changed type. Garrison weakness acts later at damageCalculate.
            if let Rule::WeaknessDamage { members } = &h.rule
                && name == "hit"
                && !h.once
                && h.owner.is_none()
            {
                if self.units[j].side == "enemy" && members.contains(&self.units[i].id) {
                    let (_, raw) = damage.ok_or("missing hit amount for command weakness")?;
                    if matches!(ty, Some("phys" | "arts"))
                        && let Some(best) =
                            self.weakness_type(i, j, raw * amount_scale, ignore, def_flat)?
                    {
                        retyped = Some(best);
                        ty = retyped;
                    }
                }
                continue;
            }
            if name == "hit"
                && !h.once
                && h.owner.is_some()
                && matches!(&h.rule,Rule::Unknown{symbol} if symbol==super::drones::CLICK_HIT)
            {
                if h.owner == Some(self.units[i].id)
                    && self.units[i].skill_active
                    && attack.ok_or("missing Click attack identity")?
                {
                    let sk = self.units[i].skill.as_ref().ok_or("missing Click skill")?;
                    if sk["id"] == "skchr_cammou_2" {
                        let params = super::drones::click_stun_params(sk)?;
                        self.click_stun(i, j, params)?;
                    }
                }
                continue;
            }
            if name == "attack"
                && !h.once
                && matches!(&h.rule,Rule::Unknown{symbol} if symbol==super::injury_runtime::SETTLE_ATTACK)
            {
                if h.owner == Some(self.units[i].id) {
                    self.settle_carried_attack(i)?;
                }
                continue;
            }
            if let Rule::CommandShield {
                target,
                key,
                probability,
            } = &h.rule
            {
                if h.once || name != "attack" {
                    return Err("invalid command shield registration".into());
                }
                if self.units[i].id == *target && self.units[i].active() {
                    let (key, p) = (key.clone(), *probability);
                    if self.draw() < p {
                        self.add_command_shield(i, &key)?;
                    }
                }
                continue;
            }
            if name == "attack"
                && !h.once
                && matches!(&h.rule,Rule::Unknown{symbol} if symbol==DUSK_FIRST_ATTACK)
            {
                if h.owner == Some(self.units[i].id)
                    && self.units[i].extras.as_ref().unwrap()["memory"]["duskSummoned"] != true
                    && self.units[j].side == "enemy"
                {
                    self.dusk_first_target(i, j)?;
                }
                continue;
            }
            if matches!(h.rule, Rule::LogosLexicon { .. })
                && name == "attack"
                && !h.once
                && h.owner != Some(self.units[i].id)
            {
                continue;
            }
            if let Rule::MinosPeak { sources } = &h.rule {
                if name != "hit" || h.once {
                    return Err("invalid Minos talent subscription".into());
                }
                let source = &self.units[i];
                if source.kind == "op"
                    && source.nation.as_deref() == Some("minos")
                    && attack.ok_or("missing attack identity for Minos talent")?
                    && self.units[j].side == "enemy"
                {
                    let mut best = 0.;
                    for &(id, scale) in sources {
                        if scale > best && self.units[self.lookup(id)?].active() {
                            best = scale;
                        }
                    }
                    if best > 1. {
                        let mut ratio = |k: usize| -> Result<f64> {
                            self.units[k].read_stats()?;
                            let u = &self.units[k];
                            let max = u.cached_max.ok_or("missing max HP for Minos talent")?;
                            Ok(if max > 0. { u.hp / max } else { 0. })
                        };
                        if ratio(j)? <= ratio(i)? {
                            amount_scale *= best;
                        }
                    }
                }
                continue;
            }
            if let Rule::LieselBlast { minimum } = h.rule {
                if name != "beforeAttack" || h.once {
                    return Err("invalid Liesel registration".into());
                }
                if h.owner == Some(self.units[i].id) {
                    let rad = self.units[i].extras.as_ref().unwrap()["combat"]["splashRadius"]
                        .as_f64()
                        .filter(|r| *r != 0.0)
                        .unwrap_or(1.1);
                    let [x, y] = self.units[j].position;
                    let mut count = 0;
                    for &id in &self.enemies {
                        let e = &mut self.units[self.index[&id]];
                        if !e.alive
                            || e.hidden
                            || (e.position[0] - x).powi(2) + (e.position[1] - y).powi(2)
                                > rad * rad + super::EPS
                        {
                            continue;
                        }
                        e.read_stats()?;
                        if !e.flag("untargetable") && !e.stealthed() {
                            count += 1;
                        }
                    }
                    self.units[i].extras.as_mut().unwrap()["memory"]["lieselBoost"] =
                        json!(f64::from(count) >= minimum);
                }
                continue;
            }
            if let Rule::GuardedHit { guard, effect } = &h.rule {
                if name != "hit" || h.once {
                    return Err("invalid filtered hit registration".into());
                }
                let owner = self.lookup(h.owner.ok_or("missing hit owner")?)?;
                let effect = effect.clone();
                match guard.as_str() {
                    "liesel" => {
                        if i == owner
                            && self.units[owner].extras.as_ref().unwrap()["memory"]["lieselBoost"]
                                == true
                            && attack.ok_or("missing Liesel attack tags")?
                        {
                            multiplier *= effect["boost"]
                                .as_f64()
                                .ok_or("missing Liesel talent ratio")?;
                        }
                        continue;
                    }
                    "pianist" => {
                        if i != owner && j != owner {
                            continue;
                        }
                        if j == owner
                            && self.units[i].side == "enemy"
                            && self.units[i].alive
                            && effect["echo"]
                                .as_f64()
                                .ok_or("missing Pianist arts counter")?
                                > 0.0
                        {
                            return Err("Pianist echo needs incoming arts identity".into());
                        }
                        if effect["trait"]
                            .as_f64()
                            .ok_or("missing Pianist trait scale")?
                            > 0.0
                            && self.units[owner].skill_active
                            && ((i == owner && attack != Some(false))
                                || (j == owner && self.units[i].side == "enemy"))
                        {
                            return Err("Pianist active trait needs attack tags and amount".into());
                        }
                        continue;
                    }
                    "target" if owner != j => continue,
                    "target"
                        if effect["symbol"]
                            == "0f9ef48efb0252c4f6a5d7ae7b11076118122cd8238b157e5c4964803562b917" =>
                    {
                        if ty.ok_or("missing damage type for physical resistance")? == "phys" {
                            let target = &mut self.units[j];
                            target.read_stats()?;
                            let max = target
                                .cached_max
                                .ok_or("missing max HP for physical resistance")?;
                            let trait_bb = &target
                                .extras
                                .as_ref()
                                .ok_or("missing defender profile")?["combat"]["tb"];
                            let threshold = trait_bb["hp_ratio"].as_f64().unwrap_or(0.);
                            let reduction = trait_bb["damage_resistance"]
                                .as_f64()
                                .ok_or("missing physical resistance")?;
                            if max > 0. && target.hp / max > threshold {
                                multiplier *= 1. - reduction;
                            }
                        }
                        continue;
                    }
                    "source" if owner != i || self.units[j].side != "enemy" => continue,
                    "source" if effect["symbol"] == super::tier_one::METEORITE_HIT => {
                        if attack.ok_or("missing Meteorite attack identity")? {
                            amount_scale *= self.meteorite_scale(i)?;
                        }
                        continue;
                    }
                    "pack_owner" => {
                        let Some(w) = self.live_pack(owner)? else {
                            continue;
                        };
                        if (i == owner || i == w)
                            && self.units[j].act().blocked_by == Some(self.units[w].id)
                            && attack
                                .ok_or("missing attack identity for wolf defense penetration")?
                        {
                            def_flat += effect["pen"]
                                .as_f64()
                                .ok_or("missing pack DEF penetration")?
                                .max(0.);
                        }
                        continue;
                    }
                    "pack" => {
                        let wolf = &self.units[owner];
                        let owner_id = wolf.extras.as_ref().unwrap()["ownerUnit"].as_u64();
                        if wolf.alive
                            && effect["managed"] == false
                            && (i == owner || owner_id == Some(self.units[i].id as u64))
                            && self.units[j].act().blocked_by == Some(wolf.id)
                            && attack.ok_or("missing attack identity for token penetration")?
                        {
                            def_flat += effect["pen"]
                                .as_f64()
                                .ok_or("missing token DEF penetration")?
                                .max(0.);
                        }
                        if j == owner && self.units[i].act().blocked_by == Some(wolf.id) {
                            multiplier *= effect["guardMul"]
                                .as_f64()
                                .ok_or("missing pack block factor")?;
                        }
                        continue;
                    }
                    "source" | "target" => {}
                    other => return Err(format!("unknown hit guard {other}")),
                }
                match effect["name"].as_str() {
                    Some("bleed") if guard == "source" => {
                        if attack.ok_or("missing bleed attack identity")?
                            && origin != HitOrigin::Splash
                            && self.units[j].alive
                            && self.units[j].act().blocked_by.is_none()
                        {
                            self.apply_bleed(
                                i,
                                j,
                                effect["duration"]
                                    .as_f64()
                                    .ok_or("missing bleed duration")?,
                                effect["scale"].as_f64().ok_or("missing bleed factor")?,
                            )?;
                        }
                        continue;
                    }
                    Some("apoptosis_bonus") if guard == "source" => {
                        if self.units[i].skill_active
                            && matches!(ty, Some("arts" | "phys"))
                            && attack.ok_or("missing Kaitou attack identity")?
                            && self.units[j].hp > 0.
                            && self.units[j]
                                .buffs
                                .iter()
                                .any(|b| b.key == "apoptosisBurst")
                        {
                            let raw = self.units[i].attack()?
                                * effect["scale"].as_f64().ok_or("missing Kaitou bonus")?;
                            self.hit_damage(
                                i,
                                j,
                                "elemental",
                                raw,
                                HitOrigin::Ability,
                                &mut |_, _, _| Ok(()),
                            )?;
                        }
                        continue;
                    }
                    Some("poison") if guard == "source" => {
                        if attack.ok_or("missing poison attack identity")?
                            && origin != HitOrigin::Splash
                            && self.units[j].hp > 0.
                        {
                            let duration = effect["duration"]
                                .as_f64()
                                .ok_or("missing poison duration")?;
                            let damage =
                                effect["damage"].as_f64().ok_or("missing poison damage")?;
                            self.blue_poison(i, j, duration, damage)?;
                        }
                        continue;
                    }
                    Some("breach") if guard == "source" => {
                        if ty == Some("phys")
                            && self.units[i].skill_active
                            && attack.ok_or("missing breach attack identity")?
                        {
                            retyped = Some("arts");
                            ty = retyped;
                        }
                        continue;
                    }
                    Some("frostleaf_arts") if guard == "source" => {
                        // Frostleaf's LOR-X runs on the main hit, before damageCalculate.
                        if attack.ok_or("missing main attack identity")?
                            && origin != HitOrigin::Splash
                            && self.units[i].active()
                            && self.units[j].alive
                        {
                            let scale = effect["scale"]
                                .as_f64()
                                .ok_or("missing Frostleaf module scale")?;
                            let raw = self.units[i].attack()? * scale;
                            self.hit_damage(
                                i,
                                j,
                                "arts",
                                raw,
                                HitOrigin::Ability,
                                &mut |_, _, _| Ok(()),
                            )?;
                        }
                        continue;
                    }
                    Some("air_attack") if guard == "source" => {
                        if self.units[i].active()
                            && self.units[i].flag("liftoff")
                            && attack.ok_or("missing airborne attack identity")?
                        {
                            amount_scale *= effect["scale"]
                                .as_f64()
                                .ok_or("missing airborne attack multiplier")?;
                        }
                        continue;
                    }
                    Some("distance_damage") if guard == "source" => {
                        let radius = effect["radius"].as_f64().ok_or("missing scope radius")?;
                        let [x, y] = self.units[i].position;
                        let [tx, ty_pos] = self.units[j].position;
                        let dx = tx - x;
                        let dy = ty_pos - y;
                        if ty.ok_or("missing scope damage type")? != "element"
                            && (dx * dx + dy * dy).sqrt() >= radius - 1e-6
                        {
                            multiplier *=
                                effect["scale"].as_f64().ok_or("missing scope multiplier")?;
                        }
                        continue;
                    }
                    Some("main_sluggish") if guard == "source" => {
                        if attack.ok_or("missing main hit identity")?
                            && origin != HitOrigin::Splash
                            && self.units[j].alive
                            && self.draw() < effect["prob"].as_f64().ok_or("missing slow chance")?
                        {
                            let duration =
                                effect["duration"].as_f64().ok_or("missing slow duration")?;
                            self.enemy_status(Some(i), j, "sluggish", duration, false)?;
                        }
                        continue;
                    }
                    // Ghost checks *any* blocker and scales the pre-DEF amount.
                    Some("attack_blocked_target") if guard == "source" => {
                        if self.units[j].act().blocked_by.is_some()
                            && attack.ok_or("missing blocked-target attack identity")?
                        {
                            amount_scale *= effect["factor"]
                                .as_f64()
                                .ok_or("missing blocked-target attack scale")?;
                        }
                        continue;
                    }
                    // Branch only reduces damage from enemies she blocks herself.
                    Some("blocked_source") if guard == "target" => {
                        if self.units[i].act().blocked_by == Some(self.units[j].id) {
                            multiplier *= effect["factor"]
                                .as_f64()
                                .ok_or("missing blocked-source damage scale")?;
                        }
                        continue;
                    }
                    Some("passenger_analysis") => {
                        if ty == Some("element") {
                            continue;
                        }
                        let key = effect["key"].as_str().ok_or("missing Passenger mark key")?;
                        if attack.ok_or("missing attack classification for Passenger mark")? {
                            self.units[j].read_stats()?;
                            let u = &self.units[j];
                            let max = u.cached_max.ok_or("missing max HP for Passenger mark")?;
                            let hp_ratio = if max > 0. { u.hp / max } else { 0. };
                            if hp_ratio
                                >= effect["threshold"]
                                    .as_f64()
                                    .ok_or("missing Passenger threshold")?
                                    - super::EPS
                            {
                                self.replace(
                                    j,
                                    key,
                                    effect["duration"]
                                        .as_f64()
                                        .ok_or("missing Passenger duration")?,
                                    Some(self.units[i].id),
                                    Value::Null,
                                )?;
                            }
                        }
                        if self.units[j].buffs.iter().any(|b| b.key == key) {
                            multiplier *= effect["multiplier"]
                                .as_f64()
                                .ok_or("missing Passenger damage scale")?;
                        }
                        continue;
                    }
                    Some("burst_damage") => {
                        if ty != Some("element") {
                            self.units[j].read_stats()?;
                            if self.units[j].flag("burstLock") {
                                multiplier *=
                                    effect["multiplier"].as_f64().ok_or("missing burst bonus")?;
                            }
                        }
                        continue;
                    }
                    Some("sleep_damage") => {
                        self.units[j].read_stats()?;
                        if self.units[j].flag("sleep") {
                            amount_scale *=
                                effect["scale"].as_f64().ok_or("missing sleep bonus")?;
                        }
                        continue;
                    }
                    Some("low_hp_arts") => {
                        if self.units[i].skill_active && ty == Some("arts") {
                            self.units[j].read_stats()?;
                            let t = &self.units[j];
                            let max = t.cached_max.ok_or("missing target max HP")?;
                            let ratio = if max > 0. { t.hp / max } else { 0. };
                            if ratio < effect["ratio"].as_f64().ok_or("missing HP threshold")? {
                                multiplier *= effect["multiplier"]
                                    .as_f64()
                                    .ok_or("missing low HP bonus")?;
                            }
                        }
                        continue;
                    }
                    _ => {}
                }
                if effect["name"] == "skill_lift" {
                    if attack.is_some() && origin != HitOrigin::SkillAttack {
                        continue;
                    }
                    return Err("Ho'olheyak skill attack levitation".into());
                }
                if effect["name"] == "flying_hit" {
                    if attack == Some(false) {
                        continue;
                    }
                    let u = &mut self.units[j];
                    u.read_stats()?;
                    let flying = u.flag("levitate")
                        || !u.flag("groundbind") && (u.act().fly || u.flag("float"));
                    if flying {
                        if attack.is_none() {
                            return Err("Ho'olheyak hit needs attack identity".into());
                        }
                        amount_scale *=
                            effect["scale"].as_f64().ok_or("missing air talent scale")?;
                        let duration = effect["silence"]
                            .as_f64()
                            .ok_or("missing air talent silence")?;
                        if duration > 0. && u.alive {
                            self.enemy_status(Some(i), j, "silence", duration, false)?;
                        }
                    }
                    continue;
                }
                if effect["name"] == "hp_scale" {
                    self.units[j].read_stats()?;
                    let target = &self.units[j];
                    let max = target.cached_max.ok_or("missing hit target max HP")?;
                    let ratio = if max > 0. { target.hp / max } else { 0. };
                    let hp_hi = effect["hpHi"].as_f64().ok_or("missing high HP threshold")?;
                    let hp_lo = effect["hpLo"].as_f64().ok_or("missing low HP threshold")?;
                    let add_hi = effect["addHi"]
                        .as_f64()
                        .ok_or("missing high damage addition")?;
                    let add_lo = effect["addLo"]
                        .as_f64()
                        .ok_or("missing low damage addition")?;
                    let t = if hp_hi > hp_lo {
                        ((hp_hi - ratio) / (hp_hi - hp_lo)).clamp(0., 1.)
                    } else {
                        f64::from(ratio <= hp_lo)
                    };
                    multiplier *= 1. + add_lo + (add_hi - add_lo) * t;
                    continue;
                }
                if effect["name"] == "skill_crit" {
                    if self.units[i]
                        .skill
                        .as_ref()
                        .is_some_and(|s| s["active"] == true && s["id"] == effect["skill"])
                        && self.draw()
                            < effect["prob"].as_f64().ok_or("missing skill crit chance")?
                    {
                        amount_scale *=
                            effect["scale"].as_f64().ok_or("missing skill crit scale")?;
                    }
                    continue;
                }
                if effect["name"] == "demetr_last" {
                    let target = self.units[j].id;
                    let Some(st) =
                        self.units[i].extras.as_mut().unwrap()["memory"].get_mut("demetrS3")
                    else {
                        continue;
                    };
                    if st.is_object()
                        && attack.ok_or("missing attack identity for Demetr target memory")?
                    {
                        st["lastHit"] = json!({"$entity":target});
                        st["lastHitAt"] = json!(self.time);
                    }
                    continue;
                }
                if effect["name"] == "demetr_means" {
                    if !self.units[j].alive || attack == Some(false) {
                        continue;
                    }
                    if attack.is_none() {
                        return Err("missing attack identity for Demetr means".into());
                    }
                    self.apply_demetr_means(i, j, &effect)?;
                    continue;
                }
                if effect["name"] == "ethan_bind" {
                    if origin == HitOrigin::Splash || attack == Some(false) {
                        continue;
                    }
                    if attack != Some(true) {
                        return Err("Ethan hit needs main/splash attack classification".into());
                    }
                    if self.units[j].alive {
                        let skill = self.units[i].skill.as_ref();
                        let boost = skill
                            .filter(|s| s["active"] == true && s["id"] == "skchr_ethan_2")
                            .and_then(|s| s["bb"]["talent_scale"].as_f64())
                            .unwrap_or(1.);
                        let prob = effect["prob"].as_f64().ok_or("missing bind chance")? * boost;
                        if self.draw() < prob {
                            self.enemy_status(
                                Some(i),
                                j,
                                "bind",
                                effect["duration"].as_f64().ok_or("missing bind duration")?,
                                false,
                            )?;
                        }
                    }
                    continue;
                }
                return Err(format!(
                    "hit[{n}] active owner {} -> {}: {effect}",
                    self.units[i].id, self.units[j].id
                ));
            }
            if let Rule::InjuryAura(aura) = &h.rule {
                if h.once || name != "hit" {
                    return Err("invalid target injury aura subscription".into());
                }
                self.sync_injury_aura(
                    self.lookup(h.owner.ok_or("missing aura owner")?)?,
                    &aura.clone(),
                    Some(j),
                )?;
                continue;
            }
            let life = self.lifecycle.as_ref().ok_or("missing lifecycle")?;
            if matches!(
                h.rule,
                Rule::CombatGuard {
                    guard: CombatGuard::SourceBonds
                }
            ) && self.units[j].alive
                && self.units[j].side == "enemy"
                && life["hitBonds"]
                    .as_array()
                    .ok_or("missing hit bonds")?
                    .iter()
                    .any(|r| {
                        r[0] == self.units[i].id && r[1].as_array().is_some_and(|fs| !fs.is_empty())
                    })
            {
                self.units[j].read_stats()?;
            }
            let (s, t) = (&self.units[i], &self.units[j]);
            if name == "hit"
                && !h.once
                && s.side == "enemy"
                && matches!(
                    h.rule,
                    Rule::CombatGuard {
                        guard: CombatGuard::EnemySource
                    }
                )
                && s.enemy_ability["atkType"].is_null()
                && s.enemy_ability["list"].as_array().is_some_and(|a| {
                    a.len() == 1 && a[0]["hitOut"]["$callback"] == super::enemy_traits::FROZEN_HIT
                })
            {
                if attack.ok_or("missing frozen hit origin")? && t.flag("freeze") {
                    amount_scale *= s.enemy_ability["t"]["atkup.atk_scale"]
                        .as_f64()
                        .unwrap_or(1.);
                }
                continue;
            }
            let mut tremble = None;
            let skip = match &h.rule {
                Rule::AcrbotRage if name == "beforeAttack" && !h.once && h.owner.is_some() => h.owner != Some(s.id),
                _ if name == "fatal" && !t.is_salt_cannon() && h.cannon_listener(super::salt_cannon::FATAL) => true,
                Rule::CombatGuard { guard } => match guard {
                    CombatGuard::FatalOwner=>h.owner.is_some()&&h.owner!=Some(t.id),
                    CombatGuard::EnemyVictim=>t.side!="enemy",
                    CombatGuard::EnemyKilledAbility=>t.side!="enemy" || no_enemy_callback(t, "killed"),
                    CombatGuard::SummonKill=>t.side!="enemy" || s.kind!="token" || s.extras.as_ref().unwrap()["ownerUnit"].is_null() || !self.hooks.contains_key("summonKill"),
                    CombatGuard::DeathWatch=>(t.side!="enemy" || no_enemy_callback(t,"death")) && life["deathWatch"].as_array().is_some_and(Vec::is_empty),
                    CombatGuard::Redeploy=>t.removed,
                    CombatGuard::LethaniaDeath=>t.side=="ally" && t.kind=="token" && t.def_id!="enemy_9026_acltm",
                    CombatGuard::OperatorDeath=>t.kind!="op",
                    CombatGuard::EnemySource => s.side != "enemy" || match name{
                        "beforeAttack"=>no_enemy_callback(s,"before")&&s.enemy_ability["list"].as_array().is_none_or(|a|a.iter().all(|v|v["atk"]!=true)),
                        "attack"=>no_enemy_callback(s,"attack"),
                        "hit"=>s.enemy_ability["atkType"].is_null() && (no_enemy_callback(s,"hitOut") ||
                            s.enemy_ability["list"].as_array().is_some_and(|a|a.iter().all(|v|v["hitOut"].is_null() ||
                                ((v["hitOut"]["$callback"]=="922f16680c072014b2a08126a3f2c19d9851dc1c0a3e7aece23ce8d023713398" ||
                                  (v["hitOut"]["$callback"]=="de05e96a4356770d69d6da46a600e7632c06bc60e7a946b8345d030ee70d4f39" && v["on"]!=true)) && !self.infection(s.position))))),
                        _=>false
                    },
                    CombatGuard::CounsellorLine=>h.owner!=Some(s.id) || !s.skill_active,
                    CombatGuard::SourceOwner => h.owner.is_some() && (Some(s.id) != h.owner ||
                        (name=="beforeAttack" && !s.skill_active)),
                    CombatGuard::MedicPriority=>h.owner!=Some(s.id)||!s.skill_active||name=="beforeAttack"&&s.extras.as_ref().unwrap()["combat"]["dmgType"]=="heal",
                    CombatGuard::FunnelTarget => name == "beforeAttack" && h.owner.is_some(),
                    CombatGuard::AllyTarget => t.side != "ally",
                    CombatGuard::EnemyTargetAbility => no_non_water_hit_callback(t),
                    CombatGuard::SourceBonds => {
                        for row in life["hitBonds"]
                            .as_array()
                            .ok_or("missing bond dispatch")?
                            .iter()
                            .filter(|r| r[0] == s.id)
                        {
                            for f in row[1].as_array().ok_or("invalid on-hit bond")? {
                                if f["symbol"]
                                    != "63b236d97e152a07667ae06f06284167e11c8077c7317242ed9ead1653e0c0cd"
                                {
                                    return Err(format!("source {} hit bond {}", s.id, f["symbol"]));
                                }
                                if t.side == "enemy" && (t.flag("cold") || t.flag("freeze")) {
                                    let p = self
                                        .players
                                        .iter()
                                        .find(|p| f["pid"] == p.id)
                                        .ok_or("missing cold-bond player")?;
                                    let layers=p.counters.as_ref().ok_or("missing bonds")?["bonds"]["kjeragShip"]["layers"].as_f64().ok_or("missing cold-bond layers")?;
                                    let base =
                                        f["base"].as_f64().ok_or("missing cold-bond base")?;
                                    let target =
                                        f["ex"].as_f64().ok_or("missing cold-bond extra")?
                                            + f["per"].as_f64().ok_or("missing cold-bond rate")?
                                                * layers;
                                    if base > 0.0 && target > 0.0 {
                                        multiplier *= target / base;
                                    }
                                }
                            }
                        }
                        true
                    }
                    CombatGuard::Chalice => life["chalices"].as_u64() == Some(0),
                },
                Rule::TrembleHit{prob,active_prob,scale,penetration,duration}=>{
                    if h.owner==Some(s.id) && t.side=="enemy"{
                        if *penetration>0.0 && t.buffs.iter().any(|b|b.key=="tremble"){ignore+=penetration;}
                        let p=if s.skill_active||s.extras.as_ref().unwrap()["memory"]["dgbFinale"]==true{*active_prob}else{*prob};
                        if p>0.0{
                            let success=p>=1.0||{let mut rng=crate::rng::Rng::from_state(self.rng);let roll=rng.next_f64();self.rng=rng.state();roll<p};
                            if success{amount_scale*=scale;if *duration>0.0 && t.alive{tremble=Some(*duration)}}
                        }
                    }
                    true
                },
                Rule::SarkazWard{resistance}=>{
                    if name!="hit"{return Err("ward outside hit".into())}
                    if t.side=="ally" && h.owner.is_some_and(|id|self.units[self.index[&id]].owner==t.owner)
                        && s.side=="enemy" && s.extras.as_ref().unwrap()["defTags"].as_array().is_some_and(|a|a.iter().any(|v|v=="sarkaz")){
                        multiplier*=1.0-resistance;
                    }
                    true
                },
                Rule::DamageFilter { filter, .. } => match filter {
                    DamageFilter::EnemyAbility => {
                        (t.side != "enemy" || no_enemy_callback(t, "taken"))
                            && (s.side != "enemy"
                                || t.side != "ally"
                                || no_enemy_callback(s, "dealt"))
                    }
                    DamageFilter::RequiresAttack => {
                        h.owner.is_some()
                            && (h.owner != Some(s.id)
                                || s.extras.as_ref().unwrap()["memory"]["kjeraRel"].is_null()
                                || s.extras.as_ref().unwrap()["memory"]["kjeraRel"] == false)
                    }
                    DamageFilter::ExceptHpLoss => h.owner.is_some() && h.owner != Some(s.id),
                    DamageFilter::RequiresEnemySourceOnOwner => {
                        h.owner != Some(t.id) || s.side != "enemy"
                    }
                },
                // Frozen registrations return before reading targets or consuming
                // RNG when another unit attacks. The second family also requires
                // an active owner skill. A matching, active body still dispatches.
                Rule::Unknown { symbol } if name == "beforeAttack" && h.owner.is_some() => match symbol.as_str() {
                    super::indigo::RETARGET => h.owner != Some(s.id),
                    "a02a7ee87945400274e35cf0a160f23b3a64e32598ce3934690a27d8822f3962"=>
                        h.owner!=Some(s.id) || !s.skill_active || s.skill.as_ref().is_none_or(|sk|sk["id"]!="skchr_logos_2"),
                    "26a2ede4b97998d389418b813144deb00c8806c5b834a78efab490163388e8a7"
                        | "7d53c22e51f7d71b1a9975809802aa00e044a5210204931e582e35a3d077ed83"
                        | "859c8e6cd48aeb4ba8ec335a2b1bbe37f0fe54bd3f39620b4a75930417aa90f1"
                        | "a43dd5133eb287f39150313d59c5d4ac8a5af08ed9351658aa61af87772950cf"
                        | "e217a7759e025f7f908425d59590da37fbecd662aac33bae749dca643e512080" => h.owner != Some(s.id),
                    "5fd949038b5f4f6e46430fad541b869c2ae84eefbd659e4780b1e187d4ec4536"
                        | "8f460745c75af9ca505c30a03d82012d423a3101959fae222ca393633fde6c04"
                        | "9070d8f9aee7e83120b318eab16f73cd747b8bc3047c6bc109afb3e6f6827f0b" => h.owner != Some(s.id) || !s.skill_active,
                    _ => false,
                },
                Rule::Unknown { symbol } if name=="attack" && h.owner.is_some() => match symbol.as_str() {
                    "abce04b2a05bc01dc2b6c05934f939c075017e2ec9cc6e5762ee2ebeeb18c12a" => h.owner!=Some(s.id),
                    "5b3626e8f0e7ba8fcdb3388ef30814ea49afc0970adfcf9169d3f23c7f8b265b" =>
                        s.kind!="op" || s.owner!=self.units[self.index[&h.owner.unwrap()]].owner ||
                        s.skill.as_ref().is_none_or(|skill|skill["spType"]!="hurt"),
                    "c9f9719e278f05de73483bf0228bcf3cc60d7db1ba9bd49fe3d01ec7ecd42a99" => h.owner!=Some(s.id) || !s.active(),
                    _=>false,
                },
                Rule::Unknown{symbol} if name=="hit" && symbol=="6e01b62d683a086fa4e7bb7619e593120d5216dd6da6d42519e2830deb3305e7" =>
                    s.kind!="op" || s.nation.as_deref()!=Some("minos") || t.side!="enemy" || attack==Some(false),
                Rule::Unknown{symbol} if name=="hit" && symbol=="27f95424130be0f283dce1085b7ad5bd80086f2b252369954e9be1dfd8726b13" =>
                    { multiplier *= self.wanted_multiplier(i,j)?; true },
                _ => false,
            };
            if !skip || h.once {
                return Err(format!("{name}[{n}] {} -> {}: {:?}", s.id, t.id, h.rule));
            }
            if let Some(duration) = tremble {
                self.enemy_status(Some(i), j, "tremble", duration, false)?;
            }
        }
        Ok(HitModifiers {
            wards,
            multiplier,
            scale: amount_scale,
            penetration: ignore,
            def_flat,
            retyped,
        })
    }

    pub fn target_trace(&self, id: u64) -> Result<Value> {
        let event = self.events.last().ok_or("missing attack event")?;
        let source =
            &self.units[self.lookup(u32::try_from(id).map_err(|_| "invalid attacker")?)?];
        let target = &self.units[self.lookup(
            event[2]
                .as_u64()
                .and_then(|v| v.try_into().ok())
                .ok_or("invalid target")?,
        )?];
        Ok(
            json!({"target":target.id,"targetHp":target.hp,"sourceDamage":source.extras.as_ref().unwrap()["dmg"],
            "attacks":source.extras.as_ref().unwrap()["attacks"],"events":self.events.len(),"rng":self.rng,"attackSeq":self.lifecycle.as_ref().unwrap()["attackSeq"]}),
        )
    }
    pub(super) fn ready_strike(
        &mut self,
        i: usize,
        observe: &mut impl FnMut(&str, Option<u64>, &Self) -> Result<()>,
    ) -> Result<()> {
        self.strike_with_targets(i, true, observe)
    }

    fn strike_with_targets(
        &mut self,
        i: usize,
        allow_commit: bool,
        observe: &mut impl FnMut(&str, Option<u64>, &Self) -> Result<()>,
    ) -> Result<()> {
        let u = &self.units[i];
        let id = u.id;
        let prof = u
            .extras
            .as_ref()
            .and_then(|e| e["combat"].as_object())
            .ok_or("missing combat profile")?;
        if prof.get("dmgType").is_some_and(|v| v == "heal")
            && prof.get("heal").is_some_and(|h| h.is_object() || h == true)
        {
            return self.healing_attack(i, observe);
        }
        let store_energy = prof.get("storeEnergy").is_some_and(|v| !v.is_null());
        let indigo = store_energy && super::indigo::profile(prof) && self.has_operator_captures(i);
        if let Some(callback) = prof.get("canAttack").filter(|v| !v.is_null()) {
            let symbol = callback["$callback"]
                .as_str()
                .ok_or("missing canAttack callback identity")?;
            if !indigo && !u.can_attack_using(symbol)? {
                if store_energy {
                    return Err("energy storage when canAttack is false".into());
                }
                return Ok(());
            }
        }
        let armed = u
            .skill
            .as_ref()
            .filter(|sk| sk["charges"].as_f64().is_some_and(|n| n >= 1.0))
            .map(super::SkillState::clock)
            .filter(|clock| clock.before_attack);
        let area_attack = prof.get("allInRange").is_some_and(|v| v == true)
            || prof.get("rangeAoe").is_some_and(|v| v == true);
        if indigo && !self.indigo_can_attack(i)? {
            return self.store_energy(i);
        }
        let mut targets = self.select_targets(i)?;
        if targets.is_empty() {
            if armed.is_some_and(|clock| clock.trigger_allies) {
                return Err("charged skill ally target condition".into());
            }
            if allow_commit
                && !area_attack
                && let Some((_, committed)) = self
                    .attack_commit
                    .as_ref()
                    .and_then(|rows| rows.iter().find(|(source, _)| *source == id))
            {
                let spec = self.units[i].act().target_spec.clone();
                for &target in committed {
                    let j = self.lookup(target)?;
                    if self.units[j].selectable(&spec)? {
                        targets.push(target);
                    }
                }
            }
            if targets.is_empty() {
                self.units[i].had_target = Some(false);
                if indigo {
                    return self.store_energy(i);
                }
                if store_energy {
                    return Err("energy storage on an empty attack search".into());
                }
                return Ok(());
            }
        }
        self.units[i].had_target = Some(true);
        if allow_commit
            && let Some(clock) = armed
            && !self.units[i].flag("silence")
            && clock
                .manual_ready
                .is_none_or(|t| self.time >= t - super::EPS)
        {
            let skill = self.units[i].skill.as_ref().unwrap()["id"].clone();
            self.activate_before_attack(i, observe)
                .map_err(|e| format!("{skill} before attack on {}: {e}", targets[0]))?;
            if self.units[i]
                .attack_profile
                .as_ref()
                .is_some_and(|p| p.overrides.get("noAttack") == Some(&Value::Bool(true)))
            {
                return Ok(());
            }
            return self.strike_with_targets(i, false, observe);
        }
        self.perform_strike(i, targets, indigo, observe)
    }

    pub(super) fn perform_strike(
        &mut self,
        i: usize,
        mut targets: Vec<super::EntityId>,
        indigo: bool,
        observe: &mut impl FnMut(&str, Option<u64>, &Self) -> Result<()>,
    ) -> Result<()> {
        let u = &self.units[i];
        let id = u.id;
        let prof = u
            .extras
            .as_ref()
            .and_then(|e| e["combat"].as_object())
            .ok_or("missing combat profile")?;
        let pending = u
            .skill
            .as_ref()
            .is_some_and(|s| s.clock().pending && s["kind"] == "instant")
            && self.has_operator_captures(i);
        if !pending && u.skill.as_ref().is_some_and(|s| s.clock().special_attack) {
            return Err("onAboutToAttack/skill attack profile".into());
        }
        let hunter = prof.get("canAttack").is_some_and(|v| {
            v["$callback"] == "a55e7d32b4ca3bf47acea30f2a2785d2db01d39aba7ab1fa14919e9749426c3a"
        }) && prof.get("afterAttack").is_some_and(|v| {
            v["$callback"] == "e2cbcd51f8d1060bd4c42512e68200f6897eba22fc1cac7ee498fe2f8723203f"
        }) && prof.get("dmgMul").is_some_and(|v| {
            v["$callback"] == "c550438fbac32246e66740e29c0a81ee42cb86731242e2039a183ce9c959b85c"
        });
        let stalker = prof.get("install").is_some_and(|s| {
            s["$callback"] == "0fef84c25251941e2420e58ca82b28223e95a9dbe07397b689c78368e3ad953d"
        });
        let lord = prof
            .get("dmgMul")
            .is_some_and(|v| v["$callback"] == super::projectiles::LORD_DAMAGE);
        let lappland = prof
            .get("dmgMul")
            .is_some_and(|v| v["$callback"] == super::tier_one::LAPPLAND_DAMAGE)
            && prof.get("isSkill").is_some_and(|v| v == true)
            && self.has_operator_captures(i);
        let spread = prof
            .get("dmgMul")
            .is_some_and(|v| v["$callback"] == super::tier_one::AOSTA_FRONT)
            && self.has_operator_captures(i);
        let fastshot = prof.get("dmgMul").is_some_and(|v| {
            v["$callback"] == super::tier_one::FASTSHOT
                || (v["$callback"] == super::tier_one::SWALLOW_CRIT
                    && self.has_operator_captures(i))
        }) && prof.get("flyScale").and_then(Value::as_f64) == Some(1.);
        let pack = prof
            .get("dmgMul")
            .is_some_and(|v| v["$callback"] == super::reinforcements::PACK_DAMAGE);
        let bombarder = super::bombarder::profile(prof) && self.has_operator_captures(i);
        let split = match prof.get("hitDmgMul") {
            None => 1.,
            Some(value)
                if value.as_f64() == Some(0.5)
                    && prof.get("hits").and_then(Value::as_u64) == Some(2)
                    && prof.get("sub").is_some_and(|v| v == "executor")
                    && prof.get("attack").is_some_and(|v| v == "melee")
                    && self.units[i]
                        .skill
                        .as_ref()
                        .is_some_and(|s| s["id"] == super::gravel::SKILL) =>
            {
                0.5
            }
            _ => return Err("unsupported split attack".into()),
        };
        for k in prof.keys() {
            // installStalker consumes this value only when it registers the persistent dodge buff.
            if stalker && k == "dodge" {
                continue;
            }
            if (pack && matches!(k.as_str(), "dmgMul" | "reinforceScale"))
                || (bombarder && super::bombarder::profile_key(k))
                || (indigo && super::indigo::profile_key(k))
                || ((lord || lappland) && matches!(k.as_str(), "dmgMul" | "rangedScale"))
                || (fastshot && matches!(k.as_str(), "dmgMul" | "flyScale"))
                || (spread && matches!(k.as_str(), "dmgMul" | "frontScale" | "frontGrid"))
            {
                continue;
            }

            if hunter
                && matches!(
                    k.as_str(),
                    "canAttack" | "dmgMul" | "afterAttack" | "ammoMax" | "ammoScale"
                )
            {
                continue;
            }
            if !matches!(
                k.as_str(),
                "sub"
                    | "attack"
                    | "dmgType"
                    | "projectile"
                    | "canHitFly"
                    | "maxTargets"
                    | "hitAllBlocked"
                    | "hitSleep"
                    | "allInRange"
                    | "splashRadius"
                    | "splashScale"
                    | "splashOthersOnly"
                    | "groundOnly"
                    | "hits"
                    | "hitDmgMul"
                    | "hitsFn"
                    | "dpOnKill"
                    | "chain"
                    | "heal"
                    | "priority"
                    | "noAttack"
                    | "noAttackUnlessSkill"
                    | "noHeal"
                    | "blockFly"
                    | "tb"
                    | "attackRangeRadius"
                    | "atkScale"
                    | "guardDef"
                    | "guardRes"
                    | "rangeAoe"
                    | "isSkill"
                    | "install"
                    | "funnel"
                    | "funnelMul"
                    | "skillOnHit"
                    | "skillOnEachHit"
                    | "onHitStatus"
            ) {
                return Err(format!("unsupported attack profile field {k}"));
            }
        }
        let flag = |k: &str| prof.get(k).is_some_and(|v| v == true);
        let flag_skill = flag("isSkill");
        let directional = prof
            .get("skillOnHit")
            .is_some_and(|p| p["$callback"] == super::sword::DIRECTIONAL_PUSH);
        let varkis = prof
            .get("skillOnHit")
            .is_some_and(|p| p["$callback"] == super::varkis::HIT);
        let mousse = prof
            .get("skillOnHit")
            .is_some_and(|v| v["$callback"] == super::tier_one::MOUSSE_HIT);
        let frostleaf = prof
            .get("skillOnHit")
            .is_some_and(|v| v["$callback"] == super::tier_one::FROSTLEAF_HIT);
        let airborne = prof
            .get("skillOnHit")
            .is_some_and(|v| v["$callback"] == super::skywalker::HIT);
        if prof.contains_key("skillOnHit")
            && !directional
            && !varkis
            && !mousse
            && !frostleaf
            && !airborne
            && !(spread && prof["skillOnHit"]["$callback"] == super::tier_one::AOSTA_HIT)
        {
            return Err("unmapped skill hit callback".into());
        }
        let fragile_hit = prof.get("skillOnEachHit").is_some_and(|v| {
            v["$callback"] == "a8f1371e7f1526ef4fdee2928c4f6f1f6c248b7a1ff303a0b7c0063d0b1e0970"
        });
        let caledo = prof
            .get("skillOnEachHit")
            .is_some_and(|v| v["$callback"] == super::caledo::HIT);
        if prof.contains_key("skillOnEachHit") && !fragile_hit && !caledo {
            return Err("unmapped per-hit skill callback".into());
        }
        // resolveHit marks a strike with a skill profile as both isAttack and isSkill.
        let skill_melee = flag_skill
            && prof.get("attack").is_some_and(|v| v == "melee")
            && prof.get("projectile").is_none_or(|v| v == "none")
            && (!prof.contains_key("skillOnEachHit") || caledo);
        if flag_skill
            && !skill_melee
            && !self.has_operator_captures(i)
            && !fragile_hit
            && !directional
            && !(prof.get("sub").is_some_and(|v| v == "phalanx")
                && prof.get("projectile").is_some_and(|v| v == "beam"))
        {
            return Err("skill attack profile and per-hit callbacks".into());
        }
        if flag("heal")
            || prof.get("chain").is_some_and(|v| !v.is_null())
                && (prof.get("attack").is_none_or(|v| v != "ranged")
                    || prof
                        .get("projectile")
                        .is_none_or(|v| v == "beam" || v == "none"))
            || (prof
                .get("splashRadius")
                .and_then(Value::as_f64)
                .is_some_and(|r| r > 0.0)
                && (prof.get("attack").is_none_or(|v| v != "ranged")
                    || prof
                        .get("projectile")
                        .is_none_or(|v| v == "none" || v == "beam")))
        {
            return Err("heal, area or chain attack".into());
        }
        let vis = prof
            .get("projectile")
            .and_then(Value::as_str)
            .unwrap_or("none")
            .to_owned();
        let ranged = prof.get("attack").is_some_and(|v| v == "ranged")
            && !matches!(vis.as_str(), "none" | "beam");
        if ranged && (directional || varkis || caledo) {
            return Err("projectile with melee skill hit callback".into());
        }
        if !ranged && prof.contains_key("funnelMul") {
            return Err("direct funnel hit".into());
        }
        if !ranged && prof.get("onHitStatus").is_some_and(|v| !v.is_null()) {
            return Err("direct hit with status".into());
        }
        let ty = prof
            .get("dmgType")
            .and_then(Value::as_str)
            .ok_or("missing damage type")?
            .to_owned();
        let scale = prof.get("atkScale").and_then(Value::as_f64).unwrap_or(1.0);
        let mousse_hits = prof
            .get("hitsFn")
            .is_some_and(|f| f["$callback"] == super::tier_one::MOUSSE_HITS);
        let wolf_hits = match prof.get("hitsFn").filter(|f| !f.is_null()) {
            Some(_) if indigo && ranged => false,
            Some(_) if mousse_hits && !ranged => false,
            Some(f)
                if f["$callback"]
                    == "fbeaeca66ce31554236eaccc9e44fb279c4ceb93c09894106b77998d6313ae02" =>
            {
                // The wolf kit writes shadows on every change of its live wolf count.
                true
            }
            Some(other) => return Err(format!("unmapped attack hit count {other}")),
            None => false,
        };
        let profile_hits = prof.get("hits").and_then(Value::as_f64).unwrap_or(1.0);
        if airborne {
            self.airborne_targets(i, &mut targets)?;
        }
        let mut first = self.lookup(targets[0])?;
        for n in 0..self.hooks.get("beforeAttack").map_or(0, Vec::len) {
            let h = &self.hooks["beforeAttack"][n];
            if h.owner == Some(id) && !h.once && matches!(h.rule, Rule::AcrbotRage) {
                if self.units[i].acrbot_raging() {
                    self.acrbot_targets(i, &mut targets)?;
                    if targets.is_empty() {
                        return Ok(());
                    }
                    first = self.lookup(targets[0])?;
                }
                continue;
            }
            if indigo
                && h.owner == Some(id)
                && !h.once
                && matches!(&h.rule,Rule::Unknown{symbol} if symbol==super::indigo::RETARGET)
            {
                self.indigo_retarget(i, &mut targets)?;
                if targets.is_empty() {
                    return Ok(());
                }
                first = self.lookup(targets[0])?;
                continue;
            }
            if h.owner == Some(id)
                && self.units[i].skill_active
                && matches!(
                    h.rule,
                    Rule::CombatGuard {
                        guard: CombatGuard::CounsellorLine
                    }
                )
            {
                if h.once {
                    return Err("one-shot line strike listener".into());
                }
                self.counsellor_line(i, first, &mut targets)?;
            } else {
                self.strike_hook_slice("beforeAttack", i, first, n..n + 1)?;
            }
        }
        if self.hooks.get("beforeAttack").is_some_and(|hs| {
            hs.iter().any(|h| {
                h.owner == Some(id)
                    && matches!(
                        h.rule,
                        Rule::CombatGuard {
                            guard: CombatGuard::FunnelTarget
                        }
                    )
            })
        }) && let Some(map) = self.units[i].extras.as_mut().unwrap()["trait"]
            .get_mut("funnelMap")
            .and_then(|m| m.get_mut("$map"))
            .and_then(Value::as_array_mut)
        {
            map.retain(|p| targets.iter().any(|id| p[0] == *id));
        }
        let life = self.lifecycle.as_mut().unwrap();
        life["attackSeq"] = json!(
            life["attackSeq"]
                .as_u64()
                .ok_or("missing attack sequence")?
                .checked_add(1)
                .ok_or("attack sequence overflow")?
        );
        let e = self.units[i].extras.as_mut().unwrap();
        e["lastAttack"] = json!(self.time);
        e["attacks"] = json!(e["attacks"].as_u64().ok_or("missing attack count")? + 1);
        if e["memory"]["engaged"] != true {
            e["memory"]["engaged"] = json!(true);
            self.event(json!(["engage", id]));
        }
        let target_count = targets.len();
        let energy = if indigo { self.release_energy(i)? } else { 0 };
        for (n, target) in targets.into_iter().enumerate() {
            let j = self.lookup(target)?;
            self.event(json!(["atk", id, target, vis]));
            if self.record_events {
                observe("allyTarget", Some(id.into()), self)?;
            }
            if ranged {
                self.launch_charged_shot(i, j, n, &vis, if n == 0 { energy } else { 0 })?
            } else {
                let raw = self.units[i].attack()? * (scale * self.units[i].mul("atkScaleMul")?);
                let hits = if mousse_hits {
                    let prob = self.operator_captures(i)?["talent"]["prob"]
                        .as_f64()
                        .ok_or("missing Mousse probability")?;
                    if self.draw() < prob { 2.0 } else { 1.0 }
                } else if wolf_hits {
                    self.units[i].extras.as_ref().unwrap()["memory"]["shadows"]
                        .as_f64()
                        .unwrap_or(1.0)
                } else {
                    profile_hits
                }
                .clamp(1.0, 100.0)
                .ceil() as u32;
                for _ in 0..hits {
                    if !self.units[j].alive {
                        break;
                    }
                    let mult = if pack {
                        self.pack_damage_scale(i, j)
                    } else if lord {
                        self.lord_damage_scale(i, j)?
                    } else {
                        1.0
                    };
                    let origin = if skill_melee {
                        HitOrigin::SkillAttack
                    } else if flag_skill {
                        HitOrigin::Unclassified
                    } else {
                        HitOrigin::Normal
                    };
                    // Only the first part may grant defensive SP. Enemy targets
                    // have no ally skill clock, so never extend this to allies.
                    if split != 1. && self.units[j].side != "enemy" {
                        return Err("split attack against non-enemy".into());
                    }
                    self.resolve_strike(i, j, &ty, raw * mult, (origin, split), observe)?;
                    if caledo && self.units[j].alive {
                        self.caledo_main_hit(i, j)?;
                    }
                }
                if fragile_hit && self.units[j].alive {
                    let bb = &self.units[i].skill.as_ref().unwrap()["bb"];
                    let value = bb["damage_scale"].as_f64().unwrap_or(1.0) - 1.0;
                    let duration = bb["weak[limit]"].as_f64().unwrap_or(2.0);
                    if value > 0.0 {
                        self.enemy_status_with_value(
                            Some(i),
                            j,
                            "fragile",
                            duration,
                            false,
                            super::statuses::StatusPayload::Strength(value),
                        )?;
                    }
                }
                if varkis {
                    self.varkis_hit(i)?;
                }
                if mousse {
                    self.mousse_debuff(i, j)?;
                }
                if airborne {
                    self.airborne_hit(i, j)?;
                }
            }
        }
        if directional {
            let force =
                self.units[i].skill.as_ref().ok_or("missing push skill")?["bb"]["attack@force"]
                    .as_f64()
                    .unwrap_or(1.);
            self.directional_push(i, first, force)?;
        }
        if hunter {
            let ammo = &mut self.units[i].extras.as_mut().unwrap()["trait"]["ammo"];
            *ammo = json!((ammo.as_f64().unwrap_or(8.0) - 1.0).max(0.0));
        }
        for n in 0..self.hooks.get("attack").map_or(0, Vec::len) {
            let h = &self.hooks["attack"][n];
            if let Rule::LogosLexicon {
                prob,
                scale,
                sluggish,
                elem,
                emit,
            } = h.rule
            {
                if h.once {
                    return Err("one-shot Lexicon handler".into());
                }
                if h.owner == Some(self.units[i].id) && self.units[i].active() {
                    for _ in 0..target_count {
                        self.lexicon(
                            i,
                            super::logos::Lexicon {
                                chance: prob,
                                scale,
                                sluggish,
                                elem,
                                emit,
                            },
                            observe,
                        )?;
                    }
                }
            } else {
                self.strike_hook_slice("attack", i, first, n..n + 1)?;
            }
        }
        if pending {
            let mut sk = self.units[i].skill.take().ok_or("missing pending skill")?;
            self.end_skill_window(i, &mut sk, false, observe)?;
            self.units[i].skill = Some(sk);
        } else if self.units[i]
            .skill
            .as_ref()
            .is_some_and(|s| s.clock().attack_sp)
        {
            self.gain_sp(i, 1.0, "attack", false)?;
        }
        self.units[i].read_stats()?;
        self.units[i].attack_cd = self.units[i].attack_cd.max(self.units[i].interval());
        Ok(())
    }

    pub(super) fn direct_hit(&mut self, i: usize, j: usize, ty: &str, raw: f64) -> Result<()> {
        self.direct_hit_observed(i, j, ty, raw, true, &mut |_, _, _| Ok(()))
    }

    pub(super) fn direct_hit_observed(
        &mut self,
        i: usize,
        j: usize,
        ty: &str,
        raw: f64,
        ordinary_attack: bool,
        observe: &mut impl FnMut(&str, Option<u64>, &Self) -> Result<()>,
    ) -> Result<()> {
        let origin = if ordinary_attack {
            HitOrigin::Normal
        } else {
            HitOrigin::Unclassified
        };
        self.hit_damage(i, j, ty, raw, origin, observe)
    }

    fn weakness_type(
        &mut self,
        i: usize,
        j: usize,
        raw: f64,
        penetration: f64,
        def_flat: f64,
    ) -> Result<Option<&'static str>> {
        self.units[i].read_stats()?;
        self.units[j].read_stats()?;
        let s = self.units[i].extras.as_ref().unwrap();
        let t = self.units[j].extras.as_ref().unwrap();
        let v = |obj: &super::stats::Extras, k: &str| {
            obj.stat(k)
                .ok_or_else(|| format!("missing {k} for weakness damage"))
        };
        let def = (v(t, "def")? - (def_flat + v(s, "defIgnoreFlat")?)).max(0.)
            * (1. - (penetration + v(s, "defIgnorePct")?).clamp(0., 1.));
        let res = (v(t, "res")? - v(s, "resIgnoreFlat")?).max(0.)
            * (1. - v(s, "resIgnorePct")?.clamp(0., 1.));
        let arts = raw + v(t, "artsAttackAddition")?;
        let ph = (raw - def).max(raw * 0.05);
        let ar = (arts * (1. - res.min(100.) / 100.)).max(arts * 0.05);
        Ok(if ar > ph + super::EPS {
            Some("arts")
        } else if ph > ar + super::EPS {
            Some("phys")
        } else {
            None
        })
    }

    pub(super) fn hit_damage(
        &mut self,
        i: usize,
        j: usize,
        ty: &str,
        raw: f64,
        origin: HitOrigin,
        observe: &mut impl FnMut(&str, Option<u64>, &Self) -> Result<()>,
    ) -> Result<()> {
        self.resolve_strike(i, j, ty, raw, (origin, 1.), observe)
    }

    fn resolve_strike(
        &mut self,
        i: usize,
        j: usize,
        ty: &str,
        raw: f64,
        (origin, split): (HitOrigin, f64),
        observe: &mut impl FnMut(&str, Option<u64>, &Self) -> Result<()>,
    ) -> Result<()> {
        if !self.units[j].active() || self.units[j].removed || self.units[j].hidden {
            return Ok(());
        }
        self.units[j].read_stats()?;
        let t = &self.units[j];
        let friendly = t.side == self.units[i].side;
        if (friendly
            && !(t.side == "ally"
                && i != j
                && t.kind != "device"
                && matches!(origin, HitOrigin::Normal | HitOrigin::SkillAttack)
                && self.units[i].acrbot_raging()))
            || t.practice
        {
            return Err("nonstandard damage recipient".into());
        }
        if t.flag("sleep")
            || t.flag("invulnerable")
            || (t.flag("liftoff")
                && self.units[i].ground_enemy()
                && !origin.ignores_selection(&self.units[i], ty))
        {
            return Ok(());
        }
        let mods = self.hit_context("hit", i, j, 0..usize::MAX, origin, Some((ty, raw)))?;
        if !self.units[j].active() {
            return Ok(());
        }
        self.units[j].read_stats()?;
        // The split coefficient scales the post-DEF result, not the ATK.
        let hook_mul = split * mods.multiplier;
        let raw = raw * mods.scale;
        let mut ty = mods.retyped.unwrap_or(ty);
        let calculation_count = if matches!(
            origin,
            HitOrigin::Precomputed | HitOrigin::Reflection | HitOrigin::Mark(_)
        ) {
            0
        } else {
            self.hooks.get("damageCalculate").map_or(0, Vec::len)
        };
        for k in 0..calculation_count {
            let h = &self.hooks["damageCalculate"][k];
            if h.once {
                return Err("one-shot damageCalculate listener".into());
            }
            match &h.rule {
                Rule::LordArts { scale } => {
                    if h.owner == Some(self.units[i].id)
                        && self.units[j].side == "enemy"
                        && self.units[j].alive
                        && self.units[j].hp > 0.
                    {
                        // Lappland attaches the addition during damageCalculate.
                        // A precomputed child skips source hooks, including this one.
                        let raw = self.units[i].attack()? * *scale;
                        self.hit_damage(i, j, "arts", raw, HitOrigin::Precomputed, observe)?;
                        if !self.units[j].active() {
                            return Ok(());
                        }
                        self.units[j].read_stats()?;
                    }
                }
                Rule::WeaknessDamage { members } => {
                    if self.units[j].side == "enemy"
                        && members.contains(&self.units[i].id)
                        && matches!(ty, "phys" | "arts")
                    {
                        ty = self
                            .weakness_type(i, j, raw, mods.penetration, mods.def_flat)?
                            .unwrap_or(ty);
                    }
                }
                Rule::SoulRend {
                    key,
                    duration,
                    addition,
                    res,
                } => {
                    if h.owner == Some(self.units[i].id)
                        && self.units[j].side == "enemy"
                        && self.units[j].alive
                        && *duration > 0.
                    {
                        let (key, dur, add, res) = (key.clone(), *duration, *addition, *res);
                        if let Some(old) = self.units[j].buffs.iter_mut().find(|b| b.key == key) {
                            if !old.data.as_ref().is_some_and(|d| {
                                d["value"].as_f64() == Some(add) && d["tail"].is_null()
                            }) {
                                return Err(format!("contested strongest effect {key}"));
                            }
                            if old.time_left.is_some_and(|t| dur > t) {
                                old.time_left = Some(dur);
                                old.duration = old.duration.map(|d| dur.max(d));
                            }
                        } else {
                            self.replace(
                                j,
                                &key,
                                dur,
                                Some(self.units[i].id),
                                json!({"resFlat":res,"artsAttackAddition":add}),
                            )?;
                            let b = self.units[j]
                                .buffs
                                .iter_mut()
                                .find(|b| b.key == key)
                                .unwrap();
                            b.data = Some(json!({"value":add,"tail":null}));
                            b.on_expire = Some(super::statuses::VALUED_EXPIRE.into());
                            b.plain = false;
                        }
                        self.units[j].read_stats()?;
                    }
                }
                rule => return Err(format!("damageCalculate[{k}] {rule:?}")),
            }
        }
        let t = &self.units[j];
        for name in [
            "damageCalculateTarget",
            "damageOutput",
            "damageBeforeApply",
            "damageApplying",
            "hpDamage",
            "damageApplied",
            "modifierApplied",
        ] {
            for hook in self.hooks.get(name).into_iter().flatten() {
                let ignored = match (&hook.rule, name) {
                    (Rule::MushaRecovery { .. }, "damageOutput") if hook.owner.is_some() => true,
                    (Rule::Unknown { symbol }, "hpDamage")
                        if symbol
                            == "1907086f5ad2aad470e2b3fcfe2ace9684abb8ca1a1d9848d229585f274f52fc"
                            && hook.owner.is_some() =>
                    {
                        let st = &t.extras.as_ref().unwrap()["memory"]["huangDefib"];
                        hook.owner != Some(t.id)
                            || ["lockA", "lockB"].iter().all(|key| {
                                st[key]["$number"] == "-Infinity"
                                    || st[key].as_f64().is_some_and(|end| self.time >= end)
                            })
                    }
                    (Rule::Unknown { symbol }, "damageApplied")
                        if symbol
                            == "9a41cedca90219e988f7e5bef79308a699ed643cf67c50ba43e3ab5ce6707dd1"
                            && hook.owner.is_some() =>
                    {
                        let o = &self.units[self.index[&hook.owner.unwrap()]];
                        o.extras.as_ref().unwrap()["memory"]["yuWall"].is_null()
                            || !o.active()
                            || o.removed
                            || o.hidden
                            || ty != "arts"
                            || self.units[i].side != "ally"
                            || t.side != "enemy"
                            || self.units[i].id == o.id
                    }
                    _ => false,
                };
                if !ignored || hook.once {
                    return Err(format!("{name} damage hook {:?}", hook.rule));
                }
            }
        }
        let stat = |n: usize, key: &str| {
            self.units[n]
                .extras
                .as_ref()
                .unwrap()
                .stat(key)
                .ok_or_else(|| format!("missing {key}"))
        };
        let (expected, base, mul, key) = match ty {
            "arts" => {
                let raw = raw + stat(j, "artsAttackAddition")?;
                let res = stat(j, "res")?;
                let mit = |r: f64| (raw * (1.0 - r.min(100.0) / 100.0)).max(raw * 0.05);
                (
                    mit(res),
                    mit((res - stat(i, "resIgnoreFlat")?).max(0.0)
                        * (1.0 - stat(i, "resIgnorePct")?)),
                    stat(i, "artsDealtMul")?,
                    "artsTakenMul",
                )
            }
            "phys" => {
                let def = stat(j, "def")?;
                let mit = |d: f64| (raw - d).max(raw * 0.05);
                (
                    mit(def),
                    mit((def - (mods.def_flat + stat(i, "defIgnoreFlat")?)).max(0.0)
                        * (1.0 - (mods.penetration + stat(i, "defIgnorePct")?).clamp(0.0, 1.0))),
                    stat(i, "physDealtMul")?,
                    "physTakenMul",
                )
            }
            "true" => (raw, raw, 1.0, "trueTakenMul"),
            "elemental" if t.side == "enemy" && !t.boss_pool && !t.leader => {
                // Elemental HP damage uses EP resistance, not the arts stat.
                let res = self
                    .spawn_config
                    .defs
                    .get(&t.def_id)
                    .and_then(|d| d["epDamageResistance"].as_f64())
                    .unwrap_or(0.);
                let base = (raw * (1. - res.clamp(0., 100.) / 100.)).max(raw * 0.05);
                (base, base, 1.0, "elementalTakenMul")
            }
            _ => return Err(format!("damage type {ty}")),
        };
        let base = base * (hook_mul * (stat(i, "dmgDealtMul")? * mul));
        let taken = if ty == "elemental" {
            1.
        } else {
            stat(j, "dmgTakenMul")?
        };
        let estimate = base * (taken * stat(j, key)?);
        if t.leader
            && estimate.ceil() >= 300000.0
            && matches!(
                self.lifecycle.as_ref().unwrap()["kind"].as_str(),
                Some("boss" | "hidden")
            )
        {
            let [x, y] = t.position;
            self.event(json!(["fx","hitCap",js_round(x*100.0)/100.0,js_round(y*100.0)/100.0,{"id":t.id,"n":estimate.ceil()}]));
            return Ok(());
        }
        if base > 0. && t.side == "enemy" && self.hooks.contains_key("damageOutput") {
            self.musha_output(i)?;
        }
        let injury = self.ordered_hp_injury(
            Some(i),
            j,
            DamageKind { ty, origin },
            key,
            (base, expected * hook_mul),
            observe,
        )?;
        if injury.dodged {
            if injury.deferred_anger > 0. && self.units[i].alive {
                self.element_hit(j, i, "anger", injury.deferred_anger)?;
            }
            return Ok(());
        }
        let amount = injury.amount;
        let t = &self.units[j];
        let is_pool = t.boss_pool;
        let hp_loss = if amount > 0.0 && (t.flag("hitCount") || t.flag("hitCountArts")) {
            f64::from(t.flag("hitCount") || matches!(ty, "arts" | "true"))
        } else {
            amount
        };
        let fatal = !is_pool && t.hp <= hp_loss;
        if fatal
            && !matches!(t.kind.as_str(), "op" | "token" | "enemy")
            && !t.is_stage_crate()
            && !t.is_salt_cannon()
        {
            return Err(format!(
                "fatal damage {} -> {} ({})",
                self.units[i].id, t.id, t.kind
            ));
        }
        let dealt = if is_pool {
            self.damage_shared_pool(Some(i), j, hp_loss)?
        } else {
            let before = self.units[j].hp;
            self.units[j].hp = (before - hp_loss).max(0.);
            if fatal {
                self.fatal_intervention(i, j)?;
            }
            (before - self.units[j].hp.max(0.)).max(0.)
        };
        let t = &mut self.units[j];
        if dealt > 0. && !self.hooks.apply_hp_change(t)? {
            return Err(format!("hpChanged damage hook on {}", t.id));
        }
        t.taken += dealt;
        t.last_hit = Some(self.time);
        let target = t.id;
        // Friendly fire still counts as damage taken and can award a kill.
        if !friendly {
            self.credit_damage(i, dealt)?;
        }
        if amount >= 0.5 {
            let mut ev = json!(["dmg", target, js_round(amount), ty]);
            if amount + EPS >= expected * hook_mul * 1.5 {
                ev.as_array_mut().unwrap().push(json!("r"))
            }
            self.event(ev);
        }
        if is_pool && dealt > 0.0 && self.audit_pool_hit {
            observe("poolHit", Some(target.into()), self)?;
        }
        self.after_damage(i, j, dealt, ty, origin, observe)?;
        if !mods.wards.is_empty() {
            self.defer_injury(Some(i), j, amount, &mods.wards)?;
        }
        if self.units[j].side == "ally" && ty != "element" {
            self.ally_damaged_skill(j, observe)?;
        }
        let dead = if is_pool {
            self.lifecycle.as_ref().unwrap()["settlement"]["bossHp"].as_f64() == Some(0.)
        } else {
            self.units[j].hp <= 0.
        };
        if dead && self.units[j].alive {
            if self.units[j].side == "enemy" {
                self.kill_enemy(Some(i), j, observe)?;
            } else {
                self.remove_ally(i, j, "killed", false, observe)?;
            }
        }
        // The frozen injury callback defers the fill until the entire HP hit
        // has settled, even if that hit interrupted the skill or killed its owner.
        if injury.deferred_anger > 0. && self.units[i].alive {
            self.element_hit(j, i, "anger", injury.deferred_anger)?;
        }
        Ok(())
    }

    pub(super) fn ally_damaged_skill(
        &mut self,
        j: usize,
        observe: &mut impl FnMut(&str, Option<u64>, &Self) -> Result<()>,
    ) -> Result<()> {
        if self.units[j]
            .skill
            .as_ref()
            .is_some_and(|sk| sk["noSkill"] != true && sk["spType"] == "hurt")
        {
            self.gain_sp(j, 1., "hurt", false)?;
        }
        let u = &self.units[j];
        if let Some(sk) = u.skill.as_ref()
            && sk["noSkill"] != true
            && sk["rule"] == "TAKE_DAMAGE"
            && sk["charges"].as_f64().unwrap_or(0.) >= 1.
            && sk["pending"] != true
            && !(sk["active"] == true
                && matches!(sk["kind"].as_str(), Some("duration" | "ammo" | "toggle")))
            && u.active()
            && !u.hidden
            && !u.stunned()
            && !u.flag("silence")
            && !(sk["manual"] == true
                && sk["opReadyAt"]
                    .as_f64()
                    .is_some_and(|t| self.time < t - EPS))
        {
            let mut sk = sk.clone();
            self.start_duration(j, &mut sk, observe)?;
            self.units[j].skill = Some(sk);
        }
        Ok(())
    }

    pub(super) fn credit_damage(&mut self, i: usize, dealt: f64) -> Result<()> {
        let s = &mut self.units[i];
        let e = s.extras.as_mut().ok_or("missing damage credit stats")?;
        e["dmg"] = json!(e["dmg"].as_f64().ok_or("missing damage counter")? + dealt);
        if s.side == "ally"
            && let Some(p) = self
                .players
                .iter_mut()
                .find(|p| Some(&p.id) == s.owner.as_ref())
        {
            let pc = p.counters.as_mut().ok_or("missing player counters")?;
            pc["damageDealt"] = json!(
                pc["damageDealt"]
                    .as_f64()
                    .ok_or("missing player damage counter")?
                    + dealt
            );
        }
        Ok(())
    }

    pub(super) fn record_leak(&mut self, i: usize, timeout: bool) -> Result<()> {
        let u = &self.units[i];
        let meta = &u.spawn_meta;
        let counted = meta["counted"].as_bool().ok_or("missing leak counted")?;
        let in_total = meta["inTotal"].as_bool().ok_or("missing leak total flag")?;
        let half = if js_round(u.position[0]) >= 11.0 {
            "R"
        } else {
            "L"
        };
        let recipient = if timeout {
            self.players
                .iter()
                .position(|p| Some(&p.id) == u.owner.as_ref())
        } else {
            self.players
                .iter()
                .position(|p| p.half.as_deref() == Some(half))
                .or_else(|| (!self.players.is_empty()).then_some(0))
        };
        let life = self.lifecycle.as_mut().ok_or("missing leak lifecycle")?;
        if let Some(j) = recipient {
            let c = self.players[j]
                .counters
                .as_mut()
                .ok_or("missing player leak counters")?;
            let mut entry = json!({"enemyKey":u.def_id,"mods":meta["mods"],"lpr":meta["lpr"].as_f64().unwrap_or(1.0),
                "sourcePlayerId":if meta["sourcePlayerId"].is_null(){json!(u.owner)}else{meta["sourcePlayerId"].clone()},
                "tag":meta["tag"],"counted":counted||u.leader,"boss":if u.leader{json!(true)}else{json!({"$undefined":true})},"spawned":true});
            if meta["uniteRuntime"] == true {
                entry["uniteRuntime"] = json!(true);
            }
            c["leaked"]
                .as_array_mut()
                .ok_or("missing player leaks")?
                .push(entry);
            if counted || u.leader {
                c["perfect"] = json!(false)
            }
            if in_total {
                c["leakedInTotal"] = json!(
                    c["leakedInTotal"]
                        .as_u64()
                        .ok_or("missing player leak total")?
                        + 1
                );
            }
        }
        if counted {
            life["leakedCount"] =
                json!(life["leakedCount"].as_u64().ok_or("missing leak count")? + 1);
        }
        if in_total {
            life["leakedInTotal"] =
                json!(life["leakedInTotal"].as_u64().ok_or("missing leak total")? + 1);
        }
        life["resolved"] = json!(
            (life["killedInTotal"].as_u64().ok_or("missing kills")?
                + life["leakedInTotal"].as_u64().ok_or("missing leaks")?)
            .min(self.total.into())
        );
        Ok(())
    }

    pub(super) fn leak_enemy(&mut self, i: usize) -> Result<()> {
        let id = self.units[i].id;
        self.record_leak(i, false)?;
        self.remove_enemy_state(i, "leak")?;
        self.death_handlers(None, i, &mut |_, _, _| Ok(()))?;
        self.lifecycle.as_mut().unwrap()["release"]
            .as_array_mut()
            .ok_or("missing release queue")?
            .push(json!(id));
        self.event(json!(["leak", id]));
        if self.match_lp.is_some() {
            let cost = self.units[i].spawn_meta["lpr"]
                .as_f64()
                .filter(|v| *v >= 0.0)
                .unwrap_or(1.0);
            self.debit_match_lp(cost);
        }
        if self.hooks.get("enemyLeak").is_some_and(|h| !h.is_empty()) {
            return Err("unmapped enemyLeak subscription".into());
        }
        Ok(())
    }

    fn remove_enemy_state(&mut self, j: usize, reason: &str) -> Result<()> {
        let u = &mut self.units[j];
        u.act_mut().cut_stand(self.time);
        u.alive = false;
        u.deployed = false;
        u.removed = true;
        if u.skill_active {
            return Err("enemy skill interrupted on removal".into());
        }
        let ext = u.extras.as_mut().ok_or("missing enemy state")?;
        ext["deathAt"] = json!(self.time);
        ext["removedReason"] = json!(reason);
        self.unblock_enemy(j)?;
        self.board.as_mut().unwrap().enemies_dirty = true;
        Ok(())
    }
    pub(super) fn kill_enemy(
        &mut self,
        killer: Option<usize>,
        j: usize,
        observe: &mut impl FnMut(&str, Option<u64>, &Self) -> Result<()>,
    ) -> Result<()> {
        self.units[j].hp = 0.0;
        self.kill_hooks(killer, j)?;
        if !self.units[j].alive {
            return Ok(());
        }
        if self.units[j].hp > 0.0 && !self.units[j].boss_pool {
            self.units[j].read_stats()?;
            self.units[j].hp = self.units[j]
                .hp
                .min(self.units[j].cached_max.ok_or("missing revived HP cap")?);
            return Ok(());
        }
        self.units[j].hp = 0.0;
        let u = &mut self.units[j];
        let id = u.id;
        let meta = &u.spawn_meta;
        if meta["bounty"]["coins"].as_f64().unwrap_or(0.0) > 0.0 {
            return Err(format!("enemy {id} kill bounty"));
        }
        let (counted, in_total) = if u.is_salt_cannon() {
            (false, false)
        } else {
            (
                meta["counted"].as_bool().ok_or("missing counted flag")?,
                meta["inTotal"].as_bool().ok_or("missing inTotal flag")?,
            )
        };
        let owner = u.owner.clone();
        self.remove_enemy_state(j, "killed")?;
        let life = self.lifecycle.as_mut().unwrap();
        let player = self
            .players
            .iter_mut()
            .find(|p| Some(&p.id) == owner.as_ref());
        let mut counters = player
            .map(|p| p.counters.as_mut().ok_or("missing player counters"))
            .transpose()?;
        for (key, enabled) in [("killed", counted), ("killedInTotal", in_total)] {
            if enabled {
                life[key] = json!(life[key].as_u64().ok_or("missing battle kill counter")? + 1);
                if let Some(p) = counters.as_mut() {
                    p[key] = json!(p[key].as_u64().ok_or("missing player kill counter")? + 1);
                }
            }
        }
        let resolved = life["killedInTotal"].as_u64().ok_or("missing kill count")?
            + life["leakedInTotal"].as_u64().ok_or("missing leak count")?;
        life["resolved"] = json!(resolved.min(self.total.into()));
        if let Some(i) = killer {
            let stats = self.units[i].extras.as_mut().unwrap();
            stats["kills"] = json!(stats["kills"].as_u64().ok_or("missing killer counter")? + 1);
        }
        self.event(json!(["die", id, "killed"]));
        observe("enemyRemoved", Some(id.into()), self)?;
        self.death_handlers(killer, j, observe)?;
        self.lifecycle.as_mut().unwrap()["release"]
            .as_array_mut()
            .ok_or("invalid release queue")?
            .push(json!(id));
        Ok(())
    }

    pub(super) fn remove_ally(
        &mut self,
        i: usize,
        j: usize,
        reason: &str,
        permanent: bool,
        observe: &mut impl FnMut(&str, Option<u64>, &Self) -> Result<()>,
    ) -> Result<()> {
        self.remove_ally_with_credit(
            (reason == "killed").then_some(i),
            j,
            reason,
            permanent,
            observe,
        )
    }

    pub(super) fn remove_ally_with_credit(
        &mut self,
        killer: Option<usize>,
        j: usize,
        reason: &str,
        permanent: bool,
        observe: &mut impl FnMut(&str, Option<u64>, &Self) -> Result<()>,
    ) -> Result<()> {
        if reason == "killed" {
            self.kill_hooks(killer, j)?;
            if !self.units[j].alive {
                self.units[j].hp = 0.0;
                return Ok(());
            }
            if self.units[j].hp > 0.0 {
                self.units[j].read_stats()?;
                self.units[j].hp = self.units[j].hp.min(
                    self.units[j]
                        .cached_max
                        .ok_or("missing revived maximum HP")?,
                );
                return Ok(());
            }
        }
        let t = &mut self.units[j];
        let id = t.id;
        let ext = t.extras.as_mut().unwrap();
        ext["deathAt"] = json!(self.time);
        ext["removedReason"] = json!(reason);
        t.alive = false;
        t.deployed = false;
        t.act_mut().cut_stand(self.time);
        if t.skill_active {
            let mut sk = t.skill.take().ok_or("missing interrupted skill")?;
            self.end_duration(j, &mut sk, observe)?;
            self.units[j].skill = Some(sk);
        }
        let t = &mut self.units[j];
        let held = std::mem::take(&mut t.act_mut().blocking);
        let cell = t.tile[0] * 21 + t.tile[1];
        if let Some(slot) = self
            .board
            .as_mut()
            .unwrap()
            .occupants
            .get_mut(cell as usize)
            && *slot == Some(id)
        {
            *slot = None;
        }
        for e in held {
            let k = self.lookup(e)?;
            let u = &mut self.units[k];
            if u.act().blocked_by == Some(id) {
                u.act_mut().blocked_by = None;
                self.stealth_after_release(k)?;
            }
        }
        let buffs = std::mem::take(&mut *self.units[j].buffs);
        for b in buffs {
            if b.details.as_ref().ok_or("missing buff persistence")?["persist"] == true {
                self.units[j].buffs.push(b)
            } else if b.visible || b.status.is_some() {
                self.event(json!(["status", id, b.status.unwrap_or(b.key), 0]));
            }
        }
        self.units[j].invalidate_stats();
        if self.units[j].kind == "op" && !permanent {
            self.schedule_return(j, reason == "killed")?
        } else {
            self.units[j].removed = true;
            self.pursuing_tokens.retain(|&index| index != j);
        }
        if self.units[j].is_stage_crate() {
            self.clear_crate_tile(self.units[j].tile)?;
        }
        self.event(json!(["die", id, reason]));
        self.death_handlers(killer, j, observe)?;
        if !self.units[j].removed {
            return Ok(());
        }
        self.lifecycle.as_mut().unwrap()["release"]
            .as_array_mut()
            .ok_or("invalid release queue")?
            .push(json!(id));
        Ok(())
    }
}
