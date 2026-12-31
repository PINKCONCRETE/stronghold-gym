use super::{Field, Result};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub(super) enum CoverageMode {
    Reflection,
    Mark,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct InjuryAura {
    pub(super) mode: CoverageMode,
    pub(super) key: String,
    pub(super) observer: String,
    pub(super) scale: f64,
    // Captured operator definitions with the same charId, including undeployed copies.
    pub(super) peers: Vec<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(tag = "effect", rename_all = "snake_case", deny_unknown_fields)]
pub(super) enum DeployTalent {
    StylingDevice {
        defense: f64,
        duration: f64,
        layers: u32,
    },
    WaitingCost {
        cut: f64,
        cap: f64,
        every: bool,
    },
    AstesiaReset,
    FirstAttack {
        atk: f64,
    },
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
enum StatCondition {
    ApoptosisInRange,
    Grounded,
    Blocking,
    Unblocked,
    Always,
    HpAbove,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct ConditionalStat {
    key: String,
    condition: StatCondition,
    gate: Option<f64>,
    mods: Value,
    flags: Value,
}
pub(super) struct AlliedAura<'a> {
    pub key: &'a str,
    pub professions: &'a [String],
    pub members: Option<&'a [super::EntityId]>,
    pub grid: Option<&'a Value>,
    pub skill: Option<&'a str>,
    pub mods: &'a Value,
    pub strength: f64,
    pub interval: f64,
}
impl Field {
    pub(super) fn allied_aura(&mut self, i: usize, aura: AlliedAura<'_>) -> Result<()> {
        let AlliedAura {
            key,
            professions,
            members,
            grid,
            skill,
            mods,
            strength,
            interval,
        } = aura;
        if !self.units[i].active() {
            return Ok(());
        }
        let source = self.units[i].id;
        let selected_skill = skill.is_none_or(|id| {
            self.units[i]
                .skill
                .as_ref()
                .is_some_and(|sk| sk["active"] == true && sk["id"] == id)
        });
        let cells = grid
            .map(|g| {
                super::skill_windows::base_range(
                    &self.units[i],
                    &json!({"grid":g,"extraKeys":[]}),
                    0,
                )
            })
            .transpose()?;
        let mut audience = Vec::new();
        for n in 0..self.allies.len() {
            let j = self.lookup(self.allies[n])?;
            let u = &mut self.units[j];
            if !u.active() || u.kind == "device" {
                continue;
            }
            if i != j {
                u.read_stats()?;
                if u.flag("isolated") {
                    continue;
                }
            }
            audience.push(j);
        }
        for j in audience {
            let u = &self.units[j];
            if !selected_skill
                || members.is_some_and(|ids| !ids.contains(&u.id))
                || cells
                    .as_ref()
                    .is_some_and(|v| j == i || !v.contains(&(u.tile[0] * 21 + u.tile[1])))
            {
                continue;
            }
            if !professions.is_empty()
                && (u.kind != "op"
                    || !u
                        .deployment
                        .as_ref()
                        .and_then(|d| d.profession.as_ref())
                        .is_some_and(|p| professions.contains(p)))
            {
                continue;
            }
            if let Some(b) = u.buffs.iter().find(|b| b.key == key)
                && b.source != Some(source)
                && b.data.as_ref().and_then(|d| d["v"].as_f64()).unwrap_or(0.0) > strength
                && b.time_left.unwrap_or(f64::INFINITY) > 0.05
            {
                continue;
            }
            self.replace(j, key, interval + 0.1, Some(source), mods.clone())?;
            let b = self.units[j]
                .buffs
                .iter_mut()
                .find(|b| b.key == key)
                .unwrap();
            b.data = Some(json!({"v":strength}));
            b.details.as_mut().ok_or("missing aura buff details")?["tags"] = json!(["aura"]);
        }
        Ok(())
    }

    // Each member supplies an independent, short-lived regeneration aura.
    // It changes HP recovery, bypassing noHeal. Element recovery is a pulse.
    pub(super) fn doc_recovery(
        &mut self,
        pid: &str,
        members: &[super::EntityId],
        ratio: f64,
        element: bool,
    ) -> Result<()> {
        if ratio <= 0. {
            return Ok(());
        }
        for &source in members {
            let i = self.lookup(source)?;
            if !self.units[i].active() {
                continue;
            }
            let amount = ratio * self.units[i].attack()?;
            if amount <= 0. {
                continue;
            }
            let key = format!("bond:doc:regen:{source}");
            for idx in 0..self.allies.len() {
                let j = self.lookup(self.allies[idx])?;
                let t = &self.units[j];
                if !t.active()
                    || t.removed
                    || t.owner.as_deref() != Some(pid)
                    || t.side != "ally"
                    || !matches!(t.kind.as_str(), "op" | "token")
                    || !self.units[i].range.contains(&(t.tile[0] * 21 + t.tile[1]))
                {
                    continue;
                }
                if element {
                    self.heal_element(j, amount)?;
                } else {
                    self.replace(j, &key, 0.5, Some(source), json!({"hpRegen":amount}))?;
                }
            }
        }
        Ok(())
    }

    pub(super) fn allies_in_grid(&mut self, i: usize) -> Result<Vec<usize>> {
        let mut selected = Vec::new();
        for n in 0..self.allies.len() {
            let j = self.lookup(self.allies[n])?;
            let a = &self.units[j];
            if !a.active()
                || a.hidden
                || a.kind == "device"
                || !self.units[i].range.contains(&(a.tile[0] * 21 + a.tile[1]))
            {
                continue;
            }
            if j != i {
                self.units[j].read_stats()?;
                if self.units[j].flag("isolated") {
                    continue;
                }
            }
            selected.push(j);
        }
        Ok(selected)
    }

    pub(super) fn blocked_pulse(&mut self, i: usize, burn: f64, arts: f64) -> Result<()> {
        let u = &self.units[i];
        if !u.active() || u.removed || u.hidden {
            return Ok(());
        }
        for id in u.act().blocking.clone() {
            let j = self.lookup(id)?;
            if !self.units[j].alive {
                continue;
            }
            if burn > 0. {
                self.units[i].read_stats()?;
                let raw = self.units[i].attack()? * burn;
                self.element_hit(i, j, "burn", raw)?;
            }
            if arts > 0. && self.units[j].alive {
                self.units[i].read_stats()?;
                let raw = self.units[i].attack()? * arts;
                self.direct_hit_observed(i, j, "arts", raw, false, &mut |_, _, _| Ok(()))?;
            }
        }
        Ok(())
    }

    pub(super) fn city_rest(
        &mut self,
        i: usize,
        count: f64,
        hp: f64,
        element: f64,
        interval: f64,
        shared: bool,
    ) -> Result<()> {
        let u = &self.units[i];
        if !u.active() || u.removed || u.hidden {
            return Ok(());
        }
        let mut ops: Vec<_> = self
            .allies
            .iter()
            .map(|id| self.index[id])
            .filter(|j| {
                let a = &self.units[*j];
                a.active() && !a.hidden && a.kind == "op" && a.owner == u.owner
            })
            .collect();
        if (ops.len() as f64) < count {
            return Ok(());
        }
        if !(shared && u.skill_active) {
            ops.clear();
            ops.push(i);
        }
        for j in ops {
            if hp > 0. {
                self.units[j].read_stats()?;
                let raw = self.units[j]
                    .cached_max
                    .ok_or("missing max HP for city aura")?
                    * hp
                    * interval;
                self.units[i].read_stats()?;
                self.apply_heal_visibility(i, j, raw, true)?;
            }
            if element > 0. {
                self.units[j].read_stats()?;
                let raw = self.units[j]
                    .cached_max
                    .ok_or("missing max HP for element recovery")?
                    * element
                    * interval;
                self.heal_element(j, raw)?;
            }
        }
        Ok(())
    }

    pub(super) fn ash_aura(&mut self, i: usize, hp: f64, resist: f64, active: f64) -> Result<()> {
        let u = &self.units[i];
        if !u.active() || u.removed || u.hidden {
            return Ok(());
        }
        let factor = if u.skill_active { active } else { 1. };
        let source = u.id;
        for j in self.allies_in_grid(i)? {
            self.replace(
                j,
                "agoat2:ash",
                0.75,
                Some(source),
                json!({"hpPct":hp*factor}),
            )?;
            self.units[j]
                .buffs
                .iter_mut()
                .find(|b| b.key == "agoat2:ash")
                .unwrap()
                .data = Some(json!({"epCut":(resist*factor).min(1.)}));
        }
        Ok(())
    }

    pub(super) fn airborne_aura(
        &mut self,
        i: usize,
        key: &str,
        resist: f64,
        block: f64,
    ) -> Result<()> {
        if !self.units[i].active() {
            return Ok(());
        }
        let owner = self.units[i].id;
        for j in self.allies_in_grid(i)? {
            self.units[j].read_stats()?;
            if !self.units[j].flag("liftoff") && !self.units[j].act().fly {
                continue;
            }
            if resist > 0.0 {
                self.hold_protect_from(j, owner, resist, 0.5)?;
            }
            if block > 0.0 {
                self.replace(j, key, 0.5, Some(owner), json!({"blockCnt":block}))?;
                let buff = self.units[j]
                    .buffs
                    .iter_mut()
                    .find(|b| b.key == key)
                    .unwrap();
                buff.details
                    .as_mut()
                    .ok_or("missing airborne aura description")?["tags"] = json!(["talent"]);
            }
        }
        Ok(())
    }

    pub(super) fn burn_tiles(
        &mut self,
        i: usize,
        interval: f64,
        duration: f64,
        slow: f64,
    ) -> Result<()> {
        let u = &mut self.units[i];
        if !u.active() || u.removed {
            return Ok(());
        }
        let memory = &mut u.extras.as_mut().unwrap()["memory"];
        let tile_set = &memory["blazeTiles"];
        if tile_set.is_null() {
            return Ok(());
        }
        let tiles: Vec<i32> = serde_json::from_value(tile_set["$set"].clone())
            .map_err(|e| format!("invalid Blaze tile set: {e}"))?;
        if tiles.is_empty() {
            return Ok(());
        }
        let mut acc = memory["blazeAcc2"].as_f64().unwrap_or(0.0) + interval;
        let pulse = acc >= 1.0 - super::EPS;
        if pulse {
            acc -= 1.0;
        }
        memory["blazeAcc2"] = json!(acc);
        let key = format!("blaze2:ground:{}", u.id);
        for n in 0..self.enemies.len() {
            let j = self.lookup(self.enemies[n])?;
            let e = &mut self.units[j];
            if !e.alive || e.hidden {
                continue;
            }
            e.read_stats()?;
            if e.flag("levitate") || (!e.flag("groundbind") && (e.act().fly || e.flag("float"))) {
                continue;
            }
            let inside = if e.has_body_rect {
                super::selection::BodyRect::from_unit(e, &self.spawn_config.defs)?
                    .keys()
                    .any(|k| tiles.contains(&i32::from(k)))
            } else {
                let row = e.position[1].round_ties_even() as i32;
                let col = e.position[0].round_ties_even() as i32;
                (0..19).contains(&row)
                    && (0..21).contains(&col)
                    && tiles.contains(&(row * 21 + col))
            };
            if inside {
                self.refresh_plain(j, &key, duration, None, ("moveMul", (1.0 + slow).max(0.0)))?;
                if pulse {
                    return Err(format!(
                        "Blaze ground arts and elemental damage on {}",
                        self.units[j].id
                    ));
                }
            }
        }
        Ok(())
    }

    pub(super) fn team_pulse(
        &mut self,
        i: usize,
        key: &str,
        duration: f64,
        mods: Value,
    ) -> Result<()> {
        let mut audience = Vec::new();
        for n in 0..self.allies.len() {
            let j = self.lookup(self.allies[n])?;
            let u = &mut self.units[j];
            if !u.active() || u.kind == "device" {
                continue;
            }
            if i != j {
                u.read_stats()?;
                if u.flag("isolated") {
                    continue;
                }
            }
            audience.push(j);
        }
        for j in audience {
            self.refresh_plain(j, key, duration, None, &mods)?;
        }
        Ok(())
    }

    pub(super) fn arcane_reveal(&mut self, members: &[u32]) -> Result<()> {
        let key = "bond:arcane:reveal";
        for n in 0..self.enemies.len() {
            let j = self.lookup(self.enemies[n])?;
            let held = self.units[j].buffs.iter().any(|b| b.key == key);
            let mut inside = false;
            if self.units[j].alive {
                self.units[j].read_stats()?;
                if self.units[j].flag("stealth") {
                    for &id in members {
                        let m = &self.units[self.lookup(id)?];
                        if m.active()
                            && self.units[j].body_overlaps(&self.spawn_config.defs, &m.range)?
                        {
                            inside = true;
                            break;
                        }
                    }
                }
            }
            if inside && !held {
                self.indefinite_buff(j, key, Value::Null, false)?;
                self.units[j]
                    .buffs
                    .iter_mut()
                    .find(|b| b.key == key)
                    .unwrap()
                    .flags = json!({"reveal":true});
            } else if !inside && held {
                self.remove_layer_buff(j, key)?;
            }
        }
        Ok(())
    }

    pub(super) fn weightless_aura(&mut self, i: usize, key: &str, ratio: f64) -> Result<()> {
        let owner = self.units[i].id;
        let mut in_range = Vec::new();
        if self.units[i].active() {
            let board = self.board.as_ref().ok_or("missing range buckets")?;
            let buckets = if self.units[i].extras.as_ref().unwrap()["combat"]["rangeTiles"] == true
            {
                &board.tile_buckets
            } else {
                &board.buckets
            };
            for key in &self.units[i].range {
                if let Some(row) = buckets.get(*key) {
                    for id in row {
                        if !in_range.contains(id) {
                            in_range.push(*id);
                        }
                    }
                }
            }
            let mut accepted = Vec::new();
            let spec = json!({"canHitFly":true});
            for id in in_range {
                let j = self.lookup(id)?;
                if self.units[j].selectable(&spec)? {
                    accepted.push(id);
                }
            }
            in_range = accepted;
        }
        for n in 0..self.enemies.len() {
            let id = self.enemies[n];
            let j = self.lookup(id)?;
            let u = &mut self.units[j];
            if !u.alive {
                continue;
            }
            let mine = u.buffs.iter().position(|b| b.key == key);
            let mut want = in_range.contains(&id);
            if want {
                u.read_stats()?;
                want = u.hp / u.cached_max.ok_or("missing weightless target max HP")?
                    > ratio + 1e-9
                    && !u
                        .buffs
                        .iter()
                        .any(|b| b.status.as_deref() == Some("weightless") && b.key != key);
            }
            if let Some(k) = mine {
                if !want && u.buffs[k].source == Some(owner) {
                    u.buffs.remove(k);
                    u.invalidate_stats();
                    if !u
                        .buffs
                        .iter()
                        .any(|b| b.status.as_deref().unwrap_or(&b.key) == "weightless")
                    {
                        self.event(json!(["status", id, "weightless", 0]));
                    }
                }
            } else if want {
                let emit = !u
                    .buffs
                    .iter()
                    .any(|b| b.status.as_deref().unwrap_or(&b.key) == "weightless");
                self.indefinite_buff(j, key, json!({"massFlat":-1}), false)?;
                let b = self.units[j]
                    .buffs
                    .iter_mut()
                    .find(|b| b.key == key)
                    .unwrap();
                b.status = Some("weightless".into());
                b.visible = true;
                b.source = Some(owner);
                if emit {
                    self.event(json!(["status", id, "weightless", 1]));
                }
            }
        }
        Ok(())
    }

    /// Run a single registered callback from its exported entry, for offline differential tests.
    pub fn deploy_coverage_boundary(
        &mut self,
        index: usize,
        target: u32,
        initial: bool,
    ) -> Result<()> {
        let h = self
            .hooks
            .get("deploy")
            .and_then(|l| l.get(index))
            .cloned()
            .ok_or("missing deploy registration")?;
        let t = self.lookup(target)?;
        if h.once {
            return Err("one-shot deployment registration".into());
        }
        if let super::Rule::DeployBond(rule) = &h.rule {
            return self.deploy_bond(t, h.owner, initial, rule);
        }
        let o = self.lookup(h.owner.ok_or("missing registration owner")?)?;
        match h.rule {
            super::Rule::Stylist { stock, token } if o == t => {
                self.stylist_deploy(o, stock, token.as_ref(), initial, &mut |_, _, _| Ok(()))
            }
            super::Rule::Wildfire { sp, aspd, max_rule } => self.wildfire(o, t, sp, aspd, max_rule),
            super::Rule::ConditionalStat(rule) => self.conditional_deploy(o, t, &rule),
            super::Rule::Librator { initial } if o == t => self.librator_stance(o, Some(initial)),
            super::Rule::DeployTalent(rule) => self.deploy_talent(o, t, &rule),
            super::Rule::InjuryAura(aura) => self.sync_injury_aura(o, &aura, None),
            other => Err(format!("unsupported isolated deployment {other:?}")),
        }
    }
    // The three current deployment entry points are placement, summon, and enemy spawn.
    // A future movement event also supplies the frozen hook's move flag.
    pub(super) fn deploy_talent(
        &mut self,
        owner: usize,
        target: usize,
        rule: &DeployTalent,
    ) -> Result<()> {
        match *rule {
            DeployTalent::StylingDevice {
                defense,
                duration,
                layers,
            } => {
                if owner != target || duration <= 0.0 {
                    return Ok(());
                }
                let source = &self.units[owner];
                let [row, col] = source.tile;
                let delta = match source.extras.as_ref().and_then(|e| e["dir"].as_str()) {
                    Some("RIGHT") => 1,
                    Some("LEFT") => -1,
                    Some("UP") => 21,
                    Some("DOWN") => -21,
                    _ => return Err("styling device has no facing".into()),
                };
                // Battle.unitAt queries the occupied-cell array by its linear key.
                let cell = row * 21 + col + delta;
                let Some(id) = usize::try_from(cell)
                    .ok()
                    .and_then(|k| self.board.as_ref()?.occupants.get(k).copied().flatten())
                else {
                    return Ok(());
                };
                let i = self.lookup(id)?;
                let u = &self.units[i];
                if !u.alive || u.kind != "op" || u.side != "ally" {
                    return Ok(());
                }
                let extra = u.extras.as_ref().ok_or("missing recipient profile")?;
                if extra["combat"]["attack"] != "melee"
                    && extra
                        .get("positionClass")
                        .ok_or("missing deployment position class")?
                        != "MELEE"
                {
                    return Ok(());
                }
                let dev = self.units[owner].id;
                if defense > 0.0 {
                    self.replace(
                        i,
                        "robrta:def",
                        duration,
                        Some(dev),
                        json!({"defPct":defense}),
                    )?;
                    let buff = self.units[i]
                        .buffs
                        .iter_mut()
                        .find(|b| b.key == "robrta:def")
                        .unwrap();
                    buff.details
                        .as_mut()
                        .ok_or("missing talent buff metadata")?["tags"] = json!(["talent"]);
                }
                if layers > 0 {
                    let key = "robrta:shield";
                    let prior = self.units[i]
                        .buffs
                        .iter()
                        .any(|b| b.status.as_deref().unwrap_or(&b.key) == key);
                    self.replace(i, key, duration, Some(dev), Value::Null)?;
                    let buff = self.units[i]
                        .buffs
                        .iter_mut()
                        .find(|b| b.key == key)
                        .unwrap();
                    buff.visible = true;
                    let details = buff.details.as_mut().ok_or("missing shield metadata")?;
                    details["tags"] = json!(["talent"]);
                    details["shieldHits"] = json!(layers);
                    if !prior {
                        self.event(json!(["status", id, key, 1]));
                    }
                }
            }
            DeployTalent::AstesiaReset => {
                if owner == target {
                    let memory = &mut self.units[owner]
                        .extras
                        .as_mut()
                        .ok_or("missing sky state")?["memory"];
                    memory["astesiAcc"] = json!(0);
                    memory["astesiN"] = json!(0);
                    self.remove_layer_buff(owner, "astesi:sky")?;
                }
            }
            DeployTalent::FirstAttack { atk } => {
                let unit = &mut self.units[target];
                let memory = &mut unit.extras.as_mut().ok_or("missing deployment state")?["memory"];
                if owner == target && memory["bdhkgtFirst"] != true {
                    memory["bdhkgtFirst"] = json!(true);
                    self.talent_stat_buff(target, "bdhkgt:first", json!({"atkPct": atk}))?;
                }
            }
            DeployTalent::WaitingCost { cut, cap, every } if owner == target => {
                let extra = self.units[owner]
                    .extras
                    .as_mut()
                    .ok_or("missing deployment state")?;
                let count = extra["wildManeDeploys"]
                    .as_u64()
                    .ok_or("missing Wild Mane deploy count")?
                    + 1;
                extra["wildManeDeploys"] = json!(count);
                if !every && count > 1 {
                    return Ok(());
                }
                for n in 0..self.allies.len() {
                    let j = self.lookup(self.allies[n])?;
                    if j == owner || self.units[j].owner != self.units[owner].owner {
                        continue;
                    }
                    let a = &mut self.units[j];
                    if a.kind != "op"
                        || a.alive
                        || a.removed
                        || a.deployment.as_ref().and_then(|d| d.profession.as_deref())
                            != Some("WARRIOR")
                    {
                        continue;
                    }
                    let mem = &mut a.extras.as_mut().ok_or("missing reserve state")?["memory"];
                    let done = mem["wildmnCut"].as_f64().unwrap_or(0.0);
                    let cost = a.base["cost"].as_f64().ok_or("missing reserve base cost")?;
                    let discount = cut.min(cap - done).min(cost);
                    if discount > 0.0 {
                        a.base["cost"] = json!(cost - discount);
                        mem["wildmnCut"] = json!(done + discount);
                    }
                }
            }
            DeployTalent::WaitingCost { .. } => {
                let a = &mut self.units[target];
                let mem = &mut a.extras.as_mut().ok_or("missing deployment state")?["memory"];
                if let Some(discount) = mem["wildmnCut"].as_f64().filter(|v| *v > 0.0) {
                    let cost = a.base["cost"]
                        .as_f64()
                        .ok_or("missing deployment base cost")?;
                    a.base["cost"] = json!(cost + discount);
                    mem["wildmnCut"] = json!(0);
                }
            }
        }
        Ok(())
    }

    fn talent_stat_buff(&mut self, owner: usize, key: &str, mods: Value) -> Result<()> {
        self.indefinite_buff(owner, key, mods, false)?;
        let buff = self.units[owner]
            .buffs
            .iter_mut()
            .find(|b| b.key == key)
            .ok_or("missing talent buff")?;
        buff.details
            .as_mut()
            .ok_or("missing talent buff metadata")?["tags"] = json!(["talent"]);
        Ok(())
    }

    pub(super) fn conditional_deploy(
        &mut self,
        owner: usize,
        target: usize,
        rule: &ConditionalStat,
    ) -> Result<()> {
        if owner == target
            && self
                .lifecycle
                .as_ref()
                .is_some_and(|l| l["started"] == true)
        {
            self.check_stat_condition(owner, rule)?;
        }
        Ok(())
    }
    pub(super) fn check_stat_condition(&mut self, i: usize, rule: &ConditionalStat) -> Result<()> {
        let mut seen = false;
        if self.units[i].active() && matches!(rule.condition, StatCondition::ApoptosisInRange) {
            let keys = self.units[i].range.clone();
            for id in self.range_candidates(&keys, &json!({"canHitFly":true}))? {
                if self.units[self.lookup(id)?]
                    .buffs
                    .iter()
                    .any(|b| b.key == "apoptosisBurst")
                {
                    seen = true;
                    break;
                }
            }
        }
        let u = &mut self.units[i];
        let want = u.active()
            && match rule.condition {
                StatCondition::Always => true,
                StatCondition::Grounded => !u.flag("liftoff"),
                StatCondition::ApoptosisInRange => seen,
                StatCondition::Blocking => !u.act().blocking.is_empty(),
                StatCondition::Unblocked => u.act().blocking.is_empty(),
                StatCondition::HpAbove => {
                    u.read_stats()?;
                    let max = u
                        .cached_max
                        .ok_or("missing maximum health for conditional talent")?;
                    let ratio = if max > 0.0 { u.hp / max } else { 0.0 };
                    ratio > rule.gate.ok_or("missing conditional health threshold")?
                }
            };
        let present = u.buffs.iter().position(|b| b.key == rule.key);
        if want && present.is_none() {
            self.talent_stat_buff(i, &rule.key, rule.mods.clone())?;
            let buff = self.units[i]
                .buffs
                .iter_mut()
                .find(|b| b.key == rule.key)
                .unwrap();
            buff.flags = rule.flags.clone();
        } else if !want && let Some(n) = present {
            let buff = &u.buffs[n];
            if buff.visible || buff.status.is_some() || buff.on_remove.is_some() {
                return Err(format!("custom conditional talent removal {}", rule.key));
            }
            u.buffs.remove(n);
            u.invalidate_stats();
        }
        Ok(())
    }

    /// The idle stance cannot block. Match releaseBlocked's replacement of the
    /// whole ordered list before invoking an enemy's stealth transition.
    pub(super) fn librator_stance(&mut self, i: usize, ramp: Option<f64>) -> Result<()> {
        if let Some(value) = ramp {
            self.units[i]
                .extras
                .as_mut()
                .ok_or("missing librator stats")?["trait"]["ramp"] = json!(value);
            if value > 0.0 {
                self.indefinite_buff(i, "trait:libratorRamp", json!({"atkPct":value}), false)?;
            } else {
                self.remove_layer_buff(i, "trait:libratorRamp")?;
            }
        }
        if self.units[i].skill_active {
            return self.remove_layer_buff(i, "trait:libratorBlock");
        }
        if self.units[i].alive {
            self.indefinite_buff(i, "trait:libratorBlock", json!({"blockCnt":-99}), false)?;
        }
        self.release_blocked(i)
    }

    pub(super) fn release_blocked(&mut self, i: usize) -> Result<()> {
        let blocker = self.units[i].id;
        for id in std::mem::take(&mut self.units[i].act_mut().blocking) {
            let j = self.lookup(id)?;
            if self.units[j].act().blocked_by == Some(blocker) {
                self.units[j].act_mut().blocked_by = None;
                self.stealth_after_release(j)?;
            }
        }
        Ok(())
    }

    pub(super) fn wildfire(
        &mut self,
        owner: usize,
        target: usize,
        sp: [f64; 2],
        aspd: [f64; 2],
        max_rule: bool,
    ) -> Result<()> {
        if owner != target || !self.units[owner].alive {
            return Ok(());
        }
        let mut top = false;
        if max_rule {
            let profile = self.units[owner].act().target_spec.clone();
            for n in 0..self.enemies.len() {
                let j = self.lookup(self.enemies[n])?;
                let enemy = &mut self.units[j];
                let def = self
                    .spawn_config
                    .defs
                    .get(&enemy.def_id)
                    .ok_or("missing enemy definition")?;
                if (enemy.leader || matches!(def["rank"].as_str(), Some("ELITE" | "BOSS")))
                    && enemy.selectable(&profile)?
                    && self.units[j]
                        .body_overlaps(&self.spawn_config.defs, &self.units[owner].range)?
                {
                    top = true;
                    break;
                }
            }
        }
        // The SP callback runs between the two draws and may itself advance RNG.
        let draw = |field: &mut Self, [lo, hi]: [f64; 2]| {
            if hi <= lo {
                0.0
            } else if top {
                hi.ceil() - 1.0
            } else {
                (lo + field.draw() * (hi - lo)).floor()
            }
        };
        let sp = draw(self, sp);
        if sp > 0.0 {
            self.gain_sp(owner, sp, "talent", false)?;
        }
        let speed = draw(self, aspd);
        if speed > 0.0 {
            self.talent_stat_buff(owner, "talent:amgoat:wildfire", json!({"aspd":speed}))?;
        }
        Ok(())
    }

    pub(super) fn sync_injury_aura(
        &mut self,
        owner: usize,
        aura: &InjuryAura,
        target: Option<usize>,
    ) -> Result<()> {
        let unit = &self.units[owner];
        let on = unit.active() && !unit.removed;
        let applies = match aura.mode {
            CoverageMode::Reflection => {
                on && self.allies.iter().find_map(|id| {
                    let j = self.index[id];
                    let a = &self.units[j];
                    (a.active() && !a.removed && aura.peers.contains(&a.def_id)).then_some(j)
                }) == Some(owner)
            }
            CoverageMode::Mark => on && unit.skill_active,
        };
        if let Some(j) = target {
            return self.update_injury_coverage(owner, j, applies, aura);
        }
        let roster = match aura.mode {
            CoverageMode::Reflection => &self.allies,
            CoverageMode::Mark => &self.enemies,
        };
        for n in 0..roster.len() {
            let id = match aura.mode {
                CoverageMode::Reflection => self.allies[n],
                CoverageMode::Mark => self.enemies[n],
            };
            let j = self.lookup(id)?;
            self.update_injury_coverage(owner, j, applies, aura)?;
        }
        Ok(())
    }

    fn update_injury_coverage(
        &mut self,
        owner: usize,
        j: usize,
        applies: bool,
        aura: &InjuryAura,
    ) -> Result<()> {
        let t = &self.units[j];
        let covered = applies
            && t.active()
            && !t.removed
            && match aura.mode {
                CoverageMode::Reflection => {
                    t.side == "ally"
                        && t.kind == "op"
                        && (t.bonds.iter().any(|s| s == "kazimierzShip")
                            || t.nation.as_deref() == Some("kazimierz"))
                }
                CoverageMode::Mark => {
                    t.side == "enemy"
                        && t.body_overlaps(&self.spawn_config.defs, &self.units[owner].range)?
                }
            };
        let held = t.buffs.iter().position(|b| b.key == aura.key);
        if covered && held.is_none() {
            let source = self.units[owner].id;
            self.indefinite_buff(j, &aura.key, Value::Null, false)?;
            let b = self.units[j]
                .buffs
                .iter_mut()
                .find(|b| b.key == aura.key)
                .unwrap();
            b.source = Some(source);
            b.details.as_mut().ok_or("missing injury metadata")?["observeInjury"] =
                json!({"$callback":aura.observer});
        } else if !covered && let Some(n) = held {
            let b = &self.units[j].buffs[n];
            if b.visible || b.status.is_some() || b.on_remove.is_some() {
                return Err(format!("custom injury aura removal {}", aura.key));
            }
            self.units[j].buffs.remove(n);
            self.units[j].invalidate_stats();
        }
        Ok(())
    }
}
