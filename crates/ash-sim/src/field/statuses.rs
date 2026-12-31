pub(super) const RESIST_DECAY: &str =
    "0c7733fad21129946ec1bdc3e4dd9480b14f63aa30062002422ceeeefe8d6053";
pub(super) const VALUED_EXPIRE: &str =
    "19bb74e3ea324e37bf43ecad86c80afd9933689bd0e91ecd430837211854bb89";
use super::{Field, Result, Rule, strike::no_enemy_callback};
use crate::grid::collider_tiles;
use crate::rng::Rng;
use serde_json::{Value, json};

pub(super) enum StatusPayload {
    Plain,
    Strength(f64),
    Attract([i32; 2]),
}

// Descriptors are fixed by the status. Install owned values only on first
// application or if an imported descriptor actually needs to change.
fn descriptor(key: &str) -> &'static (Value, Value) {
    use std::sync::LazyLock;
    macro_rules! rule {
        ($flags:expr, $mods:expr) => {{
            static PAIR: LazyLock<(Value, Value)> = LazyLock::new(|| ($flags, $mods));
            &*PAIR
        }};
    }
    match key {
        "stun" => rule!(json!({"stun":true,"noBlock":true}), Value::Null),
        "silence" => rule!(json!({"silence":true}), Value::Null),
        "bind" => rule!(json!({"bind":true,"noMove":true}), json!({"moveMul":0})),
        "cold" => rule!(json!({"cold":true}), json!({"aspd":-30})),
        "attract" => rule!(json!({"attract":true,"unblockable":true}), Value::Null),
        "reveal" => rule!(json!({"reveal":true}), Value::Null),
        "tremble" => rule!(json!({"tremble":true}), Value::Null),
        "fear" => rule!(json!({"fear":true,"unblockable":true}), Value::Null),
        "freeze" => rule!(json!({"freeze":true,"stun":true}), json!({"resFlat":-15})),
        _ => rule!(Value::Null, json!({"moveMul":0.2})),
    }
}

impl Field {
    pub(super) fn draw(&mut self) -> f64 {
        let mut rng = Rng::from_state(self.rng);
        let value = rng.next_f64();
        self.rng = rng.state();
        value
    }

    pub(super) fn after_damage(
        &mut self,
        source: usize,
        target: usize,
        amount: f64,
        damage_type: &str,
        origin: super::strike::HitOrigin,
        observe: &mut impl FnMut(&str, Option<u64>, &Self) -> Result<()>,
    ) -> Result<()> {
        let ordinary_attack = origin.is_ordinary();
        let count = self.hooks.get("damaged").map_or(0, Vec::len);
        for n in 0..count {
            let hook = &self.hooks["damaged"][n];
            if let Rule::GloveReset { seq } = hook.rule
                && !hook.once
            {
                if hook.owner == Some(self.units[target].id) && amount > 0. {
                    self.reset_glove(target, seq, true)?;
                }
                continue;
            }
            if let Rule::PithstElements { normal, elite } = hook.rule {
                if hook.once || hook.owner.is_none() {
                    return Err("invalid Pithst damaged hook".into());
                }
                if hook.owner == Some(self.units[source].id)
                    && amount > 0.
                    && !matches!(damage_type, "element" | "elemental")
                {
                    self.pithst_elements(source, target, normal, elite)?;
                }
                continue;
            }
            if matches!(&hook.rule,Rule::Unknown{symbol} if symbol==super::injury_runtime::TRACK_HIT)
                && !hook.once
            {
                self.track_carried_damage(
                    hook.owner.ok_or("missing carried-hit owner")?,
                    source,
                    target,
                    origin,
                )?;
                continue;
            }
            if !hook.once
                && matches!(
                    hook.rule,
                    Rule::DamageFilter {
                        filter: super::DamageFilter::EnemyAbility,
                        ..
                    }
                )
            {
                if damage_type == "element" {
                    continue;
                }
                if self.units[target].enemy_ability["list"][0]["taken"]["$callback"]
                    == super::self_fear::TAKEN
                {
                    self.trigger_self_fear(target)?;
                    continue;
                }
            }
            if let Rule::PianistStacks {
                skill,
                key,
                per,
                cap,
            } = &hook.rule
            {
                let u = &self.units[target];
                if hook.once {
                    return Err("one-shot Pianist talent".into());
                }
                if hook.owner != Some(u.id)
                    || !u.skill_active
                    || u.skill.as_ref().is_none_or(|s| s["id"] != skill.as_str())
                    || self.units[source].side != "enemy"
                    || damage_type == "element"
                    || amount <= 0.
                    || *per <= 0.
                    || !u.alive
                {
                    continue;
                }
                let (key, per, cap) = (key.clone(), *per, *cap);
                let u = &mut self.units[target];
                if let Some(b) = u.buffs.iter_mut().find(|b| b.key == key) {
                    self.next_buff_seq = self
                        .next_buff_seq
                        .checked_add(1)
                        .ok_or("buff sequence overflow")?;
                    let info = b
                        .details
                        .as_mut()
                        .ok_or("missing Pianist stacking metadata")?;
                    let max = info["maxStacks"]
                        .as_f64()
                        .ok_or("missing Pianist stack cap")?
                        .max(cap);
                    b.stacks = (b.stacks + 1.0).min(max);
                    info["maxStacks"] = json!(max);
                    b.time_left = None;
                    b.duration = None;
                    b.mods = json!({"atkPct":per});
                    u.invalidate_stats();
                } else {
                    self.indefinite_buff(target, &key, json!({"atkPct":per}), false)?;
                    let info = self.units[target]
                        .buffs
                        .iter_mut()
                        .find(|b| b.key == key)
                        .unwrap()
                        .details
                        .as_mut()
                        .unwrap();
                    info["refresh"] = json!("stack");
                    info["maxStacks"] = json!(cap);
                }
                continue;
            }
            if let Rule::AfterHit { effect } = &hook.rule {
                if hook.once {
                    return Err("one-shot damaged registration".into());
                }
                self.apply_after_hit(
                    hook.owner,
                    source,
                    target,
                    super::strike::DamageKind {
                        ty: damage_type,
                        origin,
                    },
                    &effect.clone(),
                    observe,
                )?;
                continue;
            }
            if matches!(
                hook.rule,
                Rule::DamageFilter {
                    filter: super::DamageFilter::EnemyAbility,
                    ..
                }
            ) && !hook.once
                && ordinary_attack
                && self.units[target].side == "ally"
            {
                match self.units[source].enemy_ability["list"][0]["dealt"]["$callback"].as_str() {
                    Some(super::reborn::DEALT) => {
                        self.reborn_dealt(source, target)?;
                        continue;
                    }
                    Some(super::enemy_traits::EP_DEALT) => {
                        self.enemy_element_attack(source, target)?;
                        continue;
                    }
                    _ => {}
                }
            }
            if matches!(
                hook.rule,
                Rule::DamageFilter {
                    filter: super::DamageFilter::EnemyAbility,
                    ..
                }
            ) && !hook.once
                && ordinary_attack
                && self.units[source].enemy_ability["list"][0]["tick"]["$callback"]
                    == super::gun::TICK
                && self.units[target].side == "ally"
            {
                self.gun_erosion(source, target)?;
                continue;
            }
            if matches!(
                hook.rule,
                Rule::DamageFilter {
                    filter: super::DamageFilter::EnemyAbility,
                    ..
                }
            ) && !ordinary_attack
                && !hook.once
                && (self.units[target].side != "enemy"
                    || no_enemy_callback(&self.units[target], "taken"))
            {
                continue;
            }
            if matches!(
                hook.rule,
                Rule::DamageFilter {
                    filter: super::DamageFilter::RequiresAttack,
                    ..
                }
            ) {
                if hook.once {
                    return Err("one-shot damage listener".into());
                }
                let u = &self.units[source];
                if ordinary_attack
                    && hook.owner == Some(u.id)
                    && self.units[target].alive
                    && u.extras
                        .as_ref()
                        .is_some_and(|e| e["memory"]["kjeraRel"].is_object())
                {
                    let bb = &u.skill.as_ref().ok_or("missing drone skill")?["bb"];
                    let duration = bb["attack@cold"].as_f64().unwrap_or(0.0);
                    let p = bb["attack@prob"].as_f64().unwrap_or(0.0);
                    if duration > 0.0 && self.draw() < p {
                        self.enemy_status(Some(source), target, "cold", duration, false)?;
                    }
                }
            } else if let Rule::DamagedCold { prob, duration } = hook.rule {
                if hook.once {
                    return Err("one-shot damage listener".into());
                }
                let t = &self.units[target];
                if hook.owner == Some(self.units[source].id)
                    && amount > 0.0
                    && t.side == "enemy"
                    && t.alive
                    && t.hp > 0.0
                    && prob > 0.0
                    && (prob >= 1.0 || self.draw() < prob)
                {
                    self.enemy_status(Some(source), target, "cold", duration, false)?;
                }
            } else {
                self.strike_hook_slice("damaged", source, target, n..n + 1)?;
            }
        }
        Ok(())
    }

    pub(super) fn enemy_status(
        &mut self,
        source: Option<usize>,
        j: usize,
        key: &str,
        duration: f64,
        resisted: bool,
    ) -> Result<bool> {
        self.enemy_status_with_value(source, j, key, duration, resisted, StatusPayload::Plain)
    }

    pub(super) fn enemy_status_with_value(
        &mut self,
        source: Option<usize>,
        j: usize,
        key: &str,
        mut duration: f64,
        resisted: bool,
        payload: StatusPayload,
    ) -> Result<bool> {
        let (value, point) = match payload {
            StatusPayload::Plain => (None, None),
            StatusPayload::Strength(v) => (Some(v), None),
            StatusPayload::Attract(p) => (None, Some(p)),
        };
        let enemy_source = source.is_some_and(|i| self.units[i].side != self.units[j].side);
        let ground_enemy = source.is_some_and(|i| self.units[i].ground_enemy());
        let source_id = source.map(|i| self.units[i].id);
        let t = &mut self.units[j];
        let id = t.id;
        if !t.alive || duration <= 0.0 {
            return Ok(false);
        }
        // A cancelled status has no descriptor or control effects to install.
        // This also covers abnormalities whose application is not yet ported.
        if t.acrbot_raging() && self.hooks.acrbot_immunity(id)?.iter().any(|s| s == key) {
            return Ok(false);
        }
        if (t.side != "enemy" && !matches!(key, "cold" | "freeze" | "stun" | "resist"))
            || !matches!(
                key,
                "sluggish"
                    | "slow"
                    | "cold"
                    | "freeze"
                    | "silence"
                    | "bind"
                    | "stun"
                    | "tremble"
                    | "fear"
                    | "palsy"
                    | "reveal"
                    | "resist"
                    | "fragile"
                    | "attract"
            )
        {
            return Err(format!("status {key} on {id}"));
        }
        t.read_stats()?;
        if enemy_source && t.flag("invulnerable") && t.flag("untargetable") {
            return Ok(false);
        }
        if t.flag("liftoff") && ground_enemy {
            return Ok(false);
        }
        let immune = t.extras.as_ref().unwrap()["immune"]
            .as_array()
            .ok_or("missing target immunities")?
            .iter()
            .any(|v| {
                v == if matches!(key, "tremble" | "fear") {
                    "feared"
                } else if matches!(key, "stun" | "silence" | "palsy") {
                    key
                } else {
                    "frozen"
                }
            });
        if matches!(
            key,
            "freeze" | "stun" | "silence" | "tremble" | "fear" | "palsy"
        ) && immune
        {
            return Ok(false);
        }
        for h in self.hooks.get("beforeStatus").into_iter().flatten() {
            if h.cannon_listener(super::salt_cannon::STATUS) {
                if t.is_salt_cannon() && key == "cold" {
                    return Ok(false);
                }
                continue;
            }
            if h.once {
                return Err("one-shot beforeStatus".into());
            }
            match &h.rule {
                Rule::AcrbotImmunity { .. } if h.owner.is_some() => {}
                Rule::Unknown { symbol }
                    if symbol
                        == "58293ad354cda3270e0976782efe3ac6ceb3c53d9548ed1a3f6d04c0ad57d571" =>
                {
                    if t.enemy_ability["immune"]["$set"]
                        .as_array()
                        .is_some_and(|set| set.iter().any(|k| k == key))
                    {
                        return Ok(false);
                    }
                }
                Rule::Unknown { symbol }
                    if symbol
                        == "f1b10265eb51391a9e6508d90859f4c74e0e9f0317f259f8f20d1391214310ec" => {}
                Rule::Unknown { symbol }
                    if symbol
                        == "badcecc11613b499b1e8524d584a599abe53eed28dbecc7629c811f14efbfc32" =>
                {
                    if h.owner == Some(id)
                        && t.extras.as_ref().is_some_and(|e| {
                            !e["memory"]["dgb"].is_null() && e["memory"]["dgb"] != false
                        })
                        && matches!(key, "stun" | "freeze")
                    {
                        return Ok(false);
                    }
                }
                other => return Err(format!("beforeStatus {key} on {id}: {other:?}")),
            }
        }
        if !resisted
            && matches!(
                key,
                "cold" | "freeze" | "stun" | "tremble" | "sluggish" | "attract" | "fear"
            )
        {
            let reduction = t
                .buffs
                .iter()
                .filter(|b| b.status.as_deref() == Some("resist"))
                .map(|b| {
                    b.data
                        .as_ref()
                        .and_then(|d| d["value"].as_f64())
                        .unwrap_or(0.5)
                })
                .fold(0.0, f64::max)
                .clamp(0.0, 0.95);
            duration *= 1.0 - reduction;
        }
        if key == "cold"
            && !immune
            && let Some(old) = t.buffs.iter().find(|b| b.key == "cold")
        {
            let span = duration.max(old.time_left.unwrap_or(f64::INFINITY));
            if self.enemy_status(source, j, "freeze", span, true)? && self.units[j].side == "enemy"
            {
                let u = &mut self.units[j];
                if u.buffs
                    .iter()
                    .any(|b| b.key == "cold" && b.on_remove.is_some())
                {
                    return Err("cold removal handler".into());
                }
                u.buffs.retain(|b| b.key != "cold");
                u.invalidate_stats();
                if !u.buffs.iter().any(|b| b.status.as_deref() == Some("cold")) {
                    self.event(json!(["status", id, "cold", 0]));
                }
                return Ok(true);
            }
        }
        let (flags, mods) = descriptor(key);
        let t = &mut self.units[j];
        let entered = !t
            .buffs
            .iter()
            .any(|b| b.status.as_deref().unwrap_or(&b.key) == key);
        if key == "palsy" {
            let cap = crate::raw_field::FieldCatalog::pinned()?.enemy_neural.cap;
            let stacks = value.unwrap_or(1.).floor().clamp(1., cap);
            if duration.is_finite() {
                return Err("timed palsy".into());
            }
            if let Some(n) = t.buffs.iter().position(|b| b.key == key) {
                let b = &mut t.buffs[n];
                self.next_buff_seq = self
                    .next_buff_seq
                    .checked_add(1)
                    .ok_or("buff sequence overflow")?;
                b.stacks = (b.stacks + stacks).min(cap);
                t.invalidate_stats();
            } else {
                self.indefinite_buff(j, key, Value::Null, false)?;
                let b = self.units[j].buffs.last_mut().unwrap();
                b.source = source_id;
                b.visible = true;
                b.status = Some(key.into());
                b.stacks = stacks;
                let d = b.details.as_mut().ok_or("missing palsy metadata")?;
                d["refresh"] = json!("stack");
                d["maxStacks"] = json!(cap);
                if entered {
                    self.event(json!(["status", id, key, 1]));
                }
            }
        } else if matches!(key, "fragile" | "resist" | "slow") {
            self.valued_status(
                j,
                key,
                source_id,
                duration,
                value.unwrap_or(if key == "fragile" { 0.3 } else { 0.5 }),
                entered,
            )?;
        } else if let Some(index) = t.buffs.iter().position(|b| b.key == key) {
            self.next_buff_seq = self
                .next_buff_seq
                .checked_add(1)
                .ok_or("buff sequence overflow")?;
            if t.buffs.extend_status(index, duration, flags, mods) || t.computed_stats().is_none() {
                t.invalidate_stats();
            } else {
                t.refresh_same_modifiers();
            }
        } else {
            self.replace(j, key, duration, source_id, mods.clone())?;
            let b = self.units[j].buffs.last_mut().unwrap();
            if !duration.is_finite() {
                b.time_left = None;
                b.duration = None;
            }
            b.flags = flags.clone();
            b.visible = true;
            b.status = Some(key.into());
            b.details = Some(super::buff_list::BuffDetails::extended());
            if entered {
                self.event(json!(["status", id, key, 1]));
            }
        }
        if key == "fear" {
            if source != Some(j) || !self.units[j].act().fly {
                return Err("unmapped external or ground fear".into());
            }
            self.stamp_self_fear(j)?;
            self.unblock_enemy(j)?;
        }
        if key == "attract" {
            let [r, c] = point.ok_or("missing attraction point")?;
            let b = self.units[j]
                .buffs
                .iter_mut()
                .find(|b| b.key == key)
                .unwrap();
            b.data = Some(json!({"attract":{"r":r,"c":c,"pts":null,"i":0,"ver":-1}}));
            self.unblock_enemy(j)?;
        }
        if key == "stun" && self.units[j].side == "ally" {
            for held in self.units[j].act().blocking.clone() {
                self.unblock_enemy(self.lookup(held)?)?;
            }
        }
        let count = self.hooks.get("statusApplied").map_or(0, Vec::len);
        for n in 0..count {
            let h = &self.hooks["statusApplied"][n];
            if h.once {
                return Err("one-shot statusApplied".into());
            }
            match &h.rule {
                Rule::Unknown { symbol }
                    if symbol
                        == "e3c59747ff09a756067ec4e3d84927c127f13c03e8329694146b6d062f2ecee3"
                        && (key != "stealth" || self.units[j].side != "enemy") => {}
                Rule::Unknown { symbol }
                    if symbol
                        == "b536a2ccbba9057f3182d8024bccf9eae5a8e5bd619e51096bbf225df4b46962"
                        && no_enemy_callback(&self.units[j], "status") => {}
                Rule::GarrisonStatus { rows } => {
                    if entered {
                        // The hook payload is immutable, but applying it can change the field.
                        let rows = std::sync::Arc::clone(rows);
                        self.garrison_status(j, key, &rows)?;
                    }
                }
                Rule::PalsyFeast { scale } => {
                    if key == "palsy"
                        && entered
                        && self.units[j].side == "enemy"
                        && self.units[j].alive
                    {
                        let owner = self.lookup(h.owner.ok_or("missing feast owner")?)?;
                        self.palsy_feast(owner, j, *scale)?;
                    }
                }
                other => return Err(format!("statusApplied {key} on {id}: {other:?}")),
            }
        }
        Ok(true)
    }

    pub(super) fn resist_decay(&mut self, i: usize) -> Result<()> {
        let u = &mut self.units[i];
        let Some(n) = u.buffs.iter().position(|b| b.key == "palsy") else {
            return Ok(());
        };
        u.buffs[n].stacks -= 1.;
        if u.buffs[n].stacks > 0. {
            u.invalidate_stats();
            return Ok(());
        }
        let b = u.buffs.remove(n);
        u.invalidate_stats();
        let key = b.status.as_ref().unwrap_or(&b.key);
        let id = u.id;
        let visible = (b.visible || b.status.is_some())
            && !u
                .buffs
                .iter()
                .any(|x| x.status.as_ref().unwrap_or(&x.key) == key);
        if visible {
            self.event(json!(["status", id, key, 0]));
        }
        if let Some(callback) = b.on_remove {
            return Err(format!("palsy.onRemove {callback}"));
        }
        Ok(())
    }

    fn valued_status(
        &mut self,
        j: usize,
        key: &str,
        source: Option<u32>,
        duration: f64,
        value: f64,
        entered: bool,
    ) -> Result<()> {
        let u = &mut self.units[j];

        if let Some(old) = u
            .buffs
            .iter_mut()
            .find(|b| b.key == key && b.status.as_deref() == Some(key))
        {
            let data = old.data.as_mut().ok_or("missing valued status strength")?;
            let strength = data["stackAs"]
                .as_f64()
                .or_else(|| data["value"].as_f64())
                .unwrap_or(0.3)
                .abs();
            let left = old.time_left.unwrap_or(f64::INFINITY);
            if value.abs() > strength + 1e-12 {
                if left > duration || !data["tail"].is_null() {
                    return Err(format!("overlapping stronger {key} tail"));
                }
            } else if value.abs() < strength - 1e-12 {
                if duration > left {
                    return Err(format!("weaker {key} tail"));
                }
                return Ok(());
            } else {
                if duration > left {
                    old.time_left = duration.is_finite().then_some(duration);
                    old.duration = old.duration.map(|v| v.max(duration));
                    let mut tail = data["tail"].take();
                    while tail["until"]
                        .as_f64()
                        .is_some_and(|t| t <= self.time + duration)
                    {
                        tail = tail["tail"].take()
                    }
                    data["tail"] = tail;
                }
                return Ok(());
            }
        }
        let id = u.id;
        self.replace(
            j,
            key,
            duration,
            source,
            if key == "resist" {
                Value::Null
            } else if key == "slow" {
                json!({"moveMul":1.0-value.clamp(0.,1.)})
            } else {
                json!({"dmgTakenMul":1.0+value})
            },
        )?;
        let b = self.units[j]
            .buffs
            .iter_mut()
            .find(|b| b.key == key)
            .unwrap();
        b.visible = true;
        b.status = Some(key.into());
        if !duration.is_finite() {
            b.duration = None;
            b.time_left = None;
        }
        if key == "resist" {
            b.interval = 5.;
            b.on_tick = Some(RESIST_DECAY.into());
        }
        b.data = Some(json!({"value":value,"tail":null}));
        // replace() already installed a fresh descriptor with refresh = "replace".
        b.on_expire = Some(VALUED_EXPIRE.into());
        if entered {
            self.event(json!(["status", id, key, 1]))
        }
        Ok(())
    }

    fn garrison_status(&mut self, target: usize, key: &str, rows: &[Value]) -> Result<()> {
        for row in rows {
            let bb = &row["bb"];
            let strings = &row["strings"];
            let watched = if bb["check_ab_flag"] == 33 {
                "fear"
            } else {
                "freeze"
            };
            if key != watched {
                continue;
            }
            let id = row["owner"]
                .as_u64()
                .and_then(|n| n.try_into().ok())
                .ok_or("invalid garrison owner")?;
            let i = self.lookup(id)?;
            if !self.units[i].active() {
                continue;
            }
            let t = &self.units[target];
            if t.has_body_rect {
                return Err("garrison target body rectangle".into());
            }
            if !collider_tiles(t.position)[1..]
                .iter()
                .any(|&k| k >= 0 && self.units[i].range.contains(&i32::from(k)))
            {
                continue;
            }
            if self.draw() >= bb["prob"].as_f64().unwrap_or(1.0) {
                continue;
            }
            if !strings["conditionkey"].is_null() {
                return Err(format!("garrison {} condition", row["gid"]));
            }
            if strings["garrison_type"] == "garrison_add_bond"
                && strings["bond_add_type"] == "by_count"
                && strings["bond_type"] == "bond_by_id"
            {
                self.grant_holder_layers(i, row, true)?;
                continue;
            }
            let child = &row["child"];
            if strings["garrison_type"] != "garrison_trigger_buff"
                || child["effectKey"] != "act3autochess_gar_effect_addsp_inrange"
                || child["bbStr"]["range_id"] != "0-1"
                || !child["bbStr"]["bond_id"].is_null()
            {
                return Err(format!(
                    "garrison {} status child {}",
                    row["gid"], child["effectKey"]
                ));
            }
            let amount = child["bb"]["sp"].as_f64().ok_or("missing child SP")?;
            if amount <= 0.0 {
                continue;
            }
            let owner = &self.units[i];
            let recipients = self
                .allies
                .iter()
                .copied()
                .filter(|id| {
                    let a = &self.units[self.index[id]];
                    a.kind == "op" && a.active() && a.owner == owner.owner && a.tile == owner.tile
                })
                .collect::<Vec<_>>();
            for id in recipients {
                let j = self.lookup(id)?;
                self.gain_sp(j, amount, "garrison", false)?;
            }
        }
        Ok(())
    }
}
