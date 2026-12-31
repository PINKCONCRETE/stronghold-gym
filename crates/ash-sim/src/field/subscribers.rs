use super::{EPS, Field, Result, Rule, js_round};
use serde::Deserialize;
use serde_json::{Value, json};

#[derive(Debug)]
pub(super) struct SnowTiles {
    layers: Vec<(i32, u32)>,
    last: SnowHistory,
}

/// The weak-key list is in roster order, not entity-ID order. New spawns
/// normally append, but a unit becoming visible can insert an earlier row.
#[derive(Debug)]
struct SnowHistory {
    rows: Vec<(u32, i32)>,
    slots: Vec<usize>,
    changed: Vec<usize>,
    ordered: bool,
}

impl SnowHistory {
    fn new(rows: Vec<(u32, i32)>, index: &super::EntityIndex) -> Self {
        let mut history = Self {
            rows,
            slots: Vec::new(),
            changed: Vec::new(),
            ordered: false,
        };
        history.reindex(index);
        history
    }

    fn reindex(&mut self, index: &super::EntityIndex) {
        self.slots.clear();
        for (slot, &(id, _)) in self.rows.iter().enumerate() {
            if let Some(&j) = index.get(&id) {
                if j >= self.slots.len() {
                    self.slots.resize(j + 1, usize::MAX);
                }
                // Preserve the first match even in an imported duplicate row.
                if self.slots[j] == usize::MAX {
                    self.slots[j] = slot;
                }
            }
        }
    }

    fn visit(&mut self, j: usize, id: u32, tile: i32, index: &super::EntityIndex) -> Option<i32> {
        if j >= self.slots.len() {
            self.slots.resize(j + 1, usize::MAX);
        }
        let slot = self.slots[j];
        if slot != usize::MAX {
            let old = self.rows[slot].1;
            if tile != old {
                self.rows[slot].1 = tile;
                self.changed.push(slot);
            }
            Some(old)
        } else {
            if self
                .rows
                .last()
                .is_some_and(|(last, _)| index.get(last).is_none_or(|&i| i > j))
            {
                self.ordered = false;
            }
            self.slots[j] = self.rows.len();
            self.changed.push(self.rows.len());
            self.rows.push((id, tile));
            None
        }
    }

    // Write only after callbacks finish, at the original publication point.
    fn publish(
        &mut self,
        state: &mut serde_json::Value,
        index: &super::EntityIndex,
        same_epoch: bool,
    ) {
        if self.changed.is_empty() {
            return;
        }
        if !self.ordered || !same_epoch {
            self.rows
                .sort_by_key(|(id, _)| index.get(id).copied().unwrap_or(usize::MAX));
            self.reindex(index);
            self.ordered = true;
            state["last"] = json!(self.rows);
        } else {
            let wire = state.get_mut("last").unwrap().as_array_mut().unwrap();
            for &slot in &self.changed {
                let (id, tile) = self.rows[slot];
                if let Some(row) = wire.get_mut(slot) {
                    row[1] = json!(tile);
                } else {
                    debug_assert_eq!(slot, wire.len());
                    wire.push(json!([id, tile]));
                }
            }
        }
        self.changed.clear();
    }
}

fn tile(x: f64, y: f64) -> Option<i32> {
    let (r, c) = (js_round(y) as i32, js_round(x) as i32);
    ((0..19).contains(&r) && (0..21).contains(&c)).then_some(r * 21 + c)
}
pub(super) fn air_atk(u: &super::Unit, cell: Option<&super::airflow::FlowCell>) -> f64 {
    match cell {
        Some(f) if !u.act().fly => f.attack(u.extras.as_ref().unwrap()["dir"].as_str()),
        _ => 0.0,
    }
}
impl Field {
    pub(super) fn infection(&self, pos: [f64; 2]) -> bool {
        tile(pos[0], pos[1])
            .is_some_and(|k| self.board.as_ref().unwrap().layers[k as usize] & 16 != 0)
    }
    fn ability_clock(&mut self) -> Result<()> {
        for n in 0..self.enemies.len() {
            let i = self.lookup(self.enemies[n])?;
            let u = &mut self.units[i];
            if !u.alive || u.act().carried || u.enemy_ability.is_null() {
                continue;
            }
            use super::ability_clock::Clock;
            let clock = if cfg!(feature = "reference-ability-clock") {
                Clock::General
            } else {
                u.enemy_ability.clock()
            };
            match clock {
                Clock::Dormant => continue,
                Clock::Swim { interval } => {
                    self.swim_tick(i, interval)?;
                    continue;
                }
                Clock::Infection {
                    interval,
                    silenceable,
                } => {
                    if !silenceable || !u.flag("silence") {
                        let pos = u.position;
                        let board = self.board.as_ref().unwrap();
                        u.enemy_ability.advance_infection(self.dt, interval, || {
                            if tile(pos[0], pos[1])
                                .is_some_and(|k| board.layers[k as usize] & 16 != 0)
                            {
                                return Err(format!("entity {}: due infection ability", u.id));
                            }
                            Ok(())
                        })?;
                    }
                    continue;
                }
                Clock::General => {}
            }
            if u.enemy_ability["list"][0]["tick"]["$callback"]
                == super::enemy_zones::REFRACTION_TICK
            {
                self.refraction_tick(i)?;
                continue;
            }
            if u.enemy_ability["list"][0]["tick"]["$callback"] == super::gun::TICK {
                self.gun_tick(i)?;
                continue;
            }
            if u.enemy_ability["list"][0]["tick"]["$callback"] == super::pipe::TICK {
                self.advance_instrument(i)?;
                continue;
            }
            if u.enemy_ability["list"][0]["spawn"]["$callback"] == super::echo::SPAWN {
                self.advance_echo_skill(i)?;
                continue;
            }
            if u.enemy_ability["list"][0]["tick"]["$callback"] == super::bosses::DEER_TICK {
                self.deer_tick(i)?;
                continue;
            }
            if u.enemy_ability["list"][0]["tick"]["$callback"] == super::deepsea::TICK {
                let iv = u.enemy_ability["list"][0]["iv"]
                    .as_f64()
                    .ok_or("missing swim interval")?;
                self.swim_tick(i, iv)?;
                continue;
            }
            if u.enemy_ability["list"][0]["tick"]["$callback"] == super::reborn::TICK {
                let blocker = u.act().blocked_by;
                self.sync_reborn_blocker(i, blocker)?;
                continue;
            }
            let silence = u.flag("silence");
            let infection = tile(u.position[0], u.position[1])
                .is_some_and(|k| self.board.as_ref().unwrap().layers[k as usize] & 16 != 0);
            let abilities = u.enemy_ability["list"]
                .as_array_mut()
                .ok_or("invalid enemy ability list")?;
            for ab in abilities {
                if !ab["tick"].is_null() && !(ab["sil"] == true && silence) {
                    let iv = ab["iv"].as_f64().unwrap_or(0.0);
                    let previous = ab["_acc"].as_f64().unwrap_or(0.0);
                    if iv <= 0.0 {
                        return Err(format!("entity {}: due ability tick {}", u.id, ab["tick"]));
                    }
                    let acc = super::ability_clock::advance(previous, self.dt, iv, || {
                        match ab["tick"]["$callback"].as_str() {
                            Some(super::ability_clock::INFECTION_TICK)
                                if !infection && ab["on"] != true =>
                            {
                                Ok(())
                            }
                            _ => Err(format!("entity {}: due ability tick {}", u.id, ab["tick"])),
                        }
                    })?;
                    super::write_slot(ab, "_acc", acc);
                }
                if !ab["fire"].is_null() && !ab["cd"].is_null() {
                    return Err(format!("entity {}: ability cooldown and cast", u.id));
                }
            }
            if u.enemy_ability["ownTurn"] == true {
                return Err(format!("entity {}: ability attack turn", u.id));
            }
        }
        Ok(())
    }
    pub(super) fn lay_snow(&mut self, i: usize, layers: &mut Vec<(i32, u32)>) -> Result<()> {
        let u = &self.units[i];
        let state = &u.extras.as_ref().ok_or("missing area layer state")?["snow"];
        let id = u.id;
        let limit = state["maxL"]
            .as_u64()
            .ok_or("missing maximum area layers")?;
        let ice_id = state["iceId"]
            .as_str()
            .ok_or("missing ice token definition")?;
        let mut added = 0;
        for &key in &u.range {
            if self
                .board
                .as_ref()
                .unwrap()
                .layers
                .get(key as usize)
                .is_none_or(|v| v & 1 == 0)
            {
                continue;
            }
            if self
                .allies
                .iter()
                .map(|id| &self.units[self.index[id]])
                .any(|a| {
                    a.alive
                        && a.kind == "token"
                        && a.def_id == ice_id
                        && a.extras.as_ref().is_some_and(|e| e["ownerUnit"] == id)
                        && a.tile[0] * 21 + a.tile[1] == key
                })
            {
                continue;
            }
            if let Some((_, count)) = layers.iter_mut().find(|p| p.0 == key) {
                if u64::from(*count) >= limit {
                    continue;
                }
                *count += 1;
            } else {
                layers.push((key, 1))
            }
            added += 1;
        }
        if added > 0 {
            let q = |x: f64| js_round(x * 100.0) / 100.0;
            self.event(
                json!(["fx","snow",q(u.position[0]),q(u.position[1]),{"id":id,"tiles":added}]),
            );
        }
        Ok(())
    }
    fn layer_tick(&mut self, i: usize) -> Result<()> {
        let u = &mut self.units[i];
        if !u.active() || u.hidden || u.removed {
            return Ok(());
        }
        let id = u.id;
        let extra = u.extras.as_ref().ok_or("missing area layer state")?;
        let state = &extra["snow"];
        let num = |k: &str| {
            state[k]
                .as_f64()
                .ok_or_else(|| format!("missing layer parameter {k}"))
        };
        let acc = num("acc")? + self.dt;
        let active = u.skill.as_ref().is_some_and(|s| s.clock().active);
        let iv = num(if active { "ivS" } else { "ivN" })?;
        let slow = num("slow")?;
        let scale = num("scale")?;
        let special = !extra["snowS2"].is_null();
        let cold = extra["snowS2"]["cold"].as_f64().unwrap_or(0.0);
        let dot = extra["snowS2"]["dot"].as_f64().unwrap_or(0.0);
        let epoch = u.snow_epoch;
        let SnowTiles {
            mut layers,
            mut last,
        } = match u.snow_cache.take() {
            Some(cached) => cached,
            None => SnowTiles {
                layers: Vec::deserialize(&state["snow"]).map_err(|e| e.to_string())?,
                last: SnowHistory::new(
                    Vec::deserialize(&state["last"]).map_err(|e| e.to_string())?,
                    &self.index,
                ),
            },
        };
        let spread = acc + EPS >= iv;
        let mut layers_changed = spread;
        if spread {
            if special {
                return Err("area layer spread and gate freezing".into());
            }
            self.lay_snow(i, &mut layers)?;
        }
        let had_layers = !layers.is_empty();
        if had_layers {
            for n in 0..self.enemies.len() {
                let j = self.lookup(self.enemies[n])?;
                let u = &mut self.units[j];
                if !u.alive || u.hidden {
                    continue;
                }
                let k = js_round(u.position[1]) as i32 * 21 + js_round(u.position[0]) as i32;
                let old = last.visit(j, u.id, k, &self.index);
                if old != Some(k) {
                    u.read_stats()?;
                    let fly = u.flag("levitate")
                        || (!u.flag("groundbind") && (u.act().fly || u.flag("float")));
                    let held = !fly && old.is_some_and(|v| layers.iter().any(|p| p.0 == v));
                    if held {
                        layers_changed = true;
                        layers.retain(|p| Some(p.0) != old)
                    }
                    if !fly && layers.iter().any(|p| p.0 == k) && scale > 0.0 {
                        let raw = self.units[i].attack()? * scale;
                        self.direct_hit_observed(i, j, "arts", raw, false, &mut |_, _, _| Ok(()))?;
                    }
                    if special
                        && held
                        && !layers.iter().any(|p| p.0 == k)
                        && self.units[j].alive
                        && cold > 0.0
                    {
                        return Err(format!("area exit cold on {}", self.units[j].id));
                    }
                }
                if let Some((_, count)) = layers.iter().find(|p| p.0 == k)
                    && *count > 0
                    && self.units[j].alive
                    && slow != 0.0
                {
                    self.refresh_plain(
                        j,
                        "sbell2:snow",
                        0.2,
                        Some(id),
                        ("moveMul", (1.0 + slow * f64::from(*count)).max(0.0)),
                    )?;
                }
            }
            if dot > 0.0 {
                return Err("area damage pulse".into());
            }
        }
        let same_epoch = self.units[i].snow_epoch == epoch;
        let state = self.units[i]
            .extras
            .as_mut()
            .unwrap()
            .get_mut("snow")
            .unwrap();
        super::write_slot(state, "acc", if spread { 0.0 } else { acc });
        if had_layers {
            if let Some(dot) = state.get_mut("dotAcc") {
                *dot = json!(0);
            } else {
                state["dotAcc"] = json!(0);
            }
        }
        if layers_changed {
            state["snow"] = json!(layers);
        }
        last.publish(state, &self.index, same_epoch);
        if same_epoch {
            self.units[i].snow_cache = Some(SnowTiles { layers, last });
        }
        Ok(())
    }
    fn terrain_tick(&mut self) -> Result<()> {
        let t = self
            .terrain
            .as_ref()
            .ok_or("terrain subscriber without terrain")?;
        if t.turrets != Some(0) {
            return Err("terrain turret tick".into());
        }
        if t.codes.is_empty() && !t.flow {
            return Ok(());
        }
        for n in 0..self.allies.len() {
            self.refresh_terrain(self.allies[n])?;
        }
        for n in 0..self.enemies.len() {
            self.refresh_terrain(self.enemies[n])?;
        }
        Ok(())
    }
    pub(super) fn refresh_terrain(&mut self, id: u32) -> Result<()> {
        let t = self.terrain.as_ref().ok_or("missing terrain grid")?;
        let i = self.lookup(id)?;
        let u = &mut self.units[i];
        if !u.active() || u.kind == "device" {
            return Ok(());
        }
        // Immunity is fixed by the unit definition, including for summons.
        if *u
            .terrain_mem
            .immune
            .get_or_insert_with(|| u.extras.as_ref().unwrap()["terrainImmune"] == true)
        {
            return Ok(());
        }
        let ally = u.side == "ally";
        let [x, y] = u.position;
        let k = if ally {
            Some(u.tile[0] * 21 + u.tile[1])
        } else {
            tile(x, y)
        };
        if !t.codes.is_empty() {
            if !u.hidden && !ally {
                u.read_stats()?
            }
            let fly = if ally {
                u.act().fly
            } else {
                u.flag("levitate") || (!u.flag("groundbind") && (u.act().fly || u.flag("float")))
            };
            let mut code = if u.hidden || fly {
                0
            } else {
                k.and_then(|v| t.codes.get(v as usize))
                    .copied()
                    .unwrap_or(0)
            };
            if (code == 2 && !ally) || (code == 3 && ally) {
                code = 0
            }
            if u.terrain_mem.terrain != Some(code.into()) || matches!(code, 1 | 4 | 5) {
                self.apply_tile_contact(i, code)?;
            }
        }
        let t = self.terrain.as_ref().unwrap();
        if !t.flow {
            return Ok(());
        }
        let cells = t.cells.as_ref().ok_or("missing airflow grid")?;
        let u = &mut self.units[i];
        let cell = k.and_then(|v| cells.get(v));
        if ally {
            let atk = air_atk(u, cell);
            if atk != u.terrain_mem.attack {
                u.terrain_mem.set_attack(atk);
                self.set_airflow_buff(i, (atk != 0.0).then(|| json!({"atkPct":atk})))?;
            }
        } else {
            let px = u.terrain_mem.previous_x;
            let py = u.terrain_mem.previous_y;
            u.terrain_mem.moved(x, y);
            let held = u.terrain_mem.speed;
            let mut mul = 1.0;
            if !u.hidden
                && let (Some(px), Some(f)) = (px, cell)
            {
                let dx = x - px;
                let dy = y - py;
                let d = (dx * dx + dy * dy).sqrt();
                if d <= 1e-6 {
                    mul = held
                } else {
                    let dot = (dx * f.fx.ok_or("airflow fx")? + dy * f.fy.ok_or("airflow fy")?) / d;
                    mul = f.speed(dot);
                }
            }
            if mul != held {
                u.terrain_mem.set_speed(mul);
                self.set_airflow_buff(i, (mul != 1.0).then(|| json!({"moveMul":mul})))?;
            }
        }
        Ok(())
    }
    pub(super) fn set_airflow_buff(
        &mut self,
        i: usize,
        mods: Option<serde_json::Value>,
    ) -> Result<()> {
        let key = "terrain:airflow";
        if let Some(mods) = mods {
            self.replace(i, key, f64::INFINITY, None, mods)?;
            let b = self.units[i]
                .buffs
                .iter_mut()
                .find(|b| b.key == key)
                .unwrap();
            b.time_left = None;
            b.duration = None;
        } else if let Some(n) = self.units[i].buffs.iter().position(|b| b.key == key) {
            let b = &self.units[i].buffs[n];
            if b.visible || b.status.is_some() || b.on_remove.is_some() {
                return Err("custom airflow removal".into());
            }
            self.units[i].buffs.remove(n);
            self.units[i].invalidate_stats();
        }
        Ok(())
    }
    fn pursuit_tick(&mut self, i: usize) -> Result<()> {
        fn clear_route(memory: &mut Value) {
            super::write_slot(memory, "lethaniaRoute", Value::Null);
        }

        self.units[i].act_mut().moving = false;
        if !self.units[i].active() {
            return Ok(());
        }
        let any = self
            .enemies
            .iter()
            .any(|id| self.units[self.index[id]].active());
        let [r, c] = self.units[i].tile;
        let extra = self.units[i].extras.as_mut().unwrap();
        if any {
            if extra["emptyInit"] == true && extra["hadEnemies"] != true {
                extra["memory"]["lethaniaIdleTarget"] = serde_json::Value::Null;
                if extra["memory"]["lethaniaRoute"]["idle"] == true {
                    clear_route(&mut extra["memory"]);
                }
            }
            if extra["hadEnemies"] != true {
                extra["hadEnemies"] = json!(true);
            }
        } else if extra["hadEnemies"] == true || extra["emptyInit"] != true {
            extra["memory"]["lethaniaIdleTarget"] = json!({"x":c,"y":r});
            clear_route(&mut extra["memory"]);
            extra["hadEnemies"] = json!(false);
        }
        if extra["emptyInit"] != true {
            extra["emptyInit"] = json!(true);
        }
        let a = self.units[i].act();
        if a.birth_local {
            let spec = a.target_spec.clone();
            let cell = &a.birth_cell;
            let x = cell["col"].as_f64().ok_or("missing birth col")?;
            let y = cell["row"].as_f64().ok_or("missing birth row")?;
            let r = spec["attackRangeRadius"]
                .as_f64()
                .ok_or("missing pursuit radius")?;
            let local = self.radial([x, y], r, true, &spec)?;
            if local.is_empty() {
                self.units[i].act_mut().birth_local = false;
                self.units[i].act_mut().birth_ids = json!([]);
            }
            self.birth_block(i, &local)?;
        }
        let u = &mut self.units[i];
        if u.hidden {
            return Ok(());
        }
        u.read_stats()?;
        if u.stunned()
            || u.flag("noMove")
            || !u.act().blocking.is_empty()
            || u.stored_speed().unwrap_or(0.0) <= 0.0
            || u.extras.as_ref().unwrap()["lastAttack"]
                .as_f64()
                .is_some_and(|t| self.time - t < 0.35 - EPS)
        {
            return Ok(());
        }
        if u.act().birth_local {
            clear_route(&mut u.extras.as_mut().unwrap()["memory"]);
            return Ok(());
        }
        let spec = u.act().target_spec.clone();
        let radius = spec["attackRangeRadius"]
            .as_f64()
            .ok_or("missing pursuit attack radius")?;
        let pos = u.position;
        self.pursuit_targets.clear();
        for id in &self.enemies {
            let enemy = &mut self.units[self.index[id]];
            if enemy.selectable(&spec)? {
                self.pursuit_targets.push(*id);
            }
        }
        for id in &self.pursuit_targets {
            let enemy = &self.units[self.index[id]];
            let reaches = if enemy.has_body_rect {
                super::selection::BodyRect::from_unit(enemy, &self.spawn_config.defs)?.distance(pos)
                    <= radius + EPS
            } else {
                let dx = pos[0] - enemy.position[0];
                let dy = pos[1] - enemy.position[1];
                (dx * dx + dy * dy).sqrt() <= radius + 0.1 + EPS
            };
            if reaches {
                clear_route(&mut self.units[i].extras.as_mut().unwrap()["memory"]);
                return Ok(());
            }
        }
        if self.pursuit_targets.is_empty() && any {
            return Ok(());
        }
        let targets = std::mem::take(&mut self.pursuit_targets);
        let result = self.pursue_targets(i, &targets, radius);
        self.pursuit_targets = targets;
        result
    }
    pub(super) fn finish_tick(
        &mut self,
        observe: &mut impl FnMut(&str, Option<u64>, &Self) -> Result<()>,
    ) -> Result<()> {
        if let Some(list) = self.hooks.tick_snapshot() {
            for (n, h) in list.iter().enumerate() {
                let owner = h.owner.map(|id| self.lookup(id)).transpose()?;
                match (&h.rule, owner) {
                    (Rule::AlchemyCoverage(zone), None) if !h.once => self.sync_alchemy(*zone)?,
                    (Rule::SeriousMode { max, threshold }, Some(i)) if !h.once => {
                        self.serious_mode(i, *max, *threshold)?
                    }
                    (Rule::AcrbotRage, Some(i)) if !h.once => self.acrbot_idle_swing(i, observe)?,
                    (
                        Rule::HaloGrowth {
                            interval,
                            step,
                            max,
                        },
                        Some(i),
                    ) if !h.once => {
                        self.halo_growth(i, *interval, *step, *max)?;
                    }
                    (
                        Rule::AstesiaGrowth {
                            interval,
                            step,
                            max,
                        },
                        Some(i),
                    ) if !h.once => {
                        self.astesia_growth(i, *interval, *step, *max)?;
                    }
                    (Rule::ConditionalStat(rule), Some(i)) if !h.once => {
                        self.check_stat_condition(i, rule)?
                    }
                    (Rule::InjuryAura(aura), Some(i)) if !h.once => {
                        self.sync_injury_aura(i, aura, None)?
                    }
                    (Rule::WeightlessAura { key, ratio }, Some(i)) if !h.once => {
                        self.weightless_aura(i, key, *ratio)?
                    }
                    (Rule::SandScan { player }, None) if !h.once => self.scan_sand(player)?,
                    (Rule::AbilityClock, None) => self.ability_clock()?,
                    (Rule::Unknown { symbol }, None)
                        if !h.once && symbol == super::salt_cannon::TICK =>
                    {
                        self.tick_salt_cannons()?
                    }
                    (Rule::AreaLayers, Some(i)) => self.layer_tick(i)?,
                    (Rule::TerrainTick, None) => self.terrain_tick()?,
                    (Rule::Unknown { symbol }, Some(i)) if symbol == super::caledo::CRAFT => {
                        self.caledo_craft(i)?
                    }
                    (Rule::Unknown { symbol }, Some(i))
                        if symbol
                            == "b8a9092cb433b3384051070b6573d24853b23629108df3713db6166e9ec68517" =>
                    {
                        self.refresh_wanted_range(i, false)?
                    }
                    (Rule::Unknown { symbol }, Some(i))
                        if symbol
                            == "5c15bfcad21621828eea8affea60d6fb7cae5060cd374f1e76bf9962127bff5e" =>
                    {
                        if self.units[i].active() {
                            let e = self.units[i].extras.as_mut().unwrap();
                            let max = e["combat"]["ammoMax"].as_f64().unwrap_or(8.0);
                            let ammo = e["trait"]["ammo"]
                                .as_f64()
                                .ok_or("missing hunter magazine")?;
                            let last = e["lastAttack"].as_f64().unwrap_or(f64::NEG_INFINITY);
                            let mut acc = 0.0;
                            if self.time - last >= 1.0 && ammo < max {
                                acc = e["trait"]["reloadAcc"]
                                    .as_f64()
                                    .ok_or("missing reload accumulator")?
                                    + self.dt;
                                if acc >= 1.0 {
                                    acc -= 1.0;
                                    e["trait"]["ammo"] = json!(ammo + 1.0);
                                }
                            }
                            e["trait"]["reloadAcc"] = json!(acc);
                        }
                    }
                    (Rule::Unknown { symbol }, Some(i))
                        if symbol
                            == "1d81f69d8323969f32efa9aa1ab6cd8fba901bd67f8c47d1779b1f6ce594df8b" =>
                    {
                        let u = &mut self.units[i];
                        if u.active() && !u.hidden {
                            u.read_stats()?;
                        }
                        if u.active()
                            && !u.hidden
                            && !u.stunned()
                            && !u.flag("silence")
                            && u.extras.as_ref().unwrap()["trait"]["ammo"]
                                .as_f64()
                                .unwrap_or(1.0)
                                <= 0.0
                            && u.skill.as_ref().is_some_and(|s| {
                                s["charges"].as_f64().unwrap_or(0.0) >= 1.0
                                    && !s["opReadyAt"].as_f64().is_some_and(|t| self.time < t - EPS)
                            })
                        {
                            let u = &self.units[i];
                            let keys = super::skill_windows::base_range(
                                u,
                                &u.skill.as_ref().unwrap()["endRules"],
                                u.extras.as_ref().unwrap()["baseExtend"]
                                    .as_f64()
                                    .unwrap_or(0.0) as i32,
                            )?;
                            let spec = u.act().target_spec.clone();
                            if !self.range_candidates(&keys, &spec)?.is_empty() {
                                self.hunter_volley(i, false, observe)?;
                            }
                        }
                    }
                    (Rule::Unknown { symbol }, Some(i))
                        if symbol
                            == "5a03c7e131d2796f3d4da3e19922125bde2454769a4339c6a83ac3e7778f1b41" =>
                    {
                        let e = self.units[i].extras.as_mut().unwrap();
                        let mut ammo = e["trait"]["ammo"].as_f64().unwrap_or(0.0);
                        if e["memory"]["prevAmmo"].as_f64() == Some(0.0) && ammo == 1.0 {
                            ammo = (ammo + e["combat"]["tb"]["extra_add"].as_f64().unwrap_or(0.0))
                                .min(e["combat"]["ammoMax"].as_f64().unwrap_or(8.0).max(1.0));
                            e["trait"]["ammo"] = json!(ammo);
                        }
                        e["memory"]["prevAmmo"] = json!(ammo);
                    }
                    (Rule::PursuitTick, Some(i)) => self.pursuit_tick(i)?,
                    _ => return Err(format!("tick hook {n} owner {:?}: {:?}", h.owner, h.rule)),
                }
                if h.once {
                    return Err(format!("tick hook {n}: one-shot unregister"));
                }
                observe("tickHandler", Some(n as u64), self)?;
            }
            observe("tickHook", None, self)?;
        }
        let life = self.lifecycle.as_mut().ok_or("missing lifecycle")?;
        let queue = std::mem::take(
            life.get_mut("release")
                .and_then(serde_json::Value::as_array_mut)
                .ok_or("missing release queue")?,
        );
        if !queue.is_empty() {
            let mut removed = std::collections::HashSet::new();
            for v in queue {
                let id = v
                    .as_u64()
                    .and_then(|x| x.try_into().ok())
                    .ok_or("invalid release ID")?;
                let u = &self.units[*self.index.get(&id).ok_or("unknown release ID")?];
                if u.removed && !u.alive {
                    removed.insert(id);
                }
            }
            self.hooks.release_owners(&removed);
            for t in &mut self.timers {
                if t.interval > 0.0 && t.owner.is_some_and(|id| removed.contains(&id)) {
                    t.cancelled = true;
                }
            }
        }
        if self.board.as_ref().unwrap().enemies_dirty {
            self.enemies.retain(|id| self.units[self.index[id]].alive);
            self.board.as_mut().unwrap().enemies_dirty = false;
        }
        if life["finished"] != false || life["started"] != true {
            return Err("inactive battle".into());
        }
        self.tick = self.tick.checked_add(1).ok_or("tick overflow")?;
        self.time = f64::from(self.tick) * self.dt;
        // Legacy JSON snapshots encode the Oracle's Infinity as null.
        let limit = match life.get("timeLimit") {
            Some(serde_json::Value::Null) => f64::INFINITY,
            Some(v) => v.as_f64().ok_or("invalid time limit")?,
            None => return Err("missing time limit".into()),
        };
        let timeout = self.time >= limit - EPS || self.time >= 3600.0;
        let pool = life["settlement"]["bossHp"].as_f64();
        let holds = pool.is_some() && matches!(life["kind"].as_str(), Some("boss" | "hidden"));
        if pool.is_some_and(|hp| hp <= 0.0) {
            self.settle_field("cleared")?;
        } else if !holds
            && life["autoFinish"] == true
            && self.pending.is_empty()
            && !self.enemies.iter().any(|id| {
                let u = &self.units[self.index[id]];
                u.alive && u.kind != "device"
            })
        {
            if !self
                .timers
                .iter()
                .any(|t| !t.cancelled && t.holds_battle == Some(true))
            {
                self.settle_field("cleared")?;
            } else if timeout {
                self.finish_timeout()?;
            }
        } else if timeout {
            self.finish_timeout()?;
        }
        observe("endCheck", None, self)?;
        observe("tickEnd", None, self)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn snow_history_publishes_in_unit_order_only_after_the_callback_pass() {
        let mut index = super::super::EntityIndex::default();
        for (i, id) in [10, 3, 51, 9].into_iter().enumerate() {
            index.insert(id, i);
        }
        let mut state = json!({"last":[[51,2]]});
        let mut history = SnowHistory::new(vec![(51, 2)], &index);
        assert_eq!(history.visit(2, 51, 3, &index), Some(2));
        assert_eq!(state["last"][0][1], 2);
        history.publish(&mut state, &index, true);
        assert_eq!(history.visit(3, 9, 4, &index), None);
        assert_eq!(history.visit(2, 51, 6, &index), Some(3));
        history.publish(&mut state, &index, true);
        assert_eq!(state["last"], json!([[51, 6], [9, 4]]));
        assert_eq!(history.visit(0, 10, 5, &index), None);
        assert_eq!(history.visit(1, 3, 9, &index), None);
        history.publish(&mut state, &index, true);
        assert_eq!(state["last"], json!([[10, 5], [3, 9], [51, 6], [9, 4]]));
        assert_eq!(history.visit(2, 51, 2, &index), Some(6));
        state["last"] = json!([]);
        history.publish(&mut state, &index, false);
        assert_eq!(state["last"], json!([[10, 5], [3, 9], [51, 2], [9, 4]]));
    }
}
