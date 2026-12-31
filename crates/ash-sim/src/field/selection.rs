use super::{EPS, EntityId, Field, Result, Unit, js_round};
use crate::grid::collider_tiles;
use serde_json::{Value, json};

pub(super) struct BodyRect {
    x0: f64,
    x1: f64,
    y0: f64,
    y1: f64,
}
impl BodyRect {
    pub(super) fn from_unit(
        u: &Unit,
        defs: &std::collections::BTreeMap<String, Value>,
    ) -> Result<Self> {
        let a = &defs
            .get(&u.def_id)
            .ok_or("missing rectangular enemy definition")?["hitArea"];
        let n = |k: &str| {
            a[k].as_f64()
                .ok_or_else(|| format!("{}.hitArea.{k} missing", u.def_id))
        };
        let [x, y] = u.position;
        let cx = x + n("dx")?;
        let cy = y + n("dy")?;
        let w = n("w")? / 2.0;
        let h = n("h")? / 2.0;
        Ok(Self {
            x0: cx - w,
            x1: cx + w,
            y0: cy - h,
            y1: cy + h,
        })
    }
    pub(super) fn closest(&self, [x, y]: [f64; 2]) -> [f64; 2] {
        [x.clamp(self.x0, self.x1), y.clamp(self.y0, self.y1)]
    }
    pub(super) fn extents(&self, [x, y]: [f64; 2]) -> [f64; 2] {
        [
            (self.x0 - x).abs().max((self.x1 - x).abs()),
            (self.y0 - y).abs().max((self.y1 - y).abs()),
        ]
    }
    pub(super) fn keys(&self) -> impl Iterator<Item = i16> {
        let cols = ((self.x0 + 0.5 + EPS).floor() as i16).max(0)
            ..=((self.x1 - 0.5 - EPS).ceil() as i16).min(20);
        let rows = ((self.y0 + 0.5 + EPS).floor() as i16).max(0)
            ..=((self.y1 - 0.5 - EPS).ceil() as i16).min(18);
        rows.flat_map(move |r| cols.clone().map(move |c| r * 21 + c))
    }
    pub(super) fn distance(&self, [x, y]: [f64; 2]) -> f64 {
        let dx = (self.x0 - x).max(x - self.x1).max(0.0);
        let dy = (self.y0 - y).max(y - self.y1).max(0.0);
        (dx * dx + dy * dy).sqrt()
    }
}

pub(super) type ColliderCache = std::cell::Cell<Option<([f64; 2], [i16; 5])>>;

impl Unit {
    pub(super) fn attack_target_limit(&self) -> usize {
        let spec = &self.act().target_spec;
        let base = if spec["hitAllBlocked"] == true {
            js_round(self.base["blockCnt"].as_f64().unwrap_or(0.0) + self.add("blockCnt")).max(1.0)
        } else {
            spec["maxTargets"]
                .as_f64()
                .filter(|x| *x != 0.0)
                .unwrap_or(1.0)
        };
        (base + self.add("maxTargets")).floor().max(1.0) as usize
    }

    // Movement can also come from callbacks. Check the exact position on every lookup.
    #[inline]
    fn collider_tiles(&self) -> [i16; 5] {
        if let Some((position, keys)) = self.collider.get()
            && self.position == position
        {
            return keys;
        }
        let keys = collider_tiles(self.position);
        self.collider.set(Some((self.position, keys)));
        keys
    }

    pub(super) fn body_overlaps(
        &self,
        defs: &std::collections::BTreeMap<String, Value>,
        keys: &[i32],
    ) -> Result<bool> {
        if self.has_body_rect {
            Ok(BodyRect::from_unit(self, defs)?
                .keys()
                .any(|k| keys.contains(&i32::from(k))))
        } else {
            Ok(self.collider_tiles()[1..]
                .iter()
                .any(|&k| k >= 0 && keys.contains(&i32::from(k))))
        }
    }
    pub(super) fn stealthed(&self) -> bool {
        self.flag("stealth")
            && !self.flag("reveal")
            && self.act().blocked_by.is_none()
            && (!self.flag("stealthOff")
                || self.buffs.iter().any(|b| {
                    b.flags["stealth"] == true
                        && !self
                            .buffs
                            .iter()
                            .any(|other| other.key == format!("stealthOff:{}", b.key))
                }))
    }
    pub(super) fn selectable(&mut self, spec: &Value) -> Result<bool> {
        if !self.active() || self.hidden {
            return Ok(false);
        }
        self.read_stats()?;
        if self.flag("untargetable")
            || (self.flag("sleep") && spec["hitSleep"] != true)
            || self.stealthed()
        {
            return Ok(false);
        }
        let fly = self.flag("levitate")
            || (!self.flag("groundbind") && (self.act().fly || self.flag("float")));
        if fly && (spec["canHitFly"] != true || spec["groundOnly"] == true) {
            if spec["dollHitsFly"] == true {
                return Err("doll flying target override".into());
            }
            return Ok(false);
        }
        if !spec["skipEnemy"].is_null() {
            return Err("profile.skipEnemy predicate".into());
        }
        Ok(true)
    }
    fn remaining(&mut self, board: &super::movement::Board) -> Result<f64> {
        if self.route.is_null() {
            return Ok(0.0);
        }
        if let Some(d) = self.route.cached_remaining(board.version, self.position) {
            return Ok(d);
        }
        if self.route["tailVersion"].as_u64() != Some(board.version) || self.route["tail"].is_null()
        {
            let [x, y] = self.act().origin;
            let mut start = [js_round(y) as i32, js_round(x) as i32];
            let legs = self.route["legs"].as_array().ok_or("missing route legs")?;
            let mut distances = Vec::with_capacity(legs.len());
            for leg in legs {
                let mut length = 0.0;
                if leg["t"] == "move" || leg["t"] == "appear" {
                    let tile = |k: &str| {
                        leg[k]
                            .as_f64()
                            .filter(|v| {
                                v.fract() == 0.0
                                    && *v >= f64::from(i32::MIN)
                                    && *v <= f64::from(i32::MAX)
                            })
                            .map(|v| v as i32)
                            .ok_or("invalid leg tile")
                    };
                    let goal = [tile("r")?, tile("c")?];
                    if leg["t"] == "move" {
                        let distance = |a: [i32; 2], b: [i32; 2]| {
                            let dr = f64::from(b[0]) - f64::from(a[0]);
                            let dc = f64::from(b[1]) - f64::from(a[1]);
                            (dr * dr + dc * dc).sqrt()
                        };
                        length = distance(start, goal);
                        if !self.act().fly
                            && let Some(path) = board.ground_path(start, goal)?
                        {
                            length = path
                                .windows(2)
                                .rev()
                                .fold(0.0, |sum, p| sum + distance(p[0], p[1]));
                        }
                    }
                    start = goal;
                }
                distances.push(length);
            }
            let mut total = 0.0;
            let mut tail = serde_json::Map::new();
            tail.insert(distances.len().to_string(), json!(total));
            for (i, d) in distances.into_iter().enumerate().rev() {
                total += d;
                tail.insert(i.to_string(), json!(total));
            }
            self.route["tail"] = Value::Object(tail);
            self.route["tailVersion"] = json!(board.version);
        }
        self.route.read_remaining(board.version, self.position)
    }
}
pub(super) type EnemyRank = (bool, f64, f64, f64, u32, u32);

impl Field {
    pub(super) fn rebuild_enemy_index(&mut self) -> Result<()> {
        let board = self.board.as_mut().unwrap();
        if board.enemies_dirty {
            self.enemies.retain(|id| self.units[self.index[id]].alive);
            board.enemies_dirty = false;
        }
        board.buckets.clear();
        board.tile_buckets.clear();
        for &id in &self.enemies {
            let u = &self.units[self.index[&id]];
            if !u.alive || u.hidden {
                continue;
            }
            if u.has_body_rect {
                let rect = BodyRect::from_unit(u, &self.spawn_config.defs)?;
                for k in rect.keys() {
                    board.buckets.insert(k, id);
                    board.tile_buckets.insert(k, id);
                }
                continue;
            }
            let keys = u.collider_tiles();
            board.tile_buckets.insert(keys[0], id);
            for k in &keys[1..] {
                board.buckets.insert(*k, id)
            }
        }
        Ok(())
    }
    pub(super) fn ranger_count(
        &mut self,
        i: usize,
        radius: f64,
        minimum: f64,
        resistance: f64,
    ) -> Result<()> {
        if !self.units[i].active() || self.units[i].removed {
            return Ok(());
        }
        let center = self.units[i].position;
        let mut count = 0;
        for id in &self.enemies {
            let e = &mut self.units[self.index[id]];
            if !e.alive || e.hidden {
                continue;
            }
            let inside = if e.has_body_rect {
                BodyRect::from_unit(e, &self.spawn_config.defs)?.distance(center) <= radius + EPS
            } else {
                let dx = e.position[0] - center[0];
                let dy = e.position[1] - center[1];
                dx * dx + dy * dy <= radius * radius + EPS
            };
            if inside {
                e.read_stats()?;
                if !e.flag("untargetable") && !e.stealthed() {
                    count += 1;
                }
            }
        }
        self.units[i].extras.as_mut().unwrap()["memory"]["mlyNear"] = json!(count);
        if resistance > 0.0 && f64::from(count) >= minimum {
            self.refresh_plain(
                i,
                "mlynar:ranger",
                0.3,
                None,
                ("dmgTakenMul", 1.0 - resistance),
            )?;
        }
        Ok(())
    }

    pub(super) fn radial(
        &mut self,
        center: [f64; 2],
        radius: f64,
        birth: bool,
        spec: &Value,
    ) -> Result<Vec<EntityId>> {
        let mut out = Vec::new();
        let reach = radius + 0.1;
        for j in 0..self.enemies.len() {
            let id = self.enemies[j];
            let u = &mut self.units[self.index[&id]];
            if !u.alive || u.hidden {
                continue;
            }
            let rect = if u.has_body_rect {
                Some(BodyRect::from_unit(u, &self.spawn_config.defs)?)
            } else {
                None
            };
            let [x, y] = u.position;
            let dx = x - center[0];
            let dy = y - center[1];
            if rect
                .as_ref()
                .map_or(dx * dx + dy * dy > reach * reach + EPS, |r| {
                    r.distance(center) > radius + EPS
                })
            {
                continue;
            }
            u.read_stats()?;
            if u.flag("untargetable") || u.stealthed() {
                continue;
            }
            if birth && [x.round_ties_even(), y.round_ties_even()] != center {
                continue;
            }
            if u.selectable(spec)? {
                out.push(id)
            }
        }
        Ok(out)
    }
    pub(super) fn select_targets(&mut self, i: usize) -> Result<Vec<EntityId>> {
        self.ranked_targets(i, true)
    }

    pub(super) fn ranked_targets(&mut self, i: usize, for_attack: bool) -> Result<Vec<EntityId>> {
        let u = &self.units[i];
        let id = u.id;
        let spec = u.act().target_spec.clone();
        if spec.is_null() {
            return Err(format!("entity {id}: missing targeting profile"));
        }
        let radius = spec["attackRangeRadius"].as_f64();
        let pos = u.position;
        let mut targets = Vec::new();
        let mut local = false;
        if u.act().birth_local {
            let cell = &u.act().birth_cell;
            if let (Some(x), Some(y), Some(r)) =
                (cell["col"].as_f64(), cell["row"].as_f64(), radius)
            {
                targets = self.radial([x, y], r, true, &spec)?;
            }
            local = !targets.is_empty();
            if !local {
                let a = self.units[i].act_mut();
                a.birth_local = false;
                a.birth_ids = json!([]);
            }
        }
        if !local {
            if spec["fortress"] == true || !self.board.as_ref().unwrap().ally_targets.is_empty() {
                return Err(format!("entity {id}: fortress/ally targeting"));
            }
            if let Some(r) = radius {
                targets = self.radial(pos, r, false, &spec)?
            } else {
                let b = self.board.as_ref().unwrap();
                let buckets = if spec["rangeTiles"] == true {
                    &b.tile_buckets
                } else {
                    &b.buckets
                };
                for key in &self.units[i].range {
                    if let Some(row) = buckets.get(*key) {
                        for candidate in row {
                            if !targets.contains(candidate) {
                                targets.push(*candidate)
                            }
                        }
                    }
                }
                let mut valid = Vec::new();
                for t in targets {
                    if self.units[self.lookup(t)?].active() {
                        let j = self.lookup(t)?;
                        if self.units[j].selectable(&spec)? {
                            valid.push(t)
                        }
                    }
                }
                targets = valid;
            }
            if spec["strictAttackRange"] != true {
                let held = self.units[i].act().blocking.clone();
                for t in held {
                    let j = self.lookup(t)?;
                    if self.units[j].act().blocked_by == Some(id)
                        && self.units[j].selectable(&spec)?
                        && !targets.contains(&t)
                    {
                        targets.push(t)
                    }
                }
            }
        }
        if for_attack
            && !local
            && self.units[i]
                .extras
                .as_ref()
                .is_some_and(|e| e["combat"]["allInRange"] == true)
        {
            return Ok(targets);
        }
        self.rank_enemies(i, &mut targets, spec["priority"].as_str())?;
        if !for_attack {
            return Ok(targets);
        }
        targets.truncate(self.units[i].attack_target_limit());
        Ok(targets)
    }
    pub(super) fn rank_enemies(
        &mut self,
        i: usize,
        targets: &mut Vec<u32>,
        priority: Option<&str>,
    ) -> Result<()> {
        if targets.len() > 1 {
            let id = self.units[i].id;
            let pos = self.units[i].position;
            let mut ranked = std::mem::take(&mut self.ranks);
            ranked.reserve(targets.len());
            for &t in targets.iter() {
                let j = self.lookup(t)?;
                let u = &mut self.units[j];
                // HP priority reads the raw HP before the lazy stats read for taunt.
                let before_hp = u.hp;
                u.read_stats()?;
                let extra = u.extras.as_ref().ok_or("missing enemy stats")?;
                let number = |k: &str| extra.stat(k).ok_or_else(|| format!("missing enemy {k}"));
                let p = match priority {
                    None | Some("") => 0.0,
                    Some("nearest" | "farthest") => {
                        let d = if u.has_body_rect {
                            BodyRect::from_unit(u, &self.spawn_config.defs)?.distance(pos)
                        } else {
                            let dx = u.position[0] - pos[0];
                            let dy = u.position[1] - pos[1];
                            (dx * dx + dy * dy).sqrt()
                        };
                        if priority == Some("nearest") { d } else { -d }
                    }
                    Some("lowDef") => number("def")?,
                    Some("highDef") => -number("def")?,
                    Some("lowestHp") => before_hp,
                    Some("highestHp") => -before_hp,
                    Some("lowestHpRatio") => {
                        let max = number("maxHp")?;
                        if max > 0.0 { u.hp / max } else { 0.0 }
                    }
                    Some("highestAtk") => -number("atk")?,
                    Some("heaviest") => -number("massLevel")?,
                    Some("boss") => f64::from(!u.leader),
                    Some("elite") => f64::from(
                        !(u.leader
                            || self.spawn_config.defs.get(&u.def_id).is_some_and(|d| {
                                matches!(d["rank"].as_str(), Some("ELITE" | "BOSS"))
                            })),
                    ),
                    Some("ranged") => f64::from(
                        !(u.base["rangeRadius"].as_f64().unwrap_or(0.0) > 0.0
                            && self
                                .spawn_config
                                .defs
                                .get(&u.def_id)
                                .is_none_or(|d| d["applyWay"] != "MELEE")),
                    ),
                    Some("notBurst") => f64::from(extra.stored_flags()["burstLock"] == true),
                    Some("fly" | "ground") => {
                        let flags = extra.stored_flags();
                        let fly = flags["levitate"] == true
                            || (flags["groundbind"] != true
                                && (u.act().fly || flags["float"] == true));
                        f64::from(if priority == Some("fly") { !fly } else { fly })
                    }
                    _ => 0.0, // the frozen comparator has no special priority for this name
                };
                let taunt = u.stored_taunt().ok_or("missing enemy taunt")?;
                ranked.push((
                    u.act().blocked_by != Some(id),
                    p,
                    -taunt,
                    u.remaining(self.board.as_ref().unwrap())?,
                    u.spawn_seq,
                    t,
                ));
            }
            ranked.sort_by(|a, b| {
                (if priority == Some("fly") {
                    a.1.total_cmp(&b.1)
                } else {
                    std::cmp::Ordering::Equal
                })
                .then_with(|| a.0.cmp(&b.0))
                .then_with(|| a.1.total_cmp(&b.1))
                .then_with(|| a.2.total_cmp(&b.2))
                .then_with(|| a.3.total_cmp(&b.3))
                .then_with(|| a.4.cmp(&b.4))
            });
            targets.clear();
            targets.extend(ranked.drain(..).map(|v| v.5));
            self.ranks = ranked;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn collider_keys_follow_position_without_changing_snapshots() {
        let mut unit = Unit::default();
        for position in [
            [1.0, 2.0],
            [1.41, 2.0],
            [1.5, 2.5],
            [20.5, 18.5],
            [-0.55, 0.0],
            [-2.0, 2.0],
            [1.0, 2.0],
        ] {
            unit.position = position;
            let before = serde_json::to_value(&unit).unwrap();
            let keys = collider_tiles(position);
            assert_eq!(unit.collider_tiles(), keys);
            assert_eq!(unit.collider_tiles(), keys);
            assert_eq!(serde_json::to_value(&unit).unwrap(), before);
        }
    }
}
