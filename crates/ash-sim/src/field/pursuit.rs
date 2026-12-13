use super::{EPS, EntityId, Field, Result, js_round};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::collections::{BTreeMap, VecDeque};

#[derive(Serialize, Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
struct PursuitRoute {
    path: Vec<[i32; 2]>,
    target: Option<EntityRef>,
    goal_key: i32,
    idle: bool,
    version: u64,
    index: usize,
    first_axis: Option<String>,
}

#[derive(Serialize, Deserialize)]
struct EntityRef {
    #[serde(rename = "$entity")]
    id: EntityId,
}

struct PursuitBody {
    center: [f64; 2],
    rect: Option<super::selection::BodyRect>,
    radius: f64,
}
impl PursuitBody {
    fn reach(&self) -> f64 {
        self.radius + if self.rect.is_some() { 0.0 } else { 0.1 }
    }
    fn contains(&self, pos: [f64; 2]) -> bool {
        self.rect
            .as_ref()
            .map_or_else(|| distance(self.center, pos), |r| r.distance(pos))
            <= self.reach() + EPS
    }
    fn attack_point(&self, [r, c]: [i32; 2]) -> [f64; 2] {
        let enemy = self.rect.as_ref().map_or(self.center, |rect| {
            rect.closest([f64::from(c), f64::from(r)])
        });
        let (x, y) = (f64::from(c), f64::from(r));
        [
            enemy[0].clamp(x - 0.5 + 1e-6, x + 0.5 - 1e-6),
            enemy[1].clamp(y - 0.5 + 1e-6, y + 0.5 - 1e-6),
        ]
    }
}
fn distance(a: [f64; 2], b: [f64; 2]) -> f64 {
    let dx = a[0] - b[0];
    let dy = a[1] - b[1];
    (dx * dx + dy * dy).sqrt()
}

impl Field {
    fn pursuit_body(&self, id: EntityId, radius: f64) -> Result<PursuitBody> {
        let u = &self.units[self.index[&id]];
        Ok(PursuitBody {
            center: u.position,
            rect: if u.has_body_rect {
                Some(super::selection::BodyRect::from_unit(
                    u,
                    &self.spawn_config.defs,
                )?)
            } else {
                None
            },
            radius,
        })
    }
    fn find_pursuit_route(
        &self,
        start: [i32; 2],
        goals: &BTreeMap<i32, Option<EntityId>>,
        idle: bool,
    ) -> Option<PursuitRoute> {
        let board = self.board.as_ref()?;
        if !board.ground_passable(start) {
            return None;
        }
        let key = |[r, c]: [i32; 2]| r * 21 + c;
        let mut previous = [-2; 399];
        previous[key(start) as usize] = -1;
        let mut queue = VecDeque::from([start]);
        while let Some(cell) = queue.pop_front() {
            let k = key(cell);
            if let Some(&id) = goals.get(&k) {
                let mut prev = k;
                let mut path = Vec::new();
                while prev >= 0 {
                    path.push([prev / 21, prev % 21]);
                    prev = previous[prev as usize];
                }
                path.reverse();
                let first_axis = path.get(1).map(|p| {
                    if p[0] != start[0] {
                        "y".into()
                    } else {
                        "x".into()
                    }
                });
                return Some(PursuitRoute {
                    index: usize::from(first_axis.is_some()),
                    first_axis,
                    path,
                    target: id.map(|id| EntityRef { id }),
                    goal_key: k,
                    idle,
                    version: board.version,
                });
            }
            for [dr, dc] in [[1, 0], [0, 1], [-1, 0], [0, -1]] {
                let next = [cell[0] + dr, cell[1] + dc];
                if board.ground_passable(next) && previous[key(next) as usize] == -2 {
                    previous[key(next) as usize] = k;
                    queue.push_back(next);
                }
            }
        }
        None
    }
    fn set_pursuit_position(&mut self, i: usize, pos: [f64; 2]) -> Result<bool> {
        let tile = [js_round(pos[1]) as i32, js_round(pos[0]) as i32];
        let u = &mut self.units[i];
        if tile != u.tile {
            let board = self.board.as_ref().unwrap();
            if !board.ground_passable(tile) {
                return Ok(false);
            }
            u.tile = tile;
            u.act_mut().ground = board.layers[(tile[0] * 21 + tile[1]) as usize] & 32 != 0;
            u.read_stats()?;
            let stats = u.extras.as_ref().unwrap();
            let extension = stats
                .stat("rangeExtend")
                .ok_or("missing pursuit range extension")?;
            let base = stats.base_range_extension();
            // Both Leithania summon definitions use the single-cell base range.
            u.range = super::skill_windows::base_range(
                u,
                &json!({"grid":[[0,0]],"extraKeys":[]}),
                extension as i32,
            )?;
            let e = u.extras.as_mut().unwrap();
            e["rangeExtend"] = json!(extension);
            e["baseExtend"] = base;
            if let Some(sk) = u.skill.as_mut() {
                sk["_trigKeys"] = Value::Null
            }
        }
        u.position = pos;
        u.act_mut().origin = pos;
        Ok(true)
    }

    pub(super) fn pursue_targets(
        &mut self,
        i: usize,
        targets: &[EntityId],
        radius: f64,
    ) -> Result<()> {
        let board = self.board.as_ref().unwrap();
        let start = self.units[i].tile;
        let mem = &self.units[i].extras.as_ref().unwrap()["memory"];
        let idle = targets.is_empty();
        let goal = if idle {
            if !board.ground_passable(start) || mem["lethaniaIdleTarget"].is_null() {
                return Ok(());
            }
            let p = &mem["lethaniaIdleTarget"];
            Some([
                js_round(p["y"].as_f64().ok_or("idle y")?) as i32,
                js_round(p["x"].as_f64().ok_or("idle x")?) as i32,
            ])
        } else {
            None
        };
        let mut route = Option::<PursuitRoute>::deserialize(&mem["lethaniaRoute"])
            .map_err(|e| format!("invalid pursuit route: {e}"))?;

        if let Some(r) = &route {
            let valid = if let Some(g) = goal {
                r.goal_key == g[0] * 21 + g[1]
            } else if let Some(t) = &r.target {
                let body = self.pursuit_body(t.id, radius)?;
                targets.contains(&t.id)
                    && r.path
                        .last()
                        .is_some_and(|&p| body.contains(body.attack_point(p)))
            } else {
                false
            };
            if !valid
                || r.idle != idle
                || r.version != board.version
                || r.path
                    .get(r.index)
                    .is_some_and(|&p| p != start && !board.ground_passable(p))
            {
                route = None
            }
        }
        if route.is_none() {
            let mut goals = BTreeMap::new();
            if let Some(g) = goal {
                goals.insert(g[0] * 21 + g[1], None);
            } else {
                for &id in targets {
                    let body = self.pursuit_body(id, radius)?;
                    let pos = body.center;
                    let reach = body.reach();
                    let [ex, ey] = body.rect.as_ref().map_or([0.0; 2], |r| r.extents(pos));
                    for r in ((pos[1] - reach - ey - 0.5 - EPS).ceil() as i32).max(0)
                        ..=((pos[1] + reach + ey + 0.5 + EPS).floor() as i32).min(18)
                    {
                        for c in ((pos[0] - reach - ex - 0.5 - EPS).ceil() as i32).max(0)
                            ..=((pos[0] + reach + ex + 0.5 + EPS).floor() as i32).min(20)
                        {
                            if self.spawn_config.contains([r, c])
                                && body.contains(body.attack_point([r, c]))
                            {
                                goals.insert(r * 21 + c, Some(id));
                            }
                        }
                    }
                }
            }
            route = self.find_pursuit_route(start, &goals, idle);
        }
        if let Some(r) = &mut route {
            let mut budget = self.units[i]
                .stored_speed()
                .ok_or("missing pursuit speed")?
                .max(0.0)
                * 0.5
                * self.dt;
            for _ in 0..401 {
                if budget <= EPS {
                    break;
                }
                let pos = self.units[i].position;
                let Some(&[row, col]) = r.path.get(r.index) else {
                    let Some(t) = &r.target else { break };
                    let body = self.pursuit_body(t.id, radius)?;
                    if body.contains(pos) {
                        break;
                    }
                    let end = body.attack_point(*r.path.last().ok_or("empty pursuit route")?);
                    let d = distance(end, pos);
                    if d <= EPS {
                        break;
                    }
                    let step = d.min(budget);
                    let dest = [
                        pos[0] + (end[0] - pos[0]) / d * step,
                        pos[1] + (end[1] - pos[1]) / d * step,
                    ];
                    if !self.set_pursuit_position(i, dest)? {
                        break;
                    }
                    self.units[i].act_mut().moving = true;
                    budget -= step;
                    continue;
                };
                let end = [f64::from(col), f64::from(row)];
                let dx = end[0] - pos[0];
                let dy = end[1] - pos[1];
                let axis = usize::from(
                    dx.abs() <= EPS || r.first_axis.as_deref() == Some("y") && dy.abs() > EPS,
                );
                let delta = end[axis] - pos[axis];
                if delta.abs() <= EPS {
                    r.index += 1;
                    r.first_axis = None;
                    continue;
                }
                let step = budget.min(delta.abs());
                let mut dest = pos;
                dest[axis] += delta.signum() * step;
                if !self.set_pursuit_position(i, dest)? {
                    let tile = self.units[i].tile;
                    dest[axis] = f64::from(tile[1 - axis]) + delta.signum() * (0.5 - EPS);
                    if (dest[axis] - pos[axis]).abs() > EPS && self.set_pursuit_position(i, dest)? {
                        self.units[i].act_mut().moving = true
                    }
                    break;
                }
                self.units[i].act_mut().moving = true;
                budget -= step;
                if (dest[0] - end[0]).abs() <= EPS && (dest[1] - end[1]).abs() <= EPS {
                    r.index += 1;
                    r.first_axis = None
                }
            }
        }
        self.units[i].extras.as_mut().unwrap()["memory"]["lethaniaRoute"] = json!(route);
        Ok(())
    }
}
