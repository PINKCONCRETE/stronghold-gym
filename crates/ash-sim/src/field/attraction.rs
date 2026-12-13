use super::SkillState;
use super::{EPS, Field, Result, js_round};
use serde_json::{Value, json};

impl Field {
    pub(super) fn lure(&mut self, i: usize, sk: &SkillState) -> Result<()> {
        let duration = sk["bb"]["attract_time"].as_f64().unwrap_or(0.0);
        if duration <= 0.0 {
            return Ok(());
        }
        let u = &self.units[i];
        let [r, c] = u.tile;
        let [x, y] = u.position;
        let id = u.id;
        let keys = u.range.clone();
        let mut n = 0;
        for target in self.range_candidates(&keys, &json!({"canHitFly":true}))? {
            let j = self.lookup(target)?;
            let e = &self.units[j];
            if e.flag("levitate")
                || !e.flag("groundbind") && (e.act().fly || e.flag("float"))
                || e.leader
                || !e.alive
            {
                continue;
            }
            let mut goal = None;
            let mut best = f64::INFINITY;
            for [dr, dc] in [
                [1, -1],
                [1, 0],
                [1, 1],
                [0, -1],
                [0, 1],
                [-1, -1],
                [-1, 0],
                [-1, 1],
            ] {
                let tile = [r + dr, c + dc];
                if !self.board.as_ref().unwrap().ground_passable(tile) {
                    continue;
                }
                let dx = e.position[0] - f64::from(tile[1]);
                let dy = e.position[1] - f64::from(tile[0]);
                let d = (dx * dx + dy * dy).sqrt();
                if d < best - EPS {
                    best = d;
                    goal = Some(tile)
                }
            }
            if let Some(goal) = goal
                && self.enemy_status_with_value(
                    Some(i),
                    j,
                    "attract",
                    duration,
                    false,
                    super::statuses::StatusPayload::Attract(goal),
                )?
            {
                n += 1
            }
        }
        self.event(
            json!(["fx","lure",js_round(x*100.0)/100.0,js_round(y*100.0)/100.0,{"id":id,"n":n}]),
        );
        Ok(())
    }

    pub(super) fn unblock_enemy(&mut self, i: usize) -> Result<()> {
        let id = self.units[i].id;
        if let Some(blocker) = self.units[i].act_mut().blocked_by.take() {
            let j = self.lookup(blocker)?;
            self.units[j].act_mut().blocking.retain(|v| *v != id);
            self.stealth_after_release(i)?;
        }
        Ok(())
    }

    pub(super) fn stealth_after_release(&mut self, i: usize) -> Result<()> {
        let u = &mut self.units[i];
        if !u.alive || u.side != "enemy" {
            return Ok(());
        }
        u.read_stats()?;
        if u.flag("stealth") {
            let sources = u
                .buffs
                .iter()
                .filter(|b| b.flags["stealth"] == true)
                .map(|b| {
                    (
                        format!("stealthOff:{}", b.key),
                        b.data
                            .as_ref()
                            .and_then(|v| v["stealthRestore"].as_f64())
                            .unwrap_or(3.0),
                    )
                })
                .collect::<Vec<_>>();
            for (key, t) in sources {
                if t > 0.0 {
                    self.replace(i, &key, t, None, Value::Null)?;
                    self.units[i]
                        .buffs
                        .iter_mut()
                        .find(|b| b.key == key)
                        .unwrap()
                        .flags = json!({"stealthOff":true});
                }
            }
        }
        Ok(())
    }

    pub(super) fn move_attracted(&mut self, i: usize) -> Result<()> {
        let u = &mut self.units[i];
        let Some(n) = u.buffs.iter().position(|b| {
            b.status.as_deref() == Some("attract")
                && b.data.as_ref().is_some_and(|d| d["attract"].is_object())
        }) else {
            u.act_mut().moving = false;
            return Ok(());
        };
        u.read_stats()?;
        let speed = u.stored_speed().ok_or("missing lure walking speed")?;
        let fly = u.act().fly;
        let board = self.board.as_ref().unwrap();
        let a = u.buffs.attraction_mut(n).ok_or("missing attraction path")?;
        let [mut x, mut y] = u.position;
        if a["pts"].is_null()
            || a["ver"] != board.version
            || a["px"].as_f64() != Some(x)
            || a["py"].as_f64() != Some(y)
        {
            let goal = [
                a["r"].as_i64().ok_or("missing lure row")? as i32,
                a["c"].as_i64().ok_or("missing lure column")? as i32,
            ];
            let start = [js_round(y) as i32, js_round(x) as i32];
            let path = if fly {
                None
            } else {
                board.ground_path(start, goal)?
            };
            let pts = match path {
                Some(points) => points
                    .into_iter()
                    .enumerate()
                    .filter(|(n, [r, c])| {
                        *n != 0
                            || (x - f64::from(*c)).abs() >= 1e-6
                            || (y - f64::from(*r)).abs() >= 1e-6
                    })
                    .map(|(_, [r, c])| json!({"x":c,"y":r}))
                    .collect(),
                None => vec![json!({"x":goal[1],"y":goal[0]})],
            };
            a["pts"] = Value::Array(pts);
            super::write_slot(a, "i", 0);
            super::write_slot(a, "ver", board.version);
        }
        let mut index = a["i"].as_u64().ok_or("invalid lure waypoint")? as usize;
        let pts = a["pts"].as_array().ok_or("missing lure path")?;
        let mut dist = speed * 0.5 * self.dt;
        let mut moved = false;
        while dist > EPS && index < pts.len() {
            let px = pts[index]["x"].as_f64().ok_or("invalid lure waypoint x")?;
            let py = pts[index]["y"].as_f64().ok_or("invalid lure waypoint y")?;
            let dx = px - x;
            let dy = py - y;
            let d = (dx * dx + dy * dy).sqrt();
            if d <= dist {
                x = px;
                y = py;
                dist -= d;
                index += 1
            } else {
                x += (dx / d) * dist;
                y += (dy / d) * dist;
                dist = 0.0
            }
            moved = true;
        }
        super::write_slot(a, "i", index);
        super::write_slot(a, "px", x);
        super::write_slot(a, "py", y);
        u.position = [x, y];
        u.act_mut().moving = moved;
        if moved && !u.route.is_null() {
            u.route["pts"] = Value::Null
        }
        Ok(())
    }
}
