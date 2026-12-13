use super::SkillState;
use super::{EPS, Field, Result, js_round};
use serde_json::{Value, json};

pub(super) const DIRECTIONAL_PUSH: &str =
    "67baf379cc6781c3d9158b332671dda1ca71a6d5bf3e66018e985e763c6c4fb6";

impl Field {
    fn slash(
        &mut self,
        i: usize,
        sk: &SkillState,
        scale: f64,
        observe: &mut impl FnMut(&str, Option<u64>, &Self) -> Result<()>,
    ) -> Result<()> {
        let u = &self.units[i];
        let mut spec = sk["endRules"]["baseProfile"].clone();
        spec["canHitFly"] = json!(true);
        spec["groundOnly"] = json!(false);
        let keys = u.range.clone();
        let [x, y] = u.position;
        let id = u.id;
        let mut targets = self.range_candidates(&keys, &spec)?;
        self.rank_enemies(i, &mut targets, None)?;
        targets.truncate(
            sk["bb"]["max_target"]
                .as_f64()
                .unwrap_or(1.0)
                .floor()
                .max(1.0) as usize,
        );
        if !targets.is_empty() {
            self.event(json!(["fx","slash",js_round(x*100.0)/100.0,js_round(y*100.0)/100.0,{"id":id,"n":targets.len()}]));
        }
        self.units[i].skill = Some(sk.clone());
        for t in targets {
            let j = self.lookup(t)?;
            let raw = self.units[i].attack()? * scale;
            self.direct_hit_observed(i, j, "phys", raw, false, observe)?;
        }
        Ok(())
    }

    pub(super) fn sword_start(
        &mut self,
        i: usize,
        sk: &SkillState,
        observe: &mut impl FnMut(&str, Option<u64>, &Self) -> Result<()>,
    ) -> Result<()> {
        let params = &sk["startRules"]["params"];
        let slashes = params["slashes"].as_f64().ok_or("missing slash count")?;
        let interval = params["iv"].as_f64().ok_or("missing slash interval")?;
        let id = self.units[i].id;
        self.units[i].extras.as_mut().unwrap()["memory"]["dgb"] = json!({"n":1,"acc":0,"pacc":0});
        let key = "blkkgt:slashes";
        self.replace(i, key, slashes * interval + 1.0, Some(id), Value::Null)?;
        let b = self.units[i]
            .buffs
            .iter_mut()
            .find(|b| b.key == key)
            .unwrap();
        b.visible = true;
        b.flags = json!({"invulnerable":true});
        self.event(json!(["status", id, key, 1]));
        self.slash(
            i,
            sk,
            sk["bb"]["d_atk_scale"].as_f64().unwrap_or(1.0),
            observe,
        )
    }

    pub(super) fn sword_tick(
        &mut self,
        i: usize,
        sk: &SkillState,
        observe: &mut impl FnMut(&str, Option<u64>, &Self) -> Result<()>,
    ) -> Result<()> {
        let params = &sk["startRules"]["params"];
        let iv = params["iv"].as_f64().ok_or("missing slash interval")?;
        let count = params["slashes"].as_u64().ok_or("missing slash count")?;
        let bb = &sk["bb"];
        let pull_iv = bb["p_hit_interval"].as_f64().unwrap_or(1.0).max(0.1);
        let mem = &mut self.units[i].extras.as_mut().unwrap()["memory"]["dgb"];
        if mem.is_null() {
            return Ok(());
        }
        let mut acc = mem["acc"].as_f64().ok_or("missing slash timer")? + self.dt;
        let pacc = mem["pacc"].as_f64().ok_or("missing pull timer")? + self.dt;
        let mut n = mem["n"].as_u64().ok_or("missing slash number")?;
        mem["pacc"] = json!(pacc);
        mem["acc"] = json!(acc);
        while acc + EPS >= iv && n < count {
            acc -= iv;
            n += 1;
            let mem = &mut self.units[i].extras.as_mut().unwrap()["memory"]["dgb"];
            mem["acc"] = json!(acc);
            mem["n"] = json!(n);
            self.slash(i, sk, bb["d_atk_scale"].as_f64().unwrap_or(1.0), observe)?;
        }
        if pacc + EPS >= pull_iv {
            self.units[i].extras.as_mut().unwrap()["memory"]["dgb"]["pacc"] = json!(pacc - pull_iv);
            self.pull_in_range(i, bb["p_force"].as_f64().unwrap_or(0.0), true)?;
        }
        Ok(())
    }

    pub(super) fn sword_end(
        &mut self,
        i: usize,
        sk: &SkillState,
        observe: &mut impl FnMut(&str, Option<u64>, &Self) -> Result<()>,
    ) -> Result<()> {
        let u = &mut self.units[i];
        u.extras.as_mut().unwrap()["memory"]["dgb"] = Value::Null;
        let id = u.id;
        if let Some(n) = u.buffs.iter().position(|b| b.key == "blkkgt:slashes") {
            u.buffs.remove(n);
            u.invalidate_stats();
            self.event(json!(["status", id, "blkkgt:slashes", 0]));
        }
        if !self.units[i].alive {
            return Ok(());
        }
        let [x, y] = self.units[i].position;
        self.event(
            json!(["fx","finale",js_round(x*100.0)/100.0,js_round(y*100.0)/100.0,{"id":id}]),
        );
        self.units[i].extras.as_mut().unwrap()["memory"]["dgbFinale"] = json!(true);
        self.slash(
            i,
            sk,
            sk["bb"]["e_atk_scale_end"].as_f64().unwrap_or(1.0),
            observe,
        )?;
        self.units[i].extras.as_mut().unwrap()["memory"]["dgbFinale"] = json!(false);
        self.pull_in_range(i, sk["bb"]["e_force"].as_f64().unwrap_or(0.0), false)
    }

    fn pull_in_range(&mut self, i: usize, force: f64, front: bool) -> Result<()> {
        let u = &self.units[i];
        let keys = u.range.clone();
        let center = u.position;
        let mut to = center;
        if front {
            match u.extras.as_ref().unwrap()["dir"].as_str() {
                Some("UP") => to[1] += 0.5,
                Some("DOWN") => to[1] -= 0.5,
                Some("LEFT") => to[0] -= 0.5,
                Some("RIGHT") => to[0] += 0.5,
                _ => return Err("missing pull direction".into()),
            }
        }
        for id in self.range_candidates(&keys, &json!({"canHitFly":true}))? {
            let j = self.lookup(id)?;
            self.pull_enemy(i, j, force, to, center)?;
        }
        Ok(())
    }

    fn pull_enemy(
        &mut self,
        i: usize,
        j: usize,
        force: f64,
        to: [f64; 2],
        center: [f64; 2],
    ) -> Result<()> {
        let source = self.units[i].id;
        let t = &mut self.units[j];
        if t.act().blocked_by == Some(source) || t.leader {
            return Ok(());
        }
        t.read_stats()?;
        if t.flag("noDisplace") {
            return Ok(());
        }
        let level = js_round(force)
            - t.extras
                .as_ref()
                .unwrap()
                .stat("massLevel")
                .ok_or("missing pull mass")?;
        if level <= -3.0 {
            return Ok(());
        }
        let hold = if level < -1.0 { 0.5 } else { 1.0 };
        if !t.act().static_body.ok_or("missing static body flag")? {
            let [x, y] = t.position;
            let dx = to[0] - x;
            let dy = to[1] - y;
            let d = (dx * dx + dy * dy).sqrt();
            if d > 1e-6 {
                let ux = dx / d;
                let uy = dy / d;
                let wx = x - center[0];
                let wy = y - center[1];
                let wu = wx * ux + wy * uy;
                let w2 = wx * wx + wy * wy;
                let r2 = 0.6708 * 0.6708;
                let mut full = d;
                if w2 <= r2 {
                    full = 0.0
                } else {
                    let disc = wu * wu - w2 + r2;
                    if disc >= 0.0 {
                        let along = -wu - disc.sqrt();
                        if along >= 0.0 {
                            full = full.min(along)
                        }
                    }
                }
                let distance = if level >= 0.0 {
                    full
                } else if level == -1.0 {
                    full.min(0.35 * d)
                } else {
                    full.min(0.03)
                };
                if distance > 1e-6 {
                    self.displace_enemy(j, [ux, uy], distance, hold)?
                }
            }
        }
        self.units[j].act_mut().unbalance(self.time, hold);
        Ok(())
    }

    pub(super) fn directional_push(&mut self, i: usize, j: usize, force: f64) -> Result<()> {
        let source = &self.units[i];
        let [x, y] = source.position;
        let [mut dx, mut dy] = match source.extras.as_ref().unwrap()["dir"].as_str() {
            Some("RIGHT") => [1., 0.],
            Some("LEFT") => [-1., 0.],
            Some("UP") => [0., -1.],
            Some("DOWN") => [0., 1.],
            other => return Err(format!("unknown push direction {other:?}")),
        };
        let target = &mut self.units[j];
        if !target.alive || target.side != "enemy" || target.leader {
            return Ok(());
        }
        target.read_stats()?;
        if target.flag("noDisplace") {
            return Ok(());
        }
        let mut level = js_round(force)
            - target
                .extras
                .as_ref()
                .unwrap()
                .stat("massLevel")
                .ok_or("missing push mass")?;
        if target
            .act()
            .static_body
            .ok_or("missing static body descriptor")?
        {
            if level >= -2. {
                target.act_mut().unbalance(self.time, 0.1);
            }
            return Ok(());
        }
        let [tx, ty] = target.position;
        let vx = tx - x;
        let vy = ty - y;
        let length = (vx * vx + vy * vy).sqrt();
        let dot = vx * dx + vy * dy;
        if length < 0.25 || dot < length * std::f64::consts::FRAC_1_SQRT_2 {
            level -= 2.;
            if length > 1e-6 {
                dx = vx / length;
                dy = vy / length;
            }
        }
        let row = js_round(level);
        if row <= -3. {
            return Ok(());
        }
        let row = (row.min(3.) + 2.) as usize;
        let tiles = if dot < 0. {
            [0.085, 0.374, 1.562, 1.987, 2.773, 3.331]
        } else {
            [0.12, 0.44, 1.7, 2.14, 2.96, 3.53]
        };
        let hold = [0.2, 0.4, 0.8, 0.9, 32. / 30., 35. / 30.][row];
        self.displace_enemy(j, [dx, dy], tiles[row], hold)?;
        if self.units[j].position == [tx, ty] {
            self.units[j].act_mut().unbalance(self.time, 0.1);
        }
        Ok(())
    }

    fn displace_enemy(
        &mut self,
        j: usize,
        [dx, dy]: [f64; 2],
        distance: f64,
        hold: f64,
    ) -> Result<()> {
        let len = (dx * dx + dy * dy).sqrt();
        let ux = dx / len;
        let uy = dy / len;
        let limit = distance.min(42.0);
        let mut moved = 0.0;
        let t = &mut self.units[j];
        let id = t.id;
        while moved + EPS < limit {
            let step = (limit - moved).min(0.1);
            let x = t.position[0] + ux * step;
            let y = t.position[1] + uy * step;
            let tile = [js_round(y) as i32, js_round(x) as i32];
            let pass = if t.act().fly {
                self.spawn_config.contains(tile)
            } else {
                self.board.as_ref().unwrap().ground_passable(tile)
            };
            if !pass {
                break;
            }
            t.position = [x, y];
            moved += step;
        }
        if moved > 0.0 {
            self.unblock_enemy(j)?;
            let t = &mut self.units[j];
            t.act_mut().unbalance(self.time, hold);
            if !t.route.is_null() {
                t.route["pts"] = Value::Null
            }
            let [x, y] = t.position;
            self.event(json!(["fx","displace",js_round(x*100.0)/100.0,js_round(y*100.0)/100.0,{"id":id,"dur":hold,"keepFacing":true}]));
        }
        Ok(())
    }
}
