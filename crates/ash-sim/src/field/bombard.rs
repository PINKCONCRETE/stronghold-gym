//! Lemuen S3 lock tracking and bombardment. Every launch and impact is a separate scheduled event.
use super::{EPS, EntityId, Field, Result, Rule, SkillState, Timer, js_round, selection::BodyRect};
use serde_json::{Value, json};
pub(super) const START: &str = "e3f6d2678c41ef214c0d9ed9e394a48b833dbfb013c8038edaa30882dd190163";
pub(super) const TICK: &str = "bf3b3138c99b0caecd56311963dc5509be332bfcacb0a3a7b2a6f1a29712c35b";
pub(super) const END: &str = "31c181d0ff4072092e6c554b612b9c75e78cd3bcb7554e0d6ff8da62eb9df6c4";
fn coord(x: f64) -> f64 {
    js_round(x * 100.0) / 100.0
}
impl Field {
    pub(super) fn begin_lock(
        &mut self,
        i: usize,
        sk: &mut SkillState,
        observe: &mut impl FnMut(&str, Option<u64>, &Self) -> Result<()>,
    ) -> Result<()> {
        let u = &self.units[i];
        if sk["rule"] != "DEFAULT"
            || sk["hasAttack"] != true
            || sk["active"] == true
            || u.flag("silence")
            || sk["triggerAllies"] == true
        {
            return Err("invalid bombardment activation".into());
        }
        let keys = u.range.clone();
        let spec = u.act().target_spec.clone();
        let mut eligible = !self.range_candidates(&keys, &spec)?.is_empty();
        if !eligible {
            for id in self.units[i].act().blocking.clone() {
                let j = self.lookup(id)?;
                if self.units[j].act().blocked_by == Some(self.units[i].id)
                    && self.units[j].selectable(&spec)?
                {
                    eligible = true;
                    break;
                }
            }
        }
        if eligible {
            self.start_duration(i, sk, observe)?;
            self.units[i].skill = Some(sk.clone());
        }
        Ok(())
    }
    fn follow_lock(&self, lock: &mut Value) -> Result<()> {
        let id = EntityId::try_from(
            lock["e"]["$entity"]
                .as_u64()
                .ok_or("missing locked entity")?,
        )
        .map_err(|_| "invalid entity")?;
        let e = &self.units[self.lookup(id)?];
        if lock["gone"] != true && (!e.alive || !e.hidden) {
            lock["x"] = json!(e.position[0]);
            lock["y"] = json!(e.position[1]);
            if !e.alive {
                lock["gone"] = json!(true);
            }
        }
        Ok(())
    }
    pub(super) fn lock_tick(
        &mut self,
        i: usize,
        sk: &mut SkillState,
        observe: &mut impl FnMut(&str, Option<u64>, &Self) -> Result<()>,
    ) -> Result<()> {
        let u = &self.units[i];
        let id = u.id;
        let m = &u.extras.as_ref().unwrap()["memory"];
        if m["lemLocks"].is_null() {
            return Ok(());
        }
        let mut locks = m["lemLocks"]
            .as_array()
            .ok_or("invalid active lock list")?
            .clone();
        for lock in &mut locks {
            self.follow_lock(lock)?;
        }
        let aim = sk["bb"]["attack@aim_interval"]
            .as_f64()
            .unwrap_or(0.5)
            .max(0.05);
        let mut acc = m["lemAcc"].as_f64().ok_or("missing lock clock")?;
        let can_act = u.active() && !u.hidden && !u.stunned();
        if can_act {
            acc += self.dt;
        }
        if can_act && acc + EPS >= aim {
            let (keys, spec) = (u.range.clone(), u.act().target_spec.clone());
            let mut targets = self.range_candidates(&keys, &spec)?;
            if targets.is_empty() && !self.board.as_ref().unwrap().ally_targets.is_empty() {
                return Err("bombardment selectable ally device".into());
            }
            self.rank_enemies(i, &mut targets, Some("lowDef"))?;
            let picked = targets
                .iter()
                .copied()
                .min_by_key(|t| locks.iter().filter(|l| l["e"]["$entity"] == *t).count());
            if let Some(t) = picked {
                let pos = self.units[self.lookup(t)?].position;
                acc -= aim;
                locks.push(json!({"e":{"$entity":t},"x":pos[0],"y":pos[1]}));
                self.event(
                    json!(["fx","lock",coord(pos[0]),coord(pos[1]),{"id":t,"src":id,"hold":1}]),
                );
                sk["ammoLeft"] = json!(sk["ammoLeft"].as_f64().ok_or("invalid lock ammo")? - 1.0);
                if self.hooks.contains_key("ammoUsed") {
                    return Err("bombardment ammoUsed subscriber".into());
                }
            } else {
                acc = aim;
            }
        }
        let m = &mut self.units[i].extras.as_mut().unwrap()["memory"];
        m["lemLocks"] = Value::Array(locks);
        m["lemAcc"] = json!(acc);
        if sk["ammoLeft"].as_f64().is_some_and(|n| n <= 0.0) {
            self.end_duration(i, sk, observe)?;
        }
        Ok(())
    }
    pub(super) fn end_locks(&mut self, i: usize) -> Result<()> {
        let u = &mut self.units[i];
        let locks = std::mem::take(&mut u.extras.as_mut().unwrap()["memory"]["lemLocks"]);
        if !u.alive || !locks.as_array().is_some_and(|l| !l.is_empty()) {
            return Ok(());
        }
        let power = u.attack()?;
        let seq = u.deploy_seq;
        self.fire_shell(i, power, seq, 0, locks)
    }
    pub(super) fn schedule_once(&mut self, id: EntityId, delay: f64, rule: Rule) -> Result<()> {
        self.schedule_after(Some(id), delay, rule).map(|_| ())
    }

    pub(super) fn schedule_after(
        &mut self,
        owner: Option<EntityId>,
        delay: f64,
        rule: Rule,
    ) -> Result<u64> {
        let life = self.lifecycle.as_mut().unwrap();
        let seq = life["schedulerSeq"]
            .as_u64()
            .and_then(|n| n.checked_add(1))
            .ok_or("invalid scheduler sequence")?;
        life["schedulerSeq"] = json!(seq);
        self.timers.push(Timer {
            holds_battle: None,
            members: None,
            seq,
            owner,
            due: self.time + delay,
            count: None,
            interval: 0.0,
            cancelled: false,
            rule,
        });
        Ok(seq)
    }
    fn fire_shell(
        &mut self,
        i: usize,
        power: f64,
        deploy_seq: u32,
        next: usize,
        mut locks: Value,
    ) -> Result<()> {
        let u = &self.units[i];
        if !u.active() || u.deploy_seq != deploy_seq {
            return Ok(());
        }
        let id = u.id;
        let sk = u.skill.as_ref().ok_or("missing bombardment skill")?;
        let bb = &sk["bb"];
        let spread = bb["attack@emit_offset"].as_f64().unwrap_or(0.2).max(0.0);
        let radius = bb["attack@dist_2"]
            .as_f64()
            .or_else(|| bb["attack@projectile_range"].as_f64())
            .unwrap_or(1.5);
        let dir = u.extras.as_ref().unwrap()["dir"]
            .as_str()
            .unwrap_or("RIGHT")
            .to_owned();
        self.follow_lock(&mut locks[next])?;
        let dr = -spread + self.draw() * (spread + spread);
        let dc = -spread + self.draw() * (spread + spread);
        let [oy, ox] = match dir.as_str() {
            "UP" => [dc, 0.0 - dr],
            "LEFT" => [0.0 - dr, 0.0 - dc],
            "DOWN" => [0.0 - dc, dr],
            _ => [dr, dc],
        };
        let x = locks[next]["x"].as_f64().ok_or("missing lock x")? + ox;
        let y = locks[next]["y"].as_f64().ok_or("missing lock y")? + oy;
        self.event(
            json!(["fx","bombardShell",coord(x),coord(y),{"id":id,"r":radius,"t":0.3,"i":next}]),
        );
        self.schedule_once(id, 0.3, Rule::LemShell { power, x, y })?;
        if next + 1
            < locks
                .as_array()
                .ok_or("invalid lock sequence")?
                .len()
                .min(33)
        {
            self.schedule_once(
                id,
                0.3,
                Rule::LemFire {
                    power,
                    deploy_seq,
                    next: next + 1,
                    locks,
                },
            )?;
        }
        Ok(())
    }
    pub(super) fn bombard_timer(&mut self, index: usize) -> Result<()> {
        let t = &self.timers[index];
        let id = t.owner.ok_or("unowned shell")?;
        let i = self.lookup(id)?;
        match t.rule.clone() {
            Rule::LemFire {
                power,
                deploy_seq,
                next,
                locks,
            } => self.fire_shell(i, power, deploy_seq, next, locks),
            Rule::LemShell { power, x, y } => {
                let bb = &self.units[i]
                    .skill
                    .as_ref()
                    .ok_or("missing bombardment skill")?["bb"];
                let inner = bb["attack@dist_1"].as_f64().unwrap_or(0.8);
                let radius = bb["attack@dist_2"]
                    .as_f64()
                    .or_else(|| bb["attack@projectile_range"].as_f64())
                    .unwrap_or(1.5);
                let scale1 = bb["attack@proj_atk_scale_1"].as_f64().unwrap_or(1.0);
                let scale2 = bb["attack@proj_atk_scale_2"].as_f64().unwrap_or(1.0);
                self.event(json!(["fx","bombard",coord(x),coord(y),{"id":id,"r":radius}]));
                // Selection includes flying and sleeping enemies; the damage resolver handles sleep.
                let targets = self.radial(
                    [x, y],
                    radius,
                    false,
                    &json!({"canHitFly":true,"hitSleep":true}),
                )?;
                for target in targets {
                    let j = self.lookup(target)?;
                    let e = &self.units[j];
                    let dist = if e.has_body_rect {
                        BodyRect::from_unit(e, &self.spawn_config.defs)?.distance([x, y])
                    } else {
                        let dx = e.position[0] - x;
                        let dy = e.position[1] - y;
                        (dx * dx + dy * dy).sqrt()
                    };
                    let scale = if dist <= inner + EPS { scale1 } else { scale2 };
                    self.direct_hit_observed(
                        i,
                        j,
                        "phys",
                        power * scale,
                        false,
                        &mut |_, _, _| Ok(()),
                    )?;
                }
                if !self.board.as_ref().unwrap().ally_targets.is_empty() {
                    return Err("bombardment allied device impact".into());
                }
                Ok(())
            }
            _ => Err("invalid bombardment timer".into()),
        }
    }
}
