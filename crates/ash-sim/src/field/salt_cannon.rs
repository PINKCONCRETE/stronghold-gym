//! MAP10 devices use the enemy list, but never the wave budget. A shot captures
//! its passenger at launch. Enemies boarding during flight wait for the next one.
use super::{
    AttackProfile, EPS, EntityId, Field, Hook, Hooks, Result, Rule, Unit, js_round,
    movement::Action, strike::HitOrigin, summons,
};
use crate::{grid::Obstacle, raw_field::FieldCatalog, rng::Rng};
use serde_json::{Value, json};

#[cfg(all(test, not(ash_preview)))]
mod tests;

pub(crate) const KEY: &str = "trap_196_cnnon";
// Format 5 callback fingerprints for the pinned battle content.
pub(crate) const START: &str = "f03f97c24137e82f355162e116d71d9253c084128f38014274cec0807b986e27";
pub(crate) const TICK: &str = "13ee7fef1f4272e32c63d07fca56d699c60dd52fe25bf8c335fdb95827112571";
pub(crate) const HP: &str = "00be596a5fd535164114688d8774a5860fb7be4f1b74dde1402a01210d5d76c2";
pub(crate) const FATAL: &str = "68f97b024a403b56f182e82ed18481b995757c2d309707c77cafe726b99d04a8";
pub(crate) const STATUS: &str = "f37a127786eb73a4561678d2a4f73510fa79fe86b6f9f9d2a6ac897df073078d";
pub(crate) const DEATH: &str = "c68d5db4b142b8ee7e50c77cd1ff1c621cb9e7f69dae7bf1f95705df6ea63103";
pub(super) const IMPACT: &str = "3881e4b2b0201857b38e3c87a7268b0615d0c95ab6de3dac43aa8583e4354fb4";
const CANCEL: &str = "28a13f9fcb8dfb76b605902c263884738366795016d04abd28c5cebc111c2e76";
const SHOT_SPEED: f64 = 5.;

fn number(v: &Value, key: &str) -> Result<f64> {
    v[key]
        .as_f64()
        .ok_or_else(|| format!("missing salt cannon {key}"))
}

fn passenger(v: &Value) -> Result<Option<EntityId>> {
    if v["passenger"].is_null() {
        return Ok(None);
    }
    serde_json::from_value(v["passenger"]["$entity"].clone())
        .map(Some)
        .map_err(|_| "invalid salt cannon passenger".into())
}

impl Hook {
    pub(super) fn cannon_listener(&self, expected: &str) -> bool {
        !self.once
            && self.owner.is_none()
            && matches!(&self.rule, Rule::Unknown { symbol } if symbol == expected)
    }
}

impl Hooks {
    pub(super) fn apply_hp_change(&self, target: &mut Unit) -> Result<bool> {
        for h in self.get("hpChanged").into_iter().flatten() {
            if !h.cannon_listener(HP) {
                return Ok(false);
            }
            if target.is_salt_cannon() {
                let floor = target.hp <= 1.;
                target.cannon_mut()?["floor"] = json!(floor);
            }
        }
        Ok(true)
    }
}

impl Unit {
    pub(super) fn is_salt_cannon(&self) -> bool {
        self.kind == "device" && self.side == "enemy" && self.def_id == KEY
    }
    fn cannon(&self) -> Result<&Value> {
        let st = &self.extras.as_ref().ok_or("missing salt cannon extras")?["memory"]["saltCannon"];
        if !st.is_object() {
            return Err("missing salt cannon state".into());
        }
        Ok(st)
    }
    fn cannon_mut(&mut self) -> Result<&mut Value> {
        self.extras.as_mut().ok_or("missing salt cannon extras")?["memory"]
            .get_mut("saltCannon")
            .filter(|v| v.is_object())
            .ok_or_else(|| "missing salt cannon state".into())
    }
    fn aboard(&self, id: EntityId) -> bool {
        self.extras
            .as_ref()
            .is_some_and(|e| e["memory"]["carrier"]["$entity"] == id)
    }
}

impl Field {
    pub(super) fn spawn_salt_cannons(&mut self, rules: &Value) -> Result<()> {
        for d in rules["devices"]
            .as_array()
            .ok_or("missing stage devices")?
            .iter()
            .filter(|d| d["key"] == KEY)
        {
            let tile: [i32; 2] = serde_json::from_value(json!([d["row"], d["col"]]))
                .map_err(|_| "invalid cannon location")?;
            let def = FieldCatalog::pinned()?.salt_cannon(tile)?;
            let data = &def["cannon"];
            let [r, c] = tile;
            let dir = def["dir"].as_str().ok_or("missing cannon direction")?;
            let [dr, dc] = match dir {
                "UP" => [1, 0],
                "DOWN" => [-1, 0],
                "RIGHT" => [0, 1],
                "LEFT" => [0, -1],
                _ => return Err("unmapped cannon direction".into()),
            };
            let distance: i32 = serde_json::from_value(data["distance"].clone())
                .map_err(|_| "invalid salt cannon range")?;
            let [ty, tx] = [r + dr * distance, c + dc * distance];
            if !self.spawn_config.contains([ty, tx]) {
                continue;
            }
            let mut base = def["stats"].clone();
            let hp = number(&base, "maxHp")?;
            if hp <= 0.
                || number(data, "spCost")? <= 0.
                || number(data, "spRecovery")? <= 0.
                || !data["route"].is_object()
            {
                return Err("invalid salt cannon definition".into());
            }
            base["spRecovery"] = data["spRecovery"].clone();
            base["tauntLevel"] = json!(-1);
            for key in [
                "moveSpeed",
                "massLevel",
                "hpRecoveryPerSec",
                "cost",
                "respawnTime",
                "rangeRadius",
            ] {
                base[key] = json!(0);
            }
            let pos = [f64::from(c), f64::from(r)];
            let mut action = Action::default();
            action.origin = pos;
            action.static_body = Some(false);
            let mut extras = summons::ally_extras(
                dir,
                &json!([
                    "stun", "cold", "frozen", "levitate", "silence", "sleep", "dying"
                ]),
                &json!([]),
                None,
                false,
            );
            extras["enemyProfile"] = json!({"noAttack":true,"maxTargets":0});
            extras["memory"] = json!({"noLeak":true,"fixedDeviceTile":tile,"saltCannon":{
                "data":data,"to":{"x":tx,"y":ty},"sp":number(data,"initSp")?.max(0.),
                "passenger":null,"flights":{"$set":[]},"floor":false,"dying":false
            }});
            self.entity_seq = self.entity_seq.checked_add(1).ok_or("entity ID overflow")?;
            self.spawn_seq = self
                .spawn_seq
                .checked_add(1)
                .ok_or("spawn sequence overflow")?;
            self.deploy_seq = self
                .deploy_seq
                .checked_add(1)
                .ok_or("deploy sequence overflow")?;
            let id = self.entity_seq;
            let i = self.units.len();
            self.units.push(Unit {
                id,
                kind: "device".into(),
                side: "enemy".into(),
                def_id: KEY.into(),
                alive: true,
                deployed: true,
                deployed_at: Some(self.time),
                deploy_seq: self.deploy_seq,
                spawn_seq: self.spawn_seq,
                tile,
                position: pos,
                hp,
                dirty: true,
                aura_ratio: 0.1,
                terrain_mem: json!({}).into(),
                base,
                action: Some(action),
                extras: Some(extras),
                attack_profile: Some(AttackProfile {
                    no_attack: true,
                    ..Default::default()
                }),
                ..Unit::default()
            });
            self.index.insert(id, i);
            self.enemies.push(id);
            self.indefinite_buff(i, "device:saltCannon", Value::Null, true)?;
            let unit = &mut self.units[i];
            unit.buffs[0].flags = json!({"noMove":true,"unblockable":true,"noDisplace":true});
            unit.read_stats()?;
            let rate = unit.interval();
            unit.extras.as_mut().unwrap()["rateSent"] = json!(rate);
            if self.spawn_config.contains(tile) {
                self.set_obstacle(tile, Obstacle::Block, true)?;
            }
            self.event(json!(["spawn",{"id":id,"kind":"device","side":"enemy","ownerId":null,
                "defId":KEY,"name":def["name"],"tier":1,"golden":false,"atkInterval":rate,"spine":KEY,
                "avatar":KEY,"x":c,"y":r,"facing":if dir=="LEFT"{-1}else{1},"dir":dir,"maxHp":hp}]));
        }
        Ok(())
    }

    pub(super) fn tick_salt_cannons(&mut self) -> Result<()> {
        for i in 0..self.units.len() {
            if !self.units[i].is_salt_cannon() {
                continue;
            }
            self.sync_shells(i)?;
            if !self.units[i].alive {
                continue;
            }
            let id = self.units[i].id;
            let pos = self.units[i].position;
            if let Some(pid) = passenger(self.units[i].cannon()?)? {
                let p = self.lookup(pid)?;
                if self.units[p].alive && self.units[p].aboard(id) {
                    self.units[p].position = pos;
                    self.units[p].act_mut().moving = false;
                } else {
                    self.units[i].cannon_mut()?["passenger"] = Value::Null;
                }
            }
            let c = &mut self.units[i];
            if c.hidden || c.cannon()?["dying"] == true {
                continue;
            }
            c.read_stats()?;
            if ["stun", "freeze", "sleep", "levitate"]
                .into_iter()
                .any(|k| c.flag(k))
            {
                continue;
            }
            if c.cannon()?["passenger"].is_null()
                && c.act().unbalance.is_none_or(|t| t <= self.time)
            {
                for n in 0..self.enemies.len() {
                    let p = self.lookup(self.enemies[n])?;
                    let u = &mut self.units[p];
                    if u.kind != "enemy" || u.act().carried || !u.selectable(&Value::Null)? {
                        continue;
                    }
                    let ext = u.extras.as_ref().ok_or("missing passenger stats")?;
                    if ext.stat("massLevel").ok_or("missing passenger weight")? > 3.
                        || ext["memory"]["cannonBoardAfter"]
                            .as_f64()
                            .is_some_and(|t| t > self.time + EPS)
                    {
                        continue;
                    }
                    let dx = u.position[0] - pos[0];
                    let dy = u.position[1] - pos[1];
                    if (dx * dx + dy * dy).sqrt() > 1.1 + EPS {
                        continue;
                    }
                    let pid = u.id;
                    u.extras.as_mut().unwrap()["memory"]["carrier"] = json!({"$entity":id});
                    self.units[i].cannon_mut()?["passenger"] = json!({"$entity":pid});
                    self.set_passenger_hidden(p, true)?;
                    break;
                }
            }
            let c = &mut self.units[i];
            let gain = if c.flag("noSp") {
                0.
            } else {
                self.dt
                    * c.extras
                        .as_ref()
                        .unwrap()
                        .stat("spRecovery")
                        .ok_or("missing salt cannon SP rate")?
            };
            let state = c.cannon_mut()?;
            let sp = number(state, "sp")? + gain;
            if sp + EPS >= number(&state["data"], "spCost")? {
                state["sp"] = json!(0);
                self.fire_salt(i)?;
            } else {
                state["sp"] = json!(sp);
            }
        }
        Ok(())
    }

    fn set_passenger_hidden(&mut self, p: usize, hidden: bool) -> Result<()> {
        let u = &mut self.units[p];
        u.act_mut().set_carried(hidden, self.time);
        if u.hidden == hidden {
            return Ok(());
        }
        u.hidden = hidden;
        let [x, y] = u.position;
        let id = u.id;
        if hidden {
            self.unblock_enemy(p)?
        }
        self.event(json!(["fx",if hidden{"disappear"}else{"appear"},js_round(x*100.)/100.,js_round(y*100.)/100.,{"id":id}]));
        Ok(())
    }

    fn unload(&mut self, i: usize, pid: Option<EntityId>, mut at: [f64; 2]) -> Result<()> {
        let Some(pid) = pid else { return Ok(()) };
        let p = self.lookup(pid)?;
        if !self.units[p].aboard(self.units[i].id) {
            return Ok(());
        }
        let state = self.units[i].cannon_mut()?;
        if passenger(state)? == Some(pid) {
            state["passenger"] = Value::Null
        }
        let route = self
            .spawn_config
            .compile_unload_route(&state["data"]["route"])?;
        let u = &mut self.units[p];
        let mem = u.extras.as_mut().unwrap()["memory"]
            .as_object_mut()
            .ok_or("missing passenger memory")?;
        mem.remove("carrier");
        if !u.alive {
            u.act_mut().carried = false;
            return Ok(());
        }
        let mut rng = Rng::from_state(self.rng);
        for x in &mut at {
            *x += rng.range(-0.2, 0.2)
        }
        self.rng = rng.state();
        self.spawn_config.clamp_position(&mut at);
        mem.insert("cannonBoardAfter".into(), json!(self.time + 0.1));
        u.position = at;
        u.route = route.into();
        self.set_passenger_hidden(p, false)?;
        if self.units[p].def_id == "enemy_10043_sailor" {
            let def = self
                .spawn_config
                .defs
                .get(&self.units[p].def_id)
                .ok_or("missing sailor definition")?;
            let talent = &def["ability"]["talents"];
            let scale = number(talent, "MoveSpeedUp.move_speed")?;
            let duration = number(talent, "MoveSpeedUp.speed_up_duration")?;
            if scale > 0. && duration > 0. {
                self.replace(
                    p,
                    "ab:sailorCannon",
                    duration,
                    None,
                    json!({"moveMul":scale}),
                )?;
            }
        }
        Ok(())
    }

    fn fire_salt(&mut self, i: usize) -> Result<()> {
        let c = &self.units[i];
        let state = c.cannon()?;
        let [x, y] = c.position;
        let tx = number(&state["to"], "x")?;
        let ty = number(&state["to"], "y")?;
        let source = c.id;
        let life = self
            .lifecycle
            .as_mut()
            .ok_or("missing lifecycle")?
            .materialize();
        let id = life["projectileSeq"]
            .as_u64()
            .and_then(|v| v.checked_add(1))
            .ok_or("invalid projectile sequence")?;
        life["projectileSeq"] = json!(id);
        let mut shot = json!({"id":id,"x":x,"y":y,"target":null,"tseq":0,"tx":tx,"ty":ty,"speed":SHOT_SPEED,
            "onHit":{"$callback":IMPACT},"visual":"saltCannon","speedChangeable":true,"removable":true,
            "source":{"$entity":source},"hitDead":false,"data":null,"age":0,"maxAge":10});
        let capture = json!({"projectile":shot,"passenger":state["passenger"],"final":state["dying"],"done":false,"cancel":{"$callback":CANCEL}});
        shot["impact"] = Value::Null;
        life["projectiles"]
            .as_array_mut()
            .ok_or("invalid projectile list")?
            .push(shot);
        self.units[i].cannon_mut()?["flights"]["$set"]
            .as_array_mut()
            .ok_or("missing salt cannon flights")?
            .push(capture);
        let t = ((x - tx) * (x - tx) + (y - ty) * (y - ty)).sqrt() / SHOT_SPEED;
        self.event(
            json!(["fx","saltCannonShot",tx,ty,{"id":source,"fromX":x,"fromY":y,"t":t,"r":1.5}]),
        );
        Ok(())
    }

    // The wire snapshot contains the same projectile both in the live queue
    // and in the callback's capture. Reflect motion and removals only here.
    fn sync_shells(&mut self, i: usize) -> Result<()> {
        let mut n = 0;
        loop {
            let flights = self.units[i].cannon_mut()?["flights"]["$set"]
                .as_array_mut()
                .ok_or("missing salt cannon flights")?;
            let Some(f) = flights.get_mut(n) else {
                return Ok(());
            };
            let shots = self.lifecycle.as_ref().ok_or("missing lifecycle")?["projectiles"]
                .as_array()
                .ok_or("missing projectiles")?;
            if let Some(p) = shots.iter().find(|p| p["id"] == f["projectile"]["id"]) {
                for key in ["x", "y", "age", "speed"] {
                    f["projectile"][key] = p[key].clone()
                }
                n += 1;
                continue;
            }
            let f = flights.remove(n);
            if f["cancel"]["$callback"] != CANCEL {
                return Err("unknown salt cannon cancellation".into());
            }
            if f["final"] == true {
                if let Some(pid) = passenger(&f)? {
                    let p = self.lookup(pid)?;
                    if self.units[p].alive && self.units[p].aboard(self.units[i].id) {
                        self.units[p].extras.as_mut().unwrap()["memory"]
                            .as_object_mut()
                            .unwrap()
                            .remove("carrier");
                        self.units[p].act_mut().carried = false;
                        self.kill_enemy(None, p, &mut |_, _, _| Ok(()))?;
                        self.units[i].cannon_mut()?["passenger"] = Value::Null;
                    }
                }
                if self.units[i].alive {
                    self.kill_enemy(None, i, &mut |_, _, _| Ok(()))?
                }
            }
        }
    }

    pub(super) fn salt_impact(&mut self, i: usize, shot: &Value) -> Result<()> {
        let state = self.units[i].cannon_mut()?;
        let x = number(&state["to"], "x")?;
        let y = number(&state["to"], "y")?;
        let flights = state["flights"]["$set"]
            .as_array_mut()
            .ok_or("missing salt cannon flights")?;
        let n = flights
            .iter()
            .position(|f| f["projectile"]["id"] == shot["id"])
            .ok_or("missing salt cannon impact capture")?;
        let f = flights.remove(n);
        let mut targets = Vec::new();
        for n in 0..self.allies.len() {
            let j = self.lookup(self.allies[n])?;
            let a = &mut self.units[j];
            if !a.active() || a.hidden || a.kind == "device" {
                continue;
            }
            a.read_stats()?;
            if ["untargetable", "sleep", "stealth", "liftoff"]
                .into_iter()
                .any(|k| a.flag(k))
                || (f64::from(a.tile[1]) - js_round(x)).abs() > 1.
                || (f64::from(a.tile[0]) - js_round(y)).abs() > 1.
            {
                continue;
            }
            targets.push(a.id);
            let amount = self.units[i].attack()?;
            self.hit_damage(
                i,
                j,
                "phys",
                amount,
                HitOrigin::EnemyAbility,
                &mut |_, _, _| Ok(()),
            )?;
        }
        self.unload(i, passenger(&f)?, [x, y])?;
        self.event(
            json!(["fx","saltCannonHit",x,y,{"id":self.units[i].id,"r":1.5,"targets":targets}]),
        );
        if f["final"] == true && self.units[i].alive {
            self.kill_enemy(None, i, &mut |_, _, _| Ok(()))?
        }
        Ok(())
    }

    pub(super) fn salt_fatal(&mut self, i: usize) -> Result<()> {
        self.units[i].hp = 1.;
        let state = self.units[i].cannon_mut()?;
        if state["floor"] != true {
            state["floor"] = json!(true);
            return Ok(());
        }
        let p = passenger(state)?.map(|id| self.lookup(id)).transpose()?;
        if !p.is_some_and(|p| self.units[p].alive && self.units[p].aboard(self.units[i].id)) {
            return self.kill_enemy(None, i, &mut |_, _, _| Ok(()));
        }
        if self.units[i].cannon()?["dying"] == true {
            return Ok(());
        }
        self.units[i].cannon_mut()?["dying"] = json!(true);
        self.indefinite_buff(i, "device:saltCannon:dying", Value::Null, true)?;
        self.units[i].buffs.last_mut().unwrap().flags = json!({"untargetable":true});
        self.fire_salt(i)
    }

    pub(super) fn salt_removed(&mut self, i: usize) -> Result<()> {
        let tile = self.units[i].tile;
        if self.spawn_config.contains(tile) {
            self.set_obstacle(tile, Obstacle::Block, false)?
        }
        self.unload(
            i,
            passenger(self.units[i].cannon()?)?,
            self.units[i].position,
        )
    }
}
