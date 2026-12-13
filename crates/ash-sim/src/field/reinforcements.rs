use super::{Field, Result, Rule, Timer, js_round};
use serde_json::{Value, json};

pub(super) const PACK_DAMAGE: &str = "f1d7f750342be5bfed57b53f9ca1964e3333d34e4a03189fcd583698c6bfbfb3";

impl Field {
    pub(super) fn pack_damage_scale(&self, actor:usize,target:usize)->f64 {
        let e=self.units[actor].extras.as_ref().unwrap();
        let wolf=e["trait"]["reinforcement"]["$entity"].as_u64();
        if wolf.is_some() && self.units[target].act().blocked_by.map(u64::from)==wolf {
            e["combat"]["reinforceScale"].as_f64().unwrap_or(1.5)
        }else{1.0}
    }

    pub(super) fn tactician_deploy(
        &mut self,
        owner: usize,
        rule: &Value,
        initial: bool,
        opening: Option<&Value>,
        observe: &mut dyn FnMut(&str, Option<u64>, &Self) -> Result<()>,
    ) -> Result<()> {
        let id = self.units[owner].id;
        let token = rule["token"]
            .as_str()
            .ok_or("missing tactician's talent token")?;
        let fallback = rule["engineDefault"]
            .as_bool()
            .ok_or("missing tactician's registration mode")?;
        let mut available = Vec::new();
        for &ally in &self.allies {
            let j = self.lookup(ally)?;
            let t = &self.units[j];
            let ext = t.extras.as_ref().unwrap();
            if t.kind != "token"
                || t.def_id != token
                || ext["ownerUnit"] != id
                || ext["memory"]["isClone"] == true
            {
                continue;
            }
            if fallback && ext["memory"]["mlyssClone"] == true {
                continue;
            }
            if fallback || t.deployment.as_ref().is_some_and(|d| !d.uid.is_null()) {
                available.push(j);
            }
        }
        let chosen = if fallback {
            available
                .iter()
                .copied()
                .find(|&j| self.units[j].alive)
                .or_else(|| {
                    available.iter().copied().find(|&j| {
                        !self.units[j].alive
                            && !self.units[j].removed
                            && self.units[j].extras.as_ref().unwrap()["memory"]["wolfTac"]
                                .is_object()
                    })
                })
                .or_else(|| available.iter().copied().find(|&j| !self.units[j].removed))
        } else {
            available.first().copied()
        };
        let Some(j) = chosen else {
            return if fallback {
                Err(format!("spawn fresh tactical reinforcement {token}"))
            } else {
                Ok(())
            };
        };
        if fallback
            && !self.units[j].alive
            && !self.units[j].removed
            && self.units[j].extras.as_ref().unwrap()["memory"]["wolfTac"].is_object()
        {
            self.units[owner].extras.as_mut().unwrap()["trait"]["reinforcement"] =
                json!({"$entity":self.units[j].id});
            return Ok(());
        }
        if !self.units[j].alive
            && !self.units[j].removed
            && (fallback || initial && self.units[j].deploy_seq == 0)
        {
            let tile = self.units[j].rest_tile()?;
            if self.spawn_config.contains(tile)
                && !self.occupied_by_other(tile, self.units[j].id)?
            {
                self.units[j].read_stats()?;
                self.deploy_operator(j, tile, opening, false, observe)?;
            }
        }
        if self.units[j].alive {
            self.units[owner].extras.as_mut().unwrap()["trait"]["reinforcement"] =
                json!({"$entity":self.units[j].id});
        } else if fallback {
            return Err(format!("unavailable tactical reinforcement {token}"));
        }
        Ok(())
    }

    pub(super) fn vigil_pack(
        &mut self,
        owner: usize,
        token: &str,
        opening: Option<&Value>,
        observe: &mut dyn FnMut(&str, Option<u64>, &Self) -> Result<()>,
    ) -> Result<()> {
        let u = &self.units[owner];
        if !u.active() {
            return Ok(());
        }
        if let Some(id) = u.extras.as_ref().unwrap()["trait"]["reinforcement"]["$entity"].as_u64() {
            let w = &self.units[self.lookup(u32::try_from(id).map_err(|_| "invalid pack ID")?)?];
            if w.alive || !w.removed && w.extras.as_ref().unwrap()["memory"]["wolfTac"].is_object()
            {
                return Ok(());
            }
        }
        let owner_id = u.id;
        let mut waiting = None;
        for &id in &self.allies {
            let j = self.lookup(id)?;
            let t = &self.units[j];
            let ext = t.extras.as_ref().unwrap();
            if t.kind != "token"
                || t.def_id != token
                || ext["ownerUnit"] != owner_id
                || ext["memory"]["isClone"] == true
            {
                continue;
            }
            if t.active() {
                self.units[owner].extras.as_mut().unwrap()["trait"]["reinforcement"] =
                    json!({"$entity": id});
                return Ok(());
            }
            if !t.alive && !t.removed && waiting.is_none() {
                waiting = Some(j);
            }
        }
        if let Some(j) = waiting {
            let tile = self.units[j].rest_tile()?;
            if self.spawn_config.contains(tile)
                && !self.occupied_by_other(tile, self.units[j].id)?
            {
                self.units[j].read_stats()?;
                self.deploy_operator(j, tile, opening, false, observe)?;
                let w = &self.units[j];
                let id = w.id;
                let event = json!(["fx","summon",js_round(w.position[0]*100.0)/100.0,js_round(w.position[1]*100.0)/100.0,
                    {"src":owner_id,"token":token,"wolves":w.extras.as_ref().unwrap()["memory"]["shadows"]}]);
                self.units[owner].extras.as_mut().unwrap()["trait"]["reinforcement"] =
                    json!({"$entity":id});
                self.event(event);
                return Ok(());
            }
        }
        Err(format!("construct Vigil's fresh tactical pack {token}"))
    }

    pub(super) fn wolf_shadows(
        &mut self,
        i: usize,
        n: u64,
        per_block: f64,
        fx: bool,
    ) -> Result<()> {
        self.units[i].extras.as_mut().unwrap()["memory"]["shadows"] = json!(n);
        self.indefinite_buff(
            i,
            "wolf:shadows",
            json!({"blockCnt":(n as f64)*per_block}),
            true,
        )?;
        if fx {
            let u = &self.units[i];
            self.event(json!(["fx","wolfShadow",js_round(u.position[0]*100.0)/100.0,js_round(u.position[1]*100.0)/100.0,{"id":u.id,"n":n}]));
        }
        Ok(())
    }
    fn mark_pack_enemy(&mut self, enemy: usize, pack: usize, level: f64) -> Result<()> {
        const KEY: &str = "token:pack_mark";
        let id = self.units[enemy].id;
        if let Some(old) = self.units[enemy].buffs.iter_mut().find(|b| b.key == KEY) {
            self.next_buff_seq = self
                .next_buff_seq
                .checked_add(1)
                .ok_or("buff counter overflow")?;
            old.time_left = old.time_left.map(|n| n.max(0.25));
            old.duration = old.duration.map(|n| n.max(0.25));
            old.mods = json!({"taunt":level});
            self.units[enemy].invalidate_stats();
        } else {
            self.replace(
                enemy,
                KEY,
                0.25,
                Some(self.units[pack].id),
                json!({"taunt":level}),
            )?;
            let b = self.units[enemy]
                .buffs
                .iter_mut()
                .find(|b| b.key == KEY)
                .unwrap();
            *b.details.as_mut().ok_or("missing pack-mark details")? =
                super::buff_list::BuffDetails::extended();
            b.visible = true;
            self.event(json!(["status", id, KEY, 1]));
        }
        Ok(())
    }

    pub(super) fn live_pack(&self, owner: usize) -> Result<Option<usize>> {
        let Some(id) =
            self.units[owner].extras.as_ref().unwrap()["trait"]["reinforcement"]["$entity"]
                .as_u64()
        else {
            return Ok(None);
        };
        let j = self.lookup(u32::try_from(id).map_err(|_| "invalid pack entity")?)?;
        Ok(self.units[j].alive.then_some(j))
    }

    fn pack_mark_level(&mut self, timer: usize, owner: usize, pack: usize) -> Result<f64> {
        if !self.units[owner].active() || !self.units[pack].active() {
            return Ok(0.0);
        }
        if let Some(n) = self.units[pack].extras.as_ref().unwrap()["memory"]["packTaunt"].as_f64() {
            return Ok(n);
        }
        let Rule::PackMarks { levels } = &self.timers[timer].rule else {
            return Err("missing pack mark registrations".into());
        };
        let lvl = *levels
            .get(&self.units[pack].def_id)
            .ok_or("missing tactical pack's taunt definition")?;
        self.units[pack].extras.as_mut().unwrap()["memory"]["packTaunt"] = json!(lvl);
        Ok(lvl)
    }

    pub(super) fn on_pack_block(&mut self, owner: u32, blocker: usize, enemy: usize) -> Result<()> {
        let o = self.lookup(owner)?;
        if self.live_pack(o)? != Some(blocker) {
            return Ok(());
        }
        let timer = self
            .timers
            .iter()
            .position(|t| t.owner == Some(owner) && matches!(t.rule, Rule::PackMarks { .. }))
            .ok_or("missing pack mark timer")?;
        let lvl = self.pack_mark_level(timer, o, blocker)?;
        if lvl != 0.0 && self.units[enemy].alive {
            self.mark_pack_enemy(enemy, blocker, lvl)?;
            let id = self.units[enemy].id;
            let members = self.timers[timer].members.get_or_insert_with(Vec::new);
            if !members.contains(&id) {
                members.push(id);
            }
        }
        Ok(())
    }

    pub(super) fn refresh_pack_marks(&mut self, timer: usize) -> Result<()> {
        let owner = self.lookup(self.timers[timer].owner.ok_or("missing pack mark owner")?)?;
        let mut next = Vec::new();
        if let Some(w) = self.live_pack(owner)? {
            let level = self.pack_mark_level(timer, owner, w)?;
            if level != 0.0 {
                for id in self.units[w].act().blocking.clone() {
                    let e = self.lookup(id)?;
                    let u = &self.units[e];
                    if u.alive && u.side == "enemy" && u.act().blocked_by == Some(self.units[w].id)
                    {
                        self.mark_pack_enemy(e, w, level)?;
                        next.push(id);
                    }
                }
            }
        }
        for id in self.timers[timer]
            .members
            .take()
            .ok_or("missing previous pack marks")?
        {
            if next.contains(&id) {
                continue;
            }
            let j = self.lookup(id)?;
            let target = &mut self.units[j];
            if let Some(n) = target.buffs.iter().position(|b| b.key == "token:pack_mark") {
                let b = target.buffs.remove(n);
                if b.on_remove.is_some() {
                    return Err("custom pack mark removal".into());
                }
                target.invalidate_stats();
                self.event(json!(["status", id, "token:pack_mark", 0]));
            }
        }
        self.timers[timer].members = Some(next);
        Ok(())
    }

    pub(super) fn deploy_wolf(&mut self, i: usize, rule: &Value) -> Result<()> {
        let ext = self.units[i].extras.as_ref().unwrap();
        let back = &ext["memory"]["wolfReturn"];
        let fx = back.is_object() && back["src"].is_null();
        let n = if back.is_object() {
            1
        } else {
            rule["initial"]
                .as_u64()
                .ok_or("missing initial wolf count")?
        };
        let per_block = rule["per_block"]
            .as_f64()
            .ok_or("missing block per wolf shadow")?;
        self.wolf_shadows(i, n, per_block, false)?;
        let u = &mut self.units[i];
        u.read_stats()?;
        u.hp = u.cached_max.ok_or("missing wolf HP")?;
        let id = u.id;
        let deploy_seq = u.deploy_seq;
        let p = u.position;
        let owner = u.extras.as_ref().unwrap()["ownerUnit"].as_u64();
        if fx {
            self.event(json!(["fx","wolfShadow",js_round(p[0]*100.0)/100.0,js_round(p[1]*100.0)/100.0,{"id":id,"n":1}]));
        }
        let iv = rule["interval"]
            .as_f64()
            .ok_or("missing wolf growth interval")?;
        if iv > 0.0 {
            let iv = iv.max(1.0 / 30.0);
            let life = self.lifecycle.as_mut().unwrap();
            let seq = life["schedulerSeq"]
                .as_u64()
                .and_then(|v| v.checked_add(1))
                .ok_or("invalid timer sequence")?;
            life["schedulerSeq"] = json!(seq);
            let capacity = rule["capacity"]
                .as_u64()
                .and_then(|v| u32::try_from(v).ok())
                .ok_or("missing wolf capacity")?;
            self.timers.push(Timer {
                seq,
                owner: Some(id),
                holds_battle: None,
                members: None,
                due: self.time + iv,
                interval: iv,
                count: Some(0),
                cancelled: false,
                rule: Rule::WolfGrowth {
                    deploy_seq,
                    capacity,
                    per_block,
                },
            });
        }
        if let Some(owner) = owner {
            let j =
                self.lookup(u32::try_from(owner).map_err(|_| "invalid reinforcement owner")?)?;
            let ext = self.units[j].extras.as_mut().unwrap();
            if ext["combat"]["sub"] == "tactician" {
                ext["trait"]["reinforcement"] = json!({"$entity":id});
            }
        }
        Ok(())
    }
}
