use super::SkillState;
use super::movement::countdown;
use super::skill_state::Activation;
use super::{EPS, Field, Result, js_round};
use serde_json::{Value, json};

fn number(v: &SkillState, key: &str) -> Result<f64> {
    v[key]
        .as_f64()
        .ok_or_else(|| format!("missing numeric skill field {key}"))
}
impl Field {
    /// Non-time SP gains share the same lock, cost and charge rules as skill resets.
    pub(super) fn gain_sp(
        &mut self,
        i: usize,
        amount: f64,
        reason: &str,
        silent: bool,
    ) -> Result<()> {
        self.gain_sp_amount(i, amount, reason, silent).map(|_| ())
    }
    pub(super) fn gain_sp_amount(
        &mut self,
        i: usize,
        amount: f64,
        reason: &str,
        silent: bool,
    ) -> Result<f64> {
        let init = reason == "init";
        let u = &mut self.units[i];
        let Some(sk) = u.skill.as_ref() else {
            return Ok(0.0);
        };
        let clock = sk.clock();
        if clock.disabled || clock.passive || amount <= 0.0 || !init && clock.active && clock.timed
        {
            return Ok(0.0);
        }
        u.read_stats()?;
        if !init && u.flag("noSp") {
            return Ok(0.0);
        }
        let flat = u.add("spCostFlat");
        let sk = u.skill.as_mut().unwrap();
        let cost = (clock
            .base_cost
            .ok_or("missing numeric skill field baseSpCost")?
            * clock
                .cost_scale
                .ok_or("missing numeric skill field _spCostMul")?
            + flat)
            .floor()
            .max(0.0);
        let max = clock
            .max_charges
            .ok_or("missing numeric skill field maxCharges")?;
        let mut charges = number(sk, "charges")?;
        let mut sp = number(sk, "sp")?;
        if charges >= max && sp >= cost {
            return Ok(0.0);
        }
        if !silent && self.hooks.contains_key("spGain") {
            return Err("spGain dispatch".into());
        }
        if cost > 0.0 {
            let before = if charges >= max {
                max * cost
            } else {
                charges * cost + sp
            };
            sp += amount;
            while sp > cost - EPS && charges < max {
                charges += 1.0;
                sp = if charges < max {
                    (sp - cost).max(0.0)
                } else {
                    cost
                };
            }
            sk["charges"] = json!(charges);
            sk["sp"] = json!(if charges >= max { cost } else { sp });
            let total = if charges >= max {
                max * cost
            } else {
                charges * cost + sp
            };
            let delta = total - before;
            if matches!(reason, "talent" | "bond" | "skill")
                && delta != 0.0
                && u.active()
                && !u.hidden
            {
                let id = u.id;
                if self.lifecycle.as_ref().unwrap()["resourceNumbers"]
                    .as_bool()
                    .ok_or("missing resource-number policy")?
                {
                    self.event(json!(["resource", id, "sp", delta, reason]));
                }
            }
        }
        Ok(if cost > 0.0 { amount } else { 0.0 })
    }
    pub fn ally_trace(&self, id: u64) -> Result<Value> {
        let u = &self.units[self.lookup(id.try_into().map_err(|_| "invalid ally ID")?)?];
        Ok(
            json!({"skill":u.skill,"attackCd":u.attack_cd,"hadTarget":u.had_target,"hp":u.hp,"dirty":u.dirty,
            "nextBuffSeq":self.next_buff_seq,"rng":self.rng,"events":self.events.len()}),
        )
    }
    pub(super) fn ally_phase(
        &mut self,
        observe: &mut impl FnMut(&str, Option<u64>, &Self) -> Result<()>,
    ) -> Result<()> {
        let mut n = 0;
        while n < self.allies.len() {
            let id = self.allies[n];
            n += 1;
            let i = self.lookup(id)?;
            if !self.units[i].active() {
                continue;
            }
            self.step_ally_skill(i, observe)
                .map_err(|e| format!("allySkill entity {id}: {e}"))?;
            observe("allySkill", Some(id.into()), self)?;
            if self.units[i].alive && self.units[i].kind != "device" {
                self.update_ally(i, observe)
                    .map_err(|e| format!("ally action {id}: {e}"))?
            }
            observe("allyEnd", Some(id.into()), self)?;
        }
        Ok(())
    }
    pub fn skill_step(&mut self, owner: u32) -> Result<()> {
        self.step_ally_skill(self.lookup(owner)?, &mut |_, _, _| Ok(()))
    }

    fn step_ally_skill(
        &mut self,
        i: usize,
        observe: &mut impl FnMut(&str, Option<u64>, &Self) -> Result<()>,
    ) -> Result<()> {
        if let Some(clock) = self.units[i].skill.as_ref().map(SkillState::clock)
            && !clock.disabled
        {
            // Active callbacks read their own live state. Charging skills need a
            // second view only when an activation actually dispatches.
            let slot = &mut self.units[i].skill;
            let mut skill = if clock.active {
                slot.as_ref().unwrap().clone()
            } else {
                slot.take().unwrap()
            };
            let result = self.skill_tick(i, &mut skill, clock, observe);
            self.units[i].skill = Some(skill);
            result?;
        }
        Ok(())
    }

    fn skill_tick(
        &mut self,
        i: usize,
        sk: &mut SkillState,
        clock: super::skill_state::SkillClock,
        observe: &mut impl FnMut(&str, Option<u64>, &Self) -> Result<()>,
    ) -> Result<()> {
        let passive = clock.passive;
        let timed = clock.timed;
        let mut active = clock.active;
        let u = &mut self.units[i];
        if !passive {
            u.read_stats()?;
        }
        let cost = (clock
            .base_cost
            .ok_or("missing numeric skill field baseSpCost")?
            * clock
                .cost_scale
                .ok_or("missing numeric skill field _spCostMul")?
            + u.add("spCostFlat"))
        .floor()
        .max(0.0);
        let mut sp = number(sk, "sp")?;
        let mut charges = number(sk, "charges")?;
        let max = clock
            .max_charges
            .ok_or("missing numeric skill field maxCharges")?;
        if !passive && sp > cost {
            if cost <= 0.0 {
                sp = 0.0;
                charges = max;
            } else {
                while sp > cost - EPS && charges < max {
                    charges += 1.0;
                    sp = if charges < max {
                        (sp - cost).max(0.0)
                    } else {
                        cost
                    }
                }
                sp = sp.min(cost);
            }
            sk["sp"] = json!(sp);
            sk["charges"] = json!(charges);
        }
        if active {
            if clock.on_tick
                && let Some(symbol) = sk["onTick"].as_str()
            {
                match symbol {
                    super::indigo::TICK if sk["id"] == "skchr_indigo_2" => {
                        self.indigo_tick(i, sk, observe)?
                    }
                    super::drones::CLICK_TICK if sk["id"] == "skchr_cammou_2" => {
                        self.click_tick(i, sk)?
                    }
                    super::projectile_slow::TICK => self.change_enemy_shots(
                        i,
                        Some(sk["bb"]["projectile_move_scale"].as_f64().unwrap_or(1.0)),
                    )?,
                    super::vigil_dp::TICK => self.vigil_dp_tick(i, sk)?,
                    super::bombard::TICK => {
                        self.lock_tick(i, sk, observe)?;
                        active = sk["active"] == true;
                    }
                    "f10b8a6b87d4323f9549b90a7026e8cef8cb4c1676bfd299fc9a10c7e0cc97fe" => {
                        self.hp_aura(i, sk)?
                    }
                    "e42455a77b92259deda02b4e61a5069b3f0ecfc96c3680b173bb8f0a9e67c065" => {
                        self.drone_tick(i, sk)?
                    }
                    "8d14e2aa936783fb4cbf559d3553998a7a8cf49740d18464c7c752b58ac0254a" => {
                        self.counsellor_tick(i, sk)?
                    }
                    "6eaa60a8e60b9fee2a325dba19de890c5319ab56ba018d697f4054fc2c6ea864" => {
                        self.sword_tick(i, sk, observe)?
                    }
                    "4a4965b7f8f2fdc2f1c2396e87be64db6b7191a800d693b58b1dc09c273dcfc0" => {
                        self.shred_aura(i, sk, false)?
                    }
                    _ => return Err(format!("unmapped active onTick {symbol}")),
                }
            }
            let timing = if clock.on_tick { sk.clock() } else { clock };
            if timing.duration || (timing.ammo && sk["timeLeft"].is_number()) {
                let left = number(sk, "timeLeft")? - self.dt;
                sk["timeLeft"] = json!(left);
                if active && left <= EPS {
                    self.end_skill_window(i, sk, true, observe)?;
                    active = false;
                }
            }
            // The expiry callback can grant SP or charges before natural recovery.
            sp = number(sk, "sp")?;
            charges = number(sk, "charges")?;
        }
        let u = &mut self.units[i];
        // An expiry callback can also change the recovery and trigger rules.
        let after = if clock.active { sk.clock() } else { clock };
        if after.time_sp && !(active && timed) {
            u.read_stats()?;
            if !u.flag("noSp") && !u.hidden {
                let rate = u.skill_recovery()?;
                if !passive && rate > 0.0 && (charges < max || sp < cost) {
                    if self.hooks.contains_key("spGain") {
                        return Err("spGain dispatch".into());
                    }
                    if cost > 0.0 {
                        sp += rate * self.dt;
                        while sp > cost - EPS && charges < max {
                            charges += 1.0;
                            sp = if charges < max {
                                (sp - cost).max(0.0)
                            } else {
                                cost
                            }
                        }
                        if charges >= max {
                            sp = cost
                        }
                    }
                }
            }
        }
        let previous_sp = std::mem::replace(&mut sk["sp"], json!(sp));
        let previous_charges = std::mem::replace(&mut sk["charges"], json!(charges));
        if u.hidden {
            return Ok(());
        }
        u.read_stats()?;
        if u.stunned() {
            return Ok(());
        }
        if after.conditional_stop {
            return Err("conditional skill stop/withdrawal".into());
        }
        if passive || charges < 1.0 || u.flag("silence") || (active && timed) || after.pending {
            return Ok(());
        }
        if after.manual_ready.is_some_and(|v| self.time < v - EPS)
            || !timed && after.next_cast.is_some_and(|v| self.time < v - EPS)
        {
            return Ok(());
        }
        if u.skill.is_none()
            && matches!(
                after.activation,
                Activation::Range | Activation::Full | Activation::Search
            )
        {
            let mut callback_view = sk.clone();
            callback_view["sp"] = previous_sp;
            callback_view["charges"] = previous_charges;
            u.skill = Some(callback_view);
        }
        match after.activation {
            Activation::Search => self.indigo_search(i, sk, observe),
            Activation::Range => self.active_range(i, sk, observe),
            Activation::Full if after.duration => self.start_duration(i, sk, observe),
            Activation::External => Ok(()),
            Activation::Attack
                if u.attack_profile
                    .as_ref()
                    .is_some_and(|p| !p.no_attack && (!p.no_attack_unless_skill || active)) =>
            {
                Ok(())
            }
            _ => Err(format!("armed skill {} trigger {}", sk["id"], sk["rule"])),
        }
    }
    fn hp_aura(&mut self, i: usize, sk: &SkillState) -> Result<()> {
        let id = self.units[i].id;
        let mut covered = Vec::new();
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
            covered.push(j);
        }
        for &j in &covered {
            if i == j {
                continue;
            }
            self.units[i].read_stats()?;
            let val = self.units[i].cached_max.ok_or("missing aura HP")?
                * sk["bb"]["max_hp"].as_f64().unwrap_or(0.65);
            let a = &self.units[j];
            if val <= 0.0 || a.extras.as_ref().is_some_and(|v| v["noInspire"] == true) {
                continue;
            }
            let key = "inspire:hp";
            let current = a.buffs.iter().find(|b| b.key == key);
            if let Some(b) = current
                && let Some(d) = &b.data
                && d["src"] != id
                && d["val"].as_f64().is_some_and(|v| v > val)
                && b.time_left.unwrap_or(f64::INFINITY) > 1e-6
            {
                continue;
            }
            let mut pct = 0.0;
            let mut mul = 1.0;
            for b in a.buffs.iter().filter(|b| b.key != key) {
                pct += b.mods["hpPct"].as_f64().unwrap_or(0.0) * b.stacks;
                if let Some(m) = b.mods["hpMul"].as_f64() {
                    if b.stacks != 1.0 {
                        return Err("stacked aura HP multiplier".into());
                    }
                    mul *= m;
                }
            }
            let fresh = current.is_none();
            let f = (1.0_f64 + pct).max(0.0) * mul;
            self.refresh_plain(
                j,
                key,
                0.25,
                Some(id),
                ("hpFlat", if f > 1e-6 { val / f } else { val }),
            )?;
            self.units[j].buffs.mark_inspired(key, id, val);
            if fresh {
                self.event(json!(["status", self.units[j].id, key, 1]));
            }
        }
        let extra = self.units[i].extras.as_mut().ok_or("missing aura memory")?;
        let acc = extra["redist"]
            .as_f64()
            .ok_or("missing redistribution accumulator")?
            + self.dt;
        let interval = sk["bb"]["attack@cetsyr_s_3[cal_hp_ratio].interval"]
            .as_f64()
            .unwrap_or(2.0)
            .max(0.5);
        extra["redist"] = json!(acc);
        if acc + EPS < interval {
            return Ok(());
        }
        extra["redist"] = json!(acc - interval);
        let mut pool = Vec::new();
        let (mut hp, mut maximum) = (0.0, 0.0);
        for j in covered {
            let u = &mut self.units[j];
            u.read_stats()?;
            if j != i
                && (u.flag("noHeal") || u.extras.as_ref().unwrap()["combat"]["noHeal"] == true)
            {
                continue;
            }
            let max = u.cached_max.ok_or("missing redistribution max HP")?;
            hp += u.hp;
            maximum += max;
            pool.push((j, max));
        }
        if maximum > 0.0 && pool.len() >= 2 {
            let ratio = (hp / maximum).min(1.0);
            for (j, max) in pool {
                self.units[j].hp = (max * ratio).min(max).max(1.0);
            }
            let [x, y] = self.units[i].position;
            self.event(json!(["fx","redistribute",js_round(x*100.0)/100.0,js_round(y*100.0)/100.0,{"id":id,"ratio":js_round(ratio*1000.0)/1000.0}]));
        }
        Ok(())
    }
    fn update_ally(
        &mut self,
        i: usize,
        observe: &mut impl FnMut(&str, Option<u64>, &Self) -> Result<()>,
    ) -> Result<()> {
        let u = &mut self.units[i];
        if !u.hidden {
            u.read_stats()?;
            if !u.stunned() && u.attack_cd > 0.0 {
                u.attack_cd = countdown(u.attack_cd, self.dt)
            }
        }
        if !u.act().blocking.is_empty() {
            let cap =
                js_round(u.base["blockCnt"].as_f64().unwrap_or(0.0) + u.add("blockCnt")).max(0.0);
            let mut used = 0.0;
            for id in &self.units[i].act().blocking {
                let &j = self.index.get(id).ok_or("invalid blocking reference")?;
                used += self.units[j].spawn_meta.block_weight();
            }
            // Capacity can drop while a duration skill expires. The last
            // enemy blocked is released first, consuming its actual weight.
            let blocker = self.units[i].id;
            while used > cap {
                let Some(id) = self.units[i].act_mut().blocking.pop() else {
                    break;
                };
                let j = self.lookup(id)?;
                used -= self.units[j].spawn_meta.block_weight();
                if self.units[j].act().blocked_by == Some(blocker) {
                    self.units[j].act_mut().blocked_by = None;
                    self.stealth_after_release(j)?;
                }
            }
        }
        let u = &self.units[i];
        let Some(p) = &u.attack_profile else {
            return Ok(());
        };
        if u.hidden || u.stunned() {
            return Ok(());
        }
        if let Some(ext) = u.extras.as_ref().and_then(|e| e["rangeExtend"].as_f64())
            && ext != js_round(u.add("rangeExtend")).max(0.0)
        {
            return Err("refresh range extension".into());
        }
        let flag = |k: &str, base| p.overrides.get(k).and_then(Value::as_bool).unwrap_or(base);
        if flag("noAttack", p.no_attack)
            || (flag("noAttackUnlessSkill", p.no_attack_unless_skill) && !p.active)
            || u.flag("disarm")
            || u.attack_cd > 0.0
        {
            return Ok(());
        }
        self.ready_strike(i, observe)
    }
    fn rate_changes(&mut self) -> Result<()> {
        if !self.record_events {
            return Ok(());
        }
        for i in 0..self.units.len() {
            let u = &mut self.units[i];
            if u.rate_checked {
                continue;
            }
            let ext = u.extras.as_mut().ok_or("missing rate state")?;
            u.rate_checked = true;
            if ext["rateDirty"] != true {
                continue;
            }
            ext["rateDirty"] = json!(false);
            if !u.active() {
                continue;
            }
            u.read_stats()?;
            let r = js_round(u.interval() * 1000.0) / 1000.0;
            let id = u.id;
            let ext = u.extras.as_mut().unwrap();
            if ext["rateSent"].as_f64() == Some(r) {
                continue;
            }
            ext["rateSent"] = json!(r);
            self.event(json!(["rate", id, r]));
        }
        Ok(())
    }
    pub(super) fn post_actions(
        &mut self,
        observe: &mut impl FnMut(&str, Option<u64>, &Self) -> Result<()>,
    ) -> Result<()> {
        self.rate_changes()?;
        observe("rate", None, self)?;
        self.projectile_phase()?;
        observe("projectiles", None, self)?;
        self.check_redeploys()?;
        observe("redeploy", None, self)?;
        if self.shared_boss {
            self.boss_sync()?;
        }
        observe("boss", None, self)?;
        self.finish_tick(observe)
    }
}
