use super::strike::{CombatGuard, no_enemy_callback};
use super::{
    Field, Hook, Result, Rule, Unit, js_round, selection::BodyRect, skill_windows::base_range,
};
use serde_json::{Value, json};

// Each fingerprint identifies a frozen registration whose first condition requires a killer.
// Other callbacks still receive the event; an applicable unmapped callback stops the field.
pub(super) fn inactive_sourceless_kill(rule: &Rule, victim: &Unit) -> bool {
    match rule {
        Rule::CombatGuard {
            guard: CombatGuard::SummonKill,
        } => true,
        Rule::CombatGuard {
            guard: CombatGuard::EnemyKilledAbility,
        } => victim.side != "enemy" || no_enemy_callback(victim, "killed"),
        Rule::Unknown { symbol } => matches!(
            symbol.as_str(),
            // Dusk, reflection, DP-on-kill and its skill rider.
            "ed72f07ab3855aedfdc1b7a9dace9cbe65d816e017116b194d4e21ca230e5e38" |
            "e48af52fc8c440a139c67d36a6525dc46d3aeb9e69fc4a5a4ee82d4acbd08b9d" |
            "777b3bd7df5abdb357239044dc644482b3e0cb7801bc2e64b457132840360a76" |
            "cd2fc8f9f1791d7ef5fa2b47c5d0ebeff20816ea73ff2e5eadd576babf081fed" |
            // Texas's recast, Penance's barrier and the killer-indexed garrison.
            "f921975bb1f02938c0bd1dba47b7f22a463cf3b6845fa6e66134e53851b82f87" |
            "33e1b7b6e835f2fdcc8b570ab7fc36619002af46cdba3c631b1e1c7b667264d0" |
            "bd933b0c980939eb61f48730af77a8d8c285ca10b6c6af313e74a7bc46c95361"
        ),
        _ => false,
    }
}

#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
#[serde(tag = "effect", rename_all = "snake_case", deny_unknown_fields)]
pub(super) enum KillTalent {
    OwnerStack { atk: f64, cap: f64 },
    SkillDp { skill: String, extra: f64 },
}

impl Field {
    pub(super) fn apply_kill_talent(
        &mut self,
        o: usize,
        k: usize,
        j: usize,
        talent: &KillTalent,
    ) -> Result<()> {
        let owner = self.units[o].id;
        match talent {
            KillTalent::SkillDp { skill, extra } => {
                if k == o
                    && self.units[o].skill_active
                    && self.units[o]
                        .skill
                        .as_ref()
                        .is_some_and(|s| s["id"] == skill.as_str())
                {
                    self.add_owner_dp(o, *extra);
                }
            }
            KillTalent::OwnerStack { atk, cap } => {
                let u = &self.units[k];
                if self.units[j].side != "enemy"
                    || (k != o
                        && (u.kind != "token" || u.extras.as_ref().unwrap()["ownerUnit"] != owner))
                    || !self.units[o].active()
                    || self.units[o].removed
                {
                    return Ok(());
                }
                let mut b =
                    self.make_field_buff("dusk:realm", f64::INFINITY, None, json!({"atkPct":atk}))?;
                b.duration = None;
                b.time_left = None;
                let d = b.details.as_mut().ok_or("missing Dusk talent metadata")?;
                d["maxStacks"] = json!(cap);
                d["refresh"] = json!("stack");
                if let Some(old) = self.units[o]
                    .buffs
                    .iter_mut()
                    .find(|b| b.key == "dusk:realm")
                {
                    let d = old
                        .details
                        .as_mut()
                        .ok_or("missing existing Dusk stack metadata")?;
                    let max = cap.max(d["maxStacks"].as_f64().unwrap_or(1.));
                    old.stacks = (old.stacks + 1.).min(max);
                    d["maxStacks"] = json!(max);
                    old.time_left = None;
                    old.duration = None;
                    old.mods = b.mods;
                } else {
                    self.units[o].buffs.push(b);
                }
                self.units[o].invalidate_stats();
            }
        }
        Ok(())
    }

    pub(super) fn fatal_intervention(&mut self, source: usize, target: usize) -> Result<()> {
        let mut prevented = false;
        let count = self.hooks.get("fatal").map_or(0, Vec::len);
        for n in 0..count {
            let h = &self.hooks["fatal"][n];
            if h.cannon_listener(super::salt_cannon::FATAL) {
                if self.units[target].is_salt_cannon() {
                    self.salt_fatal(target)?;
                    prevented = true;
                }
                continue;
            }
            if !h.once
                && let Rule::Unknown { symbol } = &h.rule
            {
                match symbol.as_str() {
                    "59fc828e7e0415c5aaac8ce81eef8c03d0a8ac8207c23ef662ba69420b57d30f"
                        if h.owner.is_some() =>
                    {
                        let id = self.units[target].id;
                        if prevented || h.owner != Some(id) {
                            continue;
                        }
                        let n = self.units[target].extras.as_ref().unwrap()["memory"]["shadows"]
                            .as_u64()
                            .unwrap_or(0);
                        if n <= 1 {
                            continue;
                        }
                        let per_block = self
                            .hooks
                            .get("deploy")
                            .into_iter()
                            .flatten()
                            .find_map(|d| match &d.rule {
                                Rule::DeployFilter {
                                    descriptor: Some(v),
                                    ..
                                } if d.owner == Some(id) => v["wolf"]["per_block"].as_f64(),
                                _ => None,
                            })
                            .ok_or("missing wolf shadow block factor")?;
                        prevented = true;
                        self.wolf_shadows(target, n - 1, per_block, false)?;
                        self.units[target].read_stats()?;
                        self.units[target].hp = self.units[target]
                            .cached_max
                            .ok_or("missing max HP on shadow loss")?;
                        let [x, y] = self.units[target].position;
                        self.event(json!(["fx","wolfShadowLost",js_round(x*100.)/100.,js_round(y*100.)/100.,{"id":id,"n":n-1}]));
                        continue;
                    }
                    "042e4d928289c6fbb1c1c289c74265feff3eac170274fdee113de9fb68732909"
                        if h.owner.is_some() =>
                    {
                        let t = &self.units[target];
                        if prevented || h.owner != Some(t.id) {
                            continue;
                        }
                        let mem = &t.extras.as_ref().unwrap()["memory"];
                        let st = &mem["demetrS3"];
                        if st.is_object()
                            && t.skill_active
                            && t.skill
                                .as_ref()
                                .is_some_and(|sk| sk["id"] == "skchr_demetr_3")
                        {
                            if st["undead"] != true {
                                return Err(
                                    "Demetr S3 first fatal hit: undying/retreat scheduling".into(),
                                );
                            }
                            prevented = true;
                        } else if mem["demetrGraceUntil"]
                            .as_f64()
                            .is_some_and(|end| self.time < end - super::EPS)
                        {
                            prevented = true;
                        }
                        continue;
                    }
                    "878fd501452d0ba081c9ac2a6d13b844199a555cc0988425970d51effca3bfea"
                        if h.owner.is_some() =>
                    {
                        if h.owner == Some(self.units[target].id) && !prevented {
                            let st = &self.units[target].extras.as_ref().unwrap()["memory"]["huangDefib"];
                            prevented = st["undeadA"] == true || st["undeadB"] == true;
                        }
                        continue;
                    }
                    "85db497d9ed2d0bd6e7d0aa0c53a750604687a5818e12dd9b48b2e6c9976c2df"
                        if h.owner.is_some() =>
                    {
                        if h.owner != Some(self.units[target].id)
                            || prevented
                            || self.units[target].extras.as_ref().unwrap()["memory"]["downed"]
                                == true
                        {
                            continue;
                        }
                        return Err("active downed transition on fatal injury".into());
                    }
                    _ => {}
                }
            }
            self.strike_hook_slice("fatal", source, target, n..n + 1)?;
        }
        if prevented && self.units[target].alive && self.units[target].hp < 1. {
            self.units[target].read_stats()?;
            self.units[target].hp = self.units[target]
                .cached_max
                .ok_or("missing fatal recovery max HP")?
                .min(1.);
        }
        Ok(())
    }

    pub(super) fn inactive_death_hook(&self, h: &Hook, target: usize) -> Result<bool> {
        let Rule::Unknown { symbol } = &h.rule else {
            return Ok(false);
        };
        let t = &self.units[target];
        let owner = || {
            h.owner
                .ok_or_else(|| "missing death listener owner".to_string())
        };
        Ok(match symbol.as_str() {
            // Own death or withdrawal of the device/wolf master, Texas or the wolf.
            "bd42a30d6b9ad52b2e23cd81f278e16abac443858f6d5b16149618b13307be0d"
            | "c189d63002f3f119765bf2214538c067b42c5d8160ddadb303bbde2a0636577f"
            | "becdc39262a55ee910379d3fd3944e310063bf43162f29dcff82b7584f7a525c"
            | "160d1a1bf44354175cfd0e549fd13dc9d5a7104b853732c58e91221b665e975f"
            | "789546101fad73450417bdd321a09c6ac894bac34f0e37b939fef5708c0099b8" => {
                t.id != owner()?
            }
            // Reinforcement listens to the death of its operator.
            "22bb7879024631fb2a5e298c3c279594589097ae159f0da6858e75d80548b88a"
            | "325ae08bd8907af171b3fdb932d83ec921a02d571f791dd8dc1eeb43834cb9f4" => {
                let op = self.units[self.lookup(owner()?)?]
                    .extras
                    .as_ref()
                    .ok_or("missing token owner")?;
                op["ownerUnit"] != t.id
            }
            // Only deployed operators can carry the self-death garrison or be hand-switched.
            "ef0adfcc19910ff5840230f4e7943ab86f18ff7081deb623c23080b8ce212712"
            | "1635cbd8fe91c297307b8411290d187957876dda6c837c4f4c572bd54291e658" => {
                t.side != "ally"
            }
            // An inactive Demetre S3 window has no target to reacquire.
            "f8ee5ea89ea9778ace09d1af03b94d307532e9012dc7cc05c20e974ec8a27a57" => self.units
                [self.lookup(owner()?)?]
            .extras
            .as_ref()
            .ok_or("missing skill memory")?["memory"]["demetrS3"]
                .is_null(),
            _ => false,
        })
    }

    pub(super) fn touch_ally_exit(&mut self, medic: usize, victim: usize) -> Result<()> {
        let m = &self.units[medic];
        let t = &self.units[victim];
        if !m.active()
            || m.skill.is_none()
            || medic == victim
            || t.kind != "op"
            || t.owner != m.owner
            || !m.range.contains(&(t.tile[0] * 21 + t.tile[1]))
        {
            return Ok(());
        }
        match t.extras.as_ref().and_then(|e| e["removedReason"].as_str()) {
            Some("killed") => {}
            Some("retreat") => return Err("dying flag required for Touch retreat talent".into()),
            Some(_) => return Ok(()),
            None => return Err("missing death reason for Touch talent".into()),
        }
        let sp = self
            .hooks
            .get("battleStart")
            .into_iter()
            .flatten()
            .find_map(|h| {
                let Rule::MapMedics { defs, .. } = &h.rule else {
                    return None;
                };
                defs[&m.def_id]["talents"].as_array()?.iter().find_map(|t| {
                    if !t["description"].as_str()?.contains("被击倒") {
                        return None;
                    }
                    t["bb"]["sp"].as_f64().filter(|v| *v > 0.)
                })
            })
            .ok_or("missing registered Touch exit SP")?;
        let [x, y] = m.position;
        let id = m.id;
        self.gain_sp(medic, sp, "talent", false)?;
        self.event(
            json!(["fx","spGain",js_round(x*100.)/100.,js_round(y*100.)/100.,{"id":id,"n":sp}]),
        );
        Ok(())
    }

    pub(super) fn nearby_death_heal(
        &mut self,
        owner: u32,
        victim: usize,
        grid: Value,
        ratio: f64,
    ) -> Result<()> {
        let i = self.lookup(owner)?;
        let u = &self.units[i];
        if !u.active() {
            return Ok(());
        }
        let t = &self.units[victim];
        let near = if !grid.is_null() {
            let keys = base_range(u, &json!({"grid":grid,"extraKeys":[]}), 0)?;
            t.body_overlaps(&self.spawn_config.defs, &keys)?
        } else {
            let [x, y] = u.position.map(js_round);
            if t.has_body_rect {
                BodyRect::from_unit(t, &self.spawn_config.defs)?
                    .keys()
                    .any(|key| {
                        (f64::from(key / 21) - y)
                            .abs()
                            .max((f64::from(key % 21) - x).abs())
                            <= 1.
                    })
            } else {
                let [tx, ty] = t.position.map(js_round);
                (tx - x).abs().max((ty - y).abs()) <= 1.
            }
        };
        if near {
            self.units[i].read_stats()?;
            let hp = self.units[i]
                .cached_max
                .ok_or("missing max HP for death heal")?;
            self.apply_direct_heal(i, i, hp * ratio)?;
        }
        Ok(())
    }
}
