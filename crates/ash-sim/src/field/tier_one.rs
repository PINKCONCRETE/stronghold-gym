//! Versioned first-tier kits. The format-5 skill state only contains the
//! fingerprint of a closure. Recover its constants from the pinned loadout.
use super::{EntityId, Field, Result, Rule, SkillState, statuses::StatusPayload};
use crate::raw_field::FieldCatalog;
use serde_json::{Value, json};
use std::collections::BTreeMap;
pub(super) const LETO_TICK: &str =
    "f44ebd9ce9f831cf8cd29ec30447292dc4f68719ab8f3457a508d7ebcddd858f";
pub(super) const LETO_START: &str =
    "edb7f1bd270a4b6521c1e403e92528d15f94625b567871932f2f8d27619e25cd";
pub(super) const LETO_END: &str =
    "5fe6f03f20004030c0d68c6b06129984ab427f7935d14ffdeef342963ae94663";
pub(super) const LAPPLAND_DAMAGE: &str =
    "e899a2594bd5311cb7652bbc7f02ec7c3593df517e26e4985080f59d22d15155";

pub(super) const BRANCH_START: &str =
    "ee831265162c4e053f3620d3021b82d6f4f9032051a9c98e27a0becf2a476067";
pub(super) const BRANCH_HEAL: &str =
    "da50c204cccefb80153c3e37cc6e12a6ae5f9657ee18c1165c5dd536b25e0c45";

pub(super) const QUERCUS_TICK: &str =
    "95bfa5390c4986790e776faad36585dadf07d0f4b645bec726d9dd87fb6491bf";
pub(super) const QUERCUS_HIT: &str =
    "2e972295ac5d460177c4ec9bb3ec2d48b64ec3ec65719ce2c58f5f5077cd197b";
const JACKIE_SPEED: &str = "0d1451c018a1d66101d222f639b9d65f8b326b811ea4fa617e7842d400d33465";
const JACKIE_COUNTER: &str = "6e6f642a2e09478c641ebccc2eada73dba0584a2931e5ed2b281939fd2ef1240";

pub(super) const METEORITE_HIT: &str =
    "8bcfe1fdee0ca448bc8ad119a1e89c660a30449d83daa6e6036b9afc0c24fa86";
pub(super) const CHESTNUT_HEAL: &str =
    "6ba1bd6ce1b6a6be680ad247f2e54f1db5cc4993c3f71162256a0eb814907bfd";
pub(super) const CHESTNUT_START: &str =
    "26d0fafaec100a2b2b20f5beb6d6e738eb4d8f510b6874c3d8af4f51231cab86";
pub(super) const MOUSSE_HITS: &str =
    "cbe35f318dc069bc95505830310495ff07dc8be28992a216eb6fc9036c963c77";
pub(super) const MOUSSE_HIT: &str =
    "05539f167bcdedde8af9de34d2b32c184c9d19f7cfbd2b73c6754cf6693556b2";
pub(super) const FROSTLEAF_HIT: &str =
    "1eeedf5cd6ae2dd0051ceff87952baec1a1263b48a4b4f8ce087c596cec9fb55";
pub(crate) const AOSTA_FRONT: &str =
    "4db8730e705b170edb5aef67112054b860fa8687c8d0bcb85519df7f676f6a87";
pub(crate) const AOSTA_HIT: &str =
    "ec2da14fd0ce51751802d29ba7b0ac64646f3054e7aa069677fbbde12dae67bc";
pub(super) const BLEED_TICK: &str =
    "4f29afd675a148637192825ef2b232ae6425461fa9baf5de5b18b99ff88de164";
pub(crate) const FASTSHOT: &str =
    "a4c74f7f882895c39c654bf27f7591d4856fac877225820e70d729b322a5406f";
pub(super) const SWALLOW_CRIT: &str =
    "dfa58bdb6c593edbd826d61df1ae0604d1722e334f410c20e05aed765d6e9b39";

#[derive(Default, Debug)]
pub(super) struct Runtime {
    captures: BTreeMap<EntityId, &'static Value>,
    // A projectile can land after other attacks have advanced the global sequence.
    pub(super) impact: Option<(usize, u64)>,
}

impl Field {
    pub(super) fn bind_operator_captures(&mut self, opening: &Value) -> Result<()> {
        for u in &self.units {
            let Some(skill) = u.skill.as_ref().and_then(|s| s["id"].as_str()) else {
                continue;
            };
            if !matches!(
                skill,
                "skchr_meteo_1"
                    | "skchr_pithst_1"
                    | "skchr_acrbot_1"
                    | "skchr_chnut_1"
                    | "skchr_podego_2"
                    | "skchr_bluep_1"
                    | "skchr_aosta_2"
                    | "skchr_kaitou_2"
                    | super::liesel::SKILL
                    | super::bubble::SKILL
                    | super::tinman::SKILL
                    | "skchr_christ_2"
                    | "skchr_glassb_2"
                    | "skchr_halo_1"
                    | "skchr_harold_1"
                    | "skchr_harold_2"
                    | "skchr_papyrs_1"
                    | "skchr_greyy2_2"
                    | "skchr_frncat_1"
                    | "skchr_frostl_2"
                    | "skchr_swllow_2"
                    | "skchr_indigo_2"
                    | "skchr_cammou_2"
                    | "skchr_jaksel_1"
                    | "skchr_quercu_2"
                    | "skchr_branch_2"
                    | "skchr_wildmn_2"
                    | "skchr_whitew_2"
                    | "skchr_leto_2"
            ) {
                continue;
            }
            let visual = &opening["pieces"][u.id.to_string()]["visual"];
            if let Some(captures) =
                FieldCatalog::pinned()?.operator_captures(&u.def_id, visual, skill)
            {
                self.tier_one.captures.insert(u.id, captures);
            }
        }
        Ok(())
    }

    pub(super) fn has_operator_captures(&self, i: usize) -> bool {
        self.tier_one.captures.contains_key(&self.units[i].id)
    }

    pub(super) fn operator_captures(&self, i: usize) -> Result<&'static Value> {
        let u = &self.units[i];
        self.tier_one
            .captures
            .get(&u.id)
            .copied()
            .ok_or_else(|| format!("missing native skill captures for {}", u.def_id))
    }

    pub(super) fn apply_bleed(
        &mut self,
        i: usize,
        j: usize,
        duration: f64,
        scale: f64,
    ) -> Result<()> {
        let source = self.units[i].id;
        let key = format!("aosta:bleed:{source}");
        self.replace(j, &key, duration, Some(source), Value::Null)?;
        let b = self.units[j]
            .buffs
            .iter_mut()
            .find(|b| b.key == key)
            .ok_or("missing bleed")?;
        b.details.as_mut().ok_or("missing bleed metadata")?["tags"] = json!(["aosta:bleed", "dot"]);
        b.interval = 1.;
        b.on_tick = Some(BLEED_TICK.into());
        b.data = Some(json!({"scale":scale}));
        Ok(())
    }

    pub(super) fn bleed_tick(&mut self, source: EntityId, j: usize, scale: f64) -> Result<()> {
        let i = self.lookup(source)?;
        if !self.units[i].active() || self.units[j].act().blocked_by.is_some() {
            return Ok(());
        }
        let bonus = if self.units[i].skill_active {
            let sk = self.units[i]
                .skill
                .as_ref()
                .ok_or("missing bleed owner skill")?;
            sk["bb"]["talent_scale"]
                .as_f64()
                .ok_or("missing bleed talent scale")?
        } else {
            1.
        };
        let amount = self.units[i].attack()? * scale * bonus;
        self.hit_damage(
            i,
            j,
            "arts",
            amount,
            super::strike::HitOrigin::Periodic,
            &mut |_, _, _| Ok(()),
        )
    }

    pub(super) fn astesia_growth(
        &mut self,
        i: usize,
        interval: f64,
        step: f64,
        max: u64,
    ) -> Result<()> {
        if !self.units[i].active() {
            return Ok(());
        }
        let memory = &mut self.units[i].extras.as_mut().unwrap()["memory"];
        let prev = memory["astesiN"]
            .as_u64()
            .ok_or("missing sky stack count")?;
        if prev >= max {
            return Ok(());
        }
        let mut elapsed = memory["astesiAcc"].as_f64().ok_or("missing sky timer")? + self.dt;
        let mut n = prev;
        for _ in 0..8 {
            if elapsed + super::EPS < interval || n >= max {
                break;
            }
            elapsed -= interval;
            n += 1;
        }
        memory["astesiAcc"] = json!(elapsed);
        if n != prev {
            memory["astesiN"] = json!(n);
            self.indefinite_buff(i, "astesi:sky", json!({"aspd":step*n as f64}), true)?;
            let buff = self.units[i]
                .buffs
                .iter_mut()
                .find(|b| b.key == "astesi:sky")
                .unwrap();
            buff.details.as_mut().ok_or("missing sky buff metadata")?["tags"] = json!(["talent"]);
        }
        Ok(())
    }

    pub(super) fn halo_growth(
        &mut self,
        i: usize,
        interval: f64,
        step: f64,
        max: u64,
    ) -> Result<()> {
        if !self.units[i].active() {
            return Ok(());
        }
        let memory = &mut self.units[i].extras.as_mut().unwrap()["memory"];
        let mut elapsed = memory["haloT"].as_f64().unwrap_or(0.) + self.dt;
        let mut n = memory["haloN"].as_u64().unwrap_or(0);
        for _ in 0..4 {
            if elapsed + super::EPS < interval || n >= max {
                break;
            }
            elapsed -= interval;
            n += 1;
            self.indefinite_buff(i, "halo:stack", json!({"aspd":step*n as f64}), false)?;
            let buff = self.units[i]
                .buffs
                .iter_mut()
                .find(|b| b.key == "halo:stack")
                .unwrap();
            buff.details.as_mut().ok_or("missing Halo stack metadata")?["tags"] = json!(["talent"]);
        }
        let memory = &mut self.units[i].extras.as_mut().unwrap()["memory"];
        memory["haloT"] = json!(elapsed);
        memory["haloN"] = json!(n);
        Ok(())
    }

    pub(super) fn swallow_ground(&mut self, i: usize, aspd: f64) -> Result<()> {
        let key = "swllow:ground";
        let has = self.units[i].buffs.iter().any(|b| b.key == key);
        let want = if self.units[i].active() {
            let keys = self.units[i].range.clone();
            !self
                .range_candidates(&keys, &json!({"canHitFly":false}))?
                .is_empty()
        } else {
            false
        };
        if want && !has {
            self.indefinite_buff(i, key, json!({"aspd":aspd}), false)?;
            let b = self.units[i]
                .buffs
                .iter_mut()
                .find(|b| b.key == key)
                .unwrap();
            b.details.as_mut().ok_or("missing ground speed buff")?["tags"] = json!(["talent"]);
        } else if !want && has {
            self.remove_layer_buff(i, key)?;
        }
        Ok(())
    }

    pub(super) fn swallow_scale(&mut self, i: usize) -> Result<f64> {
        let t = &self.operator_captures(i)?["talent"];
        let prob = t["prob"]
            .as_f64()
            .ok_or("missing Swallow critical chance")?;
        let scale = t["atk_scale"]
            .as_f64()
            .ok_or("missing Swallow critical scale")?;
        Ok(if self.draw() < prob { scale } else { 1. })
    }

    pub(super) fn meteorite_scale(&mut self, i: usize) -> Result<f64> {
        let (_, id) = self
            .tier_one
            .impact
            .filter(|&(src, _)| src == i)
            .ok_or("missing Meteorite impact attack ID")?;
        let t = &self.operator_captures(i)?["talent"];
        if self.units[i].extras.as_ref().unwrap()["memory"]["meteoLastId"] != id {
            let proc = self.draw() < t["prob"].as_f64().ok_or("missing Meteorite probability")?;
            let mem = &mut self.units[i].extras.as_mut().unwrap()["memory"];
            mem["meteoLastId"] = json!(id);
            mem["meteoProc"] = json!(proc);
        }
        Ok(
            if self.units[i].extras.as_ref().unwrap()["memory"]["meteoProc"] == true {
                1. + t["atk"].as_f64().ok_or("missing Meteorite bonus")?
            } else {
                1.
            },
        )
    }

    pub(super) fn quercus_tick(&mut self, id: EntityId) -> Result<()> {
        let i = self.lookup(id)?;
        if !self.units[i].active() {
            return Ok(());
        }
        let talent = &self.operator_captures(i)?["talent"];
        let gate = talent["hp_ratio"].as_f64().unwrap_or(0.7);
        let cut = talent["damage_resistance"]
            .as_f64()
            .ok_or("missing Quercus protection")?;
        for j in self.allies_in_grid(i)? {
            let u = &mut self.units[j];
            u.read_stats()?;
            if u.hp / u.cached_max.ok_or("missing ally max HP")? > gate {
                self.hold_protect_from(j, id, cut, 0.75)?;
            }
        }
        Ok(())
    }

    // Leto is the only student currently constructible by the native roster.
    // Keep the check per entity: two copies can start each other's S2.
    fn leto_students(&self, source: usize) -> Result<Vec<usize>> {
        let ids = self.operator_captures(source)?["students"]
            .as_array()
            .ok_or("missing Leto student membership")?;
        let mut students = Vec::new();
        for &id in &self.allies {
            let i = self.lookup(id)?;
            let u = &self.units[i];
            if !u.active() || u.kind != "op" || !ids.iter().any(|v| v == &u.def_id) {
                continue;
            }
            if u.skill.as_ref().is_some_and(|s| s["id"] == "skchr_leto_2")
                && self.has_operator_captures(i)
            {
                students.push(i);
            } else {
                return Err("unmapped student skill for Leto".into());
            }
        }
        Ok(students)
    }

    pub(super) fn leto_start(
        &mut self,
        i: usize,
        sk: &mut SkillState,
        observe: &mut impl FnMut(&str, Option<u64>, &Self) -> Result<()>,
    ) -> Result<()> {
        let e = self.units[i].extras.as_mut().unwrap();
        let base = &mut sk["endRules"]["baseProfile"];
        e["memory"]["letoProf"] = base.clone();
        base["rangedScale"] = json!(1);
        e["combat"]["rangedScale"] = json!(1);
        for j in self.leto_students(i)? {
            if j == i || self.units[j].skill_active {
                continue;
            }
            let mut other = self.units[j].skill.as_ref().unwrap().clone();
            if other["charges"].as_f64().unwrap_or(0.) < 1. {
                continue;
            }
            self.units[j].read_stats()?;
            if self.units[j].flag("silence") {
                continue;
            }
            self.start_duration(j, &mut other, observe)?;
            self.units[j].skill = Some(other);
        }
        Ok(())
    }

    pub(super) fn leto_tick(&mut self, id: EntityId) -> Result<()> {
        let i = self.lookup(id)?;
        let on = self.units[i].active() && self.units[i].skill_active;
        let aspd = self.operator_captures(i)?["talent"]["attack_speed"]
            .as_f64()
            .ok_or("missing student attack speed")?;
        let key = format!("leto:rush:{id}");
        for j in self.leto_students(i)? {
            if on {
                self.replace(j, &key, 0.45, Some(id), json!({"aspd":aspd}))?;
                let b = self.units[j]
                    .buffs
                    .iter_mut()
                    .find(|b| b.key == key)
                    .unwrap();
                b.details.as_mut().ok_or("missing student buff details")?["tags"] =
                    json!(["talent"]);
            } else {
                self.remove_layer_buff(j, &key)?;
            }
        }
        Ok(())
    }

    pub(super) fn branch_start(&mut self, i: usize, sk: &SkillState) -> Result<()> {
        let grid = &self.operator_captures(i)?["skillGrid"];
        let u = &self.units[i];
        let keys = super::skill_windows::base_range(u, &json!({"grid":grid,"extraKeys":[]}), 0)?;
        let [x, y] = u.position;
        let id = u.id;
        let mut enemies =
            self.range_candidates(&keys, &json!({"canHitFly":false,"groundOnly":true}))?;
        self.rank_enemies(i, &mut enemies, None)?;
        self.event(json!(["fx","aoe",super::js_round(x*100.)/100.,super::js_round(y*100.)/100.,{"radius":1.5,"id":id,"skill":"resolve"}]));
        let duration = sk["bb"]["not_combat"]
            .as_f64()
            .ok_or("missing Branch tremble duration")?;
        for id in enemies {
            self.enemy_status(Some(i), self.lookup(id)?, "tremble", duration, false)?;
        }
        Ok(())
    }

    pub(super) fn branch_recover(&mut self, i: usize) -> Result<()> {
        let ratio = self.operator_captures(i)?["talent"]["hp_ratio"]
            .as_f64()
            .ok_or("missing Branch recovery")?;
        self.units[i].read_stats()?;
        let max = self.units[i].cached_max.ok_or("missing Branch max HP")?;
        self.apply_direct_heal(i, i, max * ratio)
    }

    pub(super) fn quercus_hit(&mut self, i: usize, j: usize) -> Result<()> {
        let sk = self.units[i]
            .skill
            .as_ref()
            .ok_or("missing Quercus skill")?;
        if sk["id"] != "skchr_quercu_2" {
            return Err("unmapped SP gift".into());
        }
        let sp = sk["bb"]["sp"].as_f64().ok_or("missing Quercus SP")?;
        self.gain_sp(j, sp, "quercu", false)
    }

    pub(super) fn physical_dodge(&mut self, j: usize, red: bool) -> Result<()> {
        let id = self.units[j].id;
        let [x, y] = self.units[j].position;
        let mut info = json!({"id":id});
        if red {
            info["num"] = json!("m");
        }
        self.event(json!([
            "fx",
            "dodge",
            super::js_round(x * 100.) / 100.,
            super::js_round(y * 100.) / 100.,
            info
        ]));
        for n in 0..self.hooks.get("dodge").map_or(0, Vec::len) {
            let hook = &self.hooks["dodge"][n];
            let Rule::Unknown { symbol } = &hook.rule else {
                return Err("unmapped dodge subscriber".into());
            };
            if hook.once
                || hook.owner.is_none()
                || !matches!(symbol.as_str(), JACKIE_SPEED | JACKIE_COUNTER)
            {
                return Err(format!("unmapped dodge callback {symbol}"));
            }
            if hook.owner != Some(id) {
                continue;
            }
            if !self.units[j]
                .skill
                .as_ref()
                .is_some_and(|s| s["id"] == "skchr_jaksel_1")
            {
                return Err("unmapped Jackie counter window".into());
            }
            if symbol == JACKIE_COUNTER {
                continue;
            }
            let t = &self.operator_captures(j)?["talent"];
            let aspd = t["charge_atk_speed_on_evade.attack_speed"]
                .as_f64()
                .unwrap_or(0.);
            let duration = t["charge_atk_speed_on_evade.duration"]
                .as_f64()
                .unwrap_or(0.);
            if aspd > 0. && duration > 0. {
                let key = "jaksel:evadeAspd";
                self.replace(j, key, duration, None, json!({"aspd":aspd}))?;
                let buff = self.units[j]
                    .buffs
                    .iter_mut()
                    .find(|b| b.key == key)
                    .unwrap();
                buff.details.as_mut().ok_or("missing dodge speed details")?["tags"] =
                    json!(["talent"]);
            }
        }
        Ok(())
    }

    fn chestnut_amounts(&mut self, i: usize, j: usize) -> Result<(f64, f64, f64)> {
        let t = &self.operator_captures(i)?["talent"];
        self.units[j].read_stats()?;
        let u = &self.units[j];
        let fly = u.flag("levitate") || (!u.flag("groundbind") && (u.act().fly || u.flag("float")));
        let scale = if fly {
            1.
        } else {
            t["ep_heal_scale"].as_f64().unwrap_or(1.)
        };
        let atk = self.units[i].attack()?;
        let ratio = self.units[i].extras.as_ref().unwrap()["combat"]["heal"]["elementHealRatio"]
            .as_f64()
            .ok_or("missing Chestnut element recovery ratio")?;
        Ok((atk, atk * ratio, scale))
    }

    pub(super) fn chestnut_heal(&mut self, i: usize, j: usize) -> Result<()> {
        if self.units[i].extras.as_ref().unwrap()["memory"]["chnutDirect"] != true {
            let (_, base, scale) = self.chestnut_amounts(i, j)?;
            let extra = base * scale - base;
            if extra > 0. {
                self.heal_element(j, extra)?;
            }
        }
        Ok(())
    }

    pub(super) fn chestnut_start(&mut self, i: usize, sk: &SkillState) -> Result<()> {
        let mut patients = self.allies_in_grid(i)?;
        if patients.len() > 1 {
            patients.retain(|&j| j != i);
        }
        let mut best = None;
        for j in patients {
            self.units[j].read_stats()?;
            let u = &self.units[j];
            let ratio = u.hp / u.cached_max.ok_or("missing patient max HP")?;
            if best.is_none_or(|(_, v)| ratio < v) {
                best = Some((j, ratio));
            }
        }
        let Some((j, _)) = best else { return Ok(()) };
        let (atk, base, scale) = self.chestnut_amounts(i, j)?;
        self.units[i].extras.as_mut().unwrap()["memory"]["chnutDirect"] = json!(true);
        self.apply_direct_heal(i, j, atk)?;
        self.heal_element(
            j,
            base * sk["bb"]["trait_scale"].as_f64().unwrap_or(1.) * scale,
        )?;
        self.units[i].extras.as_mut().unwrap()["memory"]["chnutDirect"] = json!(false);
        Ok(())
    }

    pub(super) fn mousse_debuff(&mut self, i: usize, j: usize) -> Result<()> {
        if !self.units[j].alive {
            return Ok(());
        }
        let bb = &self.units[i].skill.as_ref().ok_or("missing Mousse skill")?["bb"];
        let cut = bb["frncat_s_1[debuff].atk"].as_f64().unwrap_or(0.);
        let duration = bb["frncat_s_1[debuff].duration"].as_f64().unwrap_or(0.);
        if cut != 0. && duration > 0. {
            self.replace(
                j,
                "frncat:s1",
                duration,
                Some(self.units[i].id),
                json!({"atkPct":cut}),
            )?;
            let buff = self.units[j]
                .buffs
                .iter_mut()
                .find(|b| b.key == "frncat:s1")
                .unwrap();
            buff.details
                .as_mut()
                .ok_or("missing Mousse debuff details")?["tags"] = json!(["skill"]);
        }
        Ok(())
    }

    pub(super) fn frostleaf_hit(&mut self, i: usize, j: usize) -> Result<()> {
        if !self.units[j].alive {
            return Ok(());
        }
        let bb = &self.units[i]
            .skill
            .as_ref()
            .ok_or("missing Frostleaf skill")?["bb"];
        let duration = bb["debuff"].as_f64().unwrap_or(0.);
        let slow = bb["move_speed"].as_f64().unwrap_or(0.).abs();
        let prob = bb["prob"].as_f64().unwrap_or(0.);
        if duration > 0. {
            if slow > 0. {
                self.enemy_status_with_value(
                    Some(i),
                    j,
                    "slow",
                    duration,
                    false,
                    StatusPayload::Strength(slow),
                )?;
            }
            if self.draw() < prob {
                self.enemy_status(Some(i), j, "bind", duration, false)?;
            }
        }
        Ok(())
    }
}
