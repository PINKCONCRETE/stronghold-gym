use super::flight::{NormalHit, number};
use super::{Field, Result};
use serde_json::{Value, json};

pub(super) const LORD_DAMAGE: &str =
    "bbe98f35f7a367b613f201b3c02067cdc2231a558e3991dd34e88b482e0a6900";
impl Field {
    pub(super) fn lord_damage_scale(&self, i: usize, j: usize) -> Result<f64> {
        let u = &self.units[i];
        let t = &self.units[j];
        if t.act().blocked_by == Some(u.id) {
            return Ok(1.0);
        }
        let [r, c] = u.tile;
        let (dr, dc) = match u.extras.as_ref().unwrap()["dir"].as_str() {
            // Battle coordinates grow upward, as in base_range and dirVec.
            Some("UP") => (1, 0),
            Some("DOWN") => (-1, 0),
            Some("LEFT") => (0, -1),
            Some("RIGHT") => (0, 1),
            other => return Err(format!("unknown lord facing {other:?}")),
        };
        let keys = [[r, c], [r + dr, c + dc]].map(|[row, col]| {
            if (0..19).contains(&row) && (0..21).contains(&col) {
                row * 21 + col
            } else {
                -1
            }
        });
        Ok(if t.body_overlaps(&self.spawn_config.defs, &keys)? {
            1.0
        } else {
            u.extras.as_ref().unwrap()["combat"]["rangedScale"]
                .as_f64()
                .unwrap_or(0.8)
        })
    }

    fn chain_impact(&mut self, i: usize, target: usize, profile: &Value, raw: f64) -> Result<()> {
        let chain = profile["chain"]
            .as_object()
            .ok_or("invalid chain configuration")?;
        let number =
            |k: &str, default: f64| chain.get(k).and_then(Value::as_f64).unwrap_or(default);
        let count = number("count", 3.0);
        let count = if count == 0.0 { 3.0 } else { count.max(1.0) };
        let radius = number("radius", 1.7);
        let radius = if radius == 0.0 { 1.7 } else { radius };
        let slow = number("sluggish", 0.0);
        let mut previous = target;
        let mut hit = vec![target];
        let mut k = 1;
        while (k as f64) < count {
            let [x, y] = self.units[previous].position;
            let mut best = None;
            let mut dist = f64::INFINITY;
            for n in 0..self.enemies.len() {
                let j = self.index[&self.enemies[n]];
                let e = &mut self.units[j];
                if !e.alive || e.hidden || hit.contains(&j) {
                    continue;
                }
                let [px, py] = e.position;
                let d2 = (px - x) * (px - x) + (py - y) * (py - y);
                if e.has_body_rect {
                    if super::selection::BodyRect::from_unit(e, &self.spawn_config.defs)?
                        .distance([x, y])
                        > radius + super::EPS
                    {
                        continue;
                    }
                } else if d2 > radius * radius + super::EPS {
                    continue;
                }
                if !e.selectable(profile)? {
                    continue;
                }
                let d = d2.sqrt();
                let seq = e.spawn_seq;
                if d < dist - super::EPS
                    || ((d - dist).abs() <= super::EPS
                        && best.is_some_and(|b: usize| seq < self.units[b].spawn_seq))
                {
                    best = Some(j);
                    dist = d;
                }
            }
            let Some(j) = best else {
                break;
            };
            hit.push(j);
            self.event(json!([
                "atk",
                self.units[previous].id,
                self.units[j].id,
                "chain"
            ]));
            let damage = raw * super::healing::chain_falloff(1.0 - number("falloff", 0.15), k);
            self.direct_hit(
                i,
                j,
                profile["dmgType"]
                    .as_str()
                    .ok_or("missing chain damage type")?,
                damage,
            )?;
            if slow > 0.0 && self.units[j].alive {
                self.enemy_status(Some(i), j, "sluggish", slow, false)?;
            }
            previous = j;
            k += 1;
        }
        if slow > 0.0 && self.units[target].alive {
            self.enemy_status(Some(i), target, "sluggish", slow, false)?;
        }
        Ok(())
    }

    pub(super) fn foes_in_center_radius(
        &mut self,
        center: [f64; 2],
        radius: f64,
    ) -> Result<Vec<usize>> {
        self.foes_in_radius(center, radius, true)
    }

    pub(super) fn foes_in_radius(
        &mut self,
        center: [f64; 2],
        radius: f64,
        center_only: bool,
    ) -> Result<Vec<usize>> {
        let r2 = radius * radius + 1e-9;
        // foesInRadius snapshots living/visible enemies and evaluates their stats before the first hit.
        let mut victims = Vec::new();
        for &id in &self.enemies {
            let j = self.index[&id];
            let u = &mut self.units[j];
            let dx = u.position[0] - center[0];
            let dy = u.position[1] - center[1];
            if !u.alive || u.hidden {
                continue;
            }
            if u.has_body_rect && !center_only {
                if super::selection::BodyRect::from_unit(u, &self.spawn_config.defs)?
                    .distance(center)
                    > radius + super::EPS
                {
                    continue;
                }
            } else if dx * dx + dy * dy > r2 {
                continue;
            }
            u.read_stats()?;
            if !u.flag("untargetable") && !u.stealthed() {
                victims.push(j);
            }
        }
        Ok(victims)
    }

    fn projectile_splash(
        &mut self,
        source: usize,
        main: Option<usize>,
        center: [f64; 2],
        prof: &Value,
        raw: f64,
    ) -> Result<()> {
        let radius = number(prof, "splashRadius")?;
        for j in self.foes_in_center_radius(center, radius)? {
            if Some(j) == main {
                continue;
            }
            let u = &mut self.units[j];
            u.read_stats()?;
            let fly =
                u.flag("levitate") || (!u.flag("groundbind") && (u.act().fly || u.flag("float")));
            if u.flag("untargetable")
                || (fly && (prof["groundOnly"] == true || prof["canHitFly"] != true))
            {
                continue;
            }
            self.hit_damage(
                source,
                j,
                prof["dmgType"].as_str().unwrap(),
                raw * prof["splashScale"].as_f64().unwrap_or(1.),
                super::strike::HitOrigin::Splash,
                &mut |_, _, _| Ok(()),
            )?;
        }
        Ok(())
    }

    pub(super) fn normal_impact(&mut self, hit: NormalHit<'_>) -> Result<()> {
        let NormalHit {
            id,
            source: i,
            target,
            profile: prof,
            energy,
            skill,
            melee,
            center,
        } = hit;
        // Validate frozen impact data even for a projectile imported mid-flight.
        let lord = prof["dmgMul"]["$callback"] == LORD_DAMAGE;
        let lappland = skill && prof["dmgMul"]["$callback"] == super::tier_one::LAPPLAND_DAMAGE;
        let swallow = prof["dmgMul"]["$callback"] == super::tier_one::SWALLOW_CRIT
            && self.has_operator_captures(i);
        let fastshot = (prof["dmgMul"]["$callback"] == super::tier_one::FASTSHOT || swallow)
            && prof["flyScale"].as_f64() == Some(1.);
        let frostleaf = prof["skillOnHit"]["$callback"] == super::tier_one::FROSTLEAF_HIT;
        let spread = prof["dmgMul"]["$callback"] == super::tier_one::AOSTA_FRONT
            && self.has_operator_captures(i);
        let bind = spread && skill && prof["skillOnHit"]["$callback"] == super::tier_one::AOSTA_HIT;
        let hits = prof["hits"].as_u64().unwrap_or(0);
        let indigo =
            prof.as_object().is_some_and(super::indigo::profile) && self.has_operator_captures(i);
        let pack = prof["dmgMul"]["$callback"] == super::reinforcements::PACK_DAMAGE;
        let bombarder = prof.as_object().is_some_and(super::bombarder::profile)
            && self.has_operator_captures(i);
        let hunter = prof["dmgMul"]["$callback"]
            == "c550438fbac32246e66740e29c0a81ee42cb86731242e2039a183ce9c959b85c"
            && prof["afterAttack"]["$callback"]
                == "e2cbcd51f8d1060bd4c42512e68200f6897eba22fc1cac7ee498fe2f8723203f"
            && prof["canAttack"]["$callback"]
                == "a55e7d32b4ca3bf47acea30f2a2785d2db01d39aba7ab1fa14919e9749426c3a";
        if !matches!(prof["dmgType"].as_str(), Some("phys" | "arts"))
            || (energy > 0 && (!indigo || prof["storeMax"].as_u64().is_none_or(|n| energy > n)))
            || prof["attack"] != "ranged"
            || skill != (prof["isSkill"] == true)
            || (skill && !self.has_operator_captures(i))
            || !(hits == 1 || (skill && fastshot && (2..=100).contains(&hits)))
            || prof.as_object().is_none_or(|o| {
                o.keys().any(|k| {
                    if (pack && matches!(k.as_str(), "dmgMul" | "reinforceScale"))
                        || (bombarder && super::bombarder::profile_key(k))
                        || (indigo && super::indigo::profile_key(k))
                        || ((lord || lappland) && matches!(k.as_str(), "dmgMul" | "rangedScale"))
                        || (fastshot && matches!(k.as_str(), "dmgMul" | "flyScale"))
                        || (spread && matches!(k.as_str(), "dmgMul" | "frontGrid" | "frontScale"))
                        || (bind && k == "skillOnHit")
                        || (frostleaf && k == "skillOnHit")
                        || (skill && k == "isSkill")
                    {
                        return false;
                    }
                    if hunter
                        && matches!(
                            k.as_str(),
                            "dmgMul" | "afterAttack" | "canAttack" | "ammoMax" | "ammoScale"
                        )
                    {
                        return false;
                    }
                    !matches!(
                        k.as_str(),
                        "sub"
                            | "attack"
                            | "dmgType"
                            | "projectile"
                            | "canHitFly"
                            | "maxTargets"
                            | "hitAllBlocked"
                            | "allInRange"
                            | "splashRadius"
                            | "splashScale"
                            | "splashOthersOnly"
                            | "groundOnly"
                            | "hits"
                            | "chain"
                            | "heal"
                            | "priority"
                            | "noAttack"
                            | "noAttackUnlessSkill"
                            | "noHeal"
                            | "blockFly"
                            | "tb"
                            | "attackRangeRadius"
                            | "atkScale"
                            | "install"
                            | "funnel"
                            | "funnelMul"
                            | "onHitStatus"
                    )
                })
            })
        {
            return Err(format!("unmapped projectile {} impact profile", id));
        }
        let raw = self.units[i].attack()?
            * (prof["atkScale"].as_f64().unwrap_or(1.0) * self.units[i].mul("atkScaleMul")?);
        if prof["splashRadius"].as_f64().is_some_and(|r| r > 0.0) {
            if !prof["funnelMul"].is_null()
                || !prof["dmgMul"].is_null()
                || !prof["onHitStatus"].is_null()
                || melee
            {
                return Err("conditional or modified splash hit".into());
            }
            let mut center = center?;
            let ty = prof["dmgType"].as_str().unwrap();
            if let Some(j) = target {
                self.projectile_hit(i, j, ty, raw, skill)?;
                center = self.units[j].position;
            }
            self.projectile_splash(i, target, center, prof, raw)?;
            if bombarder {
                self.schedule_after(
                    None,
                    0.3,
                    super::Rule::Aftershock {
                        source: self.units[i].id,
                        center,
                    },
                )?;
            }
            if self.units[i].skill_active
                && self.units[i]
                    .skill
                    .as_ref()
                    .is_some_and(|s| !s["onHit"].is_null())
            {
                return Err("active skill impact callback".into());
            }
            return Ok(());
        }
        let Some(j) = target else {
            // Arrivals are collected before any of them deal damage. If an
            // earlier shot killed this target in the same tick, resolveHit
            // sees null. No body or attached funnel attack runs in that case.
            // A chain also needs a live main target before the first jump.
            if self.units[i].skill_active
                && self.units[i].skill.as_ref().is_some_and(|s| {
                    !s["onHit"].is_null() && s["onHit"] != super::tier_one::QUERCUS_HIT
                })
            {
                return Err("impact on lost target with callback".into());
            }
            return Ok(());
        };
        if prof["funnelMul"]["$callback"] == super::drones::SINGLE_RAMP {
            let mult = self.single_funnel_scale(i, j, prof)?;
            self.projectile_hit(i, j, "arts", raw, skill)?;
            if self.units[j].alive {
                self.hit_damage(
                    i,
                    j,
                    "arts",
                    raw * mult,
                    super::strike::HitOrigin::Addition,
                    &mut |_, _, _| Ok(()),
                )?;
            }
        } else if !prof["funnelMul"].is_null() {
            if prof["funnelMul"]["$callback"]
                != "1513b9593eea3b8bb4ad20d1cf97b82a5f374ed09683ff4f3ebe170494d4d41c"
            {
                return Err("unmapped funnel ramp".into());
            }
            let target = self.units[j].id;
            let e = self.units[i].extras.as_mut().unwrap();
            let f = &e["combat"]["funnel"];
            let init = number(f, "init")?;
            let delta = number(f, "delta")?;
            let max = number(f, "max")?;
            let ramp = &mut e["trait"]["funnelMap"];
            if ramp.is_null() {
                *ramp = json!({"$map":[]})
            }
            let rows = ramp["$map"]
                .as_array_mut()
                .ok_or("invalid funnel ramp state")?;
            let mult = if let Some(r) = rows.iter_mut().find(|r| r[0] == target) {
                let last = number(&r[1], "s")?;
                if r[1]["t"].as_f64() == Some(self.time) {
                    last
                } else {
                    let v = (last + delta).min(max);
                    r[1] = json!({"t":self.time,"s":v});
                    v
                }
            } else {
                rows.push(json!([target,{"s":init,"t":self.time}]));
                init
            };
            self.direct_hit(i, j, "arts", raw)?;
            self.direct_hit_observed(i, j, "arts", raw * mult, false, &mut |_, _, _| Ok(()))?;
        } else {
            let mult = if hunter {
                self.units[i].extras.as_ref().unwrap()["combat"]["ammoScale"]
                    .as_f64()
                    .unwrap_or(1.2)
            } else if spread {
                let keys = super::skill_windows::base_range(
                    &self.units[i],
                    &json!({"grid":prof["frontGrid"],"extraKeys":[]}),
                    0,
                )?;
                if self.units[j].body_overlaps(&self.spawn_config.defs, &keys)? {
                    prof["frontScale"]
                        .as_f64()
                        .ok_or("missing front attack scale")?
                } else {
                    1.
                }
            } else if lord {
                self.lord_damage_scale(i, j)?
            } else if pack {
                self.pack_damage_scale(i, j)
            } else if swallow {
                // Roll once at impact. Both hits of S2 share the multiplier.
                self.swallow_scale(i)?
            } else {
                1.0
            };
            for _ in 0..hits + energy {
                if !self.units[j].alive {
                    break;
                }
                self.projectile_hit(i, j, prof["dmgType"].as_str().unwrap(), raw * mult, skill)?;
            }
            if frostleaf {
                self.frostleaf_hit(i, j)?;
            }
            if bind && self.units[j].alive {
                let dur=self.units[i].skill.as_ref().ok_or("missing bind skill")?["bb"]["attack@frozen_duration"]
                    .as_f64().ok_or("missing Aosta bind duration")?;
                self.enemy_status(Some(i), j, "bind", dur, false)?;
            }
            if indigo {
                self.indigo_after_hit(i, j)?;
            }
        }
        if !prof["chain"].is_null() {
            self.chain_impact(i, j, prof, raw)?;
        }
        if self.units[j].alive
            && let Some(status) = prof["onHitStatus"].as_object()
        {
            let key = status
                .get("key")
                .and_then(Value::as_str)
                .ok_or("missing impact status")?;
            let duration = status
                .get("duration")
                .and_then(Value::as_f64)
                .ok_or("missing status duration")?;
            if status.get("value").is_some_and(|v| !v.is_null()) {
                return Err("valued impact status".into());
            }
            self.enemy_status(Some(i), j, key, duration, false)?;
        }
        if self.units[i].skill_active
            && let Some(sk) = self.units[i].skill.as_ref()
        {
            if sk["onHit"] == super::tier_one::QUERCUS_HIT {
                self.quercus_hit(i, j)?;
            } else if !sk["onHit"].is_null() {
                return Err("active skill impact callback".into());
            }
        }
        Ok(())
    }

    fn projectile_hit(
        &mut self,
        i: usize,
        j: usize,
        ty: &str,
        raw: f64,
        skill: bool,
    ) -> Result<()> {
        use super::strike::HitOrigin;
        let origin = if skill {
            HitOrigin::SkillAttack
        } else {
            HitOrigin::Normal
        };
        self.hit_damage(i, j, ty, raw, origin, &mut |_, _, _| Ok(()))
    }
}
