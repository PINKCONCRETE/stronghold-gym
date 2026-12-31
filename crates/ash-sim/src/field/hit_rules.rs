//! Registrations dispatched by the frozen post-damage event.
use super::{EntityId, Field, Result};
use serde_json::{Value, json};

pub(super) const BLUE_POISON: &str =
    "7f1fa6ab18061c7502eaca156f7b8e4946750244f2e41e4d5f08fdc4fb5dbe97";

pub(super) const DRIZZLE: &str = "defb1584460cd83e38d9626c49832fbf7f66134e3c68e9d631c4e107c9a17ba1";

impl Field {
    // Each caster owns a separate DoT. A refresh extends its remaining
    // lifetime but does not postpone the already scheduled next pulse.
    pub(super) fn blue_poison(
        &mut self,
        i: usize,
        j: usize,
        duration: f64,
        damage: f64,
    ) -> Result<()> {
        let source = self.units[i].id;
        let key = format!("bluep:poison:{source}");
        if let Some(b) = self.units[j].buffs.iter_mut().find(|b| b.key == key) {
            if b.on_tick.as_deref() != Some(BLUE_POISON) || b.source != Some(source) {
                return Err("unverified poison refresh".into());
            }
            self.next_buff_seq = self
                .next_buff_seq
                .checked_add(1)
                .ok_or("buff sequence overflow")?;
            b.time_left = b.time_left.map(|t| t.max(duration));
            b.duration = b.duration.map(|t| t.max(duration));
            self.units[j].invalidate_stats();
            return Ok(());
        }
        self.replace(j, &key, duration, Some(source), Value::Null)?;
        let b = self.units[j]
            .buffs
            .iter_mut()
            .find(|b| b.key == key)
            .ok_or("missing poison effect")?;
        let mut details = super::buff_list::BuffDetails::extended();
        details["tags"] = json!(["talent", "dot"]);
        b.details = Some(details);
        b.data = Some(json!({"dmg":damage}));
        b.interval = 1.;
        b.on_tick = Some(BLUE_POISON.into());
        Ok(())
    }

    pub(super) fn add_command_shield(&mut self, i: usize, key: &str) -> Result<()> {
        let previous = self.units[i].buffs.iter().find(|b| b.key == key);
        let hits = previous
            .and_then(|b| b.details.as_ref())
            .and_then(|d| d["shieldHits"].as_f64())
            .unwrap_or(0.);
        if hits >= 1. {
            return Ok(());
        }
        let fresh = previous.is_none();
        self.indefinite_buff(i, key, Value::Null, false)?;
        let shield = self.units[i]
            .buffs
            .iter_mut()
            .find(|b| b.key == key)
            .unwrap();
        shield.visible = true;
        shield
            .details
            .as_mut()
            .ok_or("missing hit shield metadata")?["shieldHits"] = json!(hits + 1.);
        if fresh {
            self.event(json!(["status", self.units[i].id, key, 1]));
        }
        Ok(())
    }

    pub(super) fn apply_after_hit(
        &mut self,
        owner: Option<EntityId>,
        i: usize,
        j: usize,
        super::strike::DamageKind { ty, origin }: super::strike::DamageKind<'_>,
        e: &Value,
        observe: &mut impl FnMut(&str, Option<u64>, &Self) -> Result<()>,
    ) -> Result<()> {
        let ordinary = origin.is_ordinary();
        let periodic = origin == super::strike::HitOrigin::Periodic;
        let addition = matches!(
            origin,
            super::strike::HitOrigin::Addition | super::strike::HitOrigin::Mark(_)
        );
        let src = self.units[i].id;
        let enemy = self.units[j].side == "enemy" && self.units[j].alive;
        match e["name"].as_str() {
            Some("yan_rider" | "kaz_rider") => {
                if !enemy || addition {
                    return Ok(());
                }
                let pid = e["pid"].as_str().ok_or("missing rider player")?;
                let bond = e["bond"].as_str().ok_or("missing rider bond")?;
                let p = self
                    .players
                    .iter()
                    .find(|p| p.id == pid)
                    .ok_or("missing rider owner")?;
                let bonds = &p.counters.as_ref().ok_or("missing rider bonds")?["bonds"];
                let st = &bonds[bond];
                let bb = &e["bb"];
                let yan = e["name"] == "yan_rider";
                if yan {
                    if periodic
                        || !e["members"]
                            .as_array()
                            .is_some_and(|xs| xs.iter().any(|u| *u == src))
                        || matches!(ty, "element" | "elemental")
                    {
                        return Ok(());
                    }
                    let need = bb["power_bond_char_cnt"].as_f64().unwrap_or(0.);
                    let tier = e["thresholds"]
                        .as_array()
                        .and_then(|xs| xs.iter().position(|v| v.as_f64() == Some(need)));
                    if st["active"] != true
                        || (if need <= 0. {
                            e["version"] == true
                        } else {
                            st["count"].as_f64().unwrap_or(0.) < need
                                && tier.is_none_or(|n| {
                                    st["tier"].as_f64().unwrap_or(1.).max(1.) < (n + 1) as f64
                                })
                        })
                    {
                        return Ok(());
                    }
                } else {
                    let s = &self.units[i];
                    if s.owner.as_deref() != Some(pid)
                        || !(s.has_deploy_bond(bond)
                            || (e["core"] == true
                                && s.has_deploy_bond("maniShip")
                                && bonds["maniShip"]["active"] == true))
                    {
                        return Ok(());
                    }
                    if !self.lifecycle.as_ref().unwrap()["kazWindows"][pid][src.to_string()]
                        .as_f64()
                        .is_some_and(|t| self.time <= t + super::EPS)
                    {
                        return Ok(());
                    }
                }
                if !ordinary
                    && !periodic
                    && !matches!(
                        origin,
                        super::strike::HitOrigin::Reflection
                            | super::strike::HitOrigin::Precomputed
                            | super::strike::HitOrigin::Element
                    )
                {
                    return Err(format!("{bond} requires damage tags"));
                }
                let layers = if e["noStack"] == true {
                    0.
                } else {
                    st["layers"].as_f64().unwrap_or(0.).max(0.)
                        + self.lifecycle.as_ref().unwrap()["layerState"]["temporary"][pid][bond]
                            .as_f64()
                            .unwrap_or(0.)
                };
                let mut scale = bb["ex_atk_scale_base"].as_f64().unwrap_or(0.)
                    + bb["ex_atk_scale_per_stack"].as_f64().unwrap_or(0.) * layers;
                if let Some(cap) = bb["ex_atk_scale_max"].as_f64().filter(|v| *v != 0.) {
                    scale = scale.min(cap);
                }
                if !yan {
                    scale = scale.abs();
                }
                if scale <= 0. {
                    return Ok(());
                }
                self.units[i].read_stats()?;
                let amount = self.units[i].attack()? * scale;
                if yan {
                    let options = ["neural", "erosion", "burn", "apoptosis", "anger"];
                    let el = options[(self.draw() * options.len() as f64).floor() as usize];
                    self.element_hit(i, j, el, amount)?;
                } else if periodic || matches!(ty, "element" | "elemental") {
                    self.schedule_once(
                        src,
                        0.,
                        super::Rule::DeferredRider {
                            target: self.units[j].id,
                            damage: "true".into(),
                            amount,
                        },
                    )?;
                } else {
                    self.hit_damage(
                        i,
                        j,
                        "true",
                        amount,
                        super::strike::HitOrigin::Addition,
                        observe,
                    )?;
                }
            }
            Some("defibrillate") => {
                if owner != Some(self.units[j].id)
                    || !self.units[j].active()
                    || self.units[j].removed
                {
                    return Ok(());
                }
                for (charge, trigger, duration, heal, lock) in [
                    ("undeadA", "trig", "durA", "healA", "lockA"),
                    ("undeadB", "trigB", "durB", "healB", "lockB"),
                ] {
                    self.units[j].read_stats()?;
                    let max = self.units[j]
                        .cached_max
                        .ok_or("missing defibrillator max HP")?;
                    let st = &self.units[j].extras.as_ref().unwrap()["memory"]["huangDefib"];
                    if st[charge] != true
                        || (charge == "undeadB" && st["undeadA"] == true)
                        || self.units[j].hp / max
                            > e[trigger].as_f64().ok_or("missing defibrillator trigger")?
                                + super::EPS
                    {
                        continue;
                    }
                    let do_heal =
                        charge == "undeadA" || !st["lockA"].as_f64().is_some_and(|t| self.time < t);
                    let st = &mut self.units[j].extras.as_mut().unwrap()["memory"]["huangDefib"];
                    st[charge] = json!(false);
                    st[lock] = json!(
                        self.time
                            + e[duration]
                                .as_f64()
                                .ok_or("missing defibrillator duration")?
                    );
                    if do_heal {
                        self.apply_direct_heal(
                            j,
                            j,
                            max * e[heal].as_f64().ok_or("missing defibrillator heal")?,
                        )?;
                    }
                    let u = &self.units[j];
                    self.event(json!(["fx","heal",super::js_round(u.position[0]*100.)/100.,super::js_round(u.position[1]*100.)/100.,{"id":u.id}]));
                }
            }
            Some("outgoing") => {
                let enabled = match e["symbol"].as_str() {
                    Some("a39016c1caa016fece4eb88c501d5ef8a48423ce153ebdae0c30e3b5b9ac9f59") => {
                        self.units[i].skill_active
                    }
                    Some("13da8aed382a08014fd2eba60f5169e91c9070b6437c9884e8c4938a974bb30c") => {
                        ty != "element"
                            && (!ordinary
                                || self.units[j]
                                    .buffs
                                    .iter()
                                    .any(|buff| buff.key == "apoptosisBurst"))
                    }
                    _ => return Err("unknown outgoing damage predicate".into()),
                };
                if owner == Some(src) && !addition && enemy && enabled {
                    return Err(format!(
                        "active damage listener on {}: {}",
                        src, e["symbol"]
                    ));
                }
            }
            Some("texas_drizzle") => {
                if owner == Some(src) && ordinary && enemy && self.units[i].skill_active {
                    self.enemy_status(
                        Some(i),
                        j,
                        "silence",
                        e["silence"].as_f64().ok_or("missing drizzle silence")?,
                        true,
                    )?;
                    let key = format!("texas2:drizzleDot:{src}");
                    let duration = e["duration"].as_f64().ok_or("missing drizzle duration")? + 1e-6;
                    let interval = e["interval"].as_f64().ok_or("missing drizzle interval")?;
                    if let Some(b) = self.units[j].buffs.iter_mut().find(|b| b.key == key) {
                        self.next_buff_seq = self
                            .next_buff_seq
                            .checked_add(1)
                            .ok_or("buff sequence overflow")?;
                        b.time_left = b.time_left.map(|v| v.max(duration));
                        b.duration = b.duration.map(|v| v.max(duration));
                        self.units[j].invalidate_stats();
                    } else {
                        self.replace(j, &key, duration, Some(src), serde_json::Value::Null)?;
                        let b = self.units[j]
                            .buffs
                            .iter_mut()
                            .find(|b| b.key == key)
                            .unwrap();
                        *b.details.as_mut().ok_or("missing drizzle metadata")? =
                            super::buff_list::BuffDetails::extended();
                        b.on_tick = Some(super::hit_rules::DRIZZLE.into());
                        b.interval = interval;
                    }
                }
            }
            Some("demetr_idle") => {
                if owner == Some(src)
                    && self.units[j].side == "enemy"
                    && self.units[i].extras.as_ref().unwrap()["memory"]["demetrS3"].is_object()
                {
                    self.units[i].extras.as_mut().unwrap()["memory"]["demetrS3"]["next"] =
                        json!(self.time + e["idle"].as_f64().ok_or("missing Demetre idle time")?);
                }
            }
            Some("vigil_bonus" | "wolf_bonus") => {
                if !ordinary || !enemy {
                    return Ok(());
                }
                let o = self.lookup(owner.ok_or("missing wolf listener owner")?)?;
                let (v, w) = if e["name"] == "vigil_bonus" {
                    let Some(w) = self.live_pack(o)? else {
                        return Ok(());
                    };
                    (o, w)
                } else {
                    let Some(id) = self.units[o].extras.as_ref().unwrap()["ownerUnit"].as_u64()
                    else {
                        return Ok(());
                    };
                    if e["managed"] == true || !self.units[o].alive {
                        return Ok(());
                    }
                    (self.lookup(id as u32)?, o)
                };
                if (i == v || i == w)
                    && self.units[j].act().blocked_by == Some(self.units[w].id)
                    && self.units[v]
                        .skill
                        .as_ref()
                        .is_some_and(|s| s["active"] == true)
                {
                    let scale = e["scale"].as_f64().ok_or("missing wolf arts factor")?;
                    if scale > 0. {
                        self.units[v].read_stats()?;
                        let raw = self.units[v].attack()? * scale;
                        self.direct_hit_observed(i, j, "arts", raw, false, observe)?;
                    }
                }
            }
            Some("bond_outgoing") => {
                if let Some(fs) = e["sources"].get(src.to_string()).and_then(Value::as_array)
                    && !fs.is_empty()
                {
                    for f in fs {
                        if f != "1cbe66299458a1dc6ea8ef84b251f4b43173bfaf27535bd0799314857442239a" {
                            return Err(format!("bond damaged delegate for {src}: {f}"));
                        }
                        if !enemy
                            || periodic
                            || matches!(ty, "element" | "elemental")
                            || addition
                            || origin == super::strike::HitOrigin::Splash
                        {
                            continue;
                        }
                        if !ordinary {
                            return Err("Siracusa hit needs damage tags and splash identity".into());
                        }
                        let pid = self.units[i]
                            .owner
                            .clone()
                            .ok_or("missing Siracusa player")?;
                        let data = &self.lifecycle.as_ref().unwrap()["siracusa"][&pid];
                        let c = data["c"].as_f64().ok_or("missing Siracusa PRD constant")?;
                        let end = data["end"].as_f64().ok_or("missing stealth grace period")?;
                        let n = data["n"]
                            .as_u64()
                            .ok_or("missing Siracusa counter")?
                            .checked_add(1)
                            .ok_or("Siracusa counter overflow")?;
                        let bb = data["bb"].clone();
                        self.units[i].read_stats()?;
                        let last =
                            &self.units[i].extras.as_ref().unwrap()["memory"]["siraStealthEnd"];
                        if !self.units[i].flag("stealth")
                            && !last
                                .as_f64()
                                .is_some_and(|until| self.time <= until + end + super::EPS)
                        {
                            continue;
                        }
                        let fires = self.draw() < (c * n as f64).min(1.);
                        self.lifecycle.as_mut().unwrap()["siracusa"][&pid]["n"] =
                            json!(if fires { 0 } else { n });
                        if fires {
                            let layer = self
                                .hooks
                                .get("deploy")
                                .and_then(|hs| {
                                    hs.iter().find_map(|h| match &h.rule {
                                        super::Rule::DeployBond(
                                            super::deploy_bonds::DeployBond::Siracusa {
                                                layers,
                                                members,
                                                ..
                                            },
                                        ) if members.contains(&src) => Some(layers),
                                        _ => None,
                                    })
                                })
                                .ok_or("missing Siracusa layers")?;
                            let damage = bb["base_damage"].as_f64().unwrap_or(0.)
                                + bb["damage_per_stack"].as_f64().unwrap_or(0.)
                                    * self.deploy_bond_layers(layer, "siracusaShip")?;
                            let target = &self.units[j];
                            self.event(json!(["fx","bondProc",super::js_round(target.position[0]*100.)/100.,super::js_round(target.position[1]*100.)/100.,{"id":target.id,"src":"bond:siracusaShip","key":"assassin","from":src,"amount":damage}]));
                            if damage > 0. {
                                self.hit_damage(
                                    i,
                                    j,
                                    "true",
                                    damage,
                                    super::strike::HitOrigin::Addition,
                                    observe,
                                )?;
                            }
                            let fear = bb["fear"].as_f64().unwrap_or(0.);
                            if self.units[j].alive && fear > 0. {
                                self.enemy_status(Some(i), j, "fear", fear, false)?;
                            }
                        }
                    }
                }
            }
            Some("arcane_res") => {
                if enemy && !matches!(ty, "element" | "elemental") {
                    self.apply_arcane_res(j, e)?;
                }
            }
            Some("bond_damage") => {
                let p = &e["players"];
                let t = &self.units[j];
                let mut pid = t.owner.as_deref().unwrap_or("");
                if t.side == "ally"
                    && t.kind == "op"
                    && p[pid]["steady"].as_f64().unwrap_or(0.) >= 2.
                {
                    return Err("steadfast retaliation and attributed sourceless damage".into());
                }
                if !enemy || self.units[i].kind != "op" || addition {
                    return Ok(());
                }
                pid = self.units[i].owner.as_deref().unwrap_or("");
                let player = &p[pid];
                let bb = &player["bb"];
                if !player["members"]
                    .as_array()
                    .is_some_and(|a| a.iter().any(|v| v.as_u64() == Some(src as u64)))
                    || player["tier"].as_f64().unwrap_or(0.) <= 0.
                {
                    return Ok(());
                }
                if !bb["base_damage_scale"].is_null() {
                    if ty == "arts" {
                        return Err("arcane strongest damage debuff".into());
                    }
                    return Ok(());
                }
                let scale = (bb["atk_base"].as_f64().unwrap_or(0.)
                    + bb["atk_per_stack"].as_f64().unwrap_or(0.)
                        * self.effective_layers(pid, "arcaneShip")?)
                .abs();
                if scale > 0. {
                    if !ordinary
                        && !periodic
                        && !matches!(
                            origin,
                            super::strike::HitOrigin::Precomputed
                                | super::strike::HitOrigin::Element
                                | super::strike::HitOrigin::Ability
                        )
                    {
                        return Err("arcane deferred or non-normal hit classification".into());
                    }
                    self.units[i].read_stats()?;
                    let raw = scale * self.units[i].attack()?;
                    if periodic || matches!(ty, "element" | "elemental") {
                        self.schedule_once(
                            src,
                            0.,
                            super::Rule::DeferredRider {
                                target: self.units[j].id,
                                damage: "arts".into(),
                                amount: raw,
                            },
                        )?;
                    } else {
                        self.hit_damage(
                            i,
                            j,
                            "arts",
                            raw,
                            super::strike::HitOrigin::Addition,
                            observe,
                        )?;
                    }
                }
            }
            _ => return Err(format!("unknown damaged registration: {e}")),
        }
        Ok(())
    }

    pub(super) fn apply_arcane_res(&mut self, j: usize, e: &Value) -> Result<()> {
        let bb = &e["bb"];
        let need = bb["power_bond_char_cnt"].as_f64().unwrap_or(0.);
        let tier = e["thresholds"]
            .as_array()
            .and_then(|ts| ts.iter().position(|t| t.as_f64() == Some(need)))
            .map(|n| n + 1);
        let mut met = false;
        let mut layers = 0.0_f64;
        for p in &self.players {
            let b = &p.counters.as_ref().ok_or("missing arcane count")?["bonds"]["arcaneShip"];
            if need > 0.
                && b["active"] == true
                && (b["count"].as_f64().unwrap_or(0.) >= need
                    || tier.is_some_and(|t| b["tier"].as_f64().unwrap_or(1.).max(1.) >= t as f64))
            {
                met = true;
            }
            if e["noStack"] != true {
                layers = layers.max(self.effective_layers(&p.id, "arcaneShip")?);
            }
        }
        if met {
            let u = &mut self.units[j];
            let prev = u.extras.as_ref().unwrap()["memory"]["arcaneResAcc"]
                .as_f64()
                .unwrap_or(0.);
            let floor = bb["magic_res_max_min"].as_f64().unwrap_or(-100.).max(
                bb["magic_res_max_base"].as_f64().unwrap_or(-30.)
                    + bb["magic_res_max_per_stack"].as_f64().unwrap_or(0.) * layers,
            );
            if prev > floor {
                let acc = (prev + bb["magic_res_add"].as_f64().unwrap_or(-1.)).max(floor);
                u.extras.as_mut().unwrap()["memory"]["arcaneResAcc"] = json!(acc);
                let effective = u.base["res"].as_f64().unwrap_or(0.) + acc;
                let official = (100. - effective) / 100.;
                let engine = (100. - effective.clamp(0., 100.)) / 100.;
                let mut mods = json!({"resFlat":acc});
                if engine > 0. && (official - engine).abs() > super::EPS {
                    mods["artsTakenMul"] = json!(official / engine);
                }
                self.indefinite_buff(j, "bond:arcane:res", mods, true)?;
            }
        }
        Ok(())
    }
}
