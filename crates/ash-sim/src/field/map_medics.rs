use super::{AttackProfile, Field, Hook, Result, Rule, Unit, healing::HealTalent};

pub(super) const TOUCH_MULTIPLIER: &str =
    "0337f6c05850b240381ae72f03c78b8a796c058b196f36b1a5e649aa14ba4545";
pub(super) const MEDIC_HEAL_SP: &str =
    "9a1f8386f7127be7210c421256bbecb7bd926cd575d7f71a10bc6a60e79af51e";

fn heal_sp(talent: &Value) -> Option<f64> {
    let desc = talent["description"].as_str()?;
    talent["bb"]["sp"]
        .as_f64()
        .filter(|v| *v > 0.0 && desc.contains("治疗") && desc.contains("技力"))
}

pub(super) const GOSPEL: &str = "skchr_acmedc_3";
pub(super) const EXTRA: &str = "97c5262df267c63b70b84c51dec2989fc506b3206c019c62c4b1913fad76b75d";
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub(super) struct BandHolder {
    pid: String,
    columns: [i32; 2],
    variants: Vec<Variant>,
}
#[derive(Debug, Clone, Serialize, Deserialize)]
struct Variant {
    cond: String,
    cnt: u32,
    chars: Vec<String>,
}
#[derive(Debug, Clone, Serialize, Deserialize)]
pub(super) struct MapSlot {
    key: String,
    pos: [i32; 2],
    dir: Value,
    multi_only: bool,
}

impl Field {
    pub(super) fn deploy_map_medics(
        &mut self,
        holders: &[BandHolder],
        slots: &[MapSlot],
        defs: &Value,
        elites: &[u32],
        observe: &mut super::FieldObserver<'_>,
    ) -> Result<()> {
        let mut spawns = Vec::new();
        for seat in holders {
            let count = self
                .units
                .iter()
                .filter(|u| {
                    u.kind == "op"
                        && u.owner.as_ref() == Some(&seat.pid)
                        && u.active()
                        && !u.hidden
                        && elites.contains(&u.id)
                })
                .count() as u32;
            if let Some(v) = seat.variants.iter().find(|v| {
                (v.cond.ends_with("_ge") && count >= v.cnt)
                    || (v.cond.ends_with("_le") && count <= v.cnt)
            }) {
                spawns.extend(v.chars.iter().map(|key| (seat, key)));
            }
        }
        let len = spawns.len() as i64;
        for (n, (seat, key)) in spawns.into_iter().enumerate() {
            let mut candidates: Vec<_> = slots
                .iter()
                .filter(|a| {
                    a.key == *key
                        && (self.players.len() > 1 || !a.multi_only)
                        && self.spawn_config.contains(a.pos)
                })
                .collect();
            candidates.sort_by_key(|s| {
                (
                    self.players.len() > 1
                        && !(seat.columns[0]..=seat.columns[1]).contains(&s.pos[1]),
                    s.multi_only,
                )
            });
            for slot in candidates {
                if self.occupied_by_other(slot.pos, 0)? {
                    continue;
                }
                let mut reserved = false;
                for &id in &self.allies {
                    let a = &self.units[self.lookup(id)?];
                    if !a.alive
                        && !a.removed
                        && matches!(a.kind.as_str(), "op" | "token")
                        && a.rest_tile()? == slot.pos
                    {
                        reserved = true;
                        break;
                    }
                }
                if reserved {
                    continue;
                }
                let id = self.spawn_map_medic(
                    &seat.pid,
                    key,
                    slot,
                    &defs[key],
                    n as i64 - len,
                    observe,
                )?;
                self.event(json!(["fx","summon",slot.pos[1],slot.pos[0],{"id":id,"src":"band:band_amedic","key":"band_amedic"}]));
                break;
            }
        }
        Ok(())
    }

    fn spawn_map_medic(
        &mut self,
        pid: &str,
        key: &str,
        slot: &MapSlot,
        def: &Value,
        aggro: i64,
        observe: &mut super::FieldObserver<'_>,
    ) -> Result<u32> {
        let [r, c] = slot.pos;
        let source = json!({"players":[{"playerId":pid,"units":[{"kind":"token","tokenId":key,"row":r,"col":c,"dir":slot.dir,"abs":true}]}]});
        let body = crate::raw_field::FieldCatalog::pinned()?
            .allocate_rosters(&source)?
            .pop()
            .ok_or("unallocated map medic")?;
        let id = self
            .entity_seq
            .checked_add(1)
            .ok_or("entity sequence overflow")?;
        let i = self.units.len();
        let prof = &def["profile"];
        let sk = &def["skill"];
        let touch = sk["id"] == GOSPEL;
        if !touch && sk["id"] != "skcom_heal_up[2]" {
            return Err(format!("map character kit {key}"));
        }
        let base = body["base"].clone();
        let hp = base["maxHp"].as_f64().ok_or("missing map character HP")?;
        let pos = [f64::from(c), f64::from(r)];
        let target: serde_json::Map<_, _> = [
            "hitSleep",
            "canHitFly",
            "dollHitsFly",
            "groundOnly",
            "skipEnemy",
            "fortress",
            "attackRangeRadius",
            "strictAttackRange",
            "priority",
            "hitAllBlocked",
            "maxTargets",
            "rangeTiles",
        ]
        .iter()
        .filter_map(|&k| {
            prof.get(k)
                .filter(|v| !v.is_null())
                .map(|v| (k.into(), v.clone()))
        })
        .collect();
        let action=serde_json::from_value(json!({"targetSpec":target,"birthCell":null,"birthIds":null,"birthLocal":false,"blockedBy":null,
            "blocking":[],"moving":false,"swing":false,"swingTargets":null,"stand":null,"cut":null,"pause":null,"unbalance":null,
            "carried":false,"fly":false,"ground":false,"pursuit":false,"blockFly":false,"melee":false,"damage":prof["dmgType"],
            "anim":null,"attackMoves":false,"canTarget":null,"blockFree":false,"speedFloor":0,"fearMove":false,"origin":pos}))
            .map_err(|e|format!("map character action: {e}"))?;
        let never = json!({"$number":"-Infinity"});
        let bb = &sk["bb"];
        let grid = &sk["rangeGrid"];
        let target = touch && grid.is_array();
        let mut start = json!({"onStart":null,"params":null,"mods":{"atkPct":bb["atk"]},"flags":null,"targeting":target});
        if target {
            let mut targeting = json!({"rangeGrid":grid});
            if bb["attack@max_target"].as_f64().is_some_and(|v| v > 1.0) {
                targeting["maxTargets"] = bb["attack@max_target"].clone();
            }
            start["window"] = json!({"targeting":targeting,"attack":{"$undefined":true}});
        }
        let skill=serde_json::from_value(json!({"id":sk["id"],"kind":"duration","spType":sk["spType"],"rule":if target{"ACTIVE_RANGE"}else{"DEFAULT"},"noSkill":false,
          "active":false,"pending":false,"sp":0,"charges":0,"maxCharges":sk["maxCharges"],"baseSpCost":sk["spCost"],"_spCostMul":1,
          "timeLeft":0,"duration":sk["duration"],"ammoLeft":0,"ammoMax":0,"opReadyAt":never,"nextCastAt":never,"manual":sk["skillType"]=="MANUAL",
          "triggerAllies":false,"healSkill":true,"triggerRanges":[],"bb":bb,"_trigKeys":null,"_trigSet":null,"activations":0,"lastStart":never,
          "ammo":0,"initSp":sk["initSp"],"triggerEnemies":false,"triggerHpAtMost":1,"triggerGrid":if target{grid}else{&sk["trigger"]["grid"]},
          "attackTriggerRanges":{"$set":[]},"_buffKey":format!("skill:{id}"),"hasAttack":false,"onHit":if touch{Some(EXTRA)}else{None},
          "onAttack":null,"onTick":null,"skillAnimUntil":null,"activateOnDeploy":false,"endRules":{"onEnd":null,"baseProfile":prof,
          "changesRange":target,"grid":body["rangeGrid"],"extraKeys":[]},"startRules":start})).map_err(|e|format!("map character skill: {e}"))?;
        let u = Unit {
            id,
            kind: "token".into(),
            side: "ally".into(),
            def_id: key.into(),
            owner: Some(pid.into()),
            nation: body["nation"].as_str().map(str::to_owned),
            bonds: serde_json::from_value(body["bonds"].clone()).map_err(|e| e.to_string())?,
            base,
            hp,
            aura_ratio: 0.1,
            tile: [r, c],
            position: pos,
            dirty: true,
            map_aggro: Some(aggro),
            terrain_mem: json!({}).into(),
            action: Some(action),
            skill: Some(skill),
            attack_profile: Some(AttackProfile {
                heal: true,
                dmg_type: Some("heal".into()),
                ..Default::default()
            }),
            extras: Some(
                json!({"immune":def["immune"],"defTags":def["tags"],"enemyProfile":null,"removedReason":null,"cachedStats":null,"combat":prof,
             "dmg":0,"kills":0,"attacks":0,"elem":{"burn":0,"neural":0,"necrosis":0,"apoptosis":0,"anger":0,"erosion":0},"burstPending":null,"trait":{},"memory":{},
             "ownerUnit":null,"countdown":null,"deathAt":null,"dir":body["dir"],"redist":null,"noInspire":false,"terrainImmune":false,"snow":null,"snowS2":null,
             "rangeExtend":null,"baseExtend":null,"respawnAt":null,"rateSent":null,"rateDirty":false,"cachedInterval":null,"lastAttack":null,"hadEnemies":null,"emptyInit":null}).into(),
            ),
            ..Default::default()
        };
        self.entity_seq = id;
        self.units.push(u);
        self.index.insert(id, i);
        self.allies.push(id);
        self.lifecycle.as_mut().ok_or("missing lifecycle")?["settlement"]["rosters"][pid]
            .as_array_mut()
            .ok_or("missing roster")?
            .push(json!([id, null, body["name"]]));
        if touch {
            self.install_map_hook(
                "heal",
                id,
                Rule::Unknown {
                    symbol: TOUCH_MULTIPLIER.into(),
                },
                0,
            );
        }
        for t in def["talents"]
            .as_array()
            .ok_or("missing map medic talents")?
        {
            let desc = t["description"].as_str().unwrap_or("");
            let data = &t["bb"];
            if heal_sp(t).is_some() {
                self.install_map_hook(
                    "heal",
                    id,
                    Rule::Unknown {
                        symbol: MEDIC_HEAL_SP.into(),
                    },
                    -200,
                );
            } else if data["sp"].as_f64().is_some_and(|v| v > 0.0) && desc.contains("被击倒") {
                self.install_map_hook(
                    "death",
                    id,
                    Rule::Unknown {
                        symbol: "840753512d5e24bb0b81f05dda0517755e39e2716d2b28e54c41e63920a5cce0"
                            .into(),
                    },
                    0,
                );
            } else if !desc.contains(['时', '每', '若', '当']) {
                let mut mods = serde_json::Map::new();
                for (from, to) in [
                    ("atk", "atkPct"),
                    ("def", "defPct"),
                    ("max_hp", "hpPct"),
                    ("attack_speed", "aspd"),
                ] {
                    if data[from].as_f64().is_some_and(|v| v != 0.0) {
                        mods.insert(to.into(), data[from].clone());
                    }
                }
                if !mods.is_empty() {
                    let key = format!("talent:{}", t["name"].as_str().unwrap_or("stat"));
                    self.indefinite_buff(i, &key, Value::Object(mods), true)?;
                    let b = self.units[i]
                        .buffs
                        .iter_mut()
                        .find(|b| b.key == key)
                        .unwrap();
                    b.details.as_mut().unwrap()["tags"] = json!(["talent"]);
                }
            } else {
                return Err(format!("map character talent {}", t["name"]));
            }
        }
        let dir = &body["dir"];
        let info = json!({"id":id,"kind":"token","side":"ally","ownerId":pid,"defId":key,"name":body["name"],"tier":body["tier"],"golden":body["golden"],
            "spine":body["spine"],"avatar":body["avatar"],"facing":if *dir=="LEFT"{-1}else{1},"dir":dir,"skillIndex":sk["index"]});
        self.deploy_operator(
            i,
            [r, c],
            Some(&json!({"pieces":{id.to_string():{"visual":info}}})),
            false,
            observe,
        )?;
        Ok(id)
    }

    // Deployment snapshots only contain the two callback symbols. Resolve their
    // parameters from the same loadout that created this particular map medic.
    pub(super) fn map_heal_talent(&self, i: usize, symbol: &str) -> Result<Option<HealTalent>> {
        let medic = &self.units[i];
        match symbol {
            TOUCH_MULTIPLIER => {
                let skill = medic
                    .skill
                    .as_ref()
                    .filter(|skill| skill["id"] == GOSPEL)
                    .ok_or("missing Touch skill")?;
                let bb = &skill["bb"];
                Ok(Some(HealTalent::SkillBoost {
                    ratio: bb["hp_ratio"].as_f64().ok_or("missing Touch threshold")?,
                    boost: bb["heal_scale"]
                        .as_f64()
                        .ok_or("missing Touch heal boost")?,
                }))
            }
            MEDIC_HEAL_SP => {
                let amount = self
                    .hooks
                    .get("battleStart")
                    .into_iter()
                    .flatten()
                    .find_map(|h| {
                        let Rule::MapMedics { defs, .. } = &h.rule else {
                            return None;
                        };
                        defs[&medic.def_id]["talents"]
                            .as_array()?
                            .iter()
                            .find_map(heal_sp)
                    })
                    .ok_or("missing map medic heal SP")?;
                Ok(Some(HealTalent::Sp { amount }))
            }
            _ => Ok(None),
        }
    }

    fn install_map_hook(&mut self, event: &str, id: u32, rule: Rule, priority: i32) {
        let hooks = self.hooks.entry(event.into()).or_default();
        let priority = f64::from(priority);
        let index = hooks.partition_point(|h| h.priority.unwrap_or(0.0) >= priority);
        hooks.insert(
            index,
            Hook {
                priority: (priority != 0.0).then_some(priority),
                owner: Some(id),
                once: false,
                rule,
            },
        );
    }
}
