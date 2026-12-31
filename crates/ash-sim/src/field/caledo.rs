//! 镜匠 S2 and the enemy side of the anger gauge. Source-free burst damage
//! still credits the unit that filled the gauge, including after redeployment.
use super::{EntityId, Field, Result, Rule, js_round, strike::no_enemy_callback};
use crate::raw_field::FieldCatalog;
use serde::Deserialize;
use serde_json::{Value, json};
use std::collections::BTreeMap;

pub(crate) const CRAFT: &str = "1ea351ca1ca0468f6e5ff0763ec9c13bb6ff68d2013fb001790711ab52f2aaf9";
pub(crate) const BURST: &str = "16d6e09ddae320219c8485c9b1060842cfce8648ebfd15747a3b1c28ef2b38ed";
pub(super) const SKILL: &str = "skchr_caledo_2";
pub(super) const MIRROR: &str = "caledo:mirror";
pub(super) const START: &str = "c59cc529577346c9e87f756ecd6eeb16738a9951a2e026f027c1e43f99115cd9";
pub(super) const END: &str = "005604caa581d451ef2782e53a63ba191164633328be91882285406a4e4d3452";
pub(super) const HIT: &str = "82730b97fceba053258d51e7aaad2e31c0a0c104208f6670971015773f29f0a7";
pub(super) const CUT: &str = "41711549d48feb4053aedb39d1f23326117d8de549f2681e7a067c758a63237d";
pub(super) const ANGER_TICK: &str =
    "54b70227f6d5a8312167e5338d7a124b1a70a77df1f64609c86b6712242189c4";
pub(super) const ANGER_END: &str =
    "a1f8e138cb8dc443fb955c9f69b55ae3625c08e14975ad6ade7ee56d22529473";
const ENEMY_BURST: &str = "ee919187a6e4c68edfdb9244ab20980a72ed0af4134305a59bd057cdcb291e6a";

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
pub(crate) struct EnemyAnger {
    duration: f64,
    enemy_aspd: f64,
    enemy_base: f64,
    enemy_step: f64,
}

#[derive(Debug)]
struct Pulse {
    credit: EntityId,
    damage: f64,
}

// Format 5 exports only callback fingerprints, not JS closure captures.
// Bind the talent at deployment and the independent ramp at each burst.
#[derive(Default, Debug)]
pub(super) struct Runtime {
    craft: BTreeMap<EntityId, [f64; 2]>,
    pulses: BTreeMap<u64, Pulse>,
}

impl Field {
    pub(super) fn bind_caledo_talents(&mut self, opening: &Value) -> Result<()> {
        for hook in self.hooks.get("tick").into_iter().flatten() {
            if !matches!(&hook.rule, Rule::Unknown { symbol } if symbol == CRAFT) {
                continue;
            }
            let id = hook.owner.ok_or("missing Caledo talent owner")?;
            let u = &self.units[self.lookup(id)?];
            let visual = &opening["pieces"][id.to_string()]["visual"];
            let potential = visual["potential"].as_u64().unwrap_or(6);
            let ratios = FieldCatalog::pinned()?.craft_ratios(&u.def_id, potential)?;
            self.caledo.craft.insert(id, ratios);
        }
        Ok(())
    }

    pub(super) fn caledo_craft(&mut self, i: usize) -> Result<()> {
        let u = &self.units[i];
        let mut longest = -1.;
        let mut element = None;
        if u.active() {
            for b in u.buffs.iter() {
                if b.flags["burstLock"] == true && b.time_left.is_some_and(|t| t > longest) {
                    longest = b.time_left.unwrap();
                    element = b.key.strip_suffix("Burst");
                }
            }
        }
        self.set_craft(i, element.map(|el| el == "anger"))
    }

    fn set_craft(&mut self, i: usize, anger: Option<bool>) -> Result<()> {
        const KEY: &str = "caledo:craft";
        let u = &self.units[i];
        let Some(anger) = anger else {
            return self.remove_layer_buff(i, KEY);
        };
        let ratios = self
            .caledo
            .craft
            .get(&u.id)
            .ok_or("missing Caledo talent captures")?;
        let ratio = ratios[usize::from(anger)];
        if ratio <= 0. {
            return self.remove_layer_buff(i, KEY);
        }
        if u.buffs
            .iter()
            .any(|b| b.key == KEY && b.mods["hpRegenRatio"].as_f64() == Some(ratio))
        {
            return Ok(());
        }
        self.indefinite_buff(i, KEY, json!({"hpRegenRatio":ratio}), false)?;
        let b = self.units[i]
            .buffs
            .iter_mut()
            .find(|b| b.key == KEY)
            .unwrap();
        b.details.as_mut().ok_or("missing craft details")?["tags"] = json!(["talent"]);
        Ok(())
    }

    pub(super) fn caledo_mirror(&mut self, i: usize) -> Result<()> {
        self.indefinite_buff(i, MIRROR, Value::Null, false)?;
        let b = self.units[i]
            .buffs
            .iter_mut()
            .find(|b| b.key == MIRROR)
            .unwrap();
        let details = b.details.as_mut().ok_or("missing mirror details")?;
        details["tags"] = json!(["skill"]);
        details["injury"] = json!({"$callback":CUT});
        Ok(())
    }

    pub(super) fn caledo_main_hit(&mut self, i: usize, j: usize) -> Result<()> {
        let u = &mut self.units[i];
        let sk = u
            .skill
            .as_ref()
            .filter(|s| s["id"] == SKILL && s["active"] == true)
            .ok_or("Caledo hit outside S2")?;
        let ratio = sk["bb"]["attack@ep_damage_ratio"]
            .as_f64()
            .ok_or("missing S2 attack ratio")?;
        if ratio > 0. {
            u.read_stats()?;
            let amount = u.attack()? * ratio;
            self.element_hit(i, j, "anger", amount)?;
        }
        Ok(())
    }

    pub(super) fn emit_burst(&mut self, j: usize, element: &str) -> Result<()> {
        let id = self.units[j].id;
        let [x, y] = self.units[j].position.map(|n| js_round(n * 100.) / 100.);
        self.event(json!(["fx","burst",x,y,{"id":id,"element":element}]));
        for n in 0..self.hooks.get("elementBurst").map_or(0, Vec::len) {
            let h = &self.hooks["elementBurst"][n];
            if !h.once
                && h.owner == Some(id)
                && matches!(&h.rule, Rule::Unknown { symbol } if symbol == BURST)
            {
                self.set_craft(j, Some(element == "anger"))?;
                continue;
            }
            let t = &self.units[j];
            let supported = match &h.rule {
                Rule::Unknown { symbol } if symbol == ENEMY_BURST && h.owner.is_none() => {
                    no_enemy_callback(t, "burst")
                }
                Rule::Unknown { symbol } if symbol == BURST => {
                    h.owner.is_some() && h.owner != Some(t.id)
                }
                _ => false,
            };
            if !supported || h.once {
                return Err(format!("elementBurst on {}: {:?}", t.id, h.rule));
            }
        }
        Ok(())
    }

    pub(super) fn start_enemy_anger(&mut self, i: usize, j: usize) -> Result<()> {
        let t = &self.units[j];
        if t.kind != "enemy" || t.side != "enemy" || t.boss_pool || t.leader {
            return Err(format!("unmapped anger burst recipient {}", t.def_id));
        }
        let cfg = &FieldCatalog::pinned()?.enemy_anger;
        let id = t.id;
        self.emit_burst(j, "anger")?;
        self.replace(
            j,
            "angerBurst",
            cfg.duration,
            None,
            json!({"aspd":cfg.enemy_aspd}),
        )?;
        let credit = self.units[i].id;
        let u = &mut self.units[j];
        u.extras.as_mut().unwrap()["burstPending"]["anger"] = json!(false);
        let b = u.buffs.iter_mut().find(|b| b.key == "angerBurst").unwrap();
        b.flags = json!({"burstLock":true});
        b.visible = true;
        b.interval = 1.;
        b.on_tick = Some(ANGER_TICK.into());
        b.on_expire = Some(ANGER_END.into());
        b.on_remove = Some(ANGER_END.into());
        self.caledo.pulses.insert(
            b.seq,
            Pulse {
                credit,
                damage: cfg.enemy_base,
            },
        );
        self.event(json!(["status", id, "angerBurst", 1]));
        Ok(())
    }

    pub(super) fn enemy_anger_tick(&mut self, j: usize, seq: u64) -> Result<()> {
        let pulse =
            self.caledo.pulses.get_mut(&seq).ok_or(
                "anger burst lacks original credit and ramp; replay from before the burst",
            )?;
        pulse.damage += FieldCatalog::pinned()?.enemy_anger.enemy_step;
        let (credit, damage) = (pulse.credit, pulse.damage);
        self.periodic_enemy_anger(j, damage, self.lookup(credit)?)
    }

    pub(super) fn end_enemy_anger(&mut self, j: usize, seq: u64) -> Result<()> {
        self.caledo.pulses.remove(&seq);
        self.reset_element_gauges(j)
    }

    pub(super) fn reset_element_gauges(&mut self, j: usize) -> Result<()> {
        let gauges = self.units[j]
            .extras
            .as_mut()
            .ok_or("missing elemental extras")?["elem"]
            .as_object_mut()
            .ok_or("missing elemental gauges")?;
        for value in gauges.values_mut() {
            *value = json!(0);
        }
        Ok(())
    }
}

#[cfg(all(test, not(ash_preview)))]
mod tests {
    use super::*;
    use crate::field::strike::{DamageKind, HitOrigin};

    fn deployed(potential: u8) -> Field {
        let mut f = FieldCatalog::pinned()
            .unwrap()
            .construct_value(&json!({
                "seed":177,"round":1,"kind":"normal","stageId":"act3autochess_m02",
                "players":[{"playerId":"p_0","units":[{"uid":1,"chessId":"chess_char_1_20_a",
                    "row":10,"col":6,"dir":"RIGHT","potential":potential}]}],
                "timeLimit":90,"spawns":[],"routes":[]
            }))
            .unwrap();
        f.start_field(&mut |_, _, _| Ok(())).unwrap();
        f
    }

    #[test]
    fn injury_respects_damage_type_and_source() {
        let mut f = deployed(6);
        let mut sk = f.units[0].skill.take().unwrap();
        sk["charges"] = json!(1);
        f.start_duration(0, &mut sk, &mut |_, _, _| Ok(())).unwrap();
        let cut = sk["bb"]["damage_resistance"].as_f64().unwrap();
        f.units[0].skill = Some(sk);
        for (ty, key, reduced) in [
            ("phys", "physTakenMul", true),
            ("arts", "artsTakenMul", true),
            ("true", "trueTakenMul", false),
            ("elemental", "elementalTakenMul", false),
        ] {
            for source in [None, Some(0)] {
                let damage = DamageKind {
                    ty,
                    origin: HitOrigin::Unclassified,
                };
                let injury = f
                    .ordered_hp_injury(source, 0, damage, key, (100., 100.), &mut |_, _, _| Ok(()))
                    .unwrap();
                assert_eq!(
                    injury.amount,
                    if reduced { 100. * (1. - cut) } else { 100. }
                );
                assert_eq!(injury.deferred_anger, 0.);
            }
        }
    }

    #[test]
    fn craft_follows_longest_lock_and_clears_without_refreshing() {
        for potential in [1, 6] {
            let mut f = deployed(potential);
            let [other, anger] = f.caledo.craft[&f.units[0].id];
            for (key, duration, expected) in [("burnBurst", 1., other), ("angerBurst", 2., anger)] {
                let mut buff = f.make_field_buff(key, duration, None, Value::Null).unwrap();
                buff.flags = json!({"burstLock":true});
                f.units[0].buffs.push(buff);
                f.caledo_craft(0).unwrap();
                let seq = f.next_buff_seq;
                f.caledo_craft(0).unwrap();
                assert_eq!(f.next_buff_seq, seq);
                assert_eq!(f.units[0].add("hpRegenRatio"), expected);
            }
            f.units[0].buffs.retain(|b| b.flags["burstLock"] != true);
            f.caledo_craft(0).unwrap();
            assert_eq!(f.units[0].add("hpRegenRatio"), 0.);
        }
    }
}
