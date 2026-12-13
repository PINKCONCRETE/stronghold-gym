use super::{EPS, Field, Result, js_round};
use serde_json::{Value, json};

pub(super) const ECHO: &str = "enemy_9023_acdums";
pub(super) const SPAWN: &str = "a6ccae17e375f8818ea531825f3392275bc995a483b76b7c69e48845eb3bdc6b";
const TAKEN: &str = "2ffe3cc98a444c50f108c52b9cf79e767d5399801ae02779eae72cb2760c2c53";
const ENSEMBLE: &str = "898e5098755b6544d167d6bd11de1a5fca5e4424cdbf889a6d2f6733cff14677";

impl Field {
    pub(super) fn install_echo(
        &mut self,
        i: usize,
        mut header: Value,
        supply_exempt: bool,
    ) -> Result<()> {
        let entry = json!({"spawn":{"$callback":SPAWN},"taken":{"$callback":TAKEN}});
        let mut abilities = vec![entry];
        if let Some(sk) = header["sk"].get("Skill") {
            abilities.push(json!({"cd":sk["cd"],"icd":sk["icd"],"sk":sk,"fire":{"$callback":ENSEMBLE},"left":sk["icd"]}));
        }
        header["list"] = Value::Array(abilities);
        let e = &mut self.units[i];
        let hp = e.base["maxHp"].as_f64().ok_or("missing echo maximum HP")?;
        let supply = e.spawn_meta["mods"]["supplyHpMul"].as_f64().unwrap_or(1.0);
        let hits = js_round(if supply_exempt && supply > 0.0 && supply != 1.0 {
            hp / supply
        } else {
            hp
        })
        .max(1.0);
        e.enemy_ability = header.into();
        e.base["maxHp"] = json!(hits);
        e.invalidate_stats();
        e.read_stats()?;
        e.hp = hits;
        self.indefinite_buff(i, "ab:hitCount", Value::Null, true)?;
        self.units[i]
            .buffs
            .iter_mut()
            .find(|b| b.key == "ab:hitCount")
            .unwrap()
            .flags = json!({"hitCount":true});
        self.units[i].spawn_meta["blockWeight"] = json!(2);
        self.set_echo_form(i, false)
    }

    pub(super) fn set_echo_form(&mut self, i: usize, gold: bool) -> Result<()> {
        let e = &mut self.units[i];
        let id = e.id;
        let [x, y] = e.position;
        let ab = &mut e.enemy_ability;
        let form = if gold { "gold" } else { "dark" };
        ab["form"] = json!(form);
        ab["strikes"] = json!(0);
        let talent = &ab["t"];
        let mods = if gold {
            json!({"aspd":talent["1.attack_speed"].as_f64().unwrap_or(0.0)})
        } else {
            json!({"atkPct":talent["2.atk"].as_f64().unwrap_or(0.0),"moveMul":1.0-talent["2.move_speed"].as_f64().unwrap_or(0.0)})
        };
        let key = "boss:echoForm";
        let had = e.buffs.iter().any(|b| b.key == key);
        self.indefinite_buff(i, key, mods, true)?;
        self.units[i]
            .buffs
            .iter_mut()
            .find(|b| b.key == key)
            .unwrap()
            .visible = true;
        if !had {
            self.event(json!(["status", id, key, 1]));
        }
        self.event(json!(["fx","phase",js_round(x*100.0)/100.0,js_round(y*100.0)/100.0,{"id":id,"kind":format!("echo_{form}")}]));
        Ok(())
    }

    pub(super) fn advance_echo_skill(&mut self, i: usize) -> Result<()> {
        let unit = &mut self.units[i];
        let Some(skill) = unit.enemy_ability["list"].get_mut(1) else {
            return Ok(());
        };
        if skill["fire"]["$callback"] != ENSEMBLE {
            return Err("unknown echo skill".into());
        }
        let left = skill["left"].as_f64().ok_or("missing echo cooldown")? - self.dt;
        skill["left"] = json!(left);
        if left > EPS || unit.hidden {
            return Ok(());
        }
        unit.read_stats()?;
        if unit.flag("stun") || unit.act().unbalance.is_some_and(|t| self.time < t - EPS) {
            return Ok(());
        }
        let ab = &mut unit.enemy_ability;
        let gold = ab["form"] == "gold";
        let ratio = ab["t"][if gold {
            "4.ep_damage_ratio_passion"
        } else {
            "4.ep_damage_ratio_depassion"
        }]
        .as_f64()
        .unwrap_or(0.);
        let a = &mut ab["list"][1];
        a["left"] = json!(
            a["cd"]
                .as_f64()
                .ok_or("missing Ensemble cooldown")?
                .max(1. / 30.)
        );
        a["casts"] = json!(a["casts"].as_u64().unwrap_or(0) + 1);
        let slot = a["sk"]["slot"].as_i64();
        let display =
            js_round(a["sk"]["bb"]["duration"].as_f64().unwrap_or(0.).max(0.) * 100.) / 100.;
        let (id, [x, y]) = (unit.id, unit.position.map(|p| js_round(p * 100.) / 100.));
        unit.extras.as_mut().unwrap()["enemySkillAnimUntil"] = json!(self.time + 0.5);
        if let Some(slot) = slot {
            self.event(if display > 0. {
                json!(["cast", id, slot, display])
            } else {
                json!(["cast", id, slot])
            });
        }
        let (radius, name) = if gold {
            (0.8, "ensembleGold")
        } else {
            (1.6, "ensembleDark")
        };
        self.event(json!(["fx","explode",x,y,{"r":radius,"kind":name}]));
        for j in self.boss_targets(i, true, None, Some(radius))? {
            self.units[i].read_stats()?;
            let power = self.units[i].attack()?;
            if power > 0. && self.units[j].alive {
                self.hit_damage(
                    i,
                    j,
                    "arts",
                    power,
                    super::strike::HitOrigin::EnemyAbility,
                    &mut |_, _, _| Ok(()),
                )?;
            }
            self.units[i].read_stats()?;
            let ep = self.units[i].attack()? * ratio;
            if ep > 0. && self.units[j].alive {
                self.element_hit(i, j, "apoptosis", ep)?;
            }
        }
        Ok(())
    }
}
