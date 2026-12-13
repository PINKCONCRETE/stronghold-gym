//! Wind and string leader parts from the frozen pipeCore/kitPipe/kitString registration.
use super::{EPS, Field, Result, js_round};
use serde_json::{Value, json};

pub(super) const TICK: &str = "f885bf5d26bf917a061c11d8ada14140ce7a75bd9cdcdbcb0c5b98034f209511";
const SPAWN: &str = "38e70af9ae2f7bffcf14a63205174b512835ed71e269505a6a7f9bdafb9712c6";
const EVADE: &str = "49ac59ff712f85e7764bd07239a4974603d736db1f4d0e8905a1ac057596f716";
const DEATH: &str = "9e1f7461f964fb2dc0258c41f6226f5e17421d5b02b0a60368b6d11273c7a8ff";
const ETERNAL: &str = "21122a2a5066a356f23cc855b7cde7f1bd826ed4a83c664d45e7d788fb83f409";
const WIND_CAST: (&str, &str) = (
    "f09fa760268fcd327452ffe783313bf87e7c7fec68b0aeb5207f0cc872257054",
    "713aa7ff26256c5d70e132cff2fec3c1cccf674def78e1a7e44c6177804ea0f8",
);
const STRING_CAST: (&str, &str) = (
    "cd0fdf4266170b53b7e6703b95fcad05779c3fbe5b8f7df02f9caced4914a295",
    "f5eb257a7f15a2335d6c33b11f98c0fe595666665e6a03dc0f1afbda83eab779",
);
const STRING: &str = "enemy_9022_acdumm";
pub(super) fn instrument(key: &str) -> bool {
    matches!(key, "enemy_9021_acduml" | "enemy_9021_acduml_2" | STRING)
}

impl Field {
    pub(super) fn install_instrument(&mut self, i: usize, mut ab: Value) -> Result<()> {
        let u = &self.units[i];
        let is_string = u.def_id == STRING;
        let def = &self.spawn_config.defs[&u.def_id];
        let config = &def["ability"]["pipe"];
        if !config.is_object() {
            return Err("missing instrument spawn configuration".into());
        }
        if config["hasPatrol"] == true || (u.leader && config["hasMirror"] == true) {
            return Err(format!("{} instrument patrol/mirror template", u.def_id));
        }
        let floor = config["rawAspd"].as_f64() == Some(0.0);
        let aspd = def["aspd"]
            .as_f64()
            .or(u.base["aspd"].as_f64())
            .ok_or("missing instrument ASPD")?;
        if !is_string {
            self.indefinite_buff(i, "boss:selfBound", Value::Null, true)?;
            self.units[i]
                .buffs
                .iter_mut()
                .find(|b| b.key == "boss:selfBound")
                .unwrap()
                .flags = json!({"noMove":true,"selfBound":true,"unblockable":true});
        }
        if floor {
            self.indefinite_buff(i, "boss:aspd", json!({"aspd":20.0-aspd}), true)?;
        }
        let mut list = vec![json!({"spawn":{"$callback":SPAWN},"tick":{"$callback":TICK}})];
        if is_string {
            list.push(json!({"spawn":{"$callback":ETERNAL}}));
            self.indefinite_buff(i, "boss:eternal", Value::Null, true)?;
            self.units[i]
                .buffs
                .iter_mut()
                .find(|b| b.key == "boss:eternal")
                .unwrap()
                .flags = json!({"invulnerable":true,"untargetable":true});
        } else {
            if ab["t"]["1.prob"].as_f64().unwrap_or(0.0) > 0.0 {
                list.push(json!({"tick":{"$callback":EVADE}}));
            }
            list.push(json!({"death":{"$callback":DEATH}}));
        }
        if let Some(s) = ab["sk"].get("1") {
            let (cond, fire) = if is_string { STRING_CAST } else { WIND_CAST };
            let clip = if is_string { 3.333 } else { 4.167 };
            list.push(json!({"cd":s["cd"],"icd":s["icd"],"sk":s,"atk":true,"clip":clip,"cond":{"$callback":cond},"fire":{"$callback":fire},"left":s["icd"]}));
        }
        ab["list"] = json!(list);
        let u = &mut self.units[i];
        u.enemy_ability = ab.into();
        let extra = u.extras.as_mut().ok_or("missing instrument fields")?;
        extra["pipeState"] = json!({"acc":0,"atk":{"$number":"Infinity"},"heldUntil":0});
        extra["enemyProfile"]["noAttack"] = json!(true);
        u.attack_profile
            .as_mut()
            .ok_or("missing instrument attack profile")?
            .no_attack = true;
        Ok(())
    }

    pub(super) fn advance_instrument(&mut self, i: usize) -> Result<()> {
        let u = &mut self.units[i];
        let string = u.def_id == STRING;
        let (form, prefix) = if string {
            ("gold", "acdumm")
        } else {
            ("dark", "acduml")
        };
        u.read_stats()?;
        let ratio = u.hp / u.cached_max.ok_or("missing instrument HP")?;
        let data = &u.enemy_ability["t"];
        let hi = data[format!("1.{prefix}_t_1[high_hp].interval")]
            .as_f64()
            .unwrap_or(40.0);
        let period = if ratio < data["1.hp_ratio"].as_f64().unwrap_or(0.0) {
            data[format!("1.{prefix}_t_1[low_hp].interval")]
                .as_f64()
                .unwrap_or(hi)
        } else {
            hi
        };
        let awake =
            !u.hidden && !u.flag("stun") && !u.act().unbalance.is_some_and(|t| self.time < t - EPS);
        let interval = u.interval();
        let state = &mut u.extras.as_mut().unwrap()["pipeState"];
        let acc = state["acc"]
            .as_f64()
            .ok_or("missing private instrument clock")?
            + self.dt;
        state["acc"] = json!(acc);
        if acc >= period {
            return Err(format!("{} summon_enemy branch", u.def_id));
        }
        if awake {
            let charge = if state["atk"]["$number"] == "Infinity" {
                f64::INFINITY
            } else {
                state["atk"]
                    .as_f64()
                    .ok_or("invalid instrument attack clock")?
                    + self.dt
            };
            if charge.is_finite() {
                state["atk"] = json!(charge);
            }
            let held = state["heldUntil"].as_f64().ok_or("missing hold time")?;
            if charge >= interval && self.time >= held {
                let echoes: Vec<usize> = self
                    .enemies
                    .iter()
                    .map(|id| self.index[id])
                    .filter(|&j| {
                        let e = &self.units[j];
                        e.alive && e.def_id == super::echo::ECHO && e.enemy_ability["form"] == form
                    })
                    .collect();
                if !echoes.is_empty() {
                    let t = echoes[(self.draw() * echoes.len() as f64) as usize];
                    let u = &mut self.units[i];
                    u.extras.as_mut().unwrap()["pipeState"]["atk"] = json!(0);
                    if u.enemy_ability["list"]
                        .as_array()
                        .unwrap()
                        .iter()
                        .any(|a| a["atk"] == true && a["left"].as_f64().is_some_and(|t| t <= EPS))
                    {
                        return Err(format!("{} casts its attack-turn skill", u.def_id));
                    }
                    let extra = u.extras.as_mut().unwrap();
                    extra["lastAttack"] = json!(self.time);
                    extra["attacks"] =
                        json!(extra["attacks"].as_u64().ok_or("missing attack count")? + 1);
                    let [x, y] = u.position;
                    let src = u.id;
                    let dst = self.units[t].id;
                    self.event(json!(["fx","beam",js_round(x*100.0)/100.0,js_round(y*100.0)/100.0,{"from":src,"to":dst,"kind":format!("{prefix}Strike")}]));
                    self.instrument_hit_echo(t)?;
                }
            }
        }
        let chance = self.units[i].enemy_ability["t"]["1.prob"]
            .as_f64()
            .unwrap_or(0.0);
        if !string && chance > 0.0 {
            self.units[i].read_stats()?;
            if self.units[i].hp / self.units[i].cached_max.unwrap() < 0.5 {
                if !self.units[i]
                    .buffs
                    .iter()
                    .any(|b| b.key == "boss:pipeEvade")
                {
                    self.indefinite_buff(
                        i,
                        "boss:pipeEvade",
                        json!({"dodgePhys":chance,"dodgeArts":chance}),
                        true,
                    )?;
                }
            } else {
                self.remove_layer_buff(i, "boss:pipeEvade")?;
            }
        }
        for a in self.units[i].enemy_ability["list"].as_array_mut().unwrap() {
            if a["atk"] == true {
                a["left"] =
                    json!(a["left"].as_f64().ok_or("missing attack-skill cooldown")? - self.dt);
            }
        }
        Ok(())
    }

    pub(super) fn instrument_hit_echo(&mut self, t: usize) -> Result<()> {
        let e = &mut self.units[t];
        if !e.alive {
            return Ok(());
        }
        e.read_stats()?;
        let attack = e.attack()?;
        let ab = &mut e.enemy_ability;
        if ab["pulses"].is_null() {
            ab["pulses"] = json!([]);
        }
        ab["pulses"]
            .as_array_mut()
            .ok_or("invalid echo pulse queue")?
            .push(json!(attack));
        if ab["pulsing"] == true {
            return Ok(());
        }
        ab["pulsing"] = json!(true);
        let mut n = 0;
        while let Some(power) = self.units[t].enemy_ability["pulses"][n].as_f64() {
            n += 1;
            let e = &self.units[t];
            let [x, y] = e.position;
            let a = &e.enemy_ability["t"];
            let scale = a["3.atk_scale"].as_f64().unwrap_or(0.0);
            let ep = a["3.ep_damage_ratio"].as_f64().unwrap_or(0.0);
            self.event(json!(["fx","explode",js_round(x*100.0)/100.0,js_round(y*100.0)/100.0,{"r":1.6,"kind":"echoPulse"}]));
            for j in self.boss_targets(t, true, None, Some(1.6))? {
                if power * scale > 0.0 && self.units[j].alive {
                    self.hit_damage(
                        t,
                        j,
                        "arts",
                        power * scale,
                        super::strike::HitOrigin::EnemyAbility,
                        &mut |_, _, _| Ok(()),
                    )?;
                }
                if power * ep > 0.0 && self.units[j].alive {
                    self.element_hit(t, j, "apoptosis", power * ep)?;
                }
            }
            let a = &mut self.units[t].enemy_ability;
            let gold = a["form"] == "gold";
            let need = a["t"][if gold {
                "1.hit_times_to_switch"
            } else {
                "2.hit_times_to_switch"
            }]
            .as_f64()
            .unwrap_or(0.0);
            let strikes = a["strikes"].as_f64().unwrap_or(0.0) + 1.0;
            a["strikes"] = json!(strikes);
            if self.units[t].alive && need > 0.0 && strikes >= need {
                self.set_echo_form(t, !gold)?;
            }
        }
        self.units[t].enemy_ability["pulses"] = json!([]);
        self.units[t].enemy_ability["pulsing"] = json!(false);
        Ok(())
    }
}
