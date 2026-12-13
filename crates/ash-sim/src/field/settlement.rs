use super::{Field, Result, Rule, js_round};
use serde_json::{Map, Value, json};

impl Field {
    pub(super) fn settle_field(&mut self, reason: &str) -> Result<()> {
        let l = self.lifecycle.as_ref().ok_or("missing lifecycle")?;
        let cfg = l
            .get("settlement")
            .ok_or("missing settlement roster and boss state")?
            .clone();
        if !cfg["result"].is_null() {
            return Err("field already settled".into());
        }
        let mut result = json!({"time":js_round(self.time*1000.0)/1000.0,"reason":reason,
            "killed":l["killed"],"total":self.total,"resolved":l["resolved"],"errors":l["errors"]});
        if cfg["unspawned"]
            .as_array()
            .is_some_and(|rows| !rows.is_empty())
        {
            result["unspawned"] = cfg["unspawned"].clone();
        }
        let mut per_player = Map::new();
        for p in &mut self.players {
            let mut credited = 0u64;
            let mut units_end = Vec::new();
            let mut unit_stats = Vec::new();
            for row in cfg["rosters"][&p.id]
                .as_array()
                .ok_or("missing settlement roster")?
            {
                let id = row[0]
                    .as_u64()
                    .and_then(|n| u32::try_from(n).ok())
                    .ok_or("invalid roster ID")?;
                let u = &mut self.units[*self.index.get(&id).ok_or("missing roster entity")?];
                let uid = &row[1];
                if u.kind == "op" || (u.kind == "token" && !uid.is_null()) {
                    let hp_pct = if u.alive {
                        u.read_stats()?;
                        (u.hp / u.cached_max.ok_or("missing settlement max HP")?).clamp(0.0, 1.0)
                    } else {
                        0.0
                    };
                    let mut sp = 0.0;
                    if let Some(sk) = u.skill.as_ref()
                        && sk["noSkill"] != true
                        && sk["kind"] != "passive"
                    {
                        u.read_stats()?;
                        let sk = u.skill.as_ref().unwrap();
                        let num = |k: &str| sk[k].as_f64().ok_or("invalid settlement skill state");
                        let cost = (num("baseSpCost")? * num("_spCostMul")? + u.add("spCostFlat"))
                            .floor()
                            .max(0.0);
                        let charges = num("charges")?;
                        let max = num("maxCharges")?;
                        sp = if charges >= max {
                            max * cost
                        } else {
                            charges * cost + num("sp")?
                        };
                    }
                    units_end.push(
                        json!({"uid":uid,"id":id,"defId":u.def_id,"hpPct":hp_pct,"alive":u.alive,
                        "skillActive":u.skill_active,"sp":js_round(sp*100.0)/100.0}),
                    );
                }
                let e = u.extras.as_ref().ok_or("missing unit statistics")?;
                let kills = e["kills"].as_u64().ok_or("invalid kill count")?;
                credited += kills;
                unit_stats.push(json!({"id":id,"uid":uid,"defId":u.def_id,"name":row[2],"kind":u.kind,
                    "dmg":js_round(e["dmg"].as_f64().ok_or("invalid damage")?),"kills":kills,"heal":js_round(u.heal),
                    "taken":js_round(u.taken),"attacks":e["attacks"]}));
            }
            let c = p.counters.as_mut().ok_or("missing player statistics")?;
            let leaked = c["leaked"].as_array().ok_or("invalid leaks")?;
            c["perfect"] = json!(!leaked.iter().any(|r| r["counted"] != false));
            let resolved = c["killedInTotal"].as_u64().ok_or("missing kill total")?
                + c["leakedInTotal"].as_u64().ok_or("missing leak total")?;
            c["resolved"] = json!(resolved.min(u64::from(p.total)));
            c["creditedKills"] = json!(credited);
            c["unitsEnd"] = json!(units_end);
            c["unitStats"] = json!(unit_stats);
            let mut pp = c.clone();
            pp.as_object_mut().unwrap().remove("bonds");
            pp["total"] = json!(p.total);
            pp["healingDone"] = json!(p.healing);
            per_player.insert(p.id.clone(), pp);
        }
        result["perPlayer"] = Value::Object(per_player);
        if let Some(hp) = cfg["bossHp"].as_f64() {
            result["bossHpLeft"] = json!(hp.max(0.0));
        }
        for h in self.hooks.get("battleEnd").into_iter().flatten() {
            if !matches!(&h.rule,Rule::Unknown{symbol} if symbol=="aa220c0518ff6490e19a282bbb5a5b0cbdca4f0898bbb0d4ac30f20e718685cc" && !h.once)
            {
                return Err(format!("battleEnd listener {:?}", h.rule));
            }
            let loss = cfg["lpLoss"].as_f64().ok_or("missing enemy LP loss")?;
            if loss > 0.0 {
                result["lpLoss"] = json!(result["lpLoss"].as_f64().unwrap_or(0.0) + loss);
            }
        }
        let l = self.lifecycle.as_mut().unwrap();
        l["settlement"]["result"] = result;
        l.clear_shots();
        l["finished"] = json!(true);
        l["reason"] = json!(reason);
        Ok(())
    }
}
