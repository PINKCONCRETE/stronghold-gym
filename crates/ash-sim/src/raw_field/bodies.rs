//! Battle._addPlayer allocation, before any kit or domain installation.
use super::{FieldCatalog, Result, list};
use serde::Deserialize;
use serde_json::{Value, json};
use std::collections::BTreeMap;

#[derive(Deserialize)]
pub(super) struct BodyCatalog {
    pool: Vec<Value>,
    diy: Value,
    operators: BTreeMap<String, Value>,
    tokens: BTreeMap<String, Value>,
}
struct Definition<'a> {
    body: &'a Value,
    base: &'a Value,
    grid: &'a Value,
    skill: &'a Value,
    index: &'a Value,
    module: &'a Value,
}
impl BodyCatalog {
    fn record(&self, key: &Value) -> Result<&Value> {
        key.as_u64()
            .and_then(|i| self.pool.get(i as usize))
            .ok_or_else(|| "invalid static body record".into())
    }
    fn operator(&self, p: &Value) -> Result<Definition<'_>> {
        let key = p["chessId"].as_str().ok_or("operator without chessId")?;
        if p["standIn"] == true {
            return Err(format!(
                "raw body construction for {key}: stand-in definition"
            ));
        }
        if let Some(pick) = p["diy"].as_object() {
            let group = self.diy["slots"][key]
                .as_str()
                .ok_or("DIY pick on a non-DIY chess ID")?;
            let chr = pick
                .get("charId")
                .and_then(Value::as_str)
                .ok_or("missing DIY character ID")?;
            let index = pick
                .get("skillIndex")
                .and_then(Value::as_u64)
                .map(|n| n.to_string())
                .unwrap_or_else(|| "-".into());
            let module = pick
                .get("uniEquipId")
                .and_then(Value::as_str)
                .unwrap_or("-");
            let variant = format!("{chr}/{index}/{module}");
            let pot = p["potential"].as_u64().unwrap_or(6);
            if !(1..=6).contains(&pot) {
                return Err("invalid DIY potential".into());
            }
            let body = self
                .record(&self.diy["groups"][group][variant][(pot - 1) as usize])
                .map_err(|_| format!("unmapped DIY {chr}, skill {index}, module {module}"))?;
            return Ok(Definition {
                body,
                base: self.record(&body["base"])?,
                grid: self.record(&body["range"])?,
                skill: &body["skillId"],
                index: &body["skillIndex"],
                module: &body["moduleId"],
            });
        }
        let body = self
            .operators
            .get(key)
            .ok_or_else(|| format!("raw body construction for {key}"))?;
        let module = p["moduleId"].as_str().unwrap_or("-");
        let skill = p["skillIndex"]
            .as_u64()
            .or(body["defaultSkill"].as_u64())
            .ok_or_else(|| format!("missing skill index on {key}"))?;
        let pot = p["potential"]
            .as_u64()
            .or(body["defaultPotential"].as_u64())
            .unwrap_or(6);
        if !(1..=6).contains(&pot) {
            return Err(format!("invalid potential for {key}"));
        }
        let variant = self
            .record(&body["variants"][module][skill.to_string()][(pot - 1) as usize])
            .map_err(|_| {
                format!(
                    "raw body construction for {key} module {module} skill {skill} potential {pot}"
                )
            })?;
        Ok(Definition {
            body,
            base: self.record(&variant[0])?,
            grid: self.record(&variant[1])?,
            skill: &variant[2],
            index: &variant[3],
            module: &variant[4],
        })
    }
    fn token(&self, key: &str, owner: Option<&Value>) -> Result<Definition<'_>> {
        let r = self
            .tokens
            .get(key)
            .ok_or_else(|| format!("unknown token {key}"))?;
        let idx = if let Some(p) = owner {
            let owner_key = p["chessId"]
                .as_str()
                .ok_or("token owner without chess ID")?;
            let owner_def = self.operator(p)?;
            let skill = owner_def
                .index
                .as_u64()
                .ok_or("token owner without a skill index")?;
            let selection = format!("{skill}/{}", p["moduleId"].as_str().unwrap_or("-"));
            let potential = p["potential"].as_u64().unwrap_or(6);
            &r["owners"][owner_key][selection][potential.saturating_sub(1) as usize]
        } else {
            &r["base"]
        };
        let body = self
            .record(idx)
            .map_err(|_| format!("unmapped token loadout {key}"))?;
        Ok(Definition {
            body,
            base: self.record(&body["base"])?,
            grid: self.record(&body["range"])?,
            skill: &body["skillId"],
            index: &body["skillIndex"],
            module: &body["moduleId"],
        })
    }
}
fn placement(p: &Value, player: &Value, boss: bool) -> Result<(i64, i64, String)> {
    let tile = |k: &str| {
        p[k].as_i64()
            .ok_or_else(|| format!("invalid {k} on uid {}", p["uid"]))
    };
    let (mut row, mut col) = (tile("row")?, tile("col")?);
    let mirror = boss && player["side"] == "R";
    let absolute = p["abs"] == true || player["coords"] == "field";
    if !absolute {
        row += player["rowOffset"]
            .as_i64()
            .unwrap_or(if boss && row >= 7 { -7 } else { 0 });
        if mirror && col <= 10 {
            col = 20 - col;
        } else if !mirror {
            col += player["colOffset"].as_i64().unwrap_or(0);
        }
    }
    let facing = p["dir"].as_str().unwrap_or("").trim().to_uppercase();
    let mut dir = match facing.as_str() {
        "LEFT" | "RIGHT" | "UP" | "DOWN" => facing.as_str(),
        _ if p["dir"].as_f64().is_some_and(|d| d < 0.) => "LEFT",
        _ => "RIGHT",
    };
    if mirror && !absolute {
        dir = match dir {
            "LEFT" => "RIGHT",
            "RIGHT" => "LEFT",
            d => d,
        };
    }
    Ok((row, col, dir.into()))
}
impl FieldCatalog {
    pub fn allocate_rosters(&self, spec: &Value) -> Result<Vec<Value>> {
        let mut out = Vec::new();
        let boss = matches!(spec["kind"].as_str(), Some("boss" | "hidden"));
        for player in list(spec, "players")? {
            let owner = player["playerId"].as_str().ok_or("missing player ID")?;
            let units: Vec<_> = list(player, "units")?
                .iter()
                .chain(list(player, "commandReserves")?)
                .collect();
            let base_id = out.len() + 1;
            for (i, &p) in units.iter().enumerate() {
                let token = p["kind"] == "token";
                let key = p[if token { "tokenId" } else { "chessId" }]
                    .as_str()
                    .ok_or("missing piece definition")?;
                if !p["def"].is_null() {
                    return Err(format!("raw inline definition for {key}"));
                }
                let link = if token && !p["ownerUid"].is_null() {
                    units
                        .iter()
                        .enumerate()
                        .find(|(_, u)| u["kind"] != "token" && u["uid"] == p["ownerUid"])
                } else {
                    None
                };
                let def = if token {
                    self.bodies.token(key, link.map(|(_, u)| *u))?
                } else {
                    self.bodies.operator(p)?
                };
                let (row, col, dir) = placement(p, player, boss)?;
                let cultivate = if token || def.body["prototype"] == true {
                    None
                } else {
                    p["cultivate"].as_u64().filter(|i| *i < 4)
                };
                let cultivation = cultivate.and_then(|i| self.cultivation.get(i as usize));
                let body = def.body;
                let late = link.is_some_and(|(n, _)| n > i);
                out.push(json!({"id":base_id+i,"kind":if token{"token"}else{"op"},"side":"ally","defId":key,"charId":body["charId"],
                    "owner":owner,"uid":p["uid"],"ownerUnit":link.map(|(n,_)|base_id+n),"dir":dir,
                    "skin":if token {link.map(|(_,u)|&u["skin"])}else{p.get("skin")},
                    "home":[row,col],"position":[col,row],"base":def.base,"rangeGrid":def.grid,"profession":body["profession"],"nation":body["nation"],
                    "bonds":body["bonds"],"name":body["name"],"tier":body["tier"],"golden":body["golden"],"spine":body["spine"],"avatar":body["avatar"],
                    "skillId":def.skill,"skillIndex":def.index,"moduleId":def.module,"items":list(p,"items")?,
                    "itemProgress":p["itemProgress"],"garrisonTags":p["garrisonTags"],"carryState":p["carryState"],
                    "commandReserveFor":p["commandReserveFor"],"deferDeploy":!p["commandReserveFor"].is_null(),
                    "cultivate":cultivate,"cultivation":cultivation,"hp":def.base["maxHp"],"alive":false,"deployed":false,"dirty":!late}));
            }
        }
        Ok(out)
    }
}
