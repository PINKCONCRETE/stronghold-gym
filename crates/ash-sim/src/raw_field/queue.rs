use super::{FieldCatalog, Result, list};
use serde_json::{Map, Value, json};

fn pair(value: &Value) -> Result<Value> {
    if value.is_null() {
        return Ok(Value::Null);
    }
    let pair = if let Some(a) = value.as_array() {
        [a.first(), a.get(1)]
    } else if value.is_object() {
        [
            value.get("row").or(value.get("r")),
            value.get("col").or(value.get("c")),
        ]
    } else {
        return Err("invalid route coordinate".into());
    };
    Ok(json!([
        pair[0].and_then(Value::as_f64).unwrap_or(0.),
        pair[1].and_then(Value::as_f64).unwrap_or(0.)
    ]))
}
fn cp_type(v: Option<&Value>) -> &'static str {
    let ty = v.and_then(Value::as_str).unwrap_or("MOVE").to_uppercase();
    if ty.contains("DISAPPEAR") {
        "DISAPPEAR"
    } else if ty.contains("APPEAR") {
        "APPEAR"
    } else if ty.contains("WAIT") {
        "WAIT"
    } else {
        "MOVE"
    }
}
pub(crate) fn route(v: &Value) -> Result<Value> {
    let motion = v
        .get("motion")
        .or(v.get("m"))
        .and_then(Value::as_str)
        .unwrap_or("W");
    let start = pair(
        v.get("start")
            .or(v.get("s"))
            .or(v.get("startPosition"))
            .unwrap_or(&Value::Null),
    )?;
    let end = pair(
        v.get("end")
            .or(v.get("e"))
            .or(v.get("endPosition"))
            .unwrap_or(&Value::Null),
    )?;
    let mut checkpoints = Vec::new();
    if !list(v, "steps")?.is_empty() {
        for step in list(v, "steps")? {
            let t = cp_type(step.get("t").or(step.get("type")));
            let p = pair(step.get("p").or(step.get("pos")).unwrap_or(&Value::Null))?;
            checkpoints.push(json!({"type":t,"pos":if p.is_null(){json!([0,0])}else{p},"time":step.get("s").or(step.get("time")).and_then(Value::as_f64).unwrap_or(0.)}));
        }
    } else {
        let field = if v.get("checkpoints").is_some() {
            "checkpoints"
        } else {
            "cp"
        };
        for cp in list(v, field)? {
            let (ty, pos, time) = if let Some(a) = cp.as_array() {
                if a.first().is_some_and(Value::is_number) {
                    ("MOVE", pair(cp)?, 0.)
                } else {
                    (
                        cp_type(a.first()),
                        json!([
                            a.get(1).and_then(Value::as_f64).unwrap_or(0.),
                            a.get(2).and_then(Value::as_f64).unwrap_or(0.)
                        ]),
                        a.get(3).and_then(Value::as_f64).unwrap_or(0.),
                    )
                }
            } else if cp.is_object() {
                let p = cp.get("pos").or(cp.get("position")).unwrap_or(cp);
                (
                    cp_type(cp.get("type")),
                    pair(p)?,
                    cp.get("time")
                        .or(cp.get("t"))
                        .and_then(Value::as_f64)
                        .unwrap_or(0.),
                )
            } else {
                return Err("unrecognized route checkpoint".into());
            };
            checkpoints.push(json!({"type":ty,"pos":pos,"time":time}));
        }
    }
    let mut i = 0;
    while i < checkpoints.len() {
        if checkpoints[i]["type"] == "DISAPPEAR" {
            let mut j = i + 1;
            while j < checkpoints.len() && checkpoints[j]["type"] == "WAIT" {
                j += 1;
            }
            if j < checkpoints.len() && checkpoints[j]["type"] == "MOVE" {
                checkpoints.insert(
                    j,
                    json!({"type":"APPEAR","pos":checkpoints[j]["pos"],"time":0}),
                );
            }
        }
        i += 1;
    }
    Ok(
        json!({"motion":if motion.to_ascii_uppercase().starts_with('F'){"FLY"}else{"WALK"},"start":start,"end":end,"checkpoints":checkpoints}),
    )
}
pub(super) struct Queue {
    pub entries: Vec<Value>,
    pub total: u32,
    pub defs: Map<String, Value>,
    pub exclusions: Map<String, Value>,
}

impl FieldCatalog {
    pub(super) fn queue(
        &self,
        spec: &Value,
        routes: &[Value],
        start: Option<&[i32; 2]>,
        players: &mut [Value],
    ) -> Result<Queue> {
        let mut rows = Queue {
            entries: Vec::new(),
            total: 0,
            defs: Map::new(),
            exclusions: Map::new(),
        };
        for s in list(spec, "spawns")? {
            let key = s["enemyKey"].as_str().ok_or("missing enemyKey")?;
            let def = self
                .enemies
                .get(key)
                .ok_or_else(|| format!("unknown enemy definition {key}"))?;
            rows.defs.entry(key).or_insert_with(|| def.clone());
            if let Some(k) = s["mods"]["roundEnemyExcludeEffect"].as_str() {
                rows.exclusions.entry(k).or_insert_with(|| {
                    json!(
                        self.exclusions
                            .get(k)
                            .map(Vec::as_slice)
                            .unwrap_or_default()
                    )
                });
            }
            let count = s["count"].as_f64().unwrap_or(1.).floor().clamp(1., 600.) as usize;
            let interval = s["interval"].as_f64().unwrap_or(0.).max(0.);
            let time = s["time"].as_f64().unwrap_or(0.).max(0.);
            let idx = s["routeIndex"].as_u64().unwrap_or(0) as usize;
            let explicit = if s["route"].is_null() {
                Value::Null
            } else {
                route(&s["route"])?
            };
            let counted = s["countInTotal"].as_bool().unwrap_or(
                def["notCountInTotal"] != true
                    && !matches!(s["tag"].as_str(), Some("boss" | "part")),
            );
            let col = pair(&s["pos"])?[1]
                .as_f64()
                .or_else(|| explicit["start"][1].as_f64())
                .or_else(|| {
                    routes
                        .get(idx)
                        .or(routes.first())
                        .and_then(|r| r["start"][1].as_f64())
                })
                .or_else(|| start.map(|p| f64::from(p[1])));
            let owner = s["ownerPlayerId"]
                .as_str()
                .map(|id| players.iter().position(|p| p["id"] == id))
                .unwrap_or_else(|| {
                    let half = if col.is_some_and(|c| c >= 11.) {
                        "R"
                    } else {
                        "L"
                    };
                    players
                        .iter()
                        .position(|p| p["half"] == half && col.is_some())
                        .or_else(|| (!players.is_empty()).then_some(0))
                });
            for n in 0..count {
                let mut p = json!({"at":time+(n as f64)*interval,"key":key,"routeIndex":idx,"explicitRoute":explicit,"mods":s["mods"],"pos":s["pos"],"source":s["sourcePlayerId"],"owner":s["ownerPlayerId"],"bounty":s["bounty"],"tag":s["tag"],"count":s["countInTotal"],"inTotal":counted});
                if counted {
                    rows.total += 1;
                    if let Some(i) = owner {
                        players[i]["total"] = json!(players[i]["total"].as_u64().unwrap() + 1);
                    }
                    p["precounted"] = json!(true);
                }
                rows.entries.push(p);
            }
        }
        // Splits construct children synchronously from the same static season and override tables.
        let mut pending: Vec<_> = rows.defs.keys().cloned().collect();
        while let Some(key) = pending.pop() {
            let def = &rows.defs[&key]["ability"];
            let field = match def["factory"].as_str() {
                Some(crate::field::DEATH_SPAWN_FACTORY) => "DeadSpawn.enemy_key",
                Some(crate::field::REPLACEMENT_FACTORY | crate::field::enemy_traits::BROOD) => {
                    "deathrattle.enemy_key"
                }
                _ => continue,
            };
            let child = spec["enemyOverrides"][&key]["talents"]["bbStr"]
                .get(field)
                .unwrap_or(&def["strings"][field]);
            if let Some(child) = child
                .as_str()
                .filter(|s| !s.is_empty() && !rows.defs.contains_key(*s))
            {
                let def = self
                    .enemies
                    .get(child)
                    .ok_or_else(|| format!("missing split child definition {child}"))?;
                pending.push(child.to_owned());
                rows.defs.insert(child.to_owned(), def.clone());
            }
        }
        // Stable order preserves the original sequence for ties across waves.
        rows.entries.sort_by(|a, b| {
            a["at"]
                .as_f64()
                .unwrap()
                .total_cmp(&b["at"].as_f64().unwrap())
        });
        Ok(rows)
    }
}
