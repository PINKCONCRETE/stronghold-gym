//! Match-owned handoff from the ordinary field results to the reinforcement field.
use super::*;
use std::cmp::Reverse;
#[path = "opening_settle.rs"]
mod settle;

fn pp<'a>(receipts: &'a Value, i: usize) -> Result<&'a Value, String> {
    receipts[i]["result"]["perPlayer"]
        .get(format!("p_{i}"))
        .filter(|v| v.is_object())
        .ok_or_else(|| format!("missing normal result for seat {i}"))
}

fn finish_seat(ps: &mut Value, result: &Value, book: &OpeningBook) {
    reconcile_chests(ps,result);
    finish_layers(ps,result,book);
}

fn reconcile_chests(ps: &mut Value, result: &Value) {
    let lost: Vec<_> = array(&result["commandChests"])
        .iter()
        .filter(|c| c["alive"] != true)
        .map(|c| &c["id"])
        .collect();
    if let Some(marks) = ps["commandMarks"].as_array_mut() {
        marks.retain(|m| !lost.contains(&&m["id"]));
    }
}

fn finish_layers(ps: &mut Value, result: &Value, book: &OpeningBook) {
    let mut temporary = Map::new();
    if let Some(gains) = result["tempLayerGains"].as_object() {
        for (id, v) in gains {
            if let Some(n) = v.as_f64().filter(|n| *n >= 1.0) {
                if book.rules.features.bond_ids().any(|b| b == id)
                    && !book.rules.features.no_stack(id)
                {
                    temporary.insert(id.clone(), json!(n.floor().min(10000.) as u64));
                }
            }
        }
    }
    let seat = ps.as_object_mut().unwrap();
    if temporary.is_empty() {
        seat.remove("tempLayers");
    } else {
        seat.insert("tempLayers".into(), Value::Object(temporary));
    }
    if result["layerGains"]
        .as_object()
        .is_some_and(|g| !g.is_empty())
    {
        seat.insert("pendingLayerGains".into(), result["layerGains"].clone());
    }
}

fn layer_gain(stored: i64, gain: &Value) -> i64 {
    let requested = gain.as_f64().unwrap_or(0.).floor().max(0.) as i64;
    requested.min((999 - stored).max(0))
}

struct Helper {
    seat: usize,
    units: usize,
    active: bool,
    layers: i64,
    standing: usize,
}

impl Helper {
    fn new(seat: usize, ps: &Value, result: &Value, book: &OpeningBook) -> Self {
        let ids: Vec<_> = array(&ps["board"])
            .iter()
            .filter(|p| p["kind"] == "chess")
            .map(|p| &p["uid"])
            .collect();
        let mut layers = 0;
        let mut active = false;
        for (id, b) in ps["bonds"].as_object().into_iter().flatten() {
            if b["active"] != true {
                continue;
            }
            active = true;
            if book.rules.features.no_stack(id) {
                continue;
            }
            let stored = number(&ps["layers"], id);
            let stored = if stored == 0 {
                number(b, "layers")
            } else {
                stored
            };
            layers += stored + layer_gain(stored, &ps["pendingLayerGains"][id]);
        }
        let ends = array(&result["unitsEnd"]);
        let standing = if ends.is_empty() {
            ids.len()
        } else {
            ends.iter()
                .filter(|u| u["alive"] == true && ids.contains(&&u["uid"]))
                .count()
        };
        Self {
            seat,
            units: ids.len(),
            active,
            layers,
            standing,
        }
    }
}

fn reentry(l: &Value, ps: &Value, pid: &str) -> Value {
    let mods = &l["mods"];
    let id = &mods["bountyId"];
    let card = array(&ps["bounties"])
        .iter()
        .find(|b| &b["id"] == id)
        .map(|b| &b["card"]);
    let coins = if id.as_str().is_some_and(|s| !s.is_empty()) {
        card.filter(|c| c["payout"] != "perfect" && c["enemyKey"] == l["enemyKey"])
            .and_then(|c| c["coin"].as_f64())
            .unwrap_or(0.)
            .trunc()
    } else {
        mods["bountyCoins"].as_f64().unwrap_or(0.).trunc()
    };
    let bounty = if coins > 0.0 {
        json!({"coins":coins as i64,"ownerPlayerId":pid})
    } else {
        Value::Null
    };
    json!({"enemyKey":l["enemyKey"],"mods":mods,"lpr":l.get("lpr").filter(|v| !v.is_null()).cloned().unwrap_or(json!(1)),
        "sourcePlayerId":pid,"tag":l["tag"],"bounty":bounty})
}

fn carry(player: &mut Value, ps: &Value, result: &Value, book: &OpeningBook) -> Result<(), String> {
    let ends = array(&result["unitsEnd"]);
    for u in player["units"]
        .as_array_mut()
        .ok_or("missing helper units")?
    {
        if let Some(end) = ends.iter().rev().find(|v| v["uid"] == u["uid"]) {
            let sp = end["sp"].as_f64().unwrap_or(0.).max(0.);
            if u["kind"] == "token" {
                if end["alive"] == true {
                    u["carryState"] = json!({"sp":sp});
                }
            } else if end["alive"] != true {
                u["carryState"] = json!({"down":true});
            } else {
                u["carryState"] =
                    json!({"hpPct":end["hpPct"].as_f64().unwrap_or(1.).clamp(0.,1.),"sp":sp});
            }
        }
    }
    if let Some(gains) = ps["pendingLayerGains"].as_object() {
        for (id, gain) in gains {
            if !book.rules.features.no_stack(id) {
                if let Some(b) = player["bonds"].get_mut(id) {
                    let stored = number(b, "layers");
                    b["layers"] = json!(stored + layer_gain(stored, gain));
                }
            }
        }
    }
    if result["tempLayerGains"]
        .as_object()
        .is_some_and(|g| !g.is_empty())
    {
        player["tempLayers"] = result["tempLayerGains"].clone();
    }
    Ok(())
}

impl MatchOpening {
    /// Consume the four independently finished fields in seat order. All mutations commit
    /// together, so a failed reinforcement battle can be retried from the original receipts.
    pub fn resolve_post_combat(&mut self) -> Result<Value, String> {
        let state = self.prep_live.as_ref().ok_or("normal combat is not open")?;
        if let Some(out) = &state.post_combat {
            return Ok(out.clone());
        }
        let receipts = state
            .normal_receipts
            .as_ref()
            .ok_or("normal field results are not available")?;
        let mut next = state.clone();
        let book = OpeningBook::pinned()?;
        let mut helpers = Vec::new();
        let mut leakers = Vec::new();
        let mut leaked = Vec::new();
        let mut missing = BTreeMap::<String, usize>::new();
        for (i, ps) in next.seats.iter_mut().enumerate() {
            let result = pp(receipts, i)?;
            finish_seat(ps, result, book);
            if self.config.solo || number(ps, "lp") <= 0 {
                continue;
            }
            let counted: Vec<_> = array(&result["leaked"])
                .iter()
                .filter(|l| !l.is_null() && l["counted"] != false)
                .collect();
            if counted.is_empty() {
                if result["perfect"] != false {
                    helpers.push(Helper::new(i, ps, result, book));
                }
                continue;
            }
            let pid = format!("p_{i}");
            leakers.push(pid.clone());
            for l in counted {
                if !l["enemyKey"]
                    .as_str()
                    .is_some_and(|k| book.rules.round_rules.enemy_stats.contains_key(k))
                {
                    *missing.entry(pid.clone()).or_default() += 1;
                } else {
                    leaked.push(reentry(l, ps, &pid));
                }
            }
        }
        let seats_after: Vec<_> = next
            .seats
            .iter()
            .map(|p| {
                json!({"commandMarks":array(&p["commandMarks"]),
            "tempLayers":p["tempLayers"],"pendingLayerGains":p["pendingLayerGains"]})
            })
            .collect();
        let mut handoff =
            json!({"seatsAfter":seats_after,"plan":null,"options":null,"uniteReceipt":null});
        if !helpers.is_empty() && !leakers.is_empty() {
            helpers.sort_by_key(|h| {
                (
                    Reverse(h.units),
                    Reverse(h.active),
                    Reverse(h.standing),
                    h.seat,
                )
            });
            helpers.truncate(book.waves.max_helpers().map_err(|e| e.to_string())?);
            helpers.sort_by_key(|h| {
                (
                    Reverse(h.units),
                    Reverse(h.active),
                    Reverse(h.layers),
                    Reverse(h.standing),
                    h.seat,
                )
            });
            let mut wave = book
                .waves
                .unite(helpers.len(), &leaked)
                .map_err(|e| e.to_string())?;
            let mut players = Vec::new();
            for (rank, h) in helpers.iter().enumerate() {
                let ps = &next.seats[h.seat];
                let mut normal = self.normal_field(h.seat, ps, &next, book)?;
                let mut player = normal["players"][0].take();
                player["colOffset"] = json!(if rank == 0 && helpers.len() > 1 { 8 } else { 0 });
                player["contentInfo"]["kind"] = json!("unite");
                carry(&mut player, ps, pp(receipts, h.seat)?, book)?;
                players.push(player);
            }
            for s in wave["spawns"]
                .as_array_mut()
                .ok_or("missing reinforcement wave")?
            {
                let n = number(&s["bounty"], "coins");
                if n > 0 && s["mods"]["bountyId"].is_null() && s["mods"]["bountyCoins"].is_null() {
                    s["mods"]["bountyCoins"] = json!(n);
                }
            }
            let mut flags = self.config.round_one.dp.clone();
            flags["layerGainsEnabled"] = json!(false);
            let opts = json!({"seed":derive_seed(self.seed,&format!("u:{}",next.round)),"kind":"unite","modeId":self.mode,"round":next.round,
                "stageId":self.schedule.stage_id,"rect":{"r0":9,"r1":12,"c0":0,"c1":20},"timeLimit":next.wave["timeLimit"],"players":players,
                "spawns":wave["spawns"],"routes":wave["routes"],"sharedBoss":null,"flags":flags,"fieldId":"u","enemyOverrides":next.wave["overrides"],
                "waveId":wave["templateId"],"resourceNumbers":true,"content":"full"});
            handoff["uniteReceipt"] = FieldCatalog::pinned()?
                .construct_value(&opts)?
                .run_battle_value()?;
            handoff["options"] = opts;
            handoff["plan"] = json!({"helpers":helpers.iter().map(|h|format!("p_{}",h.seat)).collect::<Vec<_>>(),
                "leakers":leakers,"leaked":leaked,"notReentered":missing});
        }
        next.post_combat = Some(handoff.clone());
        self.prep_live = Some(next);
        Ok(handoff)
    }
}
