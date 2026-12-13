//! R1 competitive settlement. Charge only surviving re-entries to the original leaker.
use super::*;

fn survivors(plan: &Value, result: &Value) -> BTreeMap<String, i64> {
    let mut count = BTreeMap::new();
    for (pid, n) in plan["notReentered"].as_object().into_iter().flatten() {
        count.insert(pid.clone(), n.as_i64().unwrap_or(0));
    }
    let leaks = result["perPlayer"]
        .as_object()
        .into_iter()
        .flatten()
        .flat_map(|(_, p)| array(&p["leaked"]))
        .filter(|l| l["counted"] != false && l["uniteRuntime"] != true);
    for entry in leaks.chain(array(&result["unspawned"])) {
        if let Some(pid) = entry["sourcePlayerId"].as_str().filter(|p| !p.is_empty()) {
            *count.entry(pid.to_owned()).or_default() += 1;
        }
    }
    count
}

fn kills(r: &Value) -> i64 {
    r["creditedKills"]
        .as_i64()
        .filter(|n| *n >= 0)
        .unwrap_or_else(|| {
            array(&r["unitStats"])
                .iter()
                .map(|u| u["kills"].as_f64().unwrap_or(0.).max(0.).trunc() as i64)
                .sum()
        })
}

fn settlement_hooks(ps: &Value, book: &OpeningBook) -> Result<(), String> {
    for piece in array(&ps["board"])
        .iter()
        .chain(array(&ps["hand"]))
        .filter(|p| p["kind"] == "chess")
    {
        let id = piece["id"].as_str().ok_or("missing settlement chess")?;
        let card = &book.rules.round_rules.card_stats[id];
        if let Some(g) = array(&card["garrisons"])
            .iter()
            .find(|g| g["event"] == "onBattleResult")
        {
            return Err(format!("R1 onBattleResult garrison {} on {id}", g["id"]));
        }
        if array(&card["traitEvents"])
            .iter()
            .any(|ev| ev == "battleResult")
        {
            return Err(format!("R1 battleResult trait on {id}"));
        }
        if array(&piece["items"]).iter().any(|item| {
            item["id"]
                .as_str()
                .and_then(|key| book.rules.round_rules.card_stats.get(key))
                .is_none_or(|facts| facts["equip"]["key"] != "passive")
        }) {
            return Err(format!("R1 equipped item settlement on {id}"));
        }
    }
    Ok(())
}

impl MatchOpening {
    pub fn settle_round_one(&mut self) -> Result<Value, String> {
        let state = self.prep_live.as_ref().ok_or("normal combat is not open")?;
        if let Some(out) = &state.settlement {
            return Ok(out.clone());
        }
        let post = state
            .post_combat
            .as_ref()
            .ok_or("post-combat field results are not available")?;
        let normal = state
            .normal_receipts
            .as_ref()
            .ok_or("normal field results are not available")?;
        let plan = &post["plan"];
        let unite = &post["uniteReceipt"]["result"];
        let book = OpeningBook::pinned()?;
        let through = survivors(plan, unite);
        let mut view = Value::Null;
        if plan.is_object() {
            let total: i64 = array(&plan["leakers"])
                .iter()
                .filter_map(Value::as_str)
                .map(|p| through.get(p).copied().unwrap_or(0))
                .sum();
            view = json!({"through":total,"helpers":plan["helpers"],"leakers":plan["leakers"],"losses":{}});
        }
        let mut next = state.clone();
        let mut seats = Vec::new();
        for (i, ps) in next.seats.iter_mut().enumerate() {
            let pid = format!("p_{i}");
            let r = pp(normal, i)?;
            let helper = &unite["perPlayer"][&pid];
            let counted = array(&r["leaked"])
                .iter()
                .filter(|l| !l.is_null() && l["counted"] != false)
                .count() as i64;
            let cost = if array(&plan["leakers"]).contains(&json!(pid)) {
                through.get(&pid).copied().unwrap_or(0)
            } else {
                counted
            };
            let loss = self.config.round_one.lp_cap.min(cost);
            if view.is_object() {
                view["losses"][&pid] = json!(loss);
            }
            let lp = number(ps, "lp") - loss;
            if lp <= 0 {
                return Err(format!("R1 eliminateBroken inventory release for {pid}"));
            }
            let perfect = r["perfect"] != false && counted == 0;
            let amount = |r: &Value, key: &str| r[key].as_f64().unwrap_or(0.);
            let coin = |r: &Value| amount(r, "coins").max(0.).trunc() as i64;
            let mut coins = coin(r) + coin(helper);
            let mut bounties = array(&ps["bounties"]).to_vec();
            for b in &mut bounties {
                if perfect && b["card"]["payout"] == "perfect" {
                    coins += number(&b["card"], "coin");
                }
                b["roundsLeft"] = json!(number(b, "roundsLeft") - 1);
            }
            bounties.retain(|b| number(b, "roundsLeft") > 0);
            let mut stats = ps["stats"].clone();
            if stats.is_null() {
                stats = json!({"gold":ps["round"]["spent"],"buys":ps["round"]["buys"],"sells":ps["round"]["sells"],
                    "refreshes":ps["round"]["refreshes"],"fundsGained":number(ps,"fundsGained"),"merges":0,"itemMerges":0,
                    "itemsEquipped":number(ps,"itemsEquipped"),"bossDamage":0});
            }
            stats["dmgDealt"] = json!(
                amount(&stats, "dmgDealt")
                    + amount(r, "damageDealt")
                    + amount(helper, "damageDealt")
            );
            stats["healing"] = json!(amount(&stats, "healing") + amount(r, "healingDone"));
            for (key, delta) in [
                ("leaks", counted),
                ("kills", number(r, "killed") + number(helper, "killed")),
                ("lpLost", loss),
                ("perfectRounds", i64::from(perfect)),
                ("fundsGained", coins),
            ] {
                stats[key] = json!(number(&stats, key) + delta);
            }
            stats["perfectStreak"] = json!(if loss > 0 || counted > 0 {
                0
            } else {
                number(&stats, "perfectStreak") + 1
            });
            ps["lp"] = json!(lp);
            ps["stats"] = stats;
            ps["bounties"] = json!(bounties);
            ps["creditedKills"] = json!(number(ps, "creditedKills") + kills(r) + kills(helper));
            ps["pendingFunds"] = json!(number(ps, "pendingFunds") + coins);
            if let Some(gains) = r["layerGains"].as_object() {
                for (id, n) in gains {
                    add_layers(ps, book, id, n.as_f64().unwrap_or(0.).floor() as i64, false)?;
                }
            }
            settlement_hooks(ps, book)?;
            reconcile_chests(ps, helper);
            ps.as_object_mut().unwrap().remove("pendingLayerGains");
            book.rules
                .features
                .board_bonds(ps, &book.rules.round_rules, &self.config.off)?;
            seats.push(json!({"lp":ps["lp"],"stats":ps["stats"],"creditedKills":ps["creditedKills"],"pendingFunds":ps["pendingFunds"],
                "command":ps["command"],"commandMarks":array(&ps["commandMarks"]),"counters":ps["counters"],"layers":ps["layers"],"tempLayers":ps["tempLayers"],
                "pendingLayerGains":ps["pendingLayerGains"],"bounties":ps["bounties"],"bonds":ps["bonds"],"alive":true}));
        }
        let out = json!({"round":next.round,"rng":next.rng,"seats":seats,"uniteResult":view});
        next.phase = "SETTLE".into();
        next.settlement = Some(out.clone());
        self.prep_live = Some(next);
        Ok(out)
    }
}
