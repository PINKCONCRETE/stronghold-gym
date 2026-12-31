//! Prep-side purchases share the official stock and match UID order. Working on a candidate
//! seat keeps an unimplemented effect from leaving a partially spent shop or inventory.
use super::*;

pub(super) fn num(obj: &Value, key: &str) -> i64 {
    obj[key].as_i64().unwrap_or(0)
}
pub(super) fn increment(obj: &mut Value, key: &str, by: i64) {
    obj[key] = json!(num(obj, key) + by);
}
fn has_bond(card: &Value, b: &Value) -> bool {
    card["bonds"].as_array().is_some_and(|v| v.contains(b))
}

impl MatchOpening {
    pub fn prep_steps(&self) -> usize {
        self.prep_live
            .as_ref()
            .zip(self.prep_seat)
            .map_or(0, |(state, i)| num(&state.seats[i], "prepSteps") as usize)
    }
    pub fn purchase_state(&self) -> Result<Value, String> {
        let st = self.prep_live.as_ref().ok_or("prep is not open")?;
        let seat = &st.seats[self.prep_seat.ok_or("no active preparation seat")?];
        let stock: Vec<_> = self.pool.ids().zip(self.pool.raw_stock()).collect();
        Ok(
            json!({"uidSeq":self.uid_seq,"hand":seat["hand"],"temp":seat["temp"],"board":seat["board"],"funds":seat["funds"],"round":seat["round"],"shop":seat["shop"],
            "counters":seat["counters"],"layers":seat["layers"],"command":seat["command"],"bonds":seat["bonds"],
            "stats":{"gold":seat["stats"].get("gold").unwrap_or(&seat["round"]["spent"]),"buys":seat["stats"].get("buys").unwrap_or(&seat["round"]["buys"])},"rng":self.rng,"stock":stock}),
        )
    }

    pub fn freeze(&mut self, seat: usize) -> Result<Vec<u8>, String> {
        if self.prep_seat != Some(seat) {
            return Err("seat has no active prep decision".into());
        }
        let mut ps = self.prep_live.as_ref().ok_or("prep is not open")?.seats[seat].clone();
        let frozen = ps["shop"]["frozen"] != true;
        ps["shop"]["frozen"] = json!(frozen);
        for slot in ps["shop"]["slots"]
            .as_array_mut()
            .ok_or("missing shop row")?
        {
            if !slot.is_null() && slot["sold"] != true {
                slot["frozen"] = json!(frozen);
            }
        }
        ps["freezeBlocked"] = json!(true);
        increment(&mut ps, "prepSteps", 1);
        self.commit_prep_seat(seat, ps)
    }

    pub fn refresh(&mut self, seat: usize) -> Result<Vec<u8>, String> {
        if self.prep_seat != Some(seat) {
            return Err("seat has no active prep decision".into());
        }
        let book = OpeningBook::pinned()?;
        let rules = &book.rules.round_rules;
        let live = self.prep_live.as_ref().ok_or("prep is not open")?;
        let mut ps = live.seats[seat].clone();
        let shop = &ps["shop"];
        if shop
            .get("bondRefresh")
            .is_some_and(|jobs| jobs.as_array().is_some_and(|v| !v.is_empty()))
        {
            return Err("refresh requires a bond-filtered roll".into());
        }
        if let Some((hook, _)) = rules.effects(&ps).refresh.first() {
            return Err(format!("manual refresh band callback {hook}"));
        }
        if ["miraShip", "skillfulShip"]
            .iter()
            .any(|id| ps["bonds"][*id]["active"] == true)
        {
            return Err("manual refresh bond callback".into());
        }
        for (deployed, piece) in event_owners(&ps) {
            let card = &rules.card_stats[piece["id"].as_str().ok_or("missing chess ID")?];
            if card["garrisons"]
                .as_array()
                .into_iter()
                .flatten()
                .any(|g| g["event"] == "onRefresh" && event_applies(g, deployed))
                || card["traitEvents"]
                    .as_array()
                    .into_iter()
                    .flatten()
                    .any(|e| e == "refresh" || e == "spend")
            {
                return Err(format!("manual refresh callback for {}", piece["id"]));
            }
        }
        let mode = &self.config.round_one;
        let prices = &rules.prices[mode.price_book];
        let free = num(shop, "freeRefreshes") > 0;
        let price = if free {
            0
        } else {
            self.config.visible.refresh as i64
        };
        if num(&ps, "funds") < price {
            return Err("insufficient funds for refresh".into());
        }
        let mut rng = self.rng["shop"];
        let level = u8::try_from(num(shop, "level")).map_err(|_| "invalid shop level")?;
        let row = shop_row(&self.pool, mode, prices, &mut rng, level, None, &live.seats)?;
        increment(&mut ps, "funds", -price);
        increment(&mut ps["round"], "spent", price);
        increment(&mut ps["round"], "refreshes", 1);
        if ps["stats"].is_object() {
            increment(&mut ps["stats"], "gold", price);
            increment(&mut ps["stats"], "refreshes", 1);
        }
        if free {
            increment(&mut ps["shop"], "freeRefreshes", -1);
        }
        ps["freezeBlocked"] = json!(false);
        ps["shop"]["frozen"] = json!(false);
        ps["shop"]["specialRefresh"] = json!(false);
        ps["shop"]["slots"] = row["slots"].clone();
        ps["shop"]["layout"] = row["layout"].clone();
        increment(&mut ps["shop"], "refreshSeq", 1);
        rules.check_post_move_command(&ps, live.round)?;
        increment(&mut ps, "prepSteps", 1);
        let wire = self.commit_prep_seat(seat, ps)?;
        self.rng.insert("shop", rng);
        self.prep_live.as_mut().unwrap().rng.insert("shop", rng);
        Ok(wire)
    }

    pub fn buy(&mut self, seat: usize, index: usize) -> Result<Vec<u8>, String> {
        self.receive(seat, index, false)
    }
    pub(in crate::opening) fn claim_reward(
        &mut self,
        seat: usize,
        index: usize,
    ) -> Result<Vec<u8>, String> {
        self.receive(seat, index, true)
    }
    fn receive(&mut self, seat: usize, index: usize, reward: bool) -> Result<Vec<u8>, String> {
        if self.prep_seat != Some(seat) {
            return Err("seat has no active prep decision".into());
        }
        let book = OpeningBook::pinned()?;
        let rules = &book.rules.round_rules;
        let st = self.prep_live.as_ref().ok_or("prep is not open")?;
        let round = st.round;
        let ps = &st.seats[seat];
        let owned_chess = ps["board"]
            .as_array()
            .into_iter()
            .flatten()
            .chain(ps["hand"].as_array().into_iter().flatten())
            .filter(|p| p["kind"] == "chess");
        for piece in owned_chess.clone() {
            let facts = &rules.card_stats[piece["id"].as_str().ok_or("missing owned chess")?];
            if facts["traitEvents"]
                .as_array()
                .into_iter()
                .flatten()
                .any(|event| matches!(event.as_str(), Some("gain" | "buy" | "spend")))
            {
                return Err(format!(
                    "R{round} owned purchase callbacks for {}",
                    piece["id"]
                ));
            }
        }
        if ps["bonds"]["investShip"]["active"] == true {
            return Err(format!("R{round} investment garrison repetitions"));
        }
        let s = if reward {
            &ps["offers"][0]["slots"][index]
        } else {
            &ps["shop"]["slots"][index]
        };
        if s.is_null() || s["sold"] == true {
            return Err("shop slot unavailable".into());
        }
        let price = if reward {
            if s["kind"] != "chess"
                || s["price"] != 0
                || ps["offers"][0]["picks"].as_i64().unwrap_or(1) != 1
            {
                return Err("unsupported promotion reward".into());
            }
            0
        } else {
            rules.first_price(ps, s, round)?
        };
        if num(ps, "funds") < price {
            return Err("insufficient funds for purchase".into());
        }
        let id = s["id"]
            .as_str()
            .ok_or("shop slot without card ID")?
            .to_owned();
        let card = &rules.card_stats[&id];
        let chess = s["kind"] == "chess";
        let row = if chess { "hand" } else { "temp" };
        let slots = ps[row].as_array().ok_or("missing regular inventory")?;
        let idx = slots
            .iter()
            .rposition(Value::is_null)
            .ok_or("regular inventory full")?;
        if !chess && (card["equip"].is_null() || held_items(ps).any(|item| item["id"] == id)) {
            return Err(format!("R{round} equipment effect or merge for {id}"));
        }
        let promote = chess
            && owned_chess.filter(|p| p["id"] == id).count() + 1
                >= card["mergeCount"].as_u64().unwrap_or(u64::MAX) as usize;
        if card["traitEvents"]
            .as_array()
            .is_some_and(|v| v.iter().any(|e| e == "gain" || e == "buy"))
        {
            return Err(format!("R1 operator trait gain/buy {id}"));
        }
        let stock = if chess {
            Some(
                self.pool
                    .ids()
                    .position(|v| v == id)
                    .ok_or("displayed card absent from pool")?,
            )
        } else {
            None
        };
        let prior_bonds = &ps["bonds"];
        let effects = rules.effects(ps);
        let mut ps = super::super::wire::copy_for_rebond(
            ps,
            &[
                "hand",
                "board",
                "temp",
                "offers",
                "counters",
                "layers",
                "funds",
                "shop",
                "round",
                "stats",
                "prepSteps",
            ],
        );
        let next_uid = self.uid_seq + 1 + u32::from(promote);
        if reward {
            ps["offers"]
                .as_array_mut()
                .ok_or("invalid offer queue")?
                .remove(0);
        } else {
            increment(&mut ps, "funds", -price);
            increment(&mut ps["round"], "spent", price);
            if ps["stats"].is_object() {
                increment(&mut ps["stats"], "gold", price);
                increment(&mut ps["stats"], "buys", 1);
            }
            ps["shop"]["slots"][index]["sold"] = json!(true);
            ps["freezeBlocked"] = json!(false);
        }
        if chess {
            increment(&mut ps["round"], "gainedChess", 1);
        }
        let merged = if promote {
            Some(self.merge_chess(
                &mut ps,
                effects,
                stock.ok_or("promotion without stock")?,
                round,
            )?)
        } else {
            let mut piece = json!({"uid":next_uid,"kind":if chess{"chess"}else{"item"},"id":id,"poolCopies":i64::from(chess),"boughtRound":round,"meta":{}});
            if chess {
                piece["items"] = json!([]);
            }
            ps[row][idx] = piece;
            None
        };
        if chess {
            let card = merged
                .as_ref()
                .map_or(card, |v| &rules.card_stats[&v.golden]);
            // Match.acquireChess recomputes before onGain. A new bench card can
            // complete a deck bond and a promotion can replace a board copy.
            if (promote
                || card["bonds"]
                    .as_array()
                    .into_iter()
                    .flatten()
                    .filter_map(Value::as_str)
                    .any(|b| book.rules.features.counts_hand(b)))
                && card["garrisons"]
                    .as_array()
                    .into_iter()
                    .flatten()
                    .any(|g| g["event"] == "onGain")
            {
                book.rules
                    .features
                    .board_bonds(&mut ps, rules, &self.config.off)?;
                if ps["bonds"]["investShip"]["active"] == true {
                    return Err(format!("R{round} investment garrison repetitions"));
                }
            }
            for g in card["garrisons"]
                .as_array()
                .into_iter()
                .flatten()
                .filter(|g| g["event"] == "onGain")
            {
                let key = g["key"].as_str().ok_or("missing garrison gain opcode")?;
                let bb = &g["bb"];
                let mut count = num(bb, "count");
                match key {
                    "SERVER_ADD_BOND" => {}
                    "SERVER_ADD_BOND_UPGRADE_LAYER" | "SERVER_GAIN_FREE_REFRESH_UPGRADE_COUNT" => {
                        let counter = format!(
                            "garrison:upgrade:{}:{key}",
                            card["unit"]["base"].as_str().ok_or("missing base card")?
                        );
                        let fired = num(&ps["counters"], &counter);
                        count += ((fired / bb["n"].as_i64().unwrap_or(1).max(1))
                            * num(bb, "delta_count"))
                        .min(bb["max_count"].as_i64().unwrap_or(i64::MAX));
                        increment(&mut ps["counters"], &counter, 1);
                        if key == "SERVER_GAIN_FREE_REFRESH_UPGRADE_COUNT" {
                            increment(&mut ps["shop"], "freeRefreshes", count.max(0));
                            continue;
                        }
                    }
                    _ => return Err(format!("R1 unimplemented onGain garrison {key}")),
                }
                if g["str"]["conditionkey"] == "character_same_row" && num(bb, "check_count") > 0 {
                    continue;
                }
                for b in g["str"]["bond"]
                    .as_str()
                    .unwrap_or("")
                    .split(',')
                    .map(str::trim)
                    .filter(|b| !b.is_empty())
                {
                    if g["covered"]
                        .as_array()
                        .is_some_and(|v| v.iter().any(|x| x == b))
                        || book.rules.features.no_stack(b)
                        || g["requireActive"] == true
                            && ps.get("bonds").unwrap_or(prior_bonds)[b]["active"] != true
                    {
                        continue;
                    }
                    let layers = (num(&ps["layers"], b) + count.max(0)).min(999);
                    if layers > 0 {
                        ps["layers"][b] = json!(layers);
                    }
                }
            }
        }
        if !reward {
            increment(&mut ps["round"], "buys", 1);
        }
        for (key, p) in &effects.purchase {
            if reward
                && key != "gain_bond_cnt_shop_up_discount"
                && key != "skill_cost_reduce_on_buy_bond"
                && key != "buy_bond_char_cnt_gain_equip"
            {
                return Err(format!(
                    "R{round} unimplemented reward economic callback {key}"
                ));
            }
            match key.as_str() {
                "first_buy_in_round_char_price_change" | "round_buy_bond_char_price" => {
                    if chess && has_bond(card, &p["bond"]) {
                        ps["counters"]["band:sciurus:r"] = json!(round);
                    }
                }
                "gain_bond_cnt_shop_up_discount"
                | "skill_cost_reduce_on_buy_bond"
                | "buy_bond_char_cnt_gain_equip"
                    if !chess || !has_bond(card, &p["bond"]) => {}
                _ => return Err(format!("R1 unimplemented economic callback {key}")),
            }
        }
        ps["bonds"] = self.spare_bonds.take().unwrap_or_default();
        book.rules
            .features
            .board_bonds(&mut ps, rules, &self.config.off)?;
        increment(&mut ps, "prepSteps", 1);
        let wire = self.commit_rebond(seat, ps)?;
        if let Some(result) = merged {
            self.pool = result.pool;
            self.rng.insert("shop", result.rng);
            self.prep_live
                .as_mut()
                .unwrap()
                .rng
                .insert("shop", result.rng);
        } else if let Some(index) = stock {
            self.pool.take(index, 1, true);
        }
        self.uid_seq = next_uid;
        Ok(wire)
    }
    pub(in crate::opening) fn commit_rebond(
        &mut self,
        seat: usize,
        mut changes: Value,
    ) -> Result<Vec<u8>, String> {
        let rules = &OpeningBook::pinned()?.rules.round_rules;
        let active = self.prep_live.as_mut().ok_or("prep is not open")?;
        let current = &mut active.seats[seat];
        let updates = changes.as_object_mut().ok_or("invalid seat changes")?;
        let mut added = Vec::new();
        for (key, value) in updates.iter_mut() {
            if let Some(live) = current.get_mut(key) {
                std::mem::swap(live, value);
            } else {
                current[key] = value.take();
                added.push(key.clone());
            }
        }
        active.teammate_bonds[seat].take();
        let wire = rules
            .check_post_move_command(current, active.round)
            .and_then(|_| self.visible_wire_for(seat, self.prep_live.as_ref()));
        if wire.is_err() {
            // Restore absent keys as well as values. The failure may come from
            // a callback or the observation encoder after every change is in place.
            let current = &mut self.prep_live.as_mut().unwrap().seats[seat];
            for (key, value) in updates {
                current[key] = value.take();
            }
            for key in added {
                current.as_object_mut().unwrap().remove(&key);
            }
        } else {
            self.spare_bonds = updates.get_mut("bonds").map(Value::take);
        }
        wire
    }

    pub(in crate::opening) fn commit_prep_seat(
        &mut self,
        seat: usize,
        ps: Value,
    ) -> Result<Vec<u8>, String> {
        let active = self.prep_live.as_mut().ok_or("prep is not open")?;
        let mut previous = std::mem::replace(&mut active.seats[seat], ps);
        active.teammate_bonds[seat].take();
        let wire = match self.visible_wire_for(seat, self.prep_live.as_ref()) {
            Ok(wire) => wire,
            Err(error) => {
                self.prep_live.as_mut().unwrap().seats[seat] = previous;
                return Err(error);
            }
        };
        self.spare_bonds = previous.get_mut("bonds").map(Value::take);
        Ok(wire)
    }
}
