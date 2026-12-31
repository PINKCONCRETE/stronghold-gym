//! Prep-side purchases share the official stock and match UID order. Working on a candidate
//! seat keeps an unimplemented effect from leaving a partially spent shop or inventory.
use super::*;

pub(super) fn num(obj: &Value, key: &str) -> i64 {
    obj[key].as_i64().unwrap_or(0)
}
pub(super) fn increment(obj: &mut Value, key: &str, by: i64) {
    obj[key] = json!(num(obj, key) + by);
}
pub(super) fn refresh_income_round(p: &Value, round: i64) -> bool {
    let period = num(p, "round");
    period > 0 && round % period == 0
}
fn eligible_refresh(p: &Value, round: i64, count: i64) -> bool {
    refresh_income_round(p, round) && count <= num(p, "refresh_count")
}
// A sale, reward or promotion creates a different piece. Only the pieces
// present when a manual refresh starts count it. Moving one preserves its
// counter. The rest of the supported refresh path never changes ownership.
fn witnessed_refresh(ps: &mut Value, uid: i64, round: i64) -> Result<i64, String> {
    const KEY: &str = "garrison:SERVER_GAIN_BOND_LAYER_BY_REFRESH_CNT:refreshes";
    for area in ["board", "hand"] {
        if let Some(piece) = ps[area]
            .as_array_mut()
            .and_then(|slots| slots.iter_mut().find(|p| p["uid"].as_i64() == Some(uid)))
        {
            let cursor = &mut piece["meta"]["round"];
            if cursor["r"] != round {
                *cursor = json!({"r":round,"n":{}});
            }
            increment(&mut cursor["n"], KEY, 1);
            return Ok(num(&cursor["n"], KEY));
        }
    }
    Err("refresh owner disappeared".into())
}

fn refresh_piece_layers(
    ps: &mut Value,
    book: &OpeningBook,
    uid: i64,
    effect: &Value,
    round: i64,
) -> Result<(), String> {
    let bb = &effect["bb"];
    if witnessed_refresh(ps, uid, round)? != bb["refresh_cnt"].as_i64().unwrap_or(1) {
        return Ok(());
    }
    for id in effect["str"]["bond"]
        .as_str()
        .ok_or("invalid refresh bonds")?
        .split(',')
    {
        combat::add_layers(
            ps,
            book,
            id.trim(),
            num(bb, "layer"),
            effect["requireActive"] == true,
        )?;
    }
    Ok(())
}

fn grant_uniform_item(
    choices: &Value,
    seat: usize,
    player: &mut Value,
    live: &RoundOpening,
    prices: &Prices,
    meta: &mut Rng,
    next_uid: &mut u32,
) -> Result<(), String> {
    let choices = choices
        .as_array()
        .ok_or("unsupported equipment draw pool")?;
    let mut available = Vec::new();
    for option in choices {
        let id = option.as_str().ok_or("invalid equipment draw")?;
        let item = prices.items.get(id).ok_or("equipment outside shop pool")?;
        let held = live
            .seats
            .iter()
            .enumerate()
            .map(|(i, original)| {
                let current = if seat == i { &*player } else { original };
                held_items(current)
                    .filter(|piece| piece["id"] == id)
                    .count() as i64
            })
            .sum::<i64>();
        if item.cap.is_none_or(|cap| held < cap) {
            available.push(id);
        }
    }
    if available.is_empty() {
        return Ok(());
    }
    let id = available[meta.int(available.len())];
    let rules = &OpeningBook::pinned()?.rules.round_rules;
    if rules.card_stats[id]["equip"].is_null() || held_items(player).any(|p| p["id"] == id) {
        return Err(format!(
            "equipment draw requires an effect or merge for {id}"
        ));
    }
    let slot = player["temp"]
        .as_array()
        .and_then(|items| items.iter().rposition(Value::is_null))
        .ok_or("equipment draw requires overflow")?;
    *next_uid += 1;
    player["temp"][slot] = json!({"uid":*next_uid,"kind":"item","id":id,"poolCopies":0,
        "boughtRound":live.round,"meta":{}});
    Ok(())
}

fn has_bond(card: &Value, b: &Value) -> bool {
    card["bonds"].as_array().is_some_and(|v| v.contains(b))
}

const DISCOUNT_COUNT: &str = "command:discount";
const DISCOUNT_LEVEL: &str = "command:discount:doneLevel";

fn gain_discount(ps: &mut Value, params: &Value, cap: u8) {
    let level = num(&ps["shop"], "level");
    let counters = &mut ps["counters"];
    let done = num(counters, DISCOUNT_LEVEL);
    if level >= i64::from(cap) || done == level {
        return;
    }
    if done > 0 && done < level {
        counters[DISCOUNT_COUNT] = json!(0);
        counters[DISCOUNT_LEVEL] = json!(0);
    }
    let need = num(params, "count");
    let next = num(counters, DISCOUNT_COUNT) + 1;
    counters[DISCOUNT_COUNT] = json!(next.min(need));
    if next >= need {
        counters[DISCOUNT_LEVEL] = json!(level);
        let price = num(&ps["shop"], "upgradePrice");
        ps["shop"]["upgradePrice"] = json!((price - num(params, "value")).max(0));
    }
}

fn buy_income(ps: &mut Value, params: &Value, round: u8) {
    let counters = &mut ps["counters"];
    if counters["band:mlynar:r"] != round {
        counters["band:mlynar:r"] = json!(round);
        counters["band:mlynar"] = json!(0);
    }
    let used = num(counters, "band:mlynar");
    let limit = params["max_count"].as_i64().unwrap_or(i64::MAX);
    let add = params["count"].as_i64().unwrap_or(1).min(limit - used);
    if add > 0 {
        increment(counters, "band:mlynar", add);
        increment(ps, "pendingFunds", add);
    }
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
        // The skillful hook is gated by an optional item award on the first
        // manual refresh. Without that buff the referee uses an infinite threshold.
        let skillful = &ps["bonds"]["skillfulShip"];
        if ps["bonds"]["miraShip"]["active"] == true
            || (skillful["active"] == true
                && num(&ps["round"], "refreshes") == 0
                && rules
                    .skillful_refresh_threshold
                    .is_some_and(|threshold| num(skillful, "layers") >= threshold))
        {
            return Err("manual refresh bond callback".into());
        }
        let mut witnesses = Vec::new();
        for (deployed, piece) in event_owners(&ps) {
            let card = &rules.card_stats[piece["id"].as_str().ok_or("missing chess ID")?];
            if card["traitEvents"]
                .as_array()
                .into_iter()
                .flatten()
                .any(|e| e == "refresh" || e == "spend")
            {
                return Err(format!("manual refresh callback for {}", piece["id"]));
            }
            for g in card["garrisons"]
                .as_array()
                .into_iter()
                .flatten()
                .filter(|g| g["event"] == "onRefresh" && event_applies(g, deployed))
            {
                if g["key"] != "SERVER_GAIN_BOND_LAYER_BY_REFRESH_CNT" {
                    return Err(format!("manual refresh callback for {}", piece["id"]));
                }
                witnesses.push((piece["uid"].as_i64().ok_or("invalid refresh owner")?, g));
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
        for (uid, g) in witnesses {
            refresh_piece_layers(&mut ps, book, uid, g, i64::from(live.round))?;
        }
        // commandPassive.onRefresh sees the incremented counter on both free
        // and paid rolls. The refund cannot finance a roll retroactively.
        for (key, p) in &rules.effects(&ps).buffs {
            if key == "n_round_refresh_cnt_gain_coin"
                && eligible_refresh(p, i64::from(live.round), num(&ps["round"], "refreshes"))
            {
                inventory::gain_funds(&mut ps, num(p, "coin"));
            }
        }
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
            return Err(format!("R{round} operator trait gain/buy {id}"));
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
        let prior_command = &ps["command"];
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
                "pendingFunds",
                "shop",
                "round",
                "stats",
                "prepSteps",
            ],
        );
        let mut next_uid = self.uid_seq + 1 + u32::from(promote);
        let mut meta = self.rng["meta"];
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
                    "SERVER_ADD_BOND_METHOD" if g["str"]["add_method"] == "shoplv" => {
                        count = (num(&ps["shop"], "level") * bb["multi"].as_i64().unwrap_or(1))
                            .min(bb["max"].as_i64().unwrap_or(i64::MAX));
                    }
                    "SERVER_ADD_BOND_CHESS_ALL" => {
                        // A fresh purchase has the base card's own bonds. An
                        // equipped promotion may have inherited conversions.
                        if promote && held_items(&ps).next().is_some() {
                            return Err("promotion requires live item bonds".into());
                        }
                        if !ps["bonds"].is_object() {
                            book.rules
                                .features
                                .board_bonds(&mut ps, rules, &self.config.off)?;
                        }
                        for bond in card["bonds"].as_array().into_iter().flatten() {
                            combat::add_layers(
                                &mut ps,
                                book,
                                bond.as_str().ok_or("invalid bond")?,
                                count,
                                g["requireActive"] == true,
                            )?;
                        }
                        continue;
                    }
                    "SERVER_POOL_EQUIP" => {
                        for _ in 0..bb["count"].as_i64().unwrap_or(1).clamp(0, 10) {
                            grant_uniform_item(
                                &g["uniformItems"],
                                seat,
                                &mut ps,
                                st,
                                &rules.prices[self.config.round_one.price_book],
                                &mut meta,
                                &mut next_uid,
                            )?;
                        }
                        continue;
                    }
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
                    _ => return Err(format!("R{round} unimplemented onGain garrison {key}")),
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
            // Reward pieces fire onGain, but never onBuy.
            if reward
                && matches!(
                    key.as_str(),
                    "skill_cost_reduce_on_buy_bond"
                        | "buy_bond_char_gain_coin"
                        | "buy_bond_char_cnt_gain_equip"
                )
            {
                continue;
            }
            if reward && key != "gain_bond_cnt_shop_up_discount" {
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
                | "buy_bond_char_gain_coin"
                | "buy_bond_char_cnt_gain_equip"
                    if !chess || !has_bond(card, &p["bond"]) => {}
                "gain_bond_cnt_shop_up_discount" => {
                    gain_discount(&mut ps, p, self.config.round_one.max_level)
                }
                "buy_bond_char_gain_coin" => buy_income(&mut ps, p, round),
                "skill_cost_reduce_on_buy_bond" => {
                    let id = prior_command["currentEffectId"]
                        .as_str()
                        .ok_or("missing active command")?;
                    if !ps["command"].is_object() {
                        ps["command"] = prior_command.clone();
                    }
                    let rec = &mut ps["command"]["records"][id];
                    let cost = rec["currentCost"].as_i64().ok_or("missing command cost")?;
                    rec["currentCost"] = json!((cost - num(p, "count")).max(0));
                }
                _ => return Err(format!("R{round} unimplemented economic callback {key}")),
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
        if self.rng["meta"].state() != meta.state() {
            self.rng.insert("meta", meta);
            self.prep_live.as_mut().unwrap().rng.insert("meta", meta);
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

#[cfg(test)]
mod band_purchase_tests {
    use super::*;

    #[test]
    fn only_the_first_refresh_seen_by_each_copy_awards_active_bonds() {
        let book = OpeningBook::pinned().unwrap();
        let effect = &book.rules.round_rules.card_stats["chess_char_2_07_a"]["garrisons"][0];
        assert_eq!(effect["key"], "SERVER_GAIN_BOND_LAYER_BY_REFRESH_CNT");
        let mut ps = json!({"board":[null], "hand":[{"uid":4,"meta":{}},{"uid":5,"meta":{}}],
          "layers":{}, "bonds":{"lethaniaShip":{"active":true}, "siracusaShip":{"active":false}}});
        refresh_piece_layers(&mut ps, book, 4, effect, 2).unwrap();
        assert_eq!(ps["layers"]["lethaniaShip"], 3);
        assert!(ps["layers"]["siracusaShip"].is_null());
        ps["board"][0] = ps["hand"][0].take();
        ps["bonds"]["siracusaShip"]["active"] = json!(true);
        refresh_piece_layers(&mut ps, book, 4, effect, 2).unwrap();
        assert_eq!(ps["layers"]["lethaniaShip"], 3);
        assert!(ps["layers"]["siracusaShip"].is_null());
        refresh_piece_layers(&mut ps, book, 5, effect, 2).unwrap();
        assert_eq!(ps["layers"]["lethaniaShip"], 6);
        assert_eq!(ps["layers"]["siracusaShip"], 3);
        refresh_piece_layers(&mut ps, book, 4, effect, 3).unwrap();
        assert_eq!(ps["layers"]["lethaniaShip"], 9);
        assert_eq!(ps["layers"]["siracusaShip"], 6);
    }

    #[test]
    fn income_is_deferred_capped_and_reset_per_round() {
        let mut seat = json!({"counters":{},"funds":2,"pendingFunds":2});
        let params = json!({"count":2,"max_count":3});
        for _ in 0..3 {
            buy_income(&mut seat, &params, 1);
        }
        assert_eq!(seat["funds"], 2);
        assert_eq!(seat["pendingFunds"], 5);
        assert_eq!(seat["counters"]["band:mlynar"], 3);
        buy_income(&mut seat, &params, 2);
        assert_eq!(seat["counters"]["band:mlynar"], 2);
        assert_eq!(seat["pendingFunds"], 7);
    }

    #[test]
    fn discount_applies_once_per_level_and_never_goes_negative() {
        let mut seat = json!({"counters":{},"shop":{"level":1,"upgradePrice":5}});
        let params = json!({"count":3,"value":3});
        for expected in [5, 5, 2, 2] {
            gain_discount(&mut seat, &params, 6);
            assert_eq!(seat["shop"]["upgradePrice"], expected);
        }
        seat["shop"]["level"] = json!(2);
        for expected in [2, 2, 0] {
            gain_discount(&mut seat, &params, 6);
            assert_eq!(seat["shop"]["upgradePrice"], expected);
        }
        seat["shop"]["level"] = json!(6);
        let before = seat.clone();
        gain_discount(&mut seat, &params, 6);
        assert_eq!(seat, before);
    }
}
