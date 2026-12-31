use super::purchase::{increment, num};
use super::{MatchOpening, OpeningBook, Rng, RoundRules};
use crate::opening::wire::deployed;
use serde_json::{Value, json};

impl MatchOpening {
    pub fn inventory_action(
        &mut self,
        seat: usize,
        primary: usize,
        target: usize,
    ) -> Result<Vec<u8>, String> {
        if self.prep_seat != Some(seat) {
            return Err("seat has no active prep decision".into());
        }
        let live = self.prep_live.as_ref().ok_or("prep is not open")?;
        let book = OpeningBook::pinned()?;
        let rules = &book.rules.round_rules;
        let mut player = live.seats[seat].clone();
        let mut returned = None;
        let mut meta = self.rng["meta"];
        match primary {
            6 => self.upgrade_shop(&mut player, rules)?,
            8..=25 => {
                let (area, index) = operator_slot(&player, primary - 8)?;
                let piece = player[area][index].take();
                if piece["kind"] != "chess" {
                    return Err("only an owned operator can be sold".into());
                }
                if live.round == 1
                    && !["hand", "board"].iter().any(|area| {
                        player[*area]
                            .as_array()
                            .is_some_and(|row| row.iter().any(|unit| unit["kind"] == "chess"))
                    })
                {
                    return Err("cannot sell the last R1 operator".into());
                }
                returned = self.sell_piece(&mut player, &piece, rules)?;
            }
            26..=30 => {
                let item = player["temp"][primary - 26].take();
                let id = item["id"].as_str().ok_or("empty equipment slot")?;
                if item["kind"] != "item" || rules.card_stats[id]["equip"].is_null() {
                    return Err(format!("unsupported equipment destruction for {id}"));
                }
            }
            32..=36 => equip(&mut player, primary - 32, target, book, &mut meta)?,
            55..=62 => {
                let source = board_index(&player, primary - 55)?;
                let target = player["hand"]
                    .as_array()
                    .ok_or("missing hand")?
                    .iter()
                    .position(Value::is_null)
                    .ok_or("hand full")?;
                let piece = player["board"][source].take();
                if piece["kind"] != "chess" {
                    return Err("unsupported token retreat".into());
                }
                let uid = piece["uid"].as_u64().ok_or("missing unit UID")?;
                player["hand"][target] = piece;
                Self::record_move(&mut player, uid.to_string(), Some(source));
            }
            _ => return Err("not a tactical inventory action".into()),
        }
        book.rules
            .features
            .board_bonds(&mut player, rules, &self.config.off)?;
        rules.check_post_move_command(&player, live.round)?;
        increment(&mut player, "prepSteps", 1);
        let wire = self.commit_prep_seat(seat, player)?;
        self.rng.insert("meta", meta);
        self.prep_live.as_mut().unwrap().rng.insert("meta", meta);
        if let Some((index, copies)) = returned {
            self.pool.give(index, copies);
        }
        Ok(wire)
    }

    fn sell_piece(
        &self,
        player: &mut Value,
        piece: &Value,
        rules: &RoundRules,
    ) -> Result<Option<(usize, u32)>, String> {
        let id = piece["id"].as_str().ok_or("missing operator ID")?;
        let card = rules.card_stats.get(id).ok_or("unknown operator")?;
        for item in piece["items"].as_array().into_iter().flatten() {
            let free = player["temp"]
                .as_array()
                .and_then(|row| row.iter().rposition(Value::is_null))
                .ok_or("sale needs equipment overflow")?;
            player["temp"][free] = item.clone();
        }
        if let Some(hook) = rules.effects(player).sale.first() {
            return Err(format!("sale callback {hook}"));
        }
        let copies = u32::try_from(num(piece, "poolCopies")).map_err(|_| "invalid copy count")?;
        let returned = if copies > 0 {
            let base = card["unit"]["base"]
                .as_str()
                .ok_or("missing base operator")?;
            let index = self
                .pool
                .ids()
                .position(|entry| entry == base)
                .ok_or("operator not in pool")?;
            Some((index, copies))
        } else {
            None
        };
        for effect in card["garrisons"]
            .as_array()
            .into_iter()
            .flatten()
            .filter(|effect| effect["event"] == "onSold")
        {
            if effect["key"] != "SERVER_ONCE_GOLD"
                || player["bonds"]["investShip"]["active"] == true
            {
                return Err(format!("sale garrison for {id}"));
            }
            increment(player, "pendingFunds", num(&effect["bb"], "count"));
        }
        let gain = piece["meta"]["sellPrice"]
            .as_i64()
            .or_else(|| card["sellPrice"].as_i64())
            .ok_or("missing sale price")?
            .max(0);
        gain_funds(player, gain);
        increment(&mut player["round"], "sells", 1);
        if player["stats"].is_object() {
            increment(&mut player["stats"], "sells", 1);
        }
        Ok(returned)
    }

    fn upgrade_shop(&self, player: &mut Value, rules: &RoundRules) -> Result<(), String> {
        let shop = &player["shop"];
        let level = usize::try_from(num(shop, "level")).map_err(|_| "invalid shop level")?;
        let next = self
            .config
            .round_one
            .levels
            .get(level)
            .ok_or("maximum shop level")?;
        let price = shop["upgradePrice"]
            .as_i64()
            .ok_or("missing upgrade price")?
            .max(0);
        if num(player, "funds") < price {
            return Err("insufficient funds for upgrade".into());
        }
        if let Some(hook) = rules.effects(player).upgrade.first() {
            return Err(format!("shop upgrade callback {hook}"));
        }
        let old_chess = num(&shop["layout"], "chess") as usize;
        let old_items = num(&shop["layout"], "item") as usize;
        let mut slots = shop["slots"]
            .as_array()
            .ok_or("missing shop slots")?
            .clone();
        if old_chess.checked_add(old_items) != Some(slots.len()) {
            return Err("inconsistent shop layout".into());
        }
        let layout = &next.layout;
        if layout.chess > old_chess || layout.item > old_items {
            let mut items = slots.split_off(old_chess);
            slots.resize(old_chess.max(layout.chess), Value::Null);
            items.resize(old_items.max(layout.item), Value::Null);
            player["shop"]["layout"] = json!({"chess":slots.len(),"item":items.len()});
            slots.append(&mut items);
            player["shop"]["slots"] = Value::Array(slots);
            player["freezeBlocked"] = json!(false);
        }
        player["shop"]["level"] = json!(level + 1);
        player["shop"]["upgradePrice"] = json!(next.upgrade);
        increment(player, "funds", -price);
        increment(&mut player["round"], "spent", price);
        if player["stats"].is_object() {
            increment(&mut player["stats"], "gold", price);
        }
        if num(&player["counters"], "command:discount:doneLevel") > 0 {
            player["counters"]["command:discount"] = json!(0);
            player["counters"]["command:discount:doneLevel"] = json!(0);
        }
        Ok(())
    }
}

pub(super) fn gain_funds(player: &mut Value, gain: i64) {
    increment(player, "funds", gain);
    increment(player, "fundsGained", gain);
    if player["stats"].is_object() {
        increment(&mut player["stats"], "fundsGained", gain);
    }
}

fn equip(
    player: &mut Value,
    slot: usize,
    target: usize,
    book: &OpeningBook,
    meta: &mut Rng,
) -> Result<(), String> {
    let (area, index) = operator_slot(player, target)?;
    let item = player["temp"][slot].take();
    let id = item["id"].as_str().ok_or("empty equipment slot")?;
    let cards = &book.rules.round_rules.card_stats;
    let effect = &cards[id]["equip"];
    let operator = &mut player[area][index];
    let card = &cards[operator["id"].as_str().ok_or("empty equipment target")?];
    let capacity = card["unit"]["slots"]
        .as_u64()
        .filter(|size| *size > 0)
        .ok_or("no equipment slots")?;
    let items = operator["items"]
        .as_array_mut()
        .ok_or("not an equipment target")?;
    if items.len() >= capacity as usize {
        items.remove(0);
    }
    let params = &effect["params"];
    match effect["key"].as_str() {
        Some("passive") => items.push(item),
        Some("equip_destory_gain_random_coin") => {
            let low = num(params, "min");
            let high = num(params, "max").max(low);
            gain_funds(player, low + meta.int((high - low + 1) as usize) as i64);
        }
        Some("use_equip_next_gold") => increment(player, "pendingFunds", num(params, "count")),
        Some("use_equip_bond_layer") => {
            for bond in card["bonds"]
                .as_array()
                .into_iter()
                .flatten()
                .filter_map(Value::as_str)
            {
                super::combat::add_layers(player, book, bond, num(params, "layer"), false)?;
            }
        }
        _ => return Err(format!("unsupported equipment effect for {id}")),
    }
    if player["stats"].is_object() {
        increment(&mut player["stats"], "itemsEquipped", 1);
    } else {
        increment(player, "itemsEquipped", 1);
    }
    Ok(())
}

fn operator_slot(player: &Value, slot: usize) -> Result<(&'static str, usize), String> {
    match slot {
        0..=9 => Ok(("hand", slot)),
        10..=17 => Ok(("board", board_index(player, slot - 10)?)),
        _ => Err("invalid tactical operator slot".into()),
    }
}

fn board_index(player: &Value, slot: usize) -> Result<usize, String> {
    deployed(player)
        .get(slot)
        .map(|entry| entry.0)
        .ok_or_else(|| "empty tactical board slot".into())
}
