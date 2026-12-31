//! Seat-local JSON adapter for native rules and heuristics. Diagnostics like
//! purchase_state contain the future RNG and shared stock and must not reach a policy.
use super::{MatchOpening, OpeningBook, TILES, deployed, placement::DIRECTIONS};
use serde_json::{Value, json};

fn position(i: usize) -> (usize, usize) {
    (9 + i / 9, 2 + i % 9)
}

fn number(obj: &Value, key: &str) -> Result<usize, String> {
    obj[key]
        .as_u64()
        .and_then(|x| usize::try_from(x).ok())
        .ok_or_else(|| format!("expected an unsigned integer for {key}"))
}

fn find(ps: &Value, area: &str, uid: u64) -> Option<usize> {
    ps[area].as_array()?.iter().position(|p| p["uid"] == uid)
}

// Project a piece rather than forwarding the match's internal pool bookkeeping,
// past effects and arbitrary metadata. Only board units have a facing.
fn visible_piece(piece: &mut Value, tile: Option<usize>) -> Result<(), String> {
    if piece.is_null() {
        return Ok(());
    }
    let mut shown = json!({"uid":piece["uid"],"id":piece["id"],"kind":piece["kind"]});
    let items = piece["items"]
        .as_array()
        .into_iter()
        .flatten()
        .map(|i| json!({"uid":i["uid"],"id":i["id"]}))
        .collect();
    shown["items"] = Value::Array(items);
    if let Some(amount) = piece["meta"]["sellPrice"].as_f64() {
        shown["sellPrice"] = json!(amount.max(0.0) as u64);
    }
    if piece["kind"] == "token" {
        shown["ownerUid"] = piece["ownerUid"].clone();
        shown["count"] = json!(piece["count"].as_u64().unwrap_or(1));
    }
    if let Some(i) = tile {
        let (row, col) = position(i);
        shown["row"] = json!(row);
        shown["col"] = json!(col);
        shown["dir"] = piece["dir"].clone();
    }
    if shown["uid"].as_u64().is_none() || !shown["id"].is_string() {
        return Err("invalid visible piece".into());
    }
    *piece = shown;
    Ok(())
}

fn operator(ps: &Value, action: &Value, key: &str) -> Result<usize, String> {
    let uid = action[key].as_u64().ok_or("missing operator uid")?;
    find(ps, "hand", uid)
        .or_else(|| {
            deployed(ps)
                .iter()
                .position(|(_, p)| p["uid"] == uid)
                .map(|i| 10 + i)
        })
        .ok_or_else(|| "operator is not owned by the active seat".into())
}

impl MatchOpening {
    /// Public stage geometry and the acting seat's current preparation only.
    /// Board, tiles, bench and equipment slots keep their original indices.
    pub fn prep_view(&self, seat: usize) -> Result<Value, String> {
        if self.prep_seat() != Some(seat) {
            return Err("inactive prep seat".into());
        }
        let state = self.prep_live.as_ref().ok_or("prep is not open")?;
        let ps = &state.seats[seat];
        let rules = &OpeningBook::pinned()?.rules;
        let board = &rules.features.stage_facts[self.schedule.stage_id];
        let tiles: Vec<_> = board
            .tiles
            .iter()
            .enumerate()
            .map(|(i, tile)| {
                let (row, col) = position(i);
                json!({"row":row,"col":col,"cls":tile.cls})
            })
            .collect();
        if tiles.len() != TILES {
            return Err("unexpected normal field dimensions".into());
        }
        let mut view = json!({
            "round":state.round,"seat":seat,"stage":self.schedule.stage_id,
            "deployCap":self.config.visible.deploy_cap as usize,"tiles":tiles,
            "band":ps["band"],"lp":ps["lp"],"funds":ps["funds"],
            "bonds":ps["bonds"],"hand":ps["hand"],"temp":ps["temp"],"board":ps["board"],
            "shop":ps["shop"],
            "stats":{"merges":ps["stats"]["merges"].as_u64().or_else(||ps["round"]["merges"].as_u64()).unwrap_or_default()},
            "disabled":self.disabled
        });
        for area in ["board", "hand", "temp"] {
            let pieces = view[area].as_array_mut().ok_or("missing inventory")?;
            for (i, piece) in pieces.iter_mut().enumerate() {
                visible_piece(piece, (area == "board").then_some(i))?;
            }
        }
        let shop = &mut view["shop"];
        shop.as_object_mut()
            .ok_or("missing shop")?
            .retain(|key, _| {
                matches!(
                    key.as_str(),
                    "level"
                        | "upgradePrice"
                        | "freeRefreshes"
                        | "frozen"
                        | "refreshSeq"
                        | "specialRefresh"
                        | "slots"
                )
            });
        if let Some(q) = ps["offers"].as_array().filter(|q| !q.is_empty()) {
            shop["rewardOffer"] = q[0].clone();
            shop["rewardOffer"]["queued"] = json!(q.len() - 1);
        }
        let free = shop["freeRefreshes"].as_u64().unwrap_or(0) > 0;
        shop["refreshPrice"] = json!(if free {
            0
        } else {
            self.config.visible.refresh as i64
        });
        for slot in shop["slots"].as_array_mut().ok_or("missing slots")? {
            if !slot.is_null() {
                slot["price"] = json!(rules.round_rules.first_price(ps, slot, state.round)?);
                slot.as_object_mut()
                    .ok_or("missing slot")?
                    .retain(|key, _| {
                        matches!(
                            key.as_str(),
                            "id" | "kind" | "price" | "basePrice" | "sold" | "frozen"
                        )
                    });
            }
        }
        Ok(view)
    }

    /// Submit one explicit preparation command. A successful Ready only ends
    /// this seat's decision. The caller still has to run fields and settlement.
    pub fn prep_command(&mut self, seat: usize, action: &Value) -> Result<(), String> {
        if self.prep_seat() != Some(seat) {
            return Err("inactive prep seat".into());
        }
        let ps = &self.prep_live.as_ref().ok_or("prep is not open")?.seats[seat];
        match action["t"].as_str().ok_or("missing command")? {
            "g.reward" => {
                self.claim_reward(seat, number(action, "idx")?)?;
            }
            "g.buy" => {
                let slot = number(action, "slot")?;
                if ps["shop"]["slots"].get(slot).is_none() {
                    return Err("unknown shop slot".into());
                }
                self.buy(seat, slot)?;
            }
            "g.refresh" => {
                self.refresh(seat)?;
            }
            "g.freeze" => {
                self.freeze(seat)?;
            }
            "g.levelUp" => {
                self.inventory_action(seat, 6, 0)?;
            }
            "g.sell" => {
                self.inventory_action(seat, 8 + operator(ps, action, "uid")?, 0)?;
            }
            "g.destroy" | "g.equip" => {
                let equip = action["t"] == "g.equip";
                let uid = action[if equip { "itemUid" } else { "uid" }]
                    .as_u64()
                    .ok_or("missing item uid")?;
                let slot =
                    find(ps, "temp", uid).ok_or("item is not in the active seat's inventory")?;
                if equip {
                    self.inventory_action(seat, 32 + slot, operator(ps, action, "targetUid")?)?;
                } else {
                    self.inventory_action(seat, 26 + slot, 0)?;
                }
            }
            "g.move" => {
                let source = operator(ps, action, "uid")?;
                let to = &action["to"];
                match to["area"].as_str() {
                    Some("board") => {
                        let row = number(to, "row")?;
                        let col = number(to, "col")?;
                        if !(9..=12).contains(&row) || !(2..=10).contains(&col) {
                            return Err("outside normal field".into());
                        }
                        let dir = DIRECTIONS
                            .iter()
                            .position(|&d| action["dir"] == d)
                            .ok_or("invalid direction")?;
                        self.place(seat, source, (row - 9) * 9 + col - 2, dir)?;
                    }
                    Some("hand") if source >= 10 => {
                        let slot = number(to, "idx")?;
                        if ps["hand"]
                            .as_array()
                            .and_then(|a| a.iter().position(Value::is_null))
                            != Some(slot)
                        {
                            return Err(
                                "native retreat supports only the first empty hand slot".into()
                            );
                        }
                        self.inventory_action(seat, 55 + source - 10, 0)?;
                    }
                    _ => return Err("unsupported move destination".into()),
                }
            }
            "g.ready" if action["ready"] == true => {
                self.ready(seat)?;
            }
            cmd => return Err(format!("unsupported native preparation command {cmd}")),
        }
        Ok(())
    }
}
