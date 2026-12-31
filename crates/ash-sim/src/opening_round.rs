//! Regulation R1 handoff: confirm an empty DIY roster, build its wave, then run
//! every player's startRound in seat order up to Match's first onRoundStart dispatch.
use super::{MatchOpening, OpeningBook};
use crate::{rng::Rng, shop_pool::ShopPool};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::collections::BTreeMap;
use std::sync::{Arc, OnceLock};
#[path = "opening_combat.rs"]
mod combat;
#[path = "opening_inventory.rs"]
mod inventory;
#[path = "opening_next.rs"]
mod next;
#[path = "opening_promotion.rs"]
mod promotion;
#[path = "opening_purchase.rs"]
mod purchase;

// The catalog lists every registered grant. Only skip hooks whose schedule is
// known and inactive. Unknown hooks must reach the unsupported-effect guard.
fn prep_due(key: &str, p: &Value, round: u8) -> bool {
    let Some(at) = p["round"].as_i64().filter(|&v| v > 0) else {
        return true;
    };
    match key {
        "preparation_start_gain_chess_from_round"
        | "prep_start_gain_chess_from_pool_in_round"
        | "prep_start_random_equip_in_round" => i64::from(round) == at,
        "preparation_start_gain_chess_every_n_round"
        | "round_start_gain_char_chess_in_shop_every_n_round"
        | "preparation_start_add_special_goods_every_n_round" => i64::from(round) % at == 0,
        _ => true,
    }
}

fn round_start_due(key: &str, p: &Value, round: u8) -> bool {
    if key != "gain_bond_char_per_round" {
        return true;
    }
    let Some(start) = p["round"].as_i64().filter(|&v| v > 0) else {
        return true;
    };
    let every = p["preround"].as_i64().unwrap_or(1).max(1);
    let elapsed = i64::from(round) - start;
    elapsed >= 0 && elapsed % every == 0
}

// Global events iterate deployed chess first, then hand chess. Individual
// gain, sale and price events have separate dispatch semantics.
fn event_owners(ps: &Value) -> impl Iterator<Item = (bool, &Value)> {
    (0..4)
        .rev()
        .flat_map(|row| (0..9).map(move |col| row * 9 + col))
        .filter_map(|i| ps["board"].get(i).map(|piece| (true, piece)))
        .chain(
            ps["hand"]
                .as_array()
                .into_iter()
                .flatten()
                .map(|p| (false, p)),
        )
        .filter(|(_, piece)| piece["kind"] == "chess")
}

fn event_applies(garrison: &Value, deployed: bool) -> bool {
    deployed || garrison["str"]["conditionkey"] != "character_target_inboard"
}

#[derive(Deserialize, Serialize)]
struct Layout {
    chess: usize,
    item: usize,
}
#[derive(Deserialize)]
struct ShopLevel {
    layout: Layout,
    upgrade: i64,
}
#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct PromotionReward {
    count: usize,
    tier_offset: i64,
    max_tier: u8,
    price: i64,
}
#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
pub(super) struct ModeRound {
    reward: PromotionReward,
    golden_copies: u32,
    dp: Value,
    r1_draft: bool,
    #[serde(skip)]
    empty_bonds: OnceLock<Value>,
    draft_rounds: Vec<u8>,
    pub(super) max_level: u8,
    price_book: usize,
    levels: Vec<ShopLevel>,
    income: i64,
    incomes: Vec<i64>,
    lp_cap: i64,
    has_diy_bring: bool,
}
#[derive(Deserialize)]
struct Item {
    tier: usize,
    bond: Option<String>,
    price: i64,
    cap: Option<i64>,
}
#[derive(Deserialize)]
struct Prices {
    chess: BTreeMap<String, i64>,
    items: BTreeMap<String, Item>,
}
#[derive(Deserialize)]
struct Command {
    effects: Effects,
    cost: i64,
    next: Option<String>,
    unlock: Option<String>,
    params: Vec<Value>,
}
#[derive(Deserialize)]
struct Band {
    effects: Effects,
    income: Vec<(String, Value)>,
    first: Option<String>,
}
#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct Effects {
    buffs: Vec<(String, Value)>,
    end_hooks: Vec<String>,
    merge: Vec<String>,
    round: Vec<(String, Value)>,
    prep: Vec<(String, Value)>,
    price: Vec<(String, Value)>,
    refresh: Vec<(String, Value)>,
    sale: Vec<String>,
    upgrade: Vec<String>,
    purchase: Vec<(String, Value)>,
    devices: Vec<(String, bool)>,
    command_draft: bool,
}
type ShopTemplates = BTreeMap<&'static str, ([f32; 28], u32)>;

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
pub(super) struct RoundRules {
    #[serde(skip)]
    pub(super) shop_templates: OnceLock<ShopTemplates>,
    pub(super) card_stats: BTreeMap<String, Value>,
    pub(super) enemy_stats: BTreeMap<String, Value>,
    pub(super) deput_layers: Option<[i64; 2]>,
    pub(super) skillful_refresh_threshold: Option<i64>,
    prices: Vec<Prices>,
    band_opening: BTreeMap<String, Band>,
    skills: BTreeMap<String, Command>,
    entries: BTreeMap<String, Value>,
}
#[derive(Clone, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct RoundOpening {
    pub(super) phase: String,
    pub(super) round: u8,
    pub(super) wave: Arc<Value>,
    #[serde(skip)]
    pub(super) wave_preview: OnceLock<Result<Arc<super::wire::WavePreview>, String>>,
    #[serde(deserialize_with = "super::snapshot::streams")]
    rng: BTreeMap<&'static str, Rng>,
    pub(super) seats: Vec<Value>,
    // R1 starts with the same empty bonds on every seat. Materialize a private
    // copy only for live preparation or when exporting a round-start snapshot.
    #[serde(skip)]
    initial_bonds: Option<&'static Value>,
    // A teammate's public ID is stable until that seat changes or a round starts.
    #[serde(skip)]
    pub(super) teammate_bonds: [OnceLock<u32>; 4],
    #[serde(skip_serializing_if = "Option::is_none")]
    normal_receipts: Option<Value>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    post_combat: Option<Value>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    settlement: Option<Value>,
}

impl RoundRules {
    pub(super) fn check_post_move_command(&self, ps: &Value, round: u8) -> Result<(), String> {
        let band = ps["band"].as_str().ok_or("missing prep band")?;
        let expected = self.walk_command(
            &self.band_opening[band],
            i64::from(round),
            ps["shop"]["level"].as_i64().ok_or("missing shop level")?,
            ps["stats"]["gold"]
                .as_i64()
                .or(ps["round"]["spent"].as_i64())
                .unwrap_or(0),
            &ps["bonds"],
            |_, _| {},
        )?;
        let active = &ps["command"]["currentEffectId"];
        if !expected.map_or_else(|| active.is_null(), |id| active == id) {
            return Err("R1 command upgrade after placement".into());
        }
        Ok(())
    }
    fn effects(&self, seat: &Value) -> &Effects {
        if let Some(id) = seat["command"]["currentEffectId"].as_str() {
            &self.skills[id].effects
        } else {
            &self.band_opening[seat["band"].as_str().unwrap()].effects
        }
    }

    pub(super) fn first_price(&self, seat: &Value, slot: &Value, round: u8) -> Result<i64, String> {
        let id = slot["id"].as_str().ok_or("missing opening shop card")?;
        let mut price = slot["basePrice"]
            .as_i64()
            .ok_or("missing opening shop price")?;
        for g in self.card_stats[id]["garrisons"]
            .as_array()
            .into_iter()
            .flatten()
            .filter(|g| g["event"] == "onPrice")
        {
            if g["key"] != "SERVER_CHESS_PRICE" {
                return Err(format!("unmapped card price hook {}", g["key"]));
            }
            price = (price - g["bb"]["price"].as_i64().unwrap_or(0)).max(0);
        }
        for (key, p) in &self.effects(seat).price {
            match key.as_str() {
                "first_buy_in_round_char_price_change" | "round_buy_bond_char_price" => {
                    if slot["kind"] == "chess"
                        && seat["counters"]["band:sciurus:r"] != round
                        && self.card_stats[id]["bonds"]
                            .as_array()
                            .is_some_and(|bs| bs.contains(&p["bond"]))
                    {
                        price = price.min(p["price"].as_i64().unwrap_or(1));
                    }
                }
                _ => return Err(format!("unmapped starting shop price {key}")),
            }
        }
        Ok(price)
    }
    pub(super) fn attach_items(&self, pool: &mut ShopPool, mode: &ModeRound) {
        pool.attach_items(
            self.prices[mode.price_book]
                .items
                .iter()
                .map(|(id, s)| (s.tier, id.clone(), s.bond.clone())),
        );
    }

    fn command(
        &self,
        band_id: &str,
        band: &Band,
        round: i64,
        level: i64,
        spent: i64,
        bonds: &Value,
    ) -> Result<Value, String> {
        let mut records = serde_json::Map::new();
        let Some(id) = self.walk_command(band, round, level, spent, bonds, |id, cost| {
            records.insert(
                id.to_owned(),
                json!({"currentCost":cost,"used":0,"round":round,"readyRound":0,"totalUsed":0}),
            );
        })?
        else {
            return Ok(Value::Null);
        };
        let mut command = json!({"bandId":band_id,"currentEffectId":id,"swapped":false});
        command["records"] = Value::Object(records);
        Ok(command)
    }

    // Re-checking a move only needs the current ID. Populate command records
    // once at round start, using the same unlock and cycle checks on both paths.
    fn walk_command<'a>(
        &'a self,
        band: &'a Band,
        round: i64,
        level: i64,
        spent: i64,
        bonds: &Value,
        mut visit: impl FnMut(&str, i64),
    ) -> Result<Option<&'a str>, String> {
        let Some(mut id) = band.first.as_deref() else {
            return Ok(None);
        };
        let mut seen = Vec::new();
        loop {
            let row = self
                .skills
                .get(id)
                .ok_or_else(|| format!("missing command row {id}"))?;
            // The pinned upgrade graph is acyclic. Refuse a conflicting data row rather than looping.
            if seen.contains(&id) {
                return Err(format!("command upgrade cycle at {id}"));
            }
            visit(id, row.cost);
            let Some(next) = &row.next else {
                break;
            };
            let param = |idx: usize| {
                row.params
                    .get(idx)
                    .and_then(|v| v.as_i64().or_else(|| v.as_str()?.parse().ok()))
            };
            let unlock = match row.unlock.as_deref() {
                Some("band_skill_load_by_round") => param(0).is_some_and(|n| round >= n),
                Some("band_skill_load_by_shop_lv") => param(0).is_some_and(|n| level >= n),
                Some("band_skill_load_by_coin_cost") => param(0).is_some_and(|n| spent >= n),
                Some("band_skill_load_by_bond_act_count") => row
                    .params
                    .first()
                    .and_then(Value::as_str)
                    .zip(param(1))
                    .is_some_and(|(b, n)| bonds[b]["count"].as_i64().unwrap_or(0) >= n),
                _ => false,
            };
            if !unlock {
                break;
            }
            seen.push(id);
            id = next;
        }
        Ok(Some(id))
    }
}

fn income(band: &Band, round: i64, base: i64, funds: i64) -> Result<i64, String> {
    let mut value = base;
    for (key, params) in &band.income {
        let n = |field: &str, default: i64| params[field].as_i64().unwrap_or(default);
        match key.as_str() {
            "give_coin_in_round" => {
                if n("round", -1) == round {
                    value = n("coin", 0).max(0);
                }
            }
            "coin_carry_over" => {
                let cap = n("capital", 0);
                if cap > 0 && funds >= cap {
                    value += (funds / cap * n("interest", 0))
                        .min(n("max", i64::MAX))
                        .max(0);
                }
            }
            _ => return Err(format!("unmapped onIncome hook {key}")),
        }
    }
    Ok(value.max(0))
}

fn held_items(player: &Value) -> impl Iterator<Item = &Value> {
    let row = |area: &str| player[area].as_array().into_iter().flatten();
    row("temp").filter(|item| !item.is_null()).chain(
        row("hand")
            .chain(row("board"))
            .flat_map(|piece| piece["items"].as_array().into_iter().flatten()),
    )
}

fn shop_row(
    pool: &ShopPool,
    mode: &ModeRound,
    prices: &Prices,
    rng: &mut Rng,
    level: u8,
    previous: Option<&Value>,
    seats: &[Value],
) -> Result<Value, String> {
    let index = level.checked_sub(1).ok_or("invalid shop level")?;
    let spec = mode
        .levels
        .get(usize::from(index))
        .ok_or("invalid shop level")?;
    let layout = &spec.layout;
    let mut held = BTreeMap::<&str, i64>::new();
    for item in seats.iter().flat_map(held_items) {
        let id = item["id"].as_str().ok_or("missing held equipment id")?;
        *held.entry(id).or_default() += 1;
    }
    let mut slots = Vec::with_capacity(layout.chess + layout.item);
    let slot = |kind, id: &str, price| json!({"kind":kind,"id":id,"basePrice":price,"frozen":false,"sold":false});
    let keep = |index: usize| {
        let old = &previous?["slots"][index];
        if old["frozen"] != true || old["sold"] == true {
            return None;
        }
        let mut kept = old.clone();
        kept["frozen"] = json!(false);
        Some(kept)
    };
    for index in 0..layout.chess {
        if let Some(kept) = keep(index) {
            slots.push(kept);
            continue;
        }
        slots.push(
            pool.roll(rng, level, None)
                .map(|idx| {
                    let id = pool.id(idx);
                    slot("chess", id, prices.chess[id])
                })
                .unwrap_or(Value::Null),
        );
    }
    for index in 0..layout.item {
        if let Some(kept) = keep(layout.chess + index) {
            slots.push(kept);
            continue;
        }
        slots.push(
            pool.roll_item(
                rng,
                level,
                |id| {
                    prices.items[id]
                        .cap
                        .is_none_or(|cap| cap > held.get(id).copied().unwrap_or(0))
                },
                None,
            )
            .map(|id| slot("item", id, prices.items[id].price))
            .unwrap_or(Value::Null),
        );
    }
    let mut shop = json!({"level":level,"upgradePrice":spec.upgrade,"frozen":false,"freeRefreshes":0,
        "refreshSeq":1,"specialRefresh":false,"specialRefreshCharges":0,"layout":layout});
    shop["slots"] = Value::Array(slots);
    Ok(shop)
}

impl MatchOpening {
    pub fn ready(&mut self, seat: usize) -> Result<Option<Vec<u8>>, String> {
        if self.prep_seat != Some(seat) {
            return Err("inactive prep seat".into());
        }
        let state = self.prep_live.as_mut().ok_or("prep is not open")?;
        state.seats[seat]["ready"] = json!(true);
        let n = state.seats[seat]["prepSteps"].as_u64().unwrap_or(0);
        state.seats[seat]["prepSteps"] = json!(n + 1);
        let next = state.seats.iter().position(|p| p["ready"] != true);
        let wire = next
            .map(|id| self.visible_wire_for(id, self.prep_live.as_ref()))
            .transpose();
        match wire {
            Ok(wire) => {
                // Normal promotion choices expire at the end of this preparation.
                self.prep_live.as_mut().unwrap().seats[seat]
                    .as_object_mut()
                    .unwrap()
                    .remove("offers");
                self.prep_seat = next;
                Ok(wire)
            }
            Err(error) => {
                let ps = &mut self.prep_live.as_mut().unwrap().seats[seat];
                ps["ready"] = json!(false);
                ps["prepSteps"] = json!(n);
                Err(error)
            }
        }
    }
    pub fn ready_snapshot(&self) -> Result<Value, String> {
        let s = self.prep_live.as_ref().ok_or("prep is not open")?;
        Ok(
            json!({"uidSeq":self.uid_seq,"active":self.prep_seat,"rng":self.rng,"seats":s.seats.iter().map(|p|json!({
            "ready":p["ready"],"hand":p["hand"],"temp":p["temp"],"board":p["board"],"funds":p["funds"],"round":p["round"],
            "bonds":p["bonds"],"shop":p["shop"],"command":p["command"],"layers":p["layers"],"counters":p["counters"]
        })).collect::<Vec<_>>() }),
        )
    }
    /// Reach the first human prep decision on a default, empty DIY roster. Diagnostic
    /// and Gym callers share these guards for hooks that acquire pieces or open choices.
    pub fn first_prep_wire(&mut self) -> Result<Vec<u8>, String> {
        if let Some(state) = &self.prep_live {
            return self
                .visible_wire_for(self.prep_seat.ok_or("no active prep seat")?, Some(state));
        }
        let state = self
            .round_state
            .as_ref()
            .ok_or("R1 player startRound has not run")?;
        let rules = &OpeningBook::pinned()?.rules.round_rules;
        for seat in &state.seats {
            let band = &rules.band_opening[seat["band"].as_str().ok_or("missing opening band")?];
            if let Some((alias, _)) = band.effects.devices.first() {
                return Err(format!("unmapped R1 team device override {alias}"));
            }
            for (key, p) in &rules.effects(seat).round {
                match key.as_str() {
                    _ if !round_start_due(key, p, 1) => {}
                    "round_start_bond_check_gain_layer"
                    | "round_start_activate_char_chess_effect_in_board" => {}
                    _ => return Err(format!("unmapped active onRoundStart rule {key}")),
                }
            }
        }
        if self.config.round_one.r1_draft {
            return Err("R1 adaptation card draft".into());
        }
        let mut gifts = Vec::new();
        for (index, seat) in state.seats.iter().enumerate() {
            let effects = rules.effects(seat);
            for (key, p) in &effects.prep {
                let due = prep_due(key, p, 1);
                if due
                    && self.mode == "mode_multi_abyss"
                    && key == "preparation_start_gain_chess_from_round"
                {
                    // The two starting gifts are off-pool, non-deck pieces.
                    // Reject changes to this contract before allocating any UID.
                    let id = match seat["band"].as_str() {
                        Some("band_pith") => "chess_char_3_22_a",
                        Some("band_mech") => "chess_char_5_22_a",
                        _ => return Err(format!("unmapped active onPrepStart rule {key}")),
                    };
                    let card = &rules.card_stats[id];
                    if p != &json!({"type":"char","chess":id,"round":1,"count":1})
                        || card["garrisons"] != json!([])
                        || card["traitEvents"] != json!([])
                        || self.pool.ids().any(|other| other == id)
                        || self.banned.iter().any(|other| other == id)
                        || gifts.iter().any(|&(i, _)| i == index)
                    {
                        return Err(format!("unsupported R1 starting gift {id}"));
                    }
                    gifts.push((index, id));
                } else if due {
                    return Err(format!("unmapped active onPrepStart rule {key}"));
                }
            }
            if rules.band_opening[seat["band"].as_str().ok_or("missing opening band")?]
                .effects
                .command_draft
            {
                return Err("R1 gain_band_skill_from_pool_in_prep command draft".into());
            }
        }
        let mut prep = state.clone();
        if let Some(bonds) = prep.initial_bonds.take() {
            for seat in &mut prep.seats {
                seat["bonds"] = bonds.clone();
            }
        }
        prep.phase = "PREP".into();
        for seat in &mut prep.seats {
            seat["hand"] = Value::Array(vec![Value::Null; 10]);
            seat["temp"] = Value::Array(vec![Value::Null; 5]);
            seat["board"] = Value::Array(vec![Value::Null; 36]);
            seat["moves"] = json!({});
            seat["visited"] = json!({});
            seat["counters"] = json!({});
            seat["layers"] = json!({});
            seat["prepSteps"] = json!(0);
        }
        let mut uid = self.uid_seq;
        for (index, id) in gifts {
            uid += 1;
            let player = &mut prep.seats[index];
            player["hand"][9] = json!({
                "uid":uid,"id":id,"kind":"chess","items":[],"poolCopies":0,
                "boughtRound":1,"meta":{}
            });
            player["round"]["gainedChess"] = json!(1);
        }
        let wire = self.visible_wire_for(0, Some(&prep))?;
        self.uid_seq = uid;
        self.prep_live = Some(prep);
        self.prep_seat = Some(0);
        Ok(wire)
    }
    fn normal_wave(&self, book: &OpeningBook, round: usize) -> Result<Value, String> {
        let wave = book
            .waves
            .for_mode(self.mode)
            .map_err(|e| e.to_string())?
            .field(&self.schedule, round, self.config.solo)
            .map_err(|e| e.to_string())?;
        let mut wave = serde_json::to_value(wave).map_err(|e| e.to_string())?;
        let pick = self.schedule.picks.get(round).and_then(Option::as_ref);
        wave["pick"] = json!(pick);
        let mut entries = json!({"ground":null,"fly":null});
        if let Some(pick) = pick {
            let mut e = book
                .rules
                .round_rules
                .entries
                .get(pick.key)
                .cloned()
                .ok_or_else(|| format!("missing faction entry {}", pick.key))?;
            e["pick"] = json!(pick);
            entries[if pick.fly { "fly" } else { "ground" }] = e;
        }
        wave["entries"] = entries;
        Ok(wave)
    }

    /// Close the strategy draft and execute the R1 wave and all seats' startRound calls.
    /// Return the boundary before the first onRoundStart callback.
    pub fn start_round_one(&mut self) -> Result<Value, String> {
        self.ensure_round_one()?;
        self.round_snapshot()
    }

    pub(super) fn round_snapshot(&self) -> Result<Value, String> {
        let mut state = serde_json::to_value(&self.round_state).map_err(|e| e.to_string())?;
        if let Some(bonds) = self.round_state.as_ref().and_then(|s| s.initial_bonds) {
            for seat in state["seats"].as_array_mut().unwrap() {
                seat["bonds"] = bonds.clone();
            }
        }
        Ok(state)
    }

    pub(super) fn ensure_round_one(&mut self) -> Result<(), String> {
        if self.active().is_some() {
            return Err("a strategy seat is still to pick".into());
        }
        if self.round_state.is_none() {
            let book = OpeningBook::pinned()?;
            let rules = &book.rules.round_rules;
            let mode = &self.config.round_one;
            let wave = self.normal_wave(book, 1)?;
            let mut rng = self.rng.clone();
            let shop_rng = rng.get_mut("shop").unwrap();
            let bonds = mode.empty_bonds.get_or_init(|| {
                let rows = book
                    .rules
                    .features
                    .bond_ids()
                    .filter(|id| !self.config.off.iter().any(|off| off == id))
                    .map(|id| {
                        (
                            id.to_owned(),
                            json!({"count":0,"active":false,"tier":0,"layers":0}),
                        )
                    })
                    .collect();
                Value::Object(rows)
            });
            let mut seats = Vec::with_capacity(self.seats.len());
            for (seat, ps) in self.seats.iter().enumerate() {
                let id = ps.band.ok_or("seat has no strategy")?;
                let band = rules
                    .band_opening
                    .get(id)
                    .ok_or_else(|| format!("missing starting band {id}"))?;
                let funds = income(band, 1, mode.income, 0)?;
                let shop = shop_row(
                    &self.pool,
                    mode,
                    &rules.prices[mode.price_book],
                    shop_rng,
                    1,
                    None,
                    &[],
                )?;
                let command = rules.command(id, band, 1, 1, 0, bonds)?;
                // Move the newly constructed shop and command into the seat.
                // Passing them to json! serializes both trees a second time.
                let mut state = json!({"seat":seat,"band":id,"lp":ps.lp,"funds":funds,"fundsGained":funds,
                    "round":{"refreshes":0,"buys":0,"sells":0,"spent":0,"gainedChess":0,"arts":0},
                    "ready":false,"diyBring":if mode.has_diy_bring{json!([])}else{Value::Null}});
                state["shop"] = shop;
                state["command"] = command;
                seats.push(state);
            }
            self.rng = rng.clone();
            self.round_state = Some(RoundOpening {
                phase: "ROUND_START".into(),
                round: 1,
                wave: Arc::new(wave),
                wave_preview: OnceLock::new(),
                rng,
                seats,
                initial_bonds: Some(bonds),
                teammate_bonds: Default::default(),
                normal_receipts: None,
                post_combat: None,
                settlement: None,
            });
        }
        Ok(())
    }
}
