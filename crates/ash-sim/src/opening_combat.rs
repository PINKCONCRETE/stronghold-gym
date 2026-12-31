//! Match-owned R1 normal fields. Physical board order is the order in PlayerState.battleInput.
use super::*;
use crate::{raw_field::FieldCatalog, rng::derive_seed};
use rayon::{ThreadPool, prelude::*};
use serde_json::Map;
#[path = "opening_unite.rs"]
mod unite;

fn number(v: &Value, k: &str) -> i64 {
    v[k].as_i64().unwrap_or(0)
}
fn array(v: &Value) -> &[Value] {
    v.as_array().map(Vec::as_slice).unwrap_or(&[])
}
fn buff<'a>(effects: &'a Effects, key: &str) -> Option<&'a Value> {
    effects.buffs.iter().find(|(k, _)| k == key).map(|(_, p)| p)
}
fn board(ps: &Value) -> Vec<(usize, &Value)> {
    (0..4)
        .rev()
        .flat_map(|r| (0..9).map(move |c| r * 9 + c))
        .filter_map(|i| (!ps["board"][i].is_null()).then_some((i, &ps["board"][i])))
        .collect()
}

pub(super) fn add_layers(
    ps: &mut Value,
    book: &OpeningBook,
    id: &str,
    count: i64,
    require_active: bool,
) -> Result<(), String> {
    let facts = &book.rules.features;
    if count <= 0
        || !facts.bond_ids().any(|b| b == id)
        || facts.no_stack(id)
        || require_active && ps["bonds"][id]["active"] != true
    {
        return Ok(());
    }
    let before = number(&ps["layers"], id);
    let after = (before + count).min(999);
    if after <= before {
        return Ok(());
    }
    if ps["bonds"][id]["active"] == true && matches!(id, "visiShip" | "miraShip" | "victoriaShip") {
        return Err(format!("R1 onPrepEnd layer milestone {id}"));
    }
    ps["layers"][id] = json!(after);
    if let Some(b) = ps["bonds"].get_mut(id) {
        b["layers"] = json!(after);
    }
    Ok(())
}

fn end_prep(ps: &mut Value, book: &OpeningBook, rng: &mut Rng, round: u8) -> Result<(), String> {
    let rules = &book.rules.round_rules;
    let effects = rules.effects(ps);
    let board: Vec<_> = board(ps)
        .into_iter()
        .map(|(i, p)| (Some(i), p.clone()))
        .collect();
    ps["counters"]["bondaddon:prepEndedRound"] = json!(round);
    for key in &effects.end_hooks {
        if key != "prep_finish_char_bond_add_layer" {
            return Err(format!("R1 onPrepEnd band hook {key}"));
        }
        let amount = number(
            buff(effects, key).ok_or("missing prep end parameters")?,
            "layer",
        );
        if amount > 0 {
            let mut tiers = BTreeMap::<i64, Vec<&Value>>::new();
            for (_, piece) in &board {
                if piece["kind"] == "chess" {
                    let card = &rules.card_stats[piece["id"].as_str().unwrap()];
                    tiers.entry(number(card, "tier")).or_default().push(card);
                }
            }
            for cards in tiers.values() {
                let card = cards[rng.int(cards.len())];
                for id in array(&card["bonds"]).iter().filter_map(Value::as_str) {
                    add_layers(ps, book, id, amount, true)?;
                }
            }
        }
    }
    if let Some(p) = buff(effects, "skill_cost_round_grow_reset_on_use") {
        let id = ps["command"]["currentEffectId"]
            .as_str()
            .ok_or("missing active command")?
            .to_owned();
        let rec = &mut ps["command"]["records"][id];
        rec["currentCost"] = json!((number(rec, "currentCost") - number(p, "delta")).max(0));
    }
    if ps["bonds"]["deputShip"]["active"] == true {
        let grant = rules.deput_layers.ok_or("missing deputShip layer grant")?;
        let higher = number(&ps["bonds"]["deputShip"], "tier") >= 2;
        let amount = grant[usize::from(higher)];
        for id in book.rules.features.bond_ids() {
            if ps["bonds"][id]["active"] == true {
                add_layers(ps, book, id, amount, true)?;
            }
        }
    }
    let hand = array(&ps["hand"]).to_vec();
    for (idx, piece) in board
        .iter()
        .cloned()
        .chain(hand.into_iter().map(|p| (None, p)))
    {
        if piece["kind"] != "chess" {
            continue;
        }
        let card = &rules.card_stats[piece["id"].as_str().unwrap()];
        if array(&card["traitEvents"]).iter().any(|e| e == "prepEnd") {
            return Err(format!("R1 operator prepEnd trait {}", piece["id"]));
        }
        for g in array(&card["garrisons"])
            .iter()
            .filter(|g| g["event"] == "onPrepEnd")
        {
            let condition = g["str"]["conditionkey"].as_str();
            if idx.is_none() && condition == Some("character_target_inboard") {
                continue;
            }
            let count = number(&g["bb"], "count");
            match g["key"].as_str().unwrap_or("") {
                "SERVER_ADD_BOND" => {
                    if condition == Some("character_same_row") {
                        let row_count = idx.map_or(0, |index| {
                            board
                                .iter()
                                .filter(|(loc, p)| {
                                    p["kind"] == "chess" && loc.unwrap() / 9 == index / 9
                                })
                                .count() as i64
                        });
                        if row_count < number(&g["bb"], "check_count") {
                            continue;
                        }
                    }
                    for id in g["str"]["bond"]
                        .as_str()
                        .unwrap_or("")
                        .split(',')
                        .map(str::trim)
                        .filter(|v| !v.is_empty())
                    {
                        if !array(&g["covered"]).iter().any(|b| b == id) {
                            add_layers(ps, book, id, count, g["requireActive"] == true)?;
                        }
                    }
                }
                "SERVER_ADD_BOND_ACTIVATED_MOST_LAYER" => {
                    let mut best = None;
                    let mut max = -1;
                    for id in book.rules.features.bond_ids() {
                        if ps["bonds"][id]["active"] == true && !book.rules.features.no_stack(id) {
                            let n = number(&ps["layers"], id);
                            if n > max {
                                max = n;
                                best = Some(id);
                            }
                        }
                    }
                    if let Some(id) = best {
                        add_layers(ps, book, id, count, true)?;
                    }
                }
                key => return Err(format!("R1 onPrepEnd garrison {key} on {}", piece["id"])),
            }
        }
    }
    for slot in ps["shop"]["slots"]
        .as_array_mut()
        .ok_or("missing prep shop")?
    {
        if slot["frozen"] != true || slot["sold"] == true {
            *slot = Value::Null;
        }
    }
    if ps["command"].is_null() {
        return Err("R1 funds carry without command".into());
    }
    if buff(effects, "coin_carry_over").is_none() {
        ps["funds"] = json!(0);
    }
    Ok(())
}

fn unit(ps: &Value, card: &Value, piece: &Value) -> Result<Value, String> {
    if piece["kind"] != "chess" {
        return Err(format!("R1 field token {}", piece["id"]));
    }
    let items = array(&piece["items"])
        .iter()
        .map(|item| &item["id"])
        .collect::<Vec<_>>();
    let mut unit = json!({"uid":piece["uid"],"kind":"chess","chessId":piece["id"],"items":items,"dir":piece["dir"].as_str().unwrap_or("RIGHT")});
    for (key, v) in card["fieldLoadout"]
        .as_object()
        .ok_or("missing native default loadout")?
    {
        if matches!(key.as_str(), "skillIndex" | "moduleId") || !v.is_null() {
            unit[key] = v.clone();
        }
    }
    let mut tags = Map::new();
    for g in array(&card["garrisons"])
        .iter()
        .filter(|g| g["tag"] == true)
    {
        let key = g["key"].as_str().unwrap_or("");
        let n = match key {
            "SERVER_ADD_BOND_METHOD" if g["str"]["add_method"] == "round_gain_char" => {
                number(&ps["round"], "gainedChess")
            }
            "SERVER_ADD_REFRESH_CNT_MULTIPLIER_BOND_LAYER" => number(&ps["round"], "refreshes"),
            "SERVER_ADD_BOND_ROUND_COIN_COST" => number(&ps["round"], "spent"),
            "SERVER_ADD_BOND_UPGRADE_LAYER" | "SERVER_GAIN_FREE_REFRESH_UPGRADE_COUNT" => {
                let fired = number(
                    &ps["counters"],
                    &format!(
                        "garrison:upgrade:{}:{key}",
                        card["unit"]["base"].as_str().unwrap()
                    ),
                );
                let bb = &g["bb"];
                number(bb, "count")
                    + ((fired.max(0) / bb["n"].as_i64().unwrap_or(1).max(1))
                        * number(bb, "delta_count"))
                    .min(bb["max_count"].as_i64().unwrap_or(i64::MAX))
            }
            _ => continue,
        };
        tags.insert(g["id"].as_str().unwrap().to_owned(), json!([n]));
    }
    if !tags.is_empty() {
        unit["garrisonTags"] = Value::Object(tags);
    }
    Ok(unit)
}

fn band_progress(rules: &RoundRules, ps: &Value, max_level: u8, round: i64) -> Option<Value> {
    let id = ps["command"]["currentEffectId"].as_str()?;
    let skill = &rules.skills[id];
    let effects = &skill.effects;
    let stats = &ps["round"];
    let ctr = &ps["counters"];
    let round_count = |key: &str| {
        if number(ctr, &format!("{key}:r")) == round {
            number(ctr, key).max(0)
        } else {
            0
        }
    };
    let progress = |ty: &str, current: i64, total: i64| {
        (total > 0).then(
            || json!({"progressType":ty,"progress":{"current":current.min(total),"total":total}}),
        )
    };
    if let Some(p) = buff(effects, "refresh_shop_count_gain_coin_bond_char_chess") {
        let total = number(p, "refresh_count");
        if total <= 0 {
            return None;
        }
        let limit = number(p, "max_count");
        let awarded = round_count("band:chiave");
        let current = if limit > 0 && awarded >= limit {
            total
        } else {
            number(stats, "refreshes") % total
        };
        let mut v = json!({"progress":{"current":current,"total":total}});
        if limit > 0 {
            v["roundProgress"] = json!({"current":awarded,"total":limit})
        }
        return Some(v);
    }
    if let Some(p) = buff(effects, "gain_bond_cnt_shop_up_discount") {
        if number(&ps["shop"], "level") >= i64::from(max_level) {
            return None;
        }
        let total = number(p, "count");
        let done = number(ctr, "command:discount:doneLevel");
        return progress(
            "shop-discount",
            if done == number(&ps["shop"], "level") {
                total
            } else {
                number(ctr, "command:discount")
            },
            total,
        );
    }
    if let Some(p) = buff(effects, "buy_bond_char_cnt_gain_equip") {
        let total = number(p, "count");
        return progress(
            "purchase",
            number(ctr, &format!("command:buy:{id}")) % total.max(1),
            total,
        );
    }
    if let Some(p) = buff(effects, "n_round_refresh_cnt_gain_coin") {
        return if super::purchase::refresh_income_round(p, round) {
            progress(
                "refresh-income",
                number(stats, "refreshes"),
                number(p, "refresh_count"),
            )
        } else {
            None
        };
    }
    for (key, ty, field) in [
        ("promote_char_extra_award", "promotion", "command:promote"),
        (
            "promote_equip_extra_award",
            "equipment-merge",
            "command:equip",
        ),
    ] {
        if let Some(p) = buff(effects, key) {
            return progress(ty, number(stats, field), number(p, "n"));
        }
    }
    if buff(effects, "sell_char_swap_shop_char").is_some() {
        return progress("exchange", number(stats, "command:swap"), 1);
    }
    if skill.next.is_some() && skill.unlock.as_deref() == Some("band_skill_load_by_coin_cost") {
        return progress(
            "spend",
            number(stats, "spent"),
            skill
                .params
                .first()
                .and_then(|v| v.as_i64().or_else(|| v.as_str()?.parse().ok()))
                .unwrap_or(0),
        );
    }
    if let Some(p) = buff(effects, "buy_bond_char_gain_coin") {
        let total = number(p, "max_count");
        return (total>0).then(||json!({"progressType":"income","progress":{"current":round_count("band:mlynar"),"total":total}}));
    }
    if buff(effects, "round_buy_bond_char_price").is_some() {
        return progress(
            "discount",
            i64::from(number(ctr, "band:sciurus:r") == round),
            1,
        );
    }
    buff(effects, "shop_up_bond_refresh_once").map(
        |_| json!({"progressType":"special-refresh","remaining":number(ctr,"band:pepe:special")}),
    )
}

impl MatchOpening {
    /// R1 rolls Tier 1 chess and can grant two off-pool operators.
    /// Reject a custom setting that changes a reachable
    /// chess before producing observations or fields from the default static sheet.
    pub fn validate_r1_loadout(&self, bytes: &[u8]) -> Result<(), String> {
        let loadout: Value = serde_json::from_slice(bytes).map_err(|e| e.to_string())?;
        let rules = &OpeningBook::pinned()?.rules.round_rules;
        for (id, pick) in loadout.as_object().ok_or("invalid opening loadout")? {
            let card = rules.card_stats.get(id);
            if id == "ops" && pick.as_object().is_some_and(|m| m.is_empty()) {
                continue;
            }
            // A normal chess has no module. Its configured elite module has no
            // effect until a merge, which the R1 inventory currently rejects.
            if card.is_none_or(|c| {
                (number(c, "tier") <= 1
                    || self.mode == "mode_multi_abyss"
                        && matches!(id.as_str(), "chess_char_3_22_a" | "chess_char_5_22_a"))
                    && (c["unit"]["gold"] == true
                        || !pick.is_object()
                        || pick
                            .get("skill")
                            .is_some_and(|v| v != &c["fieldLoadout"]["skillIndex"]))
            }) {
                return Err(format!("native R1 custom loadout {id}"));
            }
        }
        Ok(())
    }
    pub fn normal_fields(&self) -> Result<Value, String> {
        Ok(Value::Array(self.prepare_fields()?.1))
    }
    pub fn end_prep_snapshot(&self) -> Result<Value, String> {
        let (state, _) = self.prepare_fields()?;
        let seats = state
            .seats
            .iter()
            .map(|p| {
                let mut view = Map::new();
                for key in [
                    "ready",
                    "funds",
                    "prepsEnded",
                    "round",
                    "shop",
                    "command",
                    "layers",
                    "bonds",
                    "counters",
                    "hand",
                    "temp",
                    "board",
                ] {
                    view.insert(key.to_owned(), p[key].clone());
                }
                Value::Object(view)
            })
            .collect::<Vec<_>>();
        Ok(json!({"rng":state.rng,"seats":seats}))
    }
    fn prepare_fields(&self) -> Result<(RoundOpening, Vec<Value>), String> {
        let prep = self.prep_live.as_ref().ok_or("prep is not open")?;
        if prep.phase == "SETTLE" {
            return Err("normal field preparation has already settled".into());
        }
        if self.prep_seat.is_some() || prep.seats.iter().any(|p| p["ready"] != true) {
            return Err("normal fields require every seat ready".into());
        }
        let book = OpeningBook::pinned()?;
        let mut combat = prep.clone();
        if combat.phase != "COMBAT" {
            let mut meta = self.rng["meta"];
            for (i, ps) in combat.seats.iter_mut().enumerate() {
                end_prep(ps, book, &mut meta, combat.round).map_err(|e| format!("n:p_{i} {e}"))?;
                ps["prepsEnded"] = json!(number(ps, "prepsEnded") + 1);
            }
            combat.phase = "COMBAT".into();
            combat.rng = self.rng.clone();
            combat.rng.insert("meta", meta);
        }
        let fields = combat
            .seats
            .iter()
            .enumerate()
            .map(|(i, ps)| self.normal_field(i, ps, &combat, book))
            .collect::<Result<_, _>>()?;
        Ok((combat, fields))
    }

    fn normal_field(
        &self,
        i: usize,
        ps: &Value,
        state: &RoundOpening,
        book: &OpeningBook,
    ) -> Result<Value, String> {
        let rules = &book.rules.round_rules;
        let round = state.round;
        let wave = &state.wave;
        let seats = &state.seats;
        let player_id = format!("p_{i}");
        let band = ps["band"].as_str().ok_or("missing strategy")?;
        let active = ps["command"]["currentEffectId"]
            .as_str()
            .ok_or("missing active command")?;
        let mut overrides = Map::new();
        for effects in [
            &rules.band_opening[band].effects,
            &rules.skills[active].effects,
        ] {
            for (_, param) in effects
                .buffs
                .iter()
                .filter(|(key, _)| key == "auto_chess_effect_replace")
            {
                overrides.extend(param.as_object().ok_or("invalid command override")?.clone());
            }
        }
        let mut needs_bench = false;
        let mut units = Vec::new();
        for (index, piece) in board(ps) {
            let card = &rules.card_stats[piece["id"].as_str().ok_or("missing chess id")?];
            let mut u = unit(ps, card, piece)?;
            u["row"] = json!(9 + index / 9);
            u["col"] = json!(2 + index % 9);
            needs_bench |= card["needsBench"] == true;
            units.push(u);
        }
        let mut hand_pieces = Vec::new();
        let mut bench = Vec::new();
        let mut hand_units = 0;
        for (slot, piece) in array(&ps["hand"])
            .iter()
            .enumerate()
            .filter(|(_, p)| !p.is_null())
        {
            hand_units += 1;
            if piece["kind"] != "chess" {
                continue;
            }
            let card = &rules.card_stats[piece["id"].as_str().unwrap()];
            hand_pieces.push(json!({"slot":slot,"id":piece["id"],"uid":piece["uid"],"bonds":card["bonds"],"position":card["pos"]}));
            if needs_bench {
                let mut u = unit(ps, card, piece)?;
                u["idx"] = json!(slot);
                u["bonds"] = card["bonds"].clone();
                bench.push(u);
            }
        }
        let mut bonds = ps["bonds"].clone();
        for b in bonds.as_object_mut().ok_or("missing bonds")?.values_mut() {
            b.as_object_mut().unwrap().remove("harmony");
        }
        let mut bands = vec![ps["band"].clone()];
        let mut mates = Vec::new();
        for (j, other) in seats.iter().enumerate().filter(|(j, _)| *j != i) {
            bands.push(other["band"].clone());
            mates.push(json!({"playerId":format!("p_{j}"),"bandId":other["band"]}));
        }
        let mut stats = json!({});
        for key in ["refreshes", "buys", "sells", "spent", "gainedChess", "arts"] {
            stats[key] = json!(number(&ps["round"], key));
        }
        let mut p = json!({"playerId":player_id,"seat":i,"side":"L","colOffset":0,"bandId":band,"units":units,"bonds":bonds,"playerEffects":[],"deviceOverrides":{},
            "commandEffectId":active,"commandMarks":[],"commandReserves":[],"bondEffectOverrides":overrides,
            "contentInfo":{"round":round,"kind":"normal","shopLevel":ps["shop"]["level"],"funds":ps["funds"],"handUnits":hand_units,"handChess":hand_pieces.len(),
                "handPieces":hand_pieces,"roundStats":stats,"matchBands":bands,"teammates":mates}});
        if let Some(v) = band_progress(rules, ps, self.config.round_one.max_level, i64::from(round))
        {
            p["bandProgress"] = v;
        }
        if needs_bench {
            p["bench"] = json!(bench);
        }
        let mut spawns = wave["spawns"].clone();
        for s in spawns.as_array_mut().ok_or("missing normal wave spawns")? {
            s["ownerPlayerId"] = json!(player_id);
            if !s["mods"].is_object() {
                s["mods"] = json!({});
            }
        }
        let mut flags = self.config.round_one.dp.clone();
        flags["layerGainsEnabled"] = json!(true);
        Ok(
            json!({"seed":derive_seed(self.seed,&format!("n:{round}:{i}")),"kind":"normal","modeId":self.mode,"round":round,"stageId":self.schedule.stage_id,
            "rect":{"r0":9,"r1":12,"c0":0,"c1":10},"timeLimit":wave["timeLimit"],"players":[p],"spawns":spawns,"routes":wave["routes"],"sharedBoss":null,
            "flags":flags,"fieldId":format!("n:{player_id}"),"enemyOverrides":wave["overrides"],"waveId":wave["templateId"],"resourceNumbers":true,"content":"full"}),
        )
    }

    pub fn resolve_normal_fields(&mut self) -> Result<Value, String> {
        self.resolve_normal_fields_with(None)
    }

    pub fn resolve_normal_fields_with(
        &mut self,
        pool: Option<&ThreadPool>,
    ) -> Result<Value, String> {
        if let Some(result) = self
            .prep_live
            .as_ref()
            .and_then(|p| p.normal_receipts.as_ref())
        {
            return Ok(result.clone());
        }
        let catalog = FieldCatalog::pinned()?;
        let (mut combat, fields) = self.prepare_fields()?;
        let resolve = |spec: &Value| -> Result<Value, String> {
            let id = spec["fieldId"].as_str().ok_or("missing field id")?;
            let stage = spec["stageId"].as_str().ok_or("missing stage id")?;
            let field = catalog
                .construct_value(spec)
                .map_err(|error| format!("R{} {stage} {id} construction: {error}", combat.round))?;
            field
                .run_battle_value()
                .map_err(|error| format!("R{} {stage} {id} battle: {error}", combat.round))
        };
        let results = if let Some(pool) = pool {
            let ordered = pool.install(|| fields.par_iter().map(resolve).collect::<Vec<_>>());
            ordered.into_iter().collect::<Result<Vec<_>, _>>()?
        } else {
            fields.iter().map(resolve).collect::<Result<Vec<_>, _>>()?
        };
        let result = Value::Array(results);
        combat.normal_receipts = Some(result.clone());
        self.rng = combat.rng.clone();
        self.prep_live = Some(combat);
        Ok(result)
    }
}
