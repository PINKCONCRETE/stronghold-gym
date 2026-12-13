//! Normal-field moves preserve the operator UID and install its selected facing.
use super::*;
use serde_json::{Value, json};
pub(super) const DIRECTIONS: [&str; 4] = ["RIGHT", "UP", "DOWN", "LEFT"];

// Stage just the fields an action reads or changes. Keep the other subtrees
// (including the command history) in the live seat until validation completes.
pub(in crate::opening) fn copy_for_rebond(seat: &Value, fields: &[&str]) -> Value {
    Value::Object(
        fields
            .iter()
            .filter_map(|&key| Some((key.to_owned(), seat.get(key)?.clone())))
            .collect(),
    )
}

pub(in crate::opening) fn deployed(ps: &Value) -> Vec<(usize, &Value)> {
    let mut units: Vec<_> = ps["board"]
        .as_array()
        .into_iter()
        .flatten()
        .enumerate()
        .filter(|(_, p)| !p.is_null())
        .collect();
    units.sort_by_key(|(_, p)| (p["kind"] == "token", p["uid"].as_u64().unwrap_or(0)));
    units
}

impl Board {
    fn deployable(&self, card: &Value) -> u64 {
        // Frozen maps use 36 row-major cells. Each bit marks a candidate tile,
        // before applying the current board's capacity and swap constraints.
        let [melee, high] = *self.deployable.get_or_init(|| {
            let mut masks = [0u64; 2];
            for (i, tile) in self.tiles.iter().take(TILES).enumerate() {
                match tile.cls.as_deref() {
                    Some("melee") => masks[0] |= 1 << i,
                    Some("ranged") => masks[1] |= 1 << i,
                    _ => {}
                }
            }
            masks
        });
        match card["unit"]["placement"].as_str() {
            Some("melee") => melee,
            Some("high") => high,
            Some("all" | "ranged") => melee | high,
            _ => 0,
        }
    }

    pub(super) fn legal_targets(
        &self,
        board: &[(usize, &Value)],
        card: &Value,
        source: Option<usize>,
        full: bool,
        rules: &super::super::round::RoundRules,
    ) -> u64 {
        let mut tiles = self.deployable(card);
        if let Some(src) = source {
            // A displaced occupant must in turn admit the source tile.
            for &(dst, piece) in board {
                if dst != src
                    && tiles & (1 << dst) != 0
                    && piece["id"]
                        .as_str()
                        .and_then(|id| rules.card_stats.get(id))
                        .is_none_or(|other| self.deployable(other) & (1 << src) == 0)
                {
                    tiles &= !(1 << dst);
                }
            }
        } else if full {
            let mut replaceable = 0;
            for &(dst, piece) in board {
                if piece["kind"] == "chess" {
                    replaceable |= 1 << dst;
                }
            }
            tiles &= replaceable;
        }
        tiles
    }
}

// A retired map can originate from a restored snapshot. Overwrite every
// field, remove obsolete harmony, and replace any noncanonical row.
fn write_bond(row: &mut Value, count: u32, tier: usize, layers: i64, bonus: bool) -> bool {
    let Some(fields) = row.as_object_mut() else {
        return false;
    };
    let harmony = fields.contains_key("harmony");
    if fields.len() != 4 + usize::from(harmony) {
        return false;
    }
    for (key, value) in [
        ("count", Value::from(count)),
        ("tier", Value::from(tier)),
        ("active", Value::from(tier > 0)),
        ("layers", Value::from(layers)),
    ] {
        let Some(slot) = fields.get_mut(key) else {
            return false;
        };
        *slot = value;
    }
    if bonus {
        fields.insert("harmony".into(), Value::from(1));
    } else if harmony {
        fields.remove("harmony");
    }
    true
}

impl Features {
    pub(in crate::opening) fn board_bonds(
        &self,
        ps: &mut Value,
        rules: &super::super::round::RoundRules,
        off: &[String],
    ) -> Result<(), String> {
        // Load each owned card once. A base counts once per bond, regardless
        // of copies, including duplicates across a deck and its board.
        let hand = ps["hand"].as_array().ok_or("missing hand")?;
        let mut cards = Vec::new();
        let mut golden = 0;
        for (_, piece) in deployed(ps) {
            let card = &rules.card_stats[piece["id"].as_str().ok_or("missing board card")?];
            golden += u32::from(card["unit"]["gold"] == true);
            cards.push(card);
        }
        let on_board = cards.len();
        for piece in hand.iter().filter(|p| p["kind"] == "chess") {
            cards.push(&rules.card_stats[piece["id"].as_str().ok_or("missing hand card")?]);
        }
        let mut names = Vec::with_capacity(cards.len());
        let mut counts = Vec::with_capacity(self.bond_facts.len());
        for b in &self.bond_facts {
            names.clear();
            let mut present = false;
            let limit = if b.deck { cards.len() } else { on_board };
            for (i, c) in cards[..limit].iter().enumerate() {
                if c["bonds"]
                    .as_array()
                    .is_some_and(|bs| bs.iter().any(|x| x == &b.id))
                {
                    present |= i < on_board;
                    let base = c["unit"]["base"].as_str().ok_or("missing unit base")?;
                    if !names.contains(&base) {
                        names.push(base);
                    }
                }
            }
            let count = if b.all_golden {
                golden
            } else {
                names.len() as u32
            };
            counts.push((count, present));
        }
        let tier = |b: &Bond, n: u32| -> usize {
            if let Some(max) = b.down_max {
                return usize::from(b.tier_at.first().is_some_and(|t| n >= *t && n <= max));
            }
            b.tier_at.iter().filter(|t| n >= **t).count()
        };
        let harmony = self
            .bond_facts
            .iter()
            .zip(&counts)
            .find(|(b, _)| b.id == "maniShip")
            .is_some_and(|(b, &(n, _))| !off.contains(&b.id) && tier(b, n) > 0);
        let mut bonds = match ps.get_mut("bonds").map(Value::take) {
            Some(Value::Object(previous)) => previous,
            _ => serde_json::Map::new(),
        };
        let mut enabled = 0;
        let mut disabled = json!({});
        for (b, (raw, has_board)) in self.bond_facts.iter().zip(counts) {
            let layers = if b.no_stack {
                0
            } else {
                ps["layers"][&b.id].as_i64().unwrap_or(0)
            };
            if off.contains(&b.id) {
                if raw > 0 {
                    disabled[&b.id] = json!({"count":raw,"tier":0,"active":false,"layers":layers});
                }
                continue;
            }
            let bonus = harmony && b.core && has_board;
            let count = raw + u32::from(bonus);
            let rank = tier(b, count);
            // R1 regular goods have no elite copies or attached equipment.
            if rank > 0
                && layers > 0
                && matches!(b.id.as_str(), "visiShip" | "miraShip" | "victoriaShip")
            {
                return Err(format!("R1 active layer milestone {}", b.id));
            }
            enabled += 1;
            if !bonds
                .get_mut(&b.id)
                .is_some_and(|row| write_bond(row, count, rank, layers, bonus))
            {
                let mut row = json!({"count":count,"tier":rank,"active":rank>0,"layers":layers});
                if bonus {
                    row["harmony"] = json!(1);
                }
                bonds.insert(b.id.clone(), row);
            }
        }
        if bonds.len() != enabled {
            bonds.retain(|id, _| self.bond_facts.iter().any(|b| b.id == *id) && !off.contains(id));
        }
        ps["bonds"] = Value::Object(bonds);
        ps["offBonds"] = disabled;
        Ok(())
    }
}
pub(super) fn public_bonds<'a>(ps: &'a Value) -> impl Fn(&str) -> (&'a Value, bool) {
    let live = &ps["bonds"];
    let disabled = &ps["offBonds"];
    move |id| match live.get(id) {
        Some(v) => (v, !v.is_null()),
        None => (&disabled[id], false),
    }
}

impl MatchOpening {
    pub(in crate::opening) fn record_move(ps: &mut Value, uid: String, left: Option<usize>) {
        let moves = ps["moves"][&uid].as_u64().unwrap_or(0);
        ps["moves"][&uid] = json!(moves + 1);
        if let Some(source) = left {
            let visits = ps["visited"]
                .as_object_mut()
                .unwrap()
                .entry(uid)
                .or_insert_with(|| json!([]));
            visits.as_array_mut().unwrap().push(json!(source));
        }
    }

    pub fn place(
        &mut self,
        seat: usize,
        source: usize,
        target: usize,
        dir: usize,
    ) -> Result<Vec<u8>, String> {
        if self.prep_seat != Some(seat) {
            return Err("seat has no active prep decision".into());
        }
        let state = self.prep_live.as_ref().ok_or("prep is not open")?;
        let mut ps = copy_for_rebond(
            &state.seats[seat],
            &["hand", "board", "layers", "moves", "visited", "prepSteps"],
        );
        let book = OpeningBook::pinned()?;
        let rules = &book.rules.round_rules;
        let stage = &book.rules.features.stage_facts[self.schedule.stage_id];
        let board = deployed(&ps);
        let from = match source {
            0..10 => None,
            10..18 => Some(board.get(source - 10).ok_or("empty tactical board slot")?.0),
            _ => return Err("invalid place source".into()),
        };
        let piece = if let Some(src) = from {
            ps["board"][src].clone()
        } else {
            ps["hand"][source].clone()
        };
        let id = piece["id"].as_str().ok_or("empty place source")?;
        if piece["kind"] != "chess" {
            return Err("R1 token placement".into());
        }
        let card = &rules.card_stats[id];
        let direction = DIRECTIONS.get(dir).ok_or("invalid facing")?;
        let tiles = stage.legal_targets(
            &board,
            card,
            from,
            board.len() >= self.config.visible.deploy_cap as usize,
            rules,
        );
        if target >= TILES || tiles & (1 << target) == 0 {
            return Err("illegal deployment tile".into());
        }
        let uid = piece["uid"].as_u64().ok_or("missing unit UID")?.to_string();
        let moves = ps["moves"][&uid].as_u64().unwrap_or(0);
        if moves >= 2
            || from == Some(target) && moves > 0
            || ps["visited"][&uid]
                .as_array()
                .is_some_and(|xs| xs.iter().any(|x| x.as_u64() == Some(target as u64)))
        {
            return Err("tactical move already consumed or revisited".into());
        }
        if from.is_none() {
            if card["placeableTokens"]
                .as_array()
                .is_some_and(|ts| !ts.is_empty())
            {
                return Err(format!("R1 deployment summons for {id}"));
            }
            if card["traitEvents"]
                .as_array()
                .is_some_and(|xs| xs.iter().any(|x| x == "deploy"))
            {
                return Err(format!("R1 deployment trait for {id}"));
            }
        }
        let occupant = ps["board"][target].clone();
        if let Some(src) = from {
            if src != target {
                ps["board"][src] = occupant;
            }
        } else {
            ps["hand"][source] = occupant;
        }
        ps["board"][target] = piece;
        ps["board"][target]["dir"] = json!(direction);
        ps["bonds"] = self.spare_bonds.take().unwrap_or_default();
        book.rules
            .features
            .board_bonds(&mut ps, rules, &self.config.off)?;
        Self::record_move(&mut ps, uid, from.filter(|&src| src != target));
        ps["prepSteps"] = json!(ps["prepSteps"].as_u64().unwrap_or(0) + 1);
        self.commit_rebond(seat, ps)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn full_boards_replace_only_chess_and_swaps_require_both_tiles() {
        let book = OpeningBook::pinned().unwrap();
        let rules = &book.rules.round_rules;
        let stage = &book.rules.features.stage_facts["act3autochess_m03"];
        let index = |class: &str| {
            stage
                .tiles
                .iter()
                .position(|t| t.cls.as_deref() == Some(class))
                .unwrap()
        };
        let low = index("melee");
        let high = index("ranged");
        let melee = json!({"kind":"chess","id":"chess_char_1_01_a"});
        let ranged = json!({"kind":"chess","id":"chess_char_1_07_a"});
        let token = json!({"kind":"token"});
        let card = &rules.card_stats["chess_char_1_07_a"];
        let full = [(low, &melee), (high, &token)];
        let targets = stage.legal_targets(&full, card, None, true, rules);
        assert_eq!(targets, 1 << low);
        let from_high = |occupant| {
            let board = [(low, occupant), (high, &ranged)];
            stage.legal_targets(&board, card, Some(high), true, rules)
        };
        assert_eq!(from_high(&melee) & (1 << low), 0);
        assert_ne!(from_high(&ranged) & (1 << low), 0);
        assert_ne!(from_high(&melee) & (1 << high), 0);
    }
}
