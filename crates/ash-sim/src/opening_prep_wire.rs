use super::super::round::RoundOpening;
use super::placement::{DIRECTIONS, deployed, public_bonds};
use super::*;
use serde_json::Value;

fn profession(c: &Value) -> f32 {
    [
        "", "PIONEER", "WARRIOR", "TANK", "SNIPER", "CASTER", "MEDIC", "SUPPORT", "SPECIAL",
    ]
    .iter()
    .position(|p| c == *p)
    .unwrap_or(0) as f32
        / 8.0
}

// These terms depend only on the pinned card catalog. Refreshes,
// affordability, duplicates and bond counts are still evaluated per seat.
fn shop_template(c: &Value) -> [f32; 28] {
    let mut row = [0.; 28];
    let flag = |b: bool| f32::from(u8::from(b));
    row[7] = profession(&c["prof"]);
    row[8] = flag(c["pos"] == "RANGED");
    row[9] = flag(c["fly"] == true || c["pos"] == "RANGED");
    row[10] = flag(c["damage"] == "arts");
    row[11] = flag(c["damage"] == "heal" || c["prof"] == "MEDIC");
    for (j, (k, d, cap)) in [
        ("hp", 5000.0, 2.0),
        ("atk", 1500.0, 2.0),
        ("def", 1000.0, 2.0),
        ("res", 100.0, 1.0),
        ("block", 4.0, 1.0),
        ("bat", 2.0, 2.0),
    ]
    .into_iter()
    .enumerate()
    {
        row[12 + j] = (c[k].as_f64().unwrap_or(0.) / d).min(cap) as f32;
    }
    row[22] = (c["bonds"].as_array().map_or(0, Vec::len) as f32) / 4.0;

    row[24] = flag(c["giveBond"] == true);
    row
}

impl MatchOpening {
    pub(super) fn encode_first_prep(
        &self,
        active: usize,
        state: &RoundOpening,
        numeric: &mut [f32; F_COUNT],
        ids: &mut [u32; ID_COUNT],
        masks: &mut [u8; MASK_COUNT],
    ) -> Result<(), String> {
        let rules = &OpeningBook::pinned()?.rules.round_rules;
        let ps = &state.seats[active];
        let bond = public_bonds(ps);
        let funds = ps["funds"].as_i64().ok_or("missing seat funds")?;
        let band = ps["band"].as_str().ok_or("missing starting strategy")?;
        numeric[4] = 0.0;
        numeric[6] = 1.0;
        numeric[10] = (funds as f64 / 50.0).min(2.0) as f32;
        numeric[15] = u8::from(band == "band_cannot") as f32;
        numeric[16] = (ps["lp"].as_f64().ok_or("missing seat LP")? / 45.0).min(2.0) as f32;
        numeric[14] = u8::from(ps["shop"]["frozen"] == true) as f32;
        ids[2] = bucket(band);
        let shop = &ps["shop"];
        let f_shop = F_BOND + BONDS * BOND_COL;
        let id_shop = ID_BOND + BONDS;
        let flag = |b: bool| f32::from(u8::from(b));
        let number = |obj: &Value, key: &str| obj[key].as_f64().unwrap_or(0.0);
        let hand: Vec<_> = ps["hand"]
            .as_array()
            .into_iter()
            .flatten()
            .enumerate()
            .filter(|(_, p)| !p.is_null())
            .collect();
        let equipment: Vec<_> = ps["temp"]
            .as_array()
            .into_iter()
            .flatten()
            .enumerate()
            .filter(|(_, p)| !p.is_null())
            .collect();
        let board = deployed(ps);
        // Unit and shop rows share the same owned base counts.
        let bases: Vec<_> = hand
            .iter()
            .chain(&board)
            .filter_map(|(_, p)| rules.card_stats.get(p["id"].as_str()?)?["unit"]["base"].as_str())
            .collect();
        let copies = |id: &str| bases.iter().filter(|&&base| base == id).count() as f64;
        numeric[21] = hand.len() as f32 / 10.0;
        numeric[19] = board.len() as f32 / 8.0;
        numeric[22] = equipment.len() as f32 / 5.0;
        // The visible policy projection masks the internal prep step count (global column 28).
        let mut total_layers = 0.;
        let mut active_bonds = 0;
        let mut max_tier = 0.;
        for (i, b) in OpeningBook::pinned()?
            .rules
            .features
            .bond_facts
            .iter()
            .take(BONDS)
            .enumerate()
        {
            let view = bond(&b.id).0;
            let layers = number(view, "layers");
            let count = number(view, "count");
            let tier = number(view, "tier");
            if tier > 0. {
                active_bonds += 1;
            }
            if tier > max_tier {
                max_tier = tier;
            }
            total_layers += layers;
            let row = &mut numeric[F_BOND + i * BOND_COL..][..BOND_COL];
            row[1] = (count / 10.).min(1.) as f32;
            row[2] = (tier / 4.).min(1.) as f32;
            row[3] = (layers / 60.).min(2.) as f32;
            let next = b
                .thresholds
                .iter()
                .find(|t| **t > count)
                .copied()
                .unwrap_or(0.);
            row[4] = (next / 10.) as f32;
            row[5] = ((next - count).max(0.) / 10.) as f32;
            row[6] = flag(b.thresholds.last().is_some_and(|t| *t <= count));
            row[10] = flag(tier > 0.);
            row[11] = flag(count > 0.);
        }
        numeric[32] = (f64::from(active_bonds) / 10.).min(1.) as f32;
        numeric[33] = (max_tier / 4.) as f32;
        numeric[34] = (total_layers / 100.0).min(2.0) as f32;
        let stage = &OpeningBook::pinned()?.rules.features.stage_facts[self.schedule.stage_id];
        let bond_hits = |card: &Value| {
            card["bonds"]
                .as_array()
                .into_iter()
                .flatten()
                .filter_map(Value::as_str)
                .map(|b| number(bond(b).0, "count"))
                .fold(0., |hits, count| hits + count)
        };
        let mut tile_coverage = [[0f32; 7]; TILES];
        for (i, p) in hand
            .iter()
            .map(|(i, p)| (*i, *p))
            .chain(board.iter().enumerate().map(|(i, (_, p))| (10 + i, *p)))
            .chain(equipment.iter().map(|(i, p)| (18 + *i, *p)))
        {
            let id = p["id"].as_str().ok_or("missing acquired card ID")?;
            let card = &rules.card_stats[id];
            let unit = &card["unit"];
            let stats = &unit["s"];
            let chess = p["kind"] == "chess";
            let row = &mut numeric[f_shop + SHOP * 28 + i * 44..][..44];
            let base = unit["base"].as_str().ok_or("missing unit base")?;
            let bat = stats["bat"]
                .as_f64()
                .filter(|v| *v != 0.)
                .unwrap_or(1.)
                .max(0.2);
            row[0] = 1.;
            row[1] = flag(i < 10);
            let source = (10..18).contains(&i).then(|| board[i - 10].0);
            row[2] = flag(source.is_some());
            row[3] = flag(i >= 18);
            row[4] = flag(chess);
            row[5] = (if chess { number(card, "tier") } else { 1. } / 6.) as f32;
            row[6] = flag(unit["gold"] == true);
            if let Some(items) = p["items"].as_array().filter(|items| !items.is_empty()) {
                row[7] = (items.len() as f64 / number(unit, "slots").max(1.)).min(1.) as f32;
                for (slot, item) in items.iter().take(4).enumerate() {
                    let key = item["id"].as_str().ok_or("missing equipped item")?;
                    ids[id_shop + SHOP + UNITS + i * 4 + slot] = bucket(key);
                    if rules.card_stats[key]["giveBond"] == true {
                        row[38] = 1.;
                    }
                }
            }
            row[8] = (number(unit, "slots") / 4.) as f32;
            row[15] = profession(&unit["prof"]);
            row[16] = flag(unit["pos"] == "RANGED");
            row[17] = flag(unit["fly"] == true || unit["pos"] == "RANGED");
            row[18] = flag(unit["damage"] == "arts");
            row[19] = flag(unit["damage"] == "heal" || unit["prof"] == "MEDIC");
            for (j, (k, d, cap)) in [
                ("maxHp", 5000., 3.),
                ("atk", 1500., 3.),
                ("def", 1000., 2.),
                ("res", 100., 1.),
                ("blockCnt", 4., 1.),
            ]
            .into_iter()
            .enumerate()
            {
                row[20 + j] = (number(stats, k) / d).min(cap) as f32;
            }
            row[25] = (bat / 2.).min(2.) as f32;
            let grid = unit["range"]
                .as_array()
                .ok_or("missing default loadout range")?;
            row[26] = (grid.len() as f64 / 20.).min(2.) as f32;
            let mut reach = [0i64; 3];
            for pt in grid {
                let dr = pt[0].as_i64().unwrap_or(0);
                let dc = pt[1].as_i64().unwrap_or(0);
                reach = [reach[0].max(dc), reach[1].max(-dc), reach[2].max(dr.abs())];
            }
            for (j, denom) in [5., 3., 3.].into_iter().enumerate() {
                row[27 + j] = (reach[j] as f64 / denom).min(1.5) as f32
            }
            row[30] = flag(grid.len() == 1 && reach == [0, 0, 0]);
            row[31] = flag(unit["high"] == true);
            row[32] = (bond_hits(card) / 10.).min(1.) as f32;
            row[33] = (copies(base) / 3.).min(1.) as f32;
            if let Some(ti) = source {
                let r = ti / 9;
                let c = ti % 9;
                let tile = &stage.tiles[ti];
                row[9] = r as f32 / 3.;
                row[10] = c as f32 / 8.;
                let dir = DIRECTIONS.iter().position(|d| p["dir"] == *d).unwrap_or(0);
                row[11 + dir] = 1.;
                row[39] = flag(tile.infection);
                row[40] = flag(tile.mire);
                row[41] = flag(tile.grass);
                row[42] = flag(tile.speed);
                let healer = row[19] > 0.;
                let air = row[17] > 0.;
                tile_coverage[ti][0] = 1.;
                tile_coverage[ti][1] =
                    flag(unit["pos"] != "RANGED" && number(stats, "blockCnt") > 0.);
                tile_coverage[ti][2] = flag(healer);
                tile_coverage[ti][3] = row[6];
                let dps = number(stats, "atk") / bat / 1000.;
                for pt in grid {
                    let dr = pt[0].as_i64().unwrap_or(0);
                    let dc = pt[1].as_i64().unwrap_or(0);
                    let (dr, dc) = match dir {
                        1 => (dc, -dr),
                        2 => (-dc, dr),
                        3 => (-dr, -dc),
                        _ => (dr, dc),
                    };
                    let (ar, ac) = (r as i64 + dr, c as i64 + dc);
                    if !(0..4).contains(&ar) || !(0..9).contains(&ac) {
                        continue;
                    }
                    let cov = &mut tile_coverage[(ar * 9 + ac) as usize];
                    if healer {
                        cov[6] += 1.;
                    } else {
                        cov[4] = (f64::from(cov[4]) + dps) as f32;
                        if air {
                            cov[5] = (f64::from(cov[5]) + dps) as f32;
                        }
                    }
                }
            }
            ids[id_shop + SHOP + i] = bucket(if chess { base } else { id });
            masks[BONDS + SHOP + i] = 1;
            if chess {
                masks[MASK_PRIMARY + 8 + i] =
                    u8::from(state.round > 1 || hand.len() + board.len() > 1);
                if source.is_some() {
                    masks[MASK_PRIMARY + 55 + i - 10] = u8::from(hand.len() < 10);
                }
                let uid = p["uid"].as_u64().unwrap_or(0).to_string();
                let moves = ps["moves"][&uid].as_u64().unwrap_or(0);
                if moves >= 2 {
                    continue;
                }
                let mut targets = stage.legal_targets(
                    &board,
                    card,
                    source,
                    board.len() >= self.config.visible.deploy_cap as usize,
                    rules,
                );
                if moves > 0
                    && let Some(src) = source
                {
                    targets &= !(1 << src);
                }
                for tile in ps["visited"][&uid].as_array().into_iter().flatten() {
                    if let Some(ti) = tile.as_u64().filter(|&ti| ti < TILES as u64) {
                        targets &= !(1 << ti);
                    }
                }
                masks[MASK_PRIMARY + 37 + i] = u8::from(targets != 0);
                while targets != 0 {
                    let ti = targets.trailing_zeros() as usize;
                    masks[MASK_PRIMARY + 128 + i * TILES + ti] = 1;
                    targets &= targets - 1;
                }
            } else {
                masks[MASK_PRIMARY + 26 + i - 18] = 1;
                if !card["equip"].is_null() {
                    for target in 0..18 {
                        if masks[BONDS + SHOP + target] != 0 {
                            masks[MASK_PRIMARY + 32 + i - 18] = 1;
                            masks[MASK_PRIMARY + 128 + 18 * TILES + (i - 18) * 18 + target] = 1;
                        }
                    }
                }
            }
        }
        for (ti, cov) in tile_coverage.into_iter().enumerate() {
            let row = &mut numeric[F_TILE + ti * TILE_COL..][..TILE_COL];
            row[21..25].copy_from_slice(&cov[..4]);
            row[25] = cov[4].min(5.);
            row[26] = cov[5].min(5.);
            row[27] = (cov[6] / 3.).min(1.);
        }
        let slots = shop["slots"]
            .as_array()
            .ok_or("missing starting shop slots")?;
        let templates = rules.shop_templates.get_or_init(|| {
            rules
                .card_stats
                .iter()
                .map(|(id, c)| (id.as_str(), (shop_template(c), bucket(id))))
                .collect()
        });
        for (i, s) in slots.iter().take(SHOP).enumerate() {
            if s.is_null() || s["sold"] == true {
                continue;
            }
            let id = s["id"].as_str().ok_or("missing shop stock ID")?;
            let c = &rules.card_stats[id];
            let price = rules.first_price(ps, s, state.round)?;
            let buying = funds >= price;
            let chess = s["kind"] == "chess";
            let row = &mut numeric[f_shop + i * 28..][..28];
            let (template, key) = &templates[id];
            row.copy_from_slice(template);
            row[0] = 1.0;
            row[1] = flag(chess);
            row[2] = flag(!chess);
            row[3] = (price as f64 / 10.0) as f32;
            row[4] = (if chess { number(c, "tier") } else { 1.0 } / 6.0) as f32;
            row[5] = flag(s["frozen"] == true);
            row[6] = flag(buying);
            let owned = copies(id);
            row[18] = (owned / 3.).min(1.) as f32;
            row[19] = flag(owned == 2.);
            row[20] = (bond_hits(c) / 10.).min(1.) as f32;
            let space = if chess {
                hand.len() < 10
            } else {
                equipment.len() < 5
            };
            row[26] = flag(buying && space);
            ids[id_shop + i] = *key;
            masks[BONDS + i] = 1;
            masks[MASK_PRIMARY + i] = u8::from(buying && space);
        }
        masks[MASK_PRIMARY + 5] = u8::from(
            shop["freeRefreshes"].as_i64().unwrap_or(0) > 0
                || (funds as f64) >= self.config.visible.refresh,
        );
        masks[MASK_PRIMARY + 6] = u8::from(
            shop["level"].as_u64().unwrap_or(1) < u64::from(self.config.round_one.max_level)
                && funds >= shop["upgradePrice"].as_i64().unwrap_or(i64::MAX),
        );
        masks[MASK_PRIMARY + 7] = u8::from(
            ps["freezeBlocked"] != true && slots.iter().any(|s| !s.is_null() && s["sold"] != true),
        );
        masks[MASK_PRIMARY + 63] = 1;
        if ps["prepSteps"].as_u64().unwrap_or(0) >= 28 {
            masks[MASK_PRIMARY..].fill(0);
            masks[MASK_PRIMARY + 63] = 1;
            for index in 0..SHOP {
                numeric[f_shop + index * 28 + 26] = 0.;
            }
        }
        if let Some(offer) = ps["offers"][0]["slots"].as_array() {
            numeric[31] = 1.;
            if hand.len() < 10 && !offer.is_empty() {
                numeric[30] = 1.;
                masks[MASK_PRIMARY..].fill(0);
                masks[MASK_PRIMARY + 63] = 1;
                for index in 0..SHOP {
                    numeric[f_shop + index * 28 + 26] = 0.;
                }
                for (i, s) in offer.iter().take(CHOICES).enumerate() {
                    let id = s["id"].as_str().ok_or("invalid reward ID")?;
                    let c = &rules.card_stats[id];
                    masks[MASK_PRIMARY + 64 + i] = 1;
                    masks[MASK_CHOICES + i] = 1;
                    ids[ID_CHOICE + i] = bucket(id);
                    let row = &mut numeric[F_CHOICE + i * CHOICE_COL..][..CHOICE_COL];
                    row[0] = 1.;
                    row[3] = 1.;
                    row[11] = (number(c, "tier") / 6.) as f32;
                    row[12] = 0.5;
                    row[14] = flag(copies(id) == 2.);
                    row[15] = (bond_hits(c) / 10.).min(1.) as f32;
                    row[18] = 1.;
                }
            }
        }
        // Enemy order, scaling, and counts are fixed for all seats until
        // settlement. A restored snapshot lazily rebuilds the same projection.
        let wave = state
            .wave_preview
            .get_or_init(|| self.encode_wave(state).map(std::sync::Arc::new))
            .as_ref()
            .map_err(Clone::clone)?;
        numeric[44..47].copy_from_slice(&wave.summary);
        numeric[F_TEAM + TEAM * TEAM_COL..].copy_from_slice(&wave.rows);
        ids[ID_CHOICE + CHOICES + TEAM..].copy_from_slice(&wave.ids);
        masks[MASK_TEAM + TEAM..MASK_PRIMARY].copy_from_slice(&wave.masks);
        Ok(())
    }

    fn encode_wave(&self, state: &RoundOpening) -> Result<WavePreview, String> {
        let rules = &OpeningBook::pinned()?.rules.round_rules;
        let flag = |b: bool| f32::from(u8::from(b));
        let number = |obj: &Value, key: &str| obj[key].as_f64().unwrap_or(0.0);
        let mut preview = WavePreview {
            summary: [0.0; 3],
            rows: [0.0; WAVES * 16],
            ids: [0; WAVES],
            masks: [0; WAVES],
        };
        let scale = self
            .config
            .visible
            .scales
            .get(usize::from(state.round) - 1)
            .ok_or("round scale unavailable")?;
        let mut enemies: Vec<(&str, u32)> = vec![];
        let mut total = 0;
        let mut spawns: Vec<_> = state.wave["spawns"]
            .as_array()
            .ok_or("missing R1 wave spawns")?
            .iter()
            .collect();
        spawns.sort_by(|a, b| {
            number(a, "time")
                .max(0.0)
                .total_cmp(&number(b, "time").max(0.0))
        });
        for spawn in spawns {
            if spawn["tag"] == "part" {
                continue;
            }
            let id = spawn["enemyKey"].as_str().ok_or("missing R1 enemy")?;
            // The official visible wire retains only the enemy name of each preview action.
            total += 1;
            if let Some((_, n)) = enemies.iter_mut().find(|(key, _)| *key == id) {
                *n += 1;
            } else {
                enemies.push((id, 1));
            }
        }
        enemies.sort_by(|(a, ac), (b, bc)| {
            let a = &rules.enemy_stats[*a];
            let b = &rules.enemy_stats[*b];
            (b["rank"] == "BOSS")
                .cmp(&(a["rank"] == "BOSS"))
                .then_with(|| {
                    (number(b, "hp") * scale[0] * f64::from(*bc))
                        .total_cmp(&(number(a, "hp") * scale[0] * f64::from(*ac)))
                })
        });
        preview.summary[0] = (f64::from(total) / 40.0).min(2.0) as f32;
        let n_of = |field: &str, value: Value| {
            enemies
                .iter()
                .filter(|(id, _)| rules.enemy_stats[*id][field] == value)
                .map(|(_, n)| *n)
                .sum::<u32>()
        };
        preview.summary[1] = n_of("fly", Value::Bool(true)) as f32 / total.max(1) as f32;
        preview.summary[2] =
            n_of("rank", Value::String("ELITE".into())) as f32 / total.max(1) as f32;
        for (i, (id, n)) in enemies.into_iter().take(WAVES).enumerate() {
            let c = &rules.enemy_stats[id];
            let row = &mut preview.rows[i * 16..][..16];
            row[0] = 1.0;
            row[1] = (f64::from(n) / 20.0).min(2.0) as f32;
            row[2] = ((number(c, "hp") * scale[0]).max(0.0).ln_1p() / 14.0).min(5.0) as f32;
            row[3] = (number(c, "atk") * scale[1] / 3000.0).min(3.0) as f32;
            row[4] = (number(c, "def") / 2000.0).min(2.0) as f32;
            row[5] = (number(c, "res") / 100.0).min(1.0) as f32;
            row[6] = (number(c, "spd") * scale[2] / 2.0).min(2.0) as f32;
            row[7] = flag(c["fly"] == true);
            row[8] = flag(c["rank"] == "ELITE");
            row[9] = flag(c["rank"] == "BOSS");
            row[11] = (number(c, "lpr") / 10.0).min(1.0) as f32;
            preview.ids[i] = bucket(id);
            preview.masks[i] = 1;
        }
        Ok(preview)
    }
}
