//! Carry the settled seats into the next normal round, up to Match.onRoundStart.
use super::*;

fn convert_layers(
    ps: &mut Value,
    book: &OpeningBook,
    grants: &[(&str, i64)],
) -> Result<(), String> {
    // Converters share one pool. Expire leftovers only after the last grant.
    for &(id, limit) in grants {
        let have = ps["tempLayers"][id].as_i64().unwrap_or_default();
        let taken = have.min(limit);
        if taken > 0 {
            ps["tempLayers"][id] = json!(have - taken);
            combat::add_layers(ps, book, id, taken, false)?;
        }
    }
    ps.as_object_mut()
        .ok_or("missing seat")?
        .remove("tempLayers");
    Ok(())
}

fn public_round(state: &RoundOpening) -> Value {
    let seats: Vec<_> = state
        .seats
        .iter()
        .map(|p| {
            let mut row = serde_json::Map::new();
            for key in [
                "lp",
                "stats",
                "funds",
                "pendingFunds",
                "shop",
                "command",
                "ready",
                "hand",
                "temp",
                "round",
                "layers",
                "bonds",
                "counters",
                "board",
            ] {
                row.insert(key.into(), p[key].clone());
            }
            Value::Object(row)
        })
        .collect();
    json!({"phase":state.phase,"round":state.round,"wave":state.wave,"rng":state.rng,"seats":seats})
}

impl MatchOpening {
    pub fn next_prep_wire(&mut self) -> Result<Vec<u8>, String> {
        if let Some(prep) = self
            .prep_live
            .as_ref()
            .filter(|s| s.round > 1 && s.phase == "PREP")
        {
            return self.visible_wire_for(self.prep_seat.ok_or("all seats are ready")?, Some(prep));
        }
        let state = self
            .round_state
            .as_ref()
            .filter(|s| s.round > 1)
            .ok_or("next normal round has not started")?;
        if self.config.round_one.draft_rounds.contains(&state.round) {
            return Err(format!("R{} adaptation choice before prep", state.round));
        }
        let book = OpeningBook::pinned()?;
        let rules = &book.rules.round_rules;
        let mut next = state.clone();
        next.teammate_bonds = Default::default();
        for ps in &mut next.seats {
            let band = ps["band"].as_str().ok_or("missing next-round strategy")?;
            let effects = rules.effects(ps);
            if let Some((key, _)) = effects
                .round
                .iter()
                .find(|(key, p)| round_start_due(key, p, next.round))
            {
                return Err(format!("R{} onRoundStart {key}", next.round));
            }
            if let Some((key, _)) = effects
                .prep
                .iter()
                .find(|(key, p)| prep_due(key, p, next.round))
            {
                return Err(format!("R{} onPrepStart {key}", next.round));
            }
            if rules.band_opening[band].effects.command_draft {
                return Err("R2 commander skill draft".into());
            }
            let mut conversions = Vec::new();
            for (deployed, p) in event_owners(ps) {
                let card = &rules.card_stats[p["id"].as_str().ok_or("missing R2 chess")?];
                for g in card["garrisons"]
                    .as_array()
                    .into_iter()
                    .flatten()
                    .filter(|g| {
                        matches!(g["event"].as_str(), Some("onRoundStart" | "onPrepStart"))
                            && event_applies(g, deployed)
                    })
                {
                    if g["event"] == "onPrepStart" && g["key"] == "SERVER_CONVERT_TEMP_BOND" {
                        let id = g["str"]["bond"].as_str().ok_or("missing temporary bond")?;
                        let n = g["bb"]["count"]
                            .as_i64()
                            .ok_or("missing conversion limit")?;
                        conversions.push((id, n));
                        continue;
                    }
                    return Err(format!("R2 {} garrison {}", g["event"], g["id"]));
                }
                if card["traitEvents"]
                    .as_array()
                    .into_iter()
                    .flatten()
                    .any(|v| matches!(v.as_str(), Some("roundStart" | "prepStart")))
                {
                    return Err(format!("R2 preparation trait on {}", p["id"]));
                }
            }
            if let Some(records) = ps["command"]["records"].as_object_mut() {
                for r in records.values_mut() {
                    if r["round"] != next.round {
                        r["round"] = json!(next.round);
                        r["used"] = json!(0);
                    }
                }
            }
            if let Some(marks) = ps["commandMarks"].as_array_mut() {
                marks.retain(|m| m["persistent"] == true || m["round"] == next.round);
            }
            if ps.get("tempLayers").is_some() {
                convert_layers(ps, book, &conversions)?;
                book.rules
                    .features
                    .board_bonds(ps, rules, &self.config.off)?;
            }
            ps["freezeBlocked"] = json!(false);
            ps["prepSteps"] = json!(0);
            ps["moves"] = json!({});
            ps["visited"] = json!({});
        }
        next.phase = "PREP".into();
        let wire = self.visible_wire_for(0, Some(&next))?;
        self.prep_live = Some(next);
        self.prep_seat = Some(0);
        Ok(wire)
    }

    pub fn start_after_settlement(&mut self) -> Result<Value, String> {
        self.ensure_after_settlement()?;
        Ok(public_round(self.round_state.as_ref().unwrap()))
    }

    pub fn advance_prep_wire(&mut self) -> Result<Vec<u8>, String> {
        self.ensure_after_settlement()?;
        self.next_prep_wire()
    }

    fn ensure_after_settlement(&mut self) -> Result<(), String> {
        let previous = self
            .prep_live
            .as_ref()
            .filter(|s| s.phase == "SETTLE")
            .ok_or("normal round has not settled")?;
        let round = previous.round.checked_add(1).ok_or("invalid next round")?;
        if self.round_state.as_ref().is_some_and(|s| s.round == round) {
            return Ok(());
        }
        let book = OpeningBook::pinned()?;
        let rules = &book.rules.round_rules;
        let mode = &self.config.round_one;
        let schedule = book.waves.for_mode(self.mode).map_err(|e| e.to_string())?;
        if usize::from(round) == schedule.boss_round()
            || Some(usize::from(round)) == schedule.hidden_round()
        {
            return Err("next round requires native Boss pairing".into());
        }
        let base_income = *mode
            .incomes
            .get(usize::from(round) - 1)
            .ok_or("regular round income unavailable")?;
        let mut next = previous.clone();
        next.round = round;
        next.phase = "ROUND_START".into();
        next.wave = Arc::new(self.normal_wave(book, usize::from(round))?);
        next.wave_preview = OnceLock::new();
        next.normal_receipts = None;
        next.post_combat = None;
        next.settlement = None;
        let rng = next.rng.get_mut("shop").ok_or("missing shop RNG")?;
        for ps in &mut next.seats {
            let band = ps["band"].as_str().ok_or("missing band at round start")?;
            let level = ps["shop"]["level"].as_i64().ok_or("missing shop level")?;
            if ps["shop"]["bondRefresh"]
                .as_array()
                .is_some_and(|jobs| !jobs.is_empty())
            {
                return Err("next round requires bond-filtered shop roll".into());
            }
            if ps["board"]
                .as_array()
                .into_iter()
                .flatten()
                .filter(|p| p["kind"] == "chess")
                .any(|p| {
                    p["id"]
                        .as_str()
                        .and_then(|id| rules.card_stats.get(id))
                        .is_some_and(|c| {
                            c["placeableTokens"]
                                .as_array()
                                .is_some_and(|a| !a.is_empty())
                        })
                })
            {
                return Err("next round grants placeable operator tokens".into());
            }
            let n = |p: &Value, k: &str| p[k].as_i64().unwrap_or(0);
            let funds = n(ps, "funds");
            let paid = income(&rules.band_opening[band], round.into(), base_income, funds)?
                + n(ps, "pendingFunds").max(0);
            let slots = shop_row(
                &self.pool,
                mode,
                &rules.prices[mode.price_book],
                rng,
                u8::try_from(level).map_err(|_| "invalid shop level")?,
                Some(&ps["shop"]),
                &previous.seats,
            )?;
            let cmd = rules.command(
                band,
                &rules.band_opening[band],
                round.into(),
                level,
                n(&ps["stats"], "gold"),
                &ps["bonds"],
            )?;
            if cmd["currentEffectId"] != ps["command"]["currentEffectId"] {
                return Err(format!("round {round} command promotion for {band}"));
            }
            ps["round"] =
                json!({"refreshes":0,"buys":0,"sells":0,"spent":0,"gainedChess":0,"arts":0});
            ps["funds"] = json!(funds + paid);
            ps["stats"]["fundsGained"] = json!(n(&ps["stats"], "fundsGained") + paid);
            ps["fundsGained"] = ps["stats"]["fundsGained"].clone();
            ps["pendingFunds"] = json!(0);
            ps["ready"] = json!(false);
            ps["shop"]["slots"] = slots["slots"].clone();
            ps["shop"]["layout"] = slots["layout"].clone();
            ps["shop"]["frozen"] = json!(false);
            ps["shop"]["specialRefresh"] = json!(false);
            ps["shop"]["upgradePrice"] = json!((n(&ps["shop"], "upgradePrice") - 1).max(0));
            ps["shop"]["refreshSeq"] = json!(n(&ps["shop"], "refreshSeq") + 1);
            book.rules
                .features
                .board_bonds(ps, rules, &self.config.off)?;
        }
        self.rng = next.rng.clone();
        self.round_state = Some(next);
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn preparation_grants_respect_their_schedules() {
        let now = |key, at, round| prep_due(key, &json!({"round":at}), round);
        for key in [
            "preparation_start_gain_chess_from_round",
            "prep_start_gain_chess_from_pool_in_round",
            "prep_start_random_equip_in_round",
        ] {
            assert!(!now(key, 3, 2));
            assert!(now(key, 3, 3));
            assert!(!now(key, 3, 6));
            assert!(prep_due(key, &json!({}), 2));
        }
        for key in [
            "preparation_start_gain_chess_every_n_round",
            "round_start_gain_char_chess_in_shop_every_n_round",
            "preparation_start_add_special_goods_every_n_round",
        ] {
            assert!(!now(key, 3, 2));
            assert!(now(key, 3, 3));
            assert!(now(key, 3, 6));
            assert!(now(key, 0, 2));
        }
        assert!(now("unknown", 5, 2));
        let p = json!({"round":4,"preround":3});
        let due = |r| round_start_due("gain_bond_char_per_round", &p, r);
        assert!(!due(1) && !due(2) && due(4) && !due(6) && due(7));
        assert!(round_start_due("unknown", &p, 2));
    }

    #[test]
    fn converted_layers_share_one_pool_and_unused_layers_expire() {
        let book = OpeningBook::pinned().unwrap();
        let id = "ursusShip";
        let facts = &book.rules.round_rules.card_stats["chess_char_1_01_a"];
        let g = &facts["garrisons"][0];
        assert_eq!(g["event"], "onPrepStart");
        assert_eq!(g["key"], "SERVER_CONVERT_TEMP_BOND");
        assert_eq!(g["str"]["bond"], id);
        assert!(event_applies(g, true));
        assert!(!event_applies(g, false));
        for (start, temp, grants, expected) in [
            (9, 7, vec![], 9),
            (9, 7, vec![(id, 2)], 11),
            (9, 3, vec![(id, 2), (id, 2)], 12),
            (998, 3, vec![(id, 2), (id, 2)], 999),
        ] {
            let mut ps = json!({
                "layers":{(id):start},
                "tempLayers":{(id):temp},
                "bonds":{(id):{"active":false,"layers":start}}
            });
            convert_layers(&mut ps, book, &grants).unwrap();
            assert!(ps.get("tempLayers").is_none());
            assert_eq!(ps["layers"][id], expected);
            assert_eq!(ps["bonds"][id]["layers"], expected);
        }
    }
}
