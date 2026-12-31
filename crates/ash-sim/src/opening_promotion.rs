//! A free chess offer is a display. Only taking a choice changes shared stock.
//! The shop stream, stock and candidate seat are committed together after observation encoding.
use super::purchase::{increment, num};
use super::*;

fn enqueue(
    ps: &mut Value,
    mode: &ModeRound,
    pool: &ShopPool,
    rng: &mut Rng,
    source: &str,
) -> Result<(), String> {
    let ro = &mode.reward;
    if ro.price != 0 {
        return Err("paid promotion offer".into());
    }
    let tier = (num(&ps["shop"], "level") + ro.tier_offset).clamp(0, i64::from(ro.max_tier)) as u8;
    let mut eligible = pool.clone();
    let mut slots = Vec::with_capacity(ro.count);
    for _ in 0..ro.count {
        let Some(index) = (1..=tier)
            .rev()
            .find_map(|t| eligible.roll(rng, t, Some(t)))
        else {
            break;
        };
        slots.push(json!({"id":pool.id(index),"sold":false,"kind":"chess","price":ro.price}));
        eligible.take(index, u32::MAX, false);
    }
    if !slots.is_empty() {
        if ps["offers"].is_null() {
            ps["offers"] = json!([]);
        }
        ps["offers"]
            .as_array_mut()
            .ok_or("invalid offer queue")?
            .push(json!({"tier":tier,"slots":slots,"source":source,"label":null}));
    }
    Ok(())
}

pub(super) struct Merge {
    pub(super) pool: ShopPool,
    pub(super) rng: Rng,
    pub(super) golden: String,
}

impl MatchOpening {
    // Only normal copies with identical base id and no per-copy effects are consumed here.
    pub(super) fn merge_chess(
        &self,
        ps: &mut Value,
        effects: &Effects,
        stock: usize,
        round: u8,
    ) -> Result<Merge, String> {
        let rules = &OpeningBook::pinned()?.rules.round_rules;
        let mode = &self.config.round_one;
        let base = self.pool.id(stock);
        let card = &rules.card_stats[base];
        let golden = card["goldenId"]
            .as_str()
            .ok_or("missing promotion recipe")?;
        let elite = &rules.card_stats[golden];
        let need = num(card, "mergeCount");
        if need < 2
            || card["unit"]["gold"] == true
            || card["unit"]["placement"] != elite["unit"]["placement"]
            || ps["temp"]
                .as_array()
                .into_iter()
                .flatten()
                .any(|p| p["kind"] == "chess")
        {
            return Err(format!("R{round} unsupported promotion recipe for {base}"));
        }
        if !effects.merge.is_empty()
            && effects
                .merge
                .iter()
                .any(|op| op != "promote_char_extra_award" && op != "promote_equip_extra_award")
        {
            return Err(format!("R{round} additional band merge effect"));
        }
        let mut copies = 1u32;
        let mut taken = 1;
        let mut tile = None;
        for area in ["hand", "board"] {
            let slots = ps[area].as_array_mut().ok_or("missing promotion area")?;
            for (idx, piece) in slots.iter_mut().enumerate() {
                if piece["kind"] != "chess" || piece["id"] != base {
                    continue;
                }
                if piece["items"].as_array().is_some_and(|v| !v.is_empty())
                    || piece["meta"].as_object().is_some_and(|v| !v.is_empty())
                {
                    return Err(format!("R{round} promotion with equipped or modified copy"));
                }
                if area == "board" {
                    if [card, elite].iter().any(|c| {
                        c["placeableTokens"]
                            .as_array()
                            .is_some_and(|v| !v.is_empty())
                    }) {
                        return Err(format!("R{round} summon stack upon promotion"));
                    }
                    let key = (idx % 9, std::cmp::Reverse(idx / 9));
                    if tile.as_ref().is_none_or(|(prev, _, _)| key < *prev) {
                        tile = Some((key, idx, piece["dir"].clone()));
                    }
                }
                taken += 1;
                copies += num(piece, "poolCopies") as u32;
                *piece = Value::Null;
            }
        }
        if taken != need {
            return Err(format!("R{round} ambiguous promotion copies"));
        }
        let mut pool = self.pool.clone();
        pool.take(stock, 1, true);
        copies += pool.take(stock, mode.golden_copies.saturating_sub(copies), true);
        let mut piece = json!({"uid":self.uid_seq+2,"kind":"chess","id":golden,"poolCopies":copies,"boughtRound":round,"meta":{},"items":[]});
        if let Some((_, i, dir)) = tile {
            piece["dir"] = dir;
            ps["board"][i] = piece;
        } else {
            let dest = ps["hand"]
                .as_array_mut()
                .and_then(|a| a.iter_mut().rfind(|v| v.is_null()))
                .ok_or("no room for promoted chess")?;
            *dest = piece;
        }
        for (_, p) in event_owners(ps) {
            let facts = &rules.card_stats[p["id"].as_str().ok_or("invalid merge owner")?];
            if facts["garrisons"]
                .as_array()
                .into_iter()
                .flatten()
                .any(|g| g["event"] == "onMerge")
                || facts["traitEvents"]
                    .as_array()
                    .into_iter()
                    .flatten()
                    .any(|v| v == "merge")
            {
                return Err(format!("R{round} operator merge callback"));
            }
        }
        if ps["stats"].is_object() {
            increment(&mut ps["stats"], "merges", 1);
        } else {
            increment(&mut ps["round"], "merges", 1);
        }
        let mut rng = self.rng["shop"];
        enqueue(ps, mode, &pool, &mut rng, "merge")?;
        for (op, p) in &effects.buffs {
            if op == "promote_char_extra_award" {
                increment(&mut ps["round"], "command:promote", 1);
                if num(&ps["round"], "command:promote") <= num(p, "n") {
                    for _ in 0..num(p, "count") {
                        enqueue(ps, mode, &pool, &mut rng, "special")?;
                    }
                }
            }
        }
        Ok(Merge {
            pool,
            rng,
            golden: golden.to_owned(),
        })
    }
}
