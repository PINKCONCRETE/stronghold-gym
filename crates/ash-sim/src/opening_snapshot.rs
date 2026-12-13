//! Portable checkpoints at native strategy-draft and preparation boundaries.
use super::{MatchOpening, Rng, Seat, round::RoundOpening};
use crate::data::REVISION;
use serde::{Deserialize, Deserializer, de::Error};
use serde_json::json;
use std::collections::{BTreeMap, HashSet};

pub(super) const STREAMS: [&str; 6] = ["setup", "shop", "waves", "draft", "bots", "meta"];

pub(super) fn streams<'de, D: Deserializer<'de>>(
    input: D,
) -> Result<BTreeMap<&'static str, Rng>, D::Error> {
    let mut saved = BTreeMap::<String, Rng>::deserialize(input)?;
    if saved.len() != STREAMS.len() {
        return Err(D::Error::custom("invalid number of RNG streams"));
    }
    STREAMS
        .into_iter()
        .map(|name| {
            saved
                .remove(name)
                .map(|r| (name, r))
                .ok_or_else(|| D::Error::custom(format!("missing RNG stream {name}")))
        })
        .collect()
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct SavedSeat {
    band: Option<String>,
    lp: u32,
    skips: u8,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields, rename_all = "camelCase")]
struct Snapshot {
    version: u32,
    revision: String,
    mode: String,
    seed: u32,
    #[serde(deserialize_with = "streams")]
    rng: BTreeMap<&'static str, Rng>,
    stock: Vec<i64>,
    seats: Vec<SavedSeat>,
    order: Vec<usize>,
    cursor: usize,
    round_state: Option<RoundOpening>,
    prep_live: Option<RoundOpening>,
    prep_seat: Option<usize>,
    uid_seq: u32,
}

impl MatchOpening {
    pub fn save_state(&self) -> Result<Vec<u8>, String> {
        let mut saved = json!({
            "version":1,"revision":REVISION,"mode":self.mode,"seed":self.seed,
            "rng":self.rng,"stock":self.pool.raw_stock(),"seats":self.seats,
            "order":self.order,"cursor":self.cursor,
            "prepLive":self.prep_live,"prepSeat":self.prep_seat,"uidSeq":self.uid_seq,
        });
        saved["roundState"] = self.round_snapshot()?;
        serde_json::to_vec(&saved).map_err(|e| e.to_string())
    }

    pub fn from_snapshot(bytes: &[u8]) -> Result<Self, String> {
        let saved: Snapshot = serde_json::from_slice(bytes).map_err(|e| e.to_string())?;
        if saved.version != 1 || saved.revision != REVISION {
            return Err("incompatible native opening checkpoint".into());
        }
        let count = saved.seats.len();
        // Only rebuild immutable seed-derived data (stage, bans and stock catalog).
        // Replace all six RNG streams and all mutable match state before resuming.
        let mut state = Self::reset(&saved.mode, saved.seed, count)?;
        let mut order = saved.order.clone();
        order.sort_unstable();
        if order != (0..count).collect::<Vec<_>>() || saved.cursor > count {
            return Err("invalid draft cursor or seat order".into());
        }
        let mut claimed = HashSet::new();
        for (i, seat) in saved.seats.into_iter().enumerate() {
            if seat.band.is_some() != saved.order[..saved.cursor].contains(&i)
                || seat.skips > state.seats[i].skips
            {
                return Err("inconsistent native draft seat".into());
            }
            let band = if let Some(id) = seat.band {
                let (name, lp) = state
                    .config
                    .bands
                    .iter()
                    .find(|(name, _)| *name == id)
                    .ok_or_else(|| format!("unknown draft strategy {id}"))?;
                if *lp != seat.lp || !claimed.insert(name) {
                    return Err("inconsistent claimed strategy".into());
                }
                Some(name.as_str())
            } else {
                if seat.lp != 0 {
                    return Err("unclaimed seat has strategy LP".into());
                }
                None
            };
            state.seats[i] = Seat {
                band,
                lp: seat.lp,
                skips: seat.skips,
            };
        }
        if saved.round_state.is_some() && saved.cursor != count
            || saved.prep_live.is_some() && saved.round_state.is_none()
        {
            return Err("inconsistent native round checkpoint".into());
        }
        if let (Some(start), Some(live)) = (&saved.round_state, &saved.prep_live) {
            let in_next_opening =
                live.round.checked_add(1) == Some(start.round) && live.phase == "SETTLE";
            if start.round != live.round && !in_next_opening {
                return Err("inconsistent native preparation round".into());
            }
        }
        for (round, phase) in [
            (&saved.round_state, "ROUND_START"),
            (&saved.prep_live, "PREP"),
        ] {
            if let Some(r) = round {
                let settled = matches!(r.phase.as_str(), "COMBAT" | "SETTLE");
                if (r.phase != phase && !(phase == "PREP" && settled))
                    || r.round == 0
                    || f64::from(r.round) >= state.boss_round()
                    || r.seats.len() != count
                {
                    return Err("invalid native round boundary".into());
                }
                for (i, p) in r.seats.iter().enumerate() {
                    if p["seat"].as_u64() != Some(i as u64)
                        || p["band"].as_str() != state.seats[i].band
                    {
                        return Err("round seats disagree with draft".into());
                    }
                    if phase == "PREP"
                        && [("board", 36), ("hand", 10), ("temp", 5)]
                            .iter()
                            .any(|(key, len)| p[*key].as_array().map(Vec::len) != Some(*len))
                    {
                        return Err("invalid prep board or hand size".into());
                    }
                }
            }
        }
        let acting = saved
            .prep_live
            .as_ref()
            .and_then(|r| r.seats.iter().position(|s| s["ready"] != true));
        if acting != saved.prep_seat {
            return Err("invalid prep decision seat".into());
        }
        state.pool.restore_stock(saved.stock)?;
        state.order = saved.order;
        state.cursor = saved.cursor;
        state.rng = saved.rng;
        state.round_state = saved.round_state;
        state.prep_live = saved.prep_live;
        state.prep_seat = saved.prep_seat;
        state.uid_seq = saved.uid_seq;
        Ok(state)
    }
}
