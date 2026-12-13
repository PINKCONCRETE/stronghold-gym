//! The all-controlled Regulation match opening, from the seed through the strategy picks.
//! No per-match data is loaded from an Oracle. Post-draft phases have separate rules.
use crate::{
    data::REVISION,
    rng::{Rng, derive_seed},
    shop_pool::ShopPool,
    waves::{Schedule, WaveBook},
};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};
use std::{
    collections::{BTreeMap, HashSet},
    sync::OnceLock,
};
#[path = "opening_round.rs"]
mod round;
#[path = "opening_snapshot.rs"]
mod snapshot;
#[path = "opening_wire.rs"]
mod wire;

#[derive(Deserialize)]
struct Counts {
    core: usize,
    addon: usize,
}
#[derive(Deserialize)]
struct Rules {
    #[serde(rename = "roundOne")]
    round_one: round::ModeRound,
    visible: wire::ModeFeatures,
    solo: bool,
    groups: bool,
    core: Vec<String>,
    addon: Vec<String>,
    off: Vec<String>,
    bans: Counts,
    stock: usize,
    bands: Vec<(String, u32)>,
    skips: u8,
}
type StockRows = Vec<(String, u8, i64, Vec<String>)>;
#[derive(Deserialize)]
struct StaticRules {
    #[serde(rename = "roundRules")]
    round_rules: round::RoundRules,
    aliases: BTreeMap<String, String>,
    #[serde(flatten)]
    features: wire::Features,
    revision: String,
    catalogs: Vec<StockRows>,
    modes: BTreeMap<String, Rules>,
}
struct OpeningBook {
    waves: WaveBook,
    rules: StaticRules,
}
impl OpeningBook {
    fn pinned() -> Result<&'static Self, String> {
        static PINNED: OnceLock<Result<OpeningBook, String>> = OnceLock::new();
        PINNED
            .get_or_init(|| {
                let rules: StaticRules = serde_json::from_slice(include_bytes!(concat!(
                    env!("OUT_DIR"),
                    "/opening_catalog.json"
                )))
                .map_err(|e| e.to_string())?;
                if rules.revision != REVISION {
                    return Err("opening catalog revision mismatch".into());
                }
                let waves = WaveBook::embedded().map_err(|e| e.to_string())?;
                Ok(Self { waves, rules })
            })
            .as_ref()
            .map_err(Clone::clone)
    }
}

#[derive(Serialize)]
struct Seat {
    band: Option<&'static str>,
    lp: u32,
    skips: u8,
}

pub struct MatchOpening {
    mode: &'static str,
    round_state: Option<round::RoundOpening>,
    prep_seat: Option<usize>,
    prep_live: Option<round::RoundOpening>,
    // One retired map for the next candidate seat. It is never serialized.
    spare_bonds: Option<Value>,
    uid_seq: u32,
    config: &'static Rules,
    seed: u32,
    schedule: Schedule<'static>,
    rng: BTreeMap<&'static str, Rng>,
    groups: Option<[Vec<String>; 2]>,
    disabled: Vec<String>,
    banned: Vec<String>,
    pool: ShopPool,
    seats: Vec<Seat>,
    order: Vec<usize>,
    cursor: usize,
}

pub struct DraftStep {
    pub wire: Vec<u8>,
    pub next: usize,
    pub prep: bool,
    pub band: &'static str,
}

/// Small reset metadata for the Gym. Stock, RNG streams and the full choice
/// list remain available through the diagnostic setup and observation APIs.
pub struct DraftHeader {
    pub seed: u32,
    pub stage: &'static str,
    pub boss: Option<&'static str>,
    pub active: usize,
    pub bands: Vec<Option<&'static str>>,
}

impl MatchOpening {
    pub fn resolve_mode(format: &str, difficulty: &str) -> Result<&'static str, String> {
        OpeningBook::pinned()?
            .rules
            .aliases
            .get(&format!("{format}/{difficulty}"))
            .map(String::as_str)
            .ok_or_else(|| format!("no official mode for {format}/{difficulty}"))
    }

    /// All seats are controlled, have their default loadout and empty DIY selection.
    /// Gym confirms the briefing and keeps its first group selected in solo Regulation.
    pub fn reset(mode: &str, seed: u32, seat_count: usize) -> Result<Self, String> {
        let book = OpeningBook::pinned()?;
        let (mode, config) = book
            .rules
            .modes
            .get_key_value(mode)
            .ok_or_else(|| format!("unknown match mode {mode}"))?;
        if !(1..=4).contains(&seat_count) || (config.solo && seat_count != 1) {
            return Err("incompatible seat count for match mode".into());
        }
        let seed = if seed == 0 { 1 } else { seed };
        let mut rng: BTreeMap<_, _> = snapshot::STREAMS
            .into_iter()
            .map(|name| (name, Rng::new(derive_seed(seed, name))))
            .collect();
        let setup = rng.get_mut("setup").unwrap();
        let schedule = book
            .waves
            .for_mode(mode)
            .map_err(|e| e.to_string())?
            .setup(setup)
            .map_err(|e| e.to_string())?;
        let mut cores = config.core.clone();
        let mut addons = config.addon.clone();
        setup.shuffle(&mut cores);
        setup.shuffle(&mut addons);
        addons.truncate(config.bans.addon);
        let groups = if config.groups {
            let half = cores.len() / 2;
            Some([cores[..half].to_vec(), cores[half..half * 2].to_vec()])
        } else {
            None
        };
        let mut disabled = addons;
        if let Some(groups) = &groups {
            disabled.extend(groups[1].iter().cloned());
        } else {
            disabled.extend(cores.into_iter().take(config.bans.core));
        }
        disabled.sort();
        let off: HashSet<_> = disabled.iter().chain(&config.off).collect();
        let mut banned = Vec::new();
        let mut stock = Vec::new();
        for (id, tier, cap, bonds) in &book.rules.catalogs[config.stock] {
            if !bonds.is_empty() && bonds.iter().all(|b| off.contains(b)) {
                banned.push(id.clone());
            } else if *cap > 0 {
                stock.push((id.clone(), *tier, *cap));
            }
        }
        let mut pool = ShopPool::from_live_catalog(stock)?;
        book.rules
            .round_rules
            .attach_items(&mut pool, &config.round_one);
        let mut order: Vec<_> = (0..seat_count).collect();
        if !config.solo {
            rng.get_mut("draft").unwrap().shuffle(&mut order);
        }
        let seats = (0..seat_count)
            .map(|_| Seat {
                band: None,
                lp: 0,
                skips: if config.solo { 0 } else { config.skips },
            })
            .collect();
        Ok(Self {
            mode,
            round_state: None,
            prep_seat: None,
            prep_live: None,
            spare_bonds: None,
            uid_seq: 0,
            config,
            seed,
            schedule,
            rng,
            groups,
            disabled,
            banned,
            pool,
            seats,
            order,
            cursor: 0,
        })
    }

    pub fn active(&self) -> Option<usize> {
        self.order.get(self.cursor).copied()
    }

    pub fn prep_seat(&self) -> Option<usize> {
        self.prep_seat
    }

    pub fn ready_continues_prep(&self) -> bool {
        self.prep_seat.is_some()
            && self.prep_live.as_ref().is_some_and(|state| {
                state
                    .seats
                    .iter()
                    .enumerate()
                    .any(|(i, player)| Some(i) != self.prep_seat && player["ready"] != true)
            })
    }

    pub fn legal_bands(&self) -> Vec<&'static str> {
        if self.active().is_none() {
            return vec![];
        }
        self.config
            .bands
            .iter()
            .map(|(id, _)| id.as_str())
            .filter(|id| !self.seats.iter().any(|s| s.band == Some(*id)))
            .collect()
    }

    pub fn pick(&mut self, seat: usize, id: &str) -> Result<(), String> {
        if self.active() != Some(seat) {
            return Err("seat has no active strategy decision".into());
        }
        let (id, lp) = self
            .config
            .bands
            .iter()
            .find(|(b, _)| b == id)
            .ok_or_else(|| format!("unknown or inactive strategy {id}"))?;
        if self.seats.iter().any(|s| s.band == Some(id)) {
            return Err("strategy already selected by a teammate".into());
        }
        self.seats[seat].band = Some(id);
        self.seats[seat].lp = *lp;
        self.cursor += 1;
        Ok(())
    }

    /// V4 tactical primary action layout, with exploration disabled as in competitive rollouts.
    pub fn tactical_mask(&self) -> Result<[u8; 128], String> {
        if self.active().is_none() {
            return Err("strategy draft has no active decision".into());
        }
        let mut mask = [0; 128];
        let count = self.legal_bands().len().min(64);
        mask[64..64 + count].fill(1);
        Ok(mask)
    }

    pub fn step_primary(&mut self, seat: usize, primary: usize) -> Result<(), String> {
        let id = primary
            .checked_sub(64)
            .filter(|&i| i < 64)
            .and_then(|i| self.legal_bands().get(i).copied())
            .ok_or("illegal strategy primary action")?;
        self.pick(seat, id)
    }

    /// Select a strategy and encode the next decision without exporting the
    /// diagnostic draft and round snapshots. On failure the seat can retry.
    pub fn draft_step(&mut self, seat: usize, primary: usize) -> Result<DraftStep, String> {
        if self.active() != Some(seat) || self.round_state.is_some() {
            return Err("seat has no active strategy decision".into());
        }
        let previous_lp = self.seats[seat].lp;
        self.step_primary(seat, primary)?;
        let band = self.seats[seat].band.unwrap();
        let previous_rng = self.active().is_none().then(|| self.rng.clone());
        let result = if let Some(next) = self.active() {
            self.visible_wire().map(|wire| DraftStep {
                wire,
                next,
                prep: false,
                band,
            })
        } else {
            self.ensure_round_one()
                .and_then(|()| self.first_prep_wire())
                .map(|wire| DraftStep {
                    wire,
                    next: self.prep_seat.unwrap(),
                    prep: true,
                    band,
                })
        };
        if result.is_err() {
            self.cursor -= 1;
            self.seats[seat].band = None;
            self.seats[seat].lp = previous_lp;
            if let Some(rng) = previous_rng {
                self.rng = rng;
                self.round_state = None;
            }
        }
        result
    }

    pub fn skip(&mut self, seat: usize) -> Result<(), String> {
        if self.active() != Some(seat) {
            return Err("seat has no active strategy decision".into());
        }
        if self.seats[seat].skips == 0 || self.cursor + 1 >= self.order.len() {
            return Err("cannot pass this strategy turn".into());
        }
        self.seats[seat].skips -= 1;
        self.order.remove(self.cursor);
        self.order.push(seat);
        Ok(())
    }

    pub fn draft_header(&self) -> Result<DraftHeader, String> {
        Ok(DraftHeader {
            seed: self.seed,
            stage: self.schedule.stage_id,
            boss: self.schedule.boss_id,
            active: self.active().ok_or("no active strategy seat")?,
            bands: self.seats.iter().map(|seat| seat.band).collect(),
        })
    }

    pub fn observation(&self) -> Value {
        json!({"phase":"BAND_DRAFT","active":self.active(),"cursor":self.cursor,"order":self.order,
               "seats":self.seats,"bands":self.legal_bands()})
    }

    pub fn setup(&self) -> Value {
        json!({"seed":self.seed,"schedule":self.schedule,"rng":self.rng,
               "groups":self.groups,"disabled":self.disabled,"staticOff":self.config.off,"banned":self.banned,
               "stock":self.pool.ids().zip(self.pool.raw_stock()).collect::<Vec<_>>()})
    }
}
