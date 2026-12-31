//! Visible v4 tactical observations while a seat is choosing its starting strategy.
//! Empty shop, hand, board and wave rows come from this actual match phase.
use super::{MatchOpening, OpeningBook};
use serde::Deserialize;
use std::collections::BTreeMap;
#[path = "opening_placement.rs"]
mod placement;
#[path = "opening_policy.rs"]
mod policy;
pub(in crate::opening) use placement::{copy_for_rebond, deployed};
#[path = "opening_prep_wire.rs"]
mod prep;

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
pub(super) struct ModeFeatures {
    abyss: bool,
    boss_round: f64,
    deploy_cap: f64,
    upgrade: f64,
    pub(super) refresh: f64,
    scales: Vec<[f64; 3]>,
}
#[derive(Deserialize)]
struct Tile {
    key: String,
    cls: Option<String>,
    dx: i8,
    dy: i8,
    infection: bool,
    mire: bool,
    grass: bool,
    speed: bool,
    #[serde(rename = "crate")]
    crate_tile: bool,
    platform: bool,
}
#[derive(Deserialize)]
struct Board {
    flags: [bool; 4],
    tiles: Vec<Tile>,
    #[serde(skip)]
    deployable: std::sync::OnceLock<[u64; 2]>,
}
#[derive(Deserialize)]
struct Bond {
    id: String,
    core: bool,
    faction: bool,
    deck: bool,
    #[serde(rename = "noStack")]
    no_stack: bool,
    thresholds: Vec<f64>,
    #[serde(rename = "tierAt")]
    tier_at: Vec<u32>,
    #[serde(rename = "downMax")]
    down_max: Option<u32>,
    #[serde(rename = "allGolden")]
    all_golden: bool,
}
#[derive(Deserialize)]
struct Band {
    hp: f64,
    skill: bool,
    #[serde(rename = "mappedBonds")]
    mapped_bonds: Vec<String>,
}
#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
pub(super) struct Features {
    stage_facts: BTreeMap<String, Board>,
    bond_facts: Vec<Bond>,
    band_facts: BTreeMap<String, Band>,
}
impl Features {
    pub(super) fn counts_hand(&self, id: &str) -> bool {
        self.bond_facts.iter().any(|b| b.id == id && b.deck)
    }
    pub(super) fn no_stack(&self, id: &str) -> bool {
        self.bond_facts.iter().any(|b| b.id == id && b.no_stack)
    }
    pub(super) fn bond_ids(&self) -> impl Iterator<Item = &str> {
        self.bond_facts.iter().map(|b| b.id.as_str())
    }
}

const TILES: usize = 36;
const BONDS: usize = 26;
const SHOP: usize = 5;
const UNITS: usize = 23;
const CHOICES: usize = 64;
const TEAM: usize = 3;
const WAVES: usize = 16;
const GLOBAL: usize = 64;
const TILE_COL: usize = 28;
const BOND_COL: usize = 18;
const CHOICE_COL: usize = 24;
const TEAM_COL: usize = 24;
const F_TILE: usize = GLOBAL;
const F_BOND: usize = F_TILE + TILES * TILE_COL;
const F_CHOICE: usize = F_BOND + BONDS * BOND_COL + SHOP * 28 + UNITS * 44;
const F_TEAM: usize = F_CHOICE + CHOICES * CHOICE_COL;
const F_COUNT: usize = F_TEAM + TEAM * TEAM_COL + WAVES * 16;
const ID_TILE: usize = 4;
const ID_BOND: usize = ID_TILE + TILES;
const ID_CHOICE: usize = ID_BOND + BONDS + SHOP + UNITS + UNITS * 4;
const ID_COUNT: usize = ID_CHOICE + CHOICES + TEAM + WAVES;
const MASK_CHOICES: usize = BONDS + SHOP + UNITS;
const MASK_TEAM: usize = MASK_CHOICES + CHOICES;
const MASK_PRIMARY: usize = MASK_TEAM + TEAM + WAVES;
const MASK_COUNT: usize = MASK_PRIMARY + 128 + 18 * TILES + 5 * 18;

pub(super) struct WavePreview {
    summary: [f32; 3],
    rows: [f32; WAVES * 16],
    ids: [u32; WAVES],
    masks: [u8; WAVES],
}

fn bucket(id: &str) -> u32 {
    if id.is_empty() {
        return 0;
    }
    let hash = id.encode_utf16().fold(2166136261u32, |h, c| {
        (h ^ u32::from(c)).wrapping_mul(16777619)
    });
    2 + hash % 2046
}

impl MatchOpening {
    pub fn boss_round(&self) -> f64 {
        self.config.visible.boss_round
    }

    pub fn visible_wire(&self) -> Result<Vec<u8>, String> {
        let active = self
            .active()
            .ok_or("strategy draft has no active decision")?;
        self.visible_wire_for(active, None)
    }

    pub(super) fn visible_wire_for(
        &self,
        active: usize,
        prep: Option<&super::round::RoundOpening>,
    ) -> Result<Vec<u8>, String> {
        let facts = &OpeningBook::pinned()?.rules.features;
        let stage = facts
            .stage_facts
            .get(self.schedule.stage_id)
            .ok_or("unknown opening stage")?;
        let mut numeric = [0f32; F_COUNT];
        let mut ids = [0u32; ID_COUNT];
        let mut masks = [0u8; MASK_COUNT];
        let mode = &self.config.visible;
        let round = prep.map_or(1., |s| f64::from(s.round));
        let scale = mode
            .scales
            .get(round as usize - 1)
            .ok_or("round scale unavailable")?;
        numeric[0] = (round / 15.0) as f32;
        numeric[1] = u8::from(mode.boss_round <= round) as f32;
        numeric[2] = u8::from(mode.abyss) as f32;
        numeric[3] = u8::from(!self.config.solo) as f32;
        numeric[4] = 1.0;
        numeric[8] = self.seats.len() as f32 / 4.0;
        let level = prep
            .and_then(|state| state.seats[active]["shop"]["level"].as_f64())
            .unwrap_or(1.);
        numeric[11] = (level / 6.0) as f32;
        let upgrade = if level < f64::from(self.config.round_one.max_level) {
            prep.and_then(|s| s.seats[active]["shop"]["upgradePrice"].as_f64())
                .unwrap_or(mode.upgrade)
        } else {
            mode.upgrade
        };
        numeric[12] = (upgrade / 15.0).min(2.0) as f32;
        numeric[13] = (mode.refresh / 5.0) as f32;
        let seat_lp = |i: usize| {
            prep.and_then(|s| s.seats[i]["lp"].as_f64())
                .unwrap_or(f64::from(self.seats[i].lp))
        };
        numeric[17] = ((0..self.seats.len()).map(seat_lp).sum::<f64>() / 180.0).min(2.0) as f32;
        numeric[20] = (mode.deploy_cap / 8.0) as f32;
        numeric[24] = (round / mode.boss_round).min(1.0) as f32;
        numeric[25] = (scale[0] / 5.0).min(3.0) as f32;
        numeric[26] = (scale[1] / 3.0).min(3.0) as f32;
        numeric[27] = (scale[2] / 1.5) as f32;
        let bands = self.legal_bands();
        numeric[30] = u8::from(!bands.is_empty()) as f32;
        ids[0] = bucket(self.schedule.stage_id);
        for (i, flag) in stage.flags.iter().enumerate() {
            numeric[47 + i] = u8::from(*flag) as f32;
        }
        if stage.tiles.len() != TILES {
            return Err("invalid board geometry".into());
        }
        for (i, tile) in stage.tiles.iter().enumerate() {
            let row = &mut numeric[F_TILE + i * TILE_COL..][..TILE_COL];
            row[0] = (i / 9) as f32 / 3.0;
            row[1] = (i % 9) as f32 / 8.0;
            row[2 + match tile.cls.as_deref() {
                Some("melee") => 0,
                Some("ranged") => 1,
                None => 2,
                Some(c) => return Err(format!("unknown deployment class {c}")),
            }] = 1.0;
            for (j, b) in [
                tile.infection,
                tile.mire,
                tile.grass,
                tile.speed,
                tile.key == "tile_fence_bound",
                tile.crate_tile,
                tile.platform,
            ]
            .into_iter()
            .enumerate()
            {
                row[5 + j] = u8::from(b) as f32;
            }
            row[12] = f32::from(tile.dx);
            row[13] = f32::from(tile.dy);
            ids[ID_TILE + i] = bucket(&tile.key);
            for (j, b) in [tile.mire, tile.grass, tile.speed, tile.infection]
                .into_iter()
                .enumerate()
            {
                if b {
                    numeric[50 + j] = 1.0;
                }
            }
        }
        for (i, bond) in facts.bond_facts.iter().take(BONDS).enumerate() {
            let row = &mut numeric[F_BOND + i * BOND_COL..][..BOND_COL];
            row[0] = 1.0;
            row[4] = (bond
                .thresholds
                .iter()
                .find(|&&t| t > 0.0)
                .copied()
                .unwrap_or(0.0)
                / 10.0) as f32;
            row[5] = row[4];
            row[6] = u8::from(bond.thresholds.last().is_some_and(|&x| x <= 0.0)) as f32;
            row[8] = u8::from(bond.core) as f32;
            row[9] = u8::from(bond.faction) as f32;
            row[12] = (bond.thresholds.len() as f32 / 4.0).min(1.0);
            ids[ID_BOND + i] = bucket(&bond.id);
            masks[i] = 1;
        }
        for (i, id) in bands.into_iter().take(CHOICES).enumerate() {
            let band = facts
                .band_facts
                .get(id)
                .ok_or("unknown strategy observation")?;
            let row = &mut numeric[F_CHOICE + i * CHOICE_COL..][..CHOICE_COL];
            row[0] = 1.0;
            row[1] = 1.0;
            row[7] = (band.hp / 45.0).min(1.5) as f32;
            row[8] = u8::from(band.skill) as f32;
            row[11] = 1.0 / 6.0;
            row[12] = 0.5;
            row[18] = 1.0;
            ids[ID_CHOICE + i] = bucket(id);
            masks[MASK_CHOICES + i] = 1;
        }
        for (i, (seat, mate)) in self
            .seats
            .iter()
            .enumerate()
            .filter(|(s, _)| *s != active)
            .take(TEAM)
            .enumerate()
        {
            let row = &mut numeric[F_TEAM + i * TEAM_COL..][..TEAM_COL];
            row[0] = 1.0;
            row[1] = 1.0;
            row[2] = (seat_lp(seat) / 45.0).min(2.0) as f32;
            masks[MASK_TEAM + i] = 1;
            // In the visible profile a teammate's ID is their first public bond. A band
            // replacing a bond effect surfaces that bond even before anything is deployed.
            if let Some(id) = mate.band {
                let mapped = &facts.band_facts[id].mapped_bonds;
                ids[ID_CHOICE + CHOICES + i] = if let Some(prep) = prep {
                    *prep.teammate_bonds[seat].get_or_init(|| {
                        let bond = placement::public_bonds(&prep.seats[seat]);
                        // Frozen bondList stable order is active, layers, data order; visible teammate
                        // then ranks that list by tier, count. Static-off rows follow the live list.
                        let mut best = None;
                        for b in &facts.bond_facts {
                            let (v, live) = bond(&b.id);
                            let count = v["count"].as_i64().unwrap_or(0);
                            let tier = v["tier"].as_i64().unwrap_or(0);
                            let layers = v["layers"].as_i64().unwrap_or(0);
                            if count == 0 && tier == 0 && layers == 0 && !mapped.contains(&b.id) {
                                continue;
                            }
                            let key = (tier, count, live, tier > 0, if live { layers } else { 0 });
                            if best.is_none_or(|(k, _)| key > k) {
                                best = Some((key, &b.id));
                            }
                        }
                        best.map_or(0, |(_, id)| bucket(id))
                    })
                } else {
                    mapped.first().map_or(0, |id| bucket(id))
                };
            }
        }
        if let Some(state) = prep {
            self.encode_first_prep(active, state, &mut numeric, &mut ids, &mut masks)?;
        } else {
            masks[MASK_PRIMARY..MASK_PRIMARY + 128].copy_from_slice(&self.tactical_mask()?);
        }
        // Write the fixed-size numeric sections in bulk, always in wire order.
        let mut bytes = Vec::with_capacity(4 * (F_COUNT + ID_COUNT) + MASK_COUNT);
        bytes.extend_from_slice(numeric.map(f32::to_le_bytes).as_flattened());
        bytes.extend_from_slice(ids.map(u32::to_le_bytes).as_flattened());
        bytes.extend_from_slice(&masks);
        Ok(bytes)
    }
}
