//! Shared operator stock on the frozen ruleset. Ordinary copy-weighted shop rolls.
use crate::{
    data::{Error, verify_protocol},
    rng::Rng,
};
use serde_json::Value;
use std::{collections::HashSet, fs, path::Path, sync::Arc};

struct Entry {
    id: String,
    tier: u8,
    cap: i64,
}

struct Item {
    id: String,
    bond: Option<String>,
}

/// Immutable catalogs stay in JS base-id order. A fork owns its signed stock and tier totals.
#[derive(Clone)]
pub struct ShopPool {
    entries: Arc<[Entry]>,
    left: Vec<i64>,
    tier_stock: [i64; 7],
    items: Arc<[Vec<Item>; 7]>,
}

impl ShopPool {
    /// Construct the ordered stock from a live match's resolved mode, bans and caps.
    /// Item rolls remain owned by the caller on this path.
    pub fn from_live_catalog(rows: Vec<(String, u8, i64)>) -> Result<Self, &'static str> {
        let mut entries = Vec::with_capacity(rows.len());
        let mut tier_stock = [0i64; 7];
        for (id, tier, cap) in rows {
            if !(1..=6).contains(&tier) || !(1..=i32::MAX.into()).contains(&cap) {
                return Err("invalid live catalog row");
            }
            tier_stock[tier as usize] += cap;
            entries.push(Entry { id, tier, cap });
        }
        Ok(Self {
            left: entries.iter().map(|e| e.cap).collect(),
            entries: entries.into(),
            tier_stock,
            items: Arc::new(Default::default()),
        })
    }

    pub fn load(protocol: &Path, mode_id: &str, banned: &HashSet<String>) -> Result<Self, Error> {
        verify_protocol(protocol)?;
        let dir = protocol.join("data/versions/act3autochess-v3_1_1");
        let cfg: Value = serde_json::from_slice(&fs::read(dir.join("config.json"))?)?;
        let chess: Value = serde_json::from_slice(&fs::read(dir.join("chess.json"))?)?;
        let economy = &cfg["economy"];
        let multiplier = match cfg["modes"][mode_id]["type"].as_str() {
            Some("SINGLE") => 1,
            Some("MULTI") => economy["coopPoolMultiplier"]
                .as_i64()
                .ok_or("pool multiplier")?,
            _ => return Err(format!("unsupported shop mode {mode_id}").into()),
        };
        let mut entries = Vec::new();
        let mut tier_stock = [0; 7];
        for (id, op) in chess.as_object().ok_or("chess table")? {
            if op["visible"] != true
                || op["isGolden"] == true
                || op["isDiy"] == true
                || op["isHidden"] == true
                || banned.contains(id)
            {
                continue;
            }
            let Some(tier) = op["tier"].as_u64() else {
                continue;
            };
            let cap = economy["poolCopiesOverrides"][id]
                .as_i64()
                .or_else(|| economy["poolCopies"][tier.to_string()].as_i64())
                .ok_or("missing tier copy count")?
                * multiplier;
            if cap > 0 {
                *tier_stock
                    .get_mut(tier as usize)
                    .ok_or("invalid shop tier")? += cap;
                entries.push(Entry {
                    id: id.clone(),
                    tier: tier.try_into()?,
                    cap,
                });
            }
        }
        entries.sort_by(|a, b| a.id.cmp(&b.id));
        let catalog: Value = serde_json::from_slice(&fs::read(dir.join("items.json"))?)?;
        let mut items: [Vec<Item>; 7] = Default::default();
        for (id, item) in catalog.as_object().ok_or("items table")? {
            if item["itemType"] != "EQUIP"
                || ["isGolden", "hideInShop", "shopExcluded"]
                    .iter()
                    .any(|k| item[k] == true)
            {
                continue;
            }
            let Some(tier) = item["tier"].as_u64() else {
                continue;
            };
            items
                .get_mut(tier as usize)
                .ok_or("invalid item tier")?
                .push(Item {
                    id: id.clone(),
                    bond: item["giveBondId"].as_str().map(str::to_owned),
                });
        }
        for row in &mut items {
            row.sort_by(|a, b| a.id.cmp(&b.id));
        }
        let left = entries.iter().map(|e| e.cap).collect();
        Ok(Self {
            entries: entries.into(),
            left,
            tier_stock,
            items: Arc::new(items),
        })
    }

    pub fn ids(&self) -> impl Iterator<Item = &str> {
        self.entries.iter().map(|e| e.id.as_str())
    }

    pub(crate) fn id(&self, index: usize) -> &str {
        &self.entries[index].id
    }

    pub(crate) fn attach_items(
        &mut self,
        rows: impl IntoIterator<Item = (usize, String, Option<String>)>,
    ) {
        let mut items: [Vec<Item>; 7] = Default::default();
        for (tier, id, bond) in rows {
            items[tier].push(Item { id, bond });
        }
        for group in &mut items {
            group.sort_by(|a, b| a.id.cmp(&b.id));
        }
        self.items = Arc::new(items);
    }
    pub(crate) fn restore_stock(&mut self, quantities: Vec<i64>) -> Result<(), &'static str> {
        if quantities.len() != self.entries.len() {
            return Err("native stock and catalog have different lengths");
        }
        let mut tiers = [0_i64; 7];
        for (entry, &quantity) in self.entries.iter().zip(&quantities) {
            if quantity > entry.cap || entry.cap.checked_sub(quantity).is_none() {
                return Err("invalid saved stock quantity");
            }
            tiers[entry.tier as usize] += quantity.max(0);
        }
        self.left = quantities;
        self.tier_stock = tiers;
        Ok(())
    }

    pub fn raw_stock(&self) -> &[i64] {
        &self.left
    }

    pub fn take(&mut self, id: usize, count: u32, displayed: bool) -> u32 {
        let Some(stock) = self.left.get_mut(id) else {
            return 0;
        };
        let requested = i64::from(count);
        let taken = if displayed {
            requested
        } else {
            requested.min((*stock).max(0))
        };
        let before = (*stock).max(0);
        *stock -= taken;
        self.tier_stock[self.entries[id].tier as usize] += (*stock).max(0) - before;
        taken as u32
    }

    pub fn give(&mut self, id: usize, count: u32) -> u32 {
        let Some(stock) = self.left.get_mut(id) else {
            return 0;
        };
        let given = i64::from(count).min(self.entries[id].cap - *stock);
        let before = (*stock).max(0);
        *stock += given;
        self.tier_stock[self.entries[id].tier as usize] += (*stock).max(0) - before;
        given as u32
    }

    /// A display consumes RNG only when an eligible copy exists and reserves no stock.
    pub fn roll(&self, rng: &mut Rng, max_tier: u8, exact_tier: Option<u8>) -> Option<usize> {
        let total = self.eligible_total(max_tier, exact_tier);
        if total == 0 {
            return None;
        }
        self.select_weight(max_tier, exact_tier, rng.next_f64() * total as f64)
    }

    pub fn eligible_total(&self, max_tier: u8, exact_tier: Option<u8>) -> i64 {
        match exact_tier {
            Some(tier) => self.tier_stock.get(tier as usize).copied().unwrap_or(0),
            None => self.tier_stock[..=usize::from(max_tier.min(6))]
                .iter()
                .sum(),
        }
    }

    /// Caller has already drawn across common stock plus the seat's eligible private stock.
    pub fn select_weight(
        &self,
        max_tier: u8,
        exact_tier: Option<u8>,
        mut draw: f64,
    ) -> Option<usize> {
        let eligible = self
            .entries
            .iter()
            .zip(&self.left)
            .enumerate()
            .filter(|(_, (e, left))| {
                **left > 0 && exact_tier.map_or(e.tier <= max_tier, |t| e.tier == t)
            });
        for (idx, (_, n)) in eligible {
            draw -= *n as f64;
            if draw < 0.0 {
                return Some(idx);
            }
        }
        None
    }

    pub fn item_tier(&self, max_tier: u8, mut draw: f64) -> usize {
        let counts = &self.tier_stock[..=usize::from(max_tier.min(6))];
        let total: i64 = counts.iter().sum();
        if total == 0 {
            1 + (draw * f64::from(max_tier.max(1))) as usize
        } else {
            // JS subtracts each normalized binary64 share, in ascending numeric key order.
            let mut selected = 0;
            for (t, &count) in counts.iter().enumerate().filter(|(_, n)| **n > 0) {
                selected = t;
                draw -= count as f64 / total as f64;
                if draw < 0.0 {
                    break;
                }
            }
            selected
        }
    }

    /// Official ordinary equipment roll. The caller provides the live stock gate.
    pub fn roll_item(
        &self,
        rng: &mut Rng,
        max_tier: u8,
        can_gain: impl Fn(&str) -> bool,
        bias: Option<&HashSet<String>>,
    ) -> Option<&str> {
        let tier = self.item_tier(max_tier, rng.next_f64());
        for t in (1..=tier.min(6)).rev().chain(tier + 1..=6) {
            let mut eligible: Vec<_> = self.items[t]
                .iter()
                .filter(|item| can_gain(&item.id))
                .collect();
            if eligible.is_empty() {
                continue;
            }
            if let Some(bonds) = bias {
                let preferred =
                    |item: &Item| item.bond.as_ref().is_some_and(|id| bonds.contains(id));
                if eligible.iter().any(|item| preferred(item)) {
                    eligible.retain(|item| preferred(item));
                }
            }
            return Some(&eligible[rng.int(eligible.len())].id);
        }
        None
    }
}
