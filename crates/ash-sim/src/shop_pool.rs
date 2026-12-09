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

/// Static entries remain in JS base-id order. Only signed stock is copied on a fork.
#[derive(Clone)]
pub struct ShopPool {
    entries: Arc<[Entry]>,
    left: Vec<i64>,
}

impl ShopPool {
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
                entries.push(Entry {
                    id: id.clone(),
                    tier: tier.try_into()?,
                    cap,
                });
            }
        }
        entries.sort_by(|a, b| a.id.cmp(&b.id));
        let left = entries.iter().map(|e| e.cap).collect();
        Ok(Self {
            entries: entries.into(),
            left,
        })
    }

    pub fn ids(&self) -> impl Iterator<Item = &str> {
        self.entries.iter().map(|e| e.id.as_str())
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
        *stock -= taken;
        taken as u32
    }

    pub fn give(&mut self, id: usize, count: u32) -> u32 {
        let Some(stock) = self.left.get_mut(id) else {
            return 0;
        };
        let given = i64::from(count).min(self.entries[id].cap - *stock);
        *stock += given;
        given as u32
    }

    /// A display consumes RNG only when an eligible copy exists and reserves no stock.
    pub fn roll(&self, rng: &mut Rng, max_tier: u8, exact_tier: Option<u8>) -> Option<usize> {
        let eligible = self
            .entries
            .iter()
            .zip(&self.left)
            .enumerate()
            .filter(|(_, (e, left))| {
                **left > 0 && exact_tier.map_or(e.tier <= max_tier, |t| e.tier == t)
            });
        let total: i64 = eligible.clone().map(|(_, (_, n))| *n).sum();
        if total == 0 {
            return None;
        }
        let mut draw = rng.next_f64() * total as f64;
        for (idx, (_, n)) in eligible {
            draw -= *n as f64;
            if draw < 0.0 {
                return Some(idx);
            }
        }
        unreachable!("positive integer pool total spans the unit draw")
    }
}
