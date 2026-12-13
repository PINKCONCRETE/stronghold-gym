//! Per-field spatial scratch with the original ordered wire representation.
use super::EntityId;
use crate::grid::AREA;
use serde::{Deserialize, Serialize, Serializer};
use std::cell::OnceCell;
use std::ops::{Deref, DerefMut};

type Rows = Vec<(i16, Vec<EntityId>)>;

/// Enemy order and first encounter order of tiles both appear in checkpoints.
/// Reuse the previous frame's rows, checking the key before trusting a slot.
#[derive(Debug, Deserialize)]
#[serde(from = "Rows")]
pub(super) struct Buckets {
    rows: Rows,
    used: usize,
    slots: Option<Box<[u16; AREA]>>,
}

impl From<Rows> for Buckets {
    fn from(rows: Rows) -> Self {
        Self {
            used: rows.len(),
            rows,
            slots: None,
        }
    }
}

impl Serialize for Buckets {
    fn serialize<S: Serializer>(&self, s: S) -> Result<S::Ok, S::Error> {
        self.rows[..self.used].serialize(s)
    }
}

impl Buckets {
    pub(super) fn clear(&mut self) {
        self.used = 0;
        self.slots.get_or_insert_with(|| Box::new([0; AREA]));
    }

    #[inline]
    pub(super) fn insert(&mut self, key: i16, id: EntityId) {
        if key < 0 {
            return;
        }
        // Only generated board keys enter here, after clear().
        let slot = &mut self.slots.as_mut().unwrap()[key as usize];
        let index = usize::from(*slot);
        if index < self.used && self.rows[index].0 == key {
            self.rows[index].1.push(id);
            return;
        }
        *slot = self.used as u16;
        if let Some((k, ids)) = self.rows.get_mut(self.used) {
            *k = key;
            ids.clear();
            ids.push(id);
        } else {
            self.rows.push((key, vec![id]));
        }
        self.used += 1;
    }

    #[inline]
    pub(super) fn get(&self, key: i32) -> Option<&[EntityId]> {
        let Some(slots) = &self.slots else {
            // An imported snapshot is observable before its first rebuild.
            return self
                .rows
                .iter()
                .find(|(k, _)| i32::from(*k) == key)
                .map(|(_, row)| row.as_slice());
        };
        let index = usize::from(*slots.get(key as usize)?);
        if index < self.used && i32::from(self.rows[index].0) == key {
            Some(&self.rows[index].1)
        } else {
            None
        }
    }
}

// Include the one-cell halo: an enemy entering from outside the board can
// already touch an edge defender. Low bits are earlier in row-major order.
const STRIDE: usize = 21 + 2;
const CELLS: usize = (19 + 2) * STRIDE;
const CROSS: u16 = 0b010_111_010;

#[derive(Debug, Serialize, Deserialize)]
#[serde(transparent)]
pub(super) struct Occupants {
    ids: Vec<Option<EntityId>>,
    #[serde(skip)]
    masks: OnceCell<Box<[u16; CELLS]>>,
}

impl Deref for Occupants {
    type Target = [Option<EntityId>];
    fn deref(&self) -> &Self::Target {
        &self.ids
    }
}

impl DerefMut for Occupants {
    fn deref_mut(&mut self) -> &mut Self::Target {
        self.masks.take();
        &mut self.ids
    }
}

impl Occupants {
    pub(super) fn empty() -> Self {
        Self {
            ids: vec![None; AREA],
            masks: OnceCell::new(),
        }
    }

    fn masks(&self) -> Box<[u16; CELLS]> {
        let mut out = Box::new([0; CELLS]);
        for (key, id) in self.ids.iter().enumerate() {
            if id.is_none() {
                continue;
            }
            let top_left = key / 21 * STRIDE + key % 21;
            for row in 0..3 {
                for col in 0..3 {
                    out[top_left + row * STRIDE + col] |= 1 << (8 - row * 3 - col);
                }
            }
        }
        out
    }

    #[inline]
    pub(super) fn neighbors(&self, r: i32, c: i32, fly: bool) -> u16 {
        if !(-1..=19).contains(&r) || !(-1..=21).contains(&c) {
            return 0;
        }
        let mask =
            self.masks.get_or_init(|| self.masks())[(r + 1) as usize * STRIDE + (c + 1) as usize];
        if fly { mask } else { mask & CROSS }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn bucket_reuse_preserves_order_and_hides_stale_rows() {
        let wire = json!([[1, [47]], [2, [51]], [8, [9]]]);
        let mut grid: Buckets = serde_json::from_value(wire.clone()).unwrap();
        assert_eq!(grid.get(1), Some([47].as_slice()));
        assert_eq!(serde_json::to_value(&grid).unwrap(), wire);
        grid.clear();
        for (k, id) in [(2, 3), (1, 7), (2, 9), (-1, 12)] {
            grid.insert(k, id);
        }
        assert_eq!(grid.get(2), Some([3, 9].as_slice()));
        assert!(grid.get(8).is_none());
        grid.clear();
        grid.insert(1, 4);
        assert!(grid.get(2).is_none());
        assert_eq!(serde_json::to_value(grid).unwrap(), json!([[1, [4]]]));
    }

    #[test]
    fn occupied_neighbors_match_clipped_scan_after_every_edit() {
        let mut board = Occupants {
            ids: vec![None; AREA],
            masks: OnceCell::new(),
        };
        for (k, id) in [
            (0, Some(1)),
            (398, Some(2)),
            (199, Some(3)),
            (200, Some(4)),
            (0, None),
        ] {
            board[k] = id;
            for r in -2..=20 {
                for c in -2..=22 {
                    for fly in [true, false] {
                        let mut expected = 0;
                        for y in (r - 1).max(0)..=(r + 1).min(18) {
                            for x in (c - 1).max(0)..=(c + 1).min(20) {
                                if (fly || r == y || c == x)
                                    && board[(y * 21 + x) as usize].is_some()
                                {
                                    expected |= 1 << ((y - r + 1) * 3 + x - c + 1);
                                }
                            }
                        }
                        assert_eq!(board.neighbors(r, c, fly), expected);
                    }
                }
            }
        }
    }
}
