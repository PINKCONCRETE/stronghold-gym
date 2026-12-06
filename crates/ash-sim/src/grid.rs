//! Dry, static ground lanes. FIFO order, row-major smoothing and corner checks
//! follow server/sim/grid.js. The supported stage has no active obstacles in this field.
use serde::Deserialize;
use std::collections::HashMap;
use std::collections::VecDeque;

pub type Tile = [i32; 2];
#[derive(Deserialize)]
pub struct Terrain {
    #[serde(rename = "groundPassable")]
    walk: bool,
    special: Option<String>,
}
#[derive(Deserialize)]
pub struct Stage {
    rows: Vec<String>,
    tiles: HashMap<char, Terrain>,
}

impl Stage {
    pub fn speed_tiles(&self) -> [[bool; 11]; 4] {
        std::array::from_fn(|r| {
            std::array::from_fn(|c| {
                let glyph = char::from(self.rows[r + 9].as_bytes()[c]);
                self.tiles[&glyph].special.as_deref() == Some("speedup")
            })
        })
    }

    fn walkable(&self, [r, c]: Tile) -> bool {
        if !(9..=12).contains(&r) || !(0..=10).contains(&c) {
            return false;
        }
        self.rows
            .get(r as usize)
            .and_then(|row| row.as_bytes().get(c as usize))
            .and_then(|ch| self.tiles.get(&char::from(*ch)))
            .is_some_and(|tile| tile.walk)
    }

    fn visible(&self, [mut r, mut c]: Tile, [end_r, end_c]: Tile) -> bool {
        let (dr, dc) = ((end_r - r).abs(), (end_c - c).abs());
        let (sr, sc) = ((end_r - r).signum(), (end_c - c).signum());
        let mut err = dc - dr;
        while [r, c] != [end_r, end_c] {
            let twice = 2 * err;
            let (old_r, old_c) = (r, c);
            if twice > -dr {
                err -= dr;
                c += sc;
            }
            if twice < dc {
                err += dc;
                r += sr;
            }
            if !self.walkable([r, c])
                || (old_r != r
                    && old_c != c
                    && !(self.walkable([r, old_c]) && self.walkable([old_r, c])))
            {
                return false;
            }
        }
        true
    }

    pub fn waypoints(&self, start: Tile, end: Tile) -> Result<Vec<Tile>, String> {
        let mut queue = VecDeque::from([end]);
        let mut parent = HashMap::from([(end, end)]);
        while let Some([r, c]) = queue.pop_front() {
            for tile in [[r + 1, c], [r, c + 1], [r - 1, c], [r, c - 1]] {
                if self.walkable(tile) && !parent.contains_key(&tile) {
                    parent.insert(tile, [r, c]);
                    queue.push_back(tile);
                }
            }
        }
        if !parent.contains_key(&start) {
            return Err("unreachable ground route".into());
        }
        for r in 9..=12 {
            for c in 0..=10 {
                let tile = [r, c];
                if let Some(mut next) = parent.get(&tile).copied() {
                    while next != end && self.visible(tile, parent[&next]) {
                        next = parent[&next];
                    }
                    parent.insert(tile, next);
                }
            }
        }
        let mut pts = Vec::new();
        let mut at = start;
        while at != end {
            at = parent[&at];
            pts.push(at);
        }
        Ok(pts)
    }
}
