//! Frozen regulation ground navigation. Geometry is shared across forks; obstacles are per battle.
use serde::Deserialize;
use std::{
    collections::{HashMap, VecDeque},
    sync::Arc,
};

pub type Tile = [i32; 2];
const ROWS: usize = 19;
const COLS: usize = 21;
pub const AREA: usize = ROWS * COLS;
pub const BLOCK_NEIGHBORS: usize = 9;

/// Centre tile followed by up to four collider tiles in oracle row-major order.
pub fn collider_tiles([x, y]: [f64; 2]) -> [i16; 5] {
    const RADIUS: f64 = 0.1;
    let mut row = [-1; 5];
    if !x.is_finite() || !y.is_finite() {
        return row;
    }
    let (r, c) = (y.round_ties_even(), x.round_ties_even());
    if (0.0..ROWS as f64).contains(&r) && (0.0..COLS as f64).contains(&c) {
        row[0] = (r as usize * COLS + c as usize) as i16;
        // Scalar counterpart of the interior fast path in collider_pairs.
        if (x - c).abs() < 0.39 && (y - r).abs() < 0.39 {
            row[1] = row[0];
            return row;
        }
    }
    let lo = |v: f64| (v - RADIUS + 0.5 + 1e-9).floor().max(0.0) as i32;
    let hi = |v: f64, size| (v + RADIUS - 0.5 - 1e-9).ceil().min(size as f64 - 1.0) as i32;
    let mut n = 1;
    for r in lo(y)..=hi(y, ROWS) {
        let dy = (r as f64 - 0.5 - y).max(y - r as f64 - 0.5).max(0.0);
        for c in lo(x)..=hi(x, COLS) {
            let dx = (c as f64 - 0.5 - x).max(x - c as f64 - 0.5).max(0.0);
            if dx > 0.0 && dy > 0.0 && dx * dx + dy * dy >= RADIUS * RADIUS {
                continue;
            }
            row[n] = (r * COLS as i32 + c) as i16;
            n += 1;
        }
    }
    row
}

/// Two neighbouring coordinate pairs at once. Interior tiles have no edge intersections.
/// The conservative margin keeps the collider's strict tangency rules on the scalar path.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn collider_pairs(xy: &[[f64; 2]], rows: &mut [[i16; 5]]) {
    use std::arch::x86_64::*;
    for (pair, out) in xy
        .as_chunks::<2>()
        .0
        .iter()
        .zip(rows.as_chunks_mut::<2>().0)
    {
        let v = unsafe { _mm256_loadu_pd(pair[0].as_ptr()) };
        let tiles = _mm256_round_pd::<{ _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC }>(v);
        let diff = _mm256_andnot_pd(_mm256_set1_pd(-0.0), _mm256_sub_pd(v, tiles));
        let interior = _mm256_cmp_pd::<_CMP_LT_OQ>(diff, _mm256_set1_pd(0.39));
        let limits = _mm256_set_pd(ROWS as f64, COLS as f64, ROWS as f64, COLS as f64);
        let valid = _mm256_and_pd(
            _mm256_cmp_pd::<_CMP_GE_OQ>(tiles, _mm256_setzero_pd()),
            _mm256_cmp_pd::<_CMP_LT_OQ>(tiles, limits),
        );
        let mask = _mm256_movemask_pd(_mm256_and_pd(valid, interior));
        let mut t = [0.0; 4];
        unsafe {
            _mm256_storeu_pd(t.as_mut_ptr(), tiles);
        }
        for i in 0..2 {
            out[i] = if ((mask >> (2 * i)) & 3) == 3 {
                let key = t[2 * i + 1] as i16 * COLS as i16 + t[2 * i] as i16;
                [key, key, -1, -1, -1]
            } else {
                collider_tiles(pair[i])
            };
        }
    }
    if xy.len() % 2 == 1 {
        rows[xy.len() - 1] = collider_tiles(xy[xy.len() - 1]);
    }
}

pub fn batch_colliders(xy: &[[f64; 2]], rows: &mut [[i16; 5]]) {
    assert_eq!(xy.len(), rows.len());
    #[cfg(target_arch = "x86_64")]
    if std::is_x86_feature_detected!("avx2") {
        unsafe {
            collider_pairs(xy, rows);
        }
        return;
    }
    for (&p, out) in xy.iter().zip(rows) {
        *out = collider_tiles(p);
    }
}

/// The oracle visits tile-centred blockers in row-major order, skipping diagonals on ground.
/// Padded rows let the host share one immutable table across all battlefields.
pub fn block_neighbors(flying: bool) -> [[i16; BLOCK_NEIGHBORS]; AREA] {
    std::array::from_fn(|key| {
        let (row, col) = ((key / COLS) as i32, (key % COLS) as i32);
        let mut neighbors = [-1; BLOCK_NEIGHBORS];
        let mut count = 0;
        for r in row - 1..=row + 1 {
            for c in col - 1..=col + 1 {
                if (0..ROWS as i32).contains(&r)
                    && (0..COLS as i32).contains(&c)
                    && (flying || r == row || c == col)
                {
                    neighbors[count] = (r * COLS as i32 + c) as i16;
                    count += 1;
                }
            }
        }
        neighbors
    })
}
const NONE: usize = AREA;
const WALK: u8 = 1;
const UNBLOCKABLE: u8 = 2;
const DEEP: u8 = 4;
const FLY: u8 = 8;

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct Terrain {
    ground_passable: bool,
    fly_passable: bool,
    tile_key: String,
    height: String,
    buildable: String,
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

    /// Bounds are inclusive [first row, last row, first column, last column].
    pub fn grid(&self, [r0, r1, c0, c1]: [i32; 4]) -> GroundGrid {
        let mut terrain = [0; AREA];
        for (i, bits) in terrain.iter_mut().enumerate() {
            let [r, c] = position(i);
            if !(r0..=r1).contains(&r) || !(c0..=c1).contains(&c) {
                continue;
            }
            let Some(t) = self
                .rows
                .get(r as usize)
                .and_then(|row| row.as_bytes().get(c as usize))
                .and_then(|g| self.tiles.get(&char::from(*g)))
            else {
                continue;
            };
            if t.fly_passable {
                *bits |= FLY;
            }
            if t.ground_passable {
                *bits |= WALK;
                if matches!(t.tile_key.as_str(), "tile_deepsea" | "tile_deepwater") {
                    *bits |= DEEP;
                }
                if !(t.height == "LOW"
                    && matches!(t.buildable.as_str(), "ALL" | "MELEE")
                    && t.tile_key != "tile_deepsea")
                {
                    *bits |= UNBLOCKABLE;
                }
            }
        }
        GroundGrid {
            terrain: Arc::new(terrain),
            obstacles: [0; AREA],
            version: 0,
        }
    }

    pub fn waypoints(&self, start: Tile, end: Tile) -> Result<Vec<Tile>, String> {
        let field = self.grid([9, 12, 0, 10]).field(end, true, false);
        let mut path = field.waypoints(start).ok_or("unreachable ground route")?;
        path.remove(0);
        Ok(path)
    }
}

fn key([r, c]: Tile) -> Option<usize> {
    if (0..ROWS as i32).contains(&r) && (0..COLS as i32).contains(&c) {
        Some(r as usize * COLS + c as usize)
    } else {
        None
    }
}
fn position(k: usize) -> Tile {
    [(k / COLS) as i32, (k % COLS) as i32]
}

#[derive(Clone, Copy)]
pub enum Obstacle {
    Block = 1,
    Crate = 2,
}

#[derive(Clone)]
pub struct GroundGrid {
    terrain: Arc<[u8; AREA]>,
    obstacles: [u8; AREA],
    pub version: u64,
}

pub struct GroundField {
    dest: usize,
    pub distance: [i32; AREA],
    next: [usize; AREA],
}

impl GroundField {
    pub fn waypoints(&self, start: Tile) -> Option<Vec<Tile>> {
        let mut k = key(start)?;
        if self.distance[k] < 0 {
            return None;
        }
        let mut points = vec![start];
        while k != self.dest {
            k = self.next[k];
            points.push(position(k));
        }
        Some(points)
    }
}

impl GroundGrid {
    /// Normalized terrain flags from the current Grid and its live obstacle bits.
    pub fn from_layers(terrain: [u8; AREA], obstacles: [u8; AREA]) -> Self {
        Self {
            terrain: Arc::new(terrain),
            obstacles,
            version: 0,
        }
    }
    pub fn set_obstacle(&mut self, tile: Tile, kind: Obstacle, on: bool) {
        if let Some(k) = key(tile) {
            let old = self.obstacles[k];
            let bit = kind as u8;
            self.obstacles[k] = if on { old | bit } else { old & !bit };
            self.version += u64::from(old != self.obstacles[k]);
        }
    }

    pub fn fly_passable(&self, tile: Tile) -> bool {
        key(tile).is_some_and(|k| self.terrain[k] & FLY != 0)
    }

    fn relax(
        &self,
        dest: usize,
        ignore: bool,
        prefer: bool,
    ) -> ([i32; AREA], [usize; AREA], [i32; AREA]) {
        let mut dist = [-1; AREA];
        let mut parent = [NONE; AREA];
        let mut pen = [0; AREA];
        let mut queued = [false; AREA];
        let mut queue = VecDeque::from([dest]);
        dist[dest] = 0;
        queued[dest] = true;
        while let Some(k) = queue.pop_front() {
            queued[k] = false;
            let [r, c] = position(k);
            for tile in [[r + 1, c], [r, c + 1], [r - 1, c], [r, c - 1]] {
                let Some(i) = key(tile) else { continue };
                let ob = if ignore { 0 } else { self.obstacles[i] };
                if self.terrain[i] & WALK == 0 || ob & 1 != 0 {
                    continue;
                }
                let d = dist[k] + if ob & 2 != 0 { 1000 } else { 1 };
                let p = pen[k] + i32::from(prefer && self.terrain[i] & UNBLOCKABLE != 0);
                if dist[i] < 0 || (d, p) < (dist[i], pen[i]) {
                    (dist[i], pen[i], parent[i]) = (d, p, k);
                    if !queued[i] {
                        queued[i] = true;
                        queue.push_back(i);
                    }
                }
            }
        }
        (dist, parent, pen)
    }

    fn smooth(
        &self,
        parent: &[usize; AREA],
        distance: &[i32; AREA],
        diagonal: bool,
        ignore: bool,
        prefer: bool,
    ) -> [usize; AREA] {
        let mut next = *parent;
        let mut chain = [NONE; AREA];
        for k in 0..AREA {
            let mut b = next[k];
            if b == NONE {
                continue;
            }
            if prefer {
                let mut x = k;
                while x != NONE {
                    chain[x] = k;
                    x = parent[x];
                }
            }
            while next[b] != NONE {
                let ancestor = next[b];
                let clear = |t: Tile| {
                    key(t).is_some_and(|i| {
                        self.terrain[i] & WALK != 0
                            && (ignore || self.obstacles[i] == 0)
                            && (!prefer
                                || self.terrain[i] & UNBLOCKABLE == 0
                                || (chain[i] == k && distance[i] >= distance[ancestor]))
                    })
                };
                if !visible(position(k), position(ancestor), diagonal, clear) {
                    break;
                }
                b = ancestor;
            }
            next[k] = b;
        }
        next
    }

    pub fn field(&self, end: Tile, diagonal: bool, ignore: bool) -> GroundField {
        self.build_field(end, diagonal, ignore, None)
    }

    /// Full solver result in Node field order: dist, next, raw parent, penalty, official, cost, deep.
    pub fn write_field(&self, end: Tile, diagonal: bool, ignore: bool, out: &mut [[i32; AREA]; 7]) {
        let field = self.build_field(end, diagonal, ignore, Some(out));
        out[0] = field.distance;
        out[1] = field.next.map(wire_index);
    }

    fn build_field(
        &self,
        end: Tile,
        diagonal: bool,
        ignore: bool,
        out: Option<&mut [[i32; AREA]; 7]>,
    ) -> GroundField {
        let Some(dest) = key(end) else {
            if let Some(out) = out {
                out[2..].fill([0; AREA]);
                out[2].fill(-1);
                out[4].fill(-1);
            }
            return GroundField {
                dest: NONE,
                distance: [-1; AREA],
                next: [NONE; AREA],
            };
        };
        let (distance, official, _) = self.relax(dest, ignore, false);
        let (_, raw_parent, penalty) = self.relax(dest, ignore, true);
        let official = self.smooth(&official, &distance, diagonal, ignore, false);
        let preferred = self.smooth(&raw_parent, &distance, diagonal, ignore, true);
        let mut order: Vec<_> = (0..AREA).filter(|&k| official[k] != NONE).collect();
        order.sort_unstable_by_key(|&k| (distance[k], k));
        let mut next = [NONE; AREA];
        let mut costs = [(0, 0); AREA];
        for k in order {
            let o = official[k];
            let p = preferred[k];
            let total = |target| {
                let (mut cost, mut wet) = costs[target];
                cross_tiles(position(k), position(target), |t| {
                    let bits = self.terrain[key(t).unwrap()];
                    cost += i32::from(bits & UNBLOCKABLE != 0);
                    wet += i32::from(bits & DEEP != 0);
                });
                (cost, wet)
            };
            let mut use_k = o;
            let mut best = total(o);
            if p != o {
                let alt = total(p);
                if alt.1 <= best.1
                    && (alt.0 < best.0
                        || (alt.0 == best.0
                            && next[o] == p
                            && between(position(k), position(o), position(p))))
                {
                    use_k = p;
                    best = alt;
                }
            }
            next[k] = use_k;
            costs[k] = best;
        }
        if let Some(out) = out {
            out[2] = raw_parent.map(wire_index);
            out[3] = penalty;
            out[4] = official.map(wire_index);
            out[5] = costs.map(|(c, _)| c);
            out[6] = costs.map(|(_, d)| d);
        }
        GroundField {
            dest,
            distance,
            next,
        }
    }
}

fn wire_index(i: usize) -> i32 {
    if i == NONE { -1 } else { i as i32 }
}

fn visible(
    [mut r, mut c]: Tile,
    [er, ec]: Tile,
    diagonal: bool,
    clear: impl Fn(Tile) -> bool,
) -> bool {
    let (dr, dc) = ((er - r).abs(), (ec - c).abs());
    if (!diagonal && dr != 0 && dc != 0) || !clear([r, c]) {
        return false;
    }
    let (sr, sc) = ((er - r).signum(), (ec - c).signum());
    let mut err = dc - dr;
    while [r, c] != [er, ec] {
        let (old_r, old_c) = (r, c);
        let twice = 2 * err;
        if twice > -dr {
            err -= dr;
            c += sc;
        }
        if twice < dc {
            err += dc;
            r += sr;
        }
        if !clear([r, c]) || (r != old_r && c != old_c && !(clear([r, old_c]) && clear([old_r, c])))
        {
            return false;
        }
    }
    true
}

// Visit cells whose interiors the centre-to-centre segment crosses, excluding its origin.
fn cross_tiles([mut r, mut c]: Tile, [er, ec]: Tile, mut visit: impl FnMut(Tile)) {
    let (dy, dx) = ((er - r).abs(), (ec - c).abs());
    let (sr, sc) = ((er - r).signum(), (ec - c).signum());
    let (mut kx, mut ky) = (1, 1);
    while [r, c] != [er, ec] {
        let tx = if kx <= dx {
            (2 * kx - 1) * dy
        } else {
            i32::MAX
        };
        let ty = if ky <= dy {
            (2 * ky - 1) * dx
        } else {
            i32::MAX
        };
        if tx <= ty {
            c += sc;
            kx += 1;
        }
        if ty <= tx {
            r += sr;
            ky += 1;
        }
        visit([r, c]);
    }
}

fn between([ar, ac]: Tile, [br, bc]: Tile, [cr, cc]: Tile) -> bool {
    (br - ar) * (cc - ac) == (bc - ac) * (cr - ar)
        && (br - ar) * (cr - br) + (bc - ac) * (cc - bc) > 0
}
