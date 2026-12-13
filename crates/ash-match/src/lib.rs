//! Scalar ABI for the optional mixed Node/Rust match runner.
//! Handles live on the calling JS thread. No borrowed JS buffers outlive a call.
use ash_sim::grid::{AREA, GroundGrid};
use ash_sim::{
    boss_pool::{BossPool, Seat},
    economy::{equip_candidates, funds},
    match_clock::TimerQueue,
    shop_pool::ShopPool,
    team_lp::split_team_lp,
};
use std::{
    cell::RefCell,
    collections::HashMap,
    ffi::{CStr, c_char},
};

struct Handles<T> {
    next: u32,
    active: HashMap<u32, T>,
}
impl<T> Default for Handles<T> {
    fn default() -> Self {
        Self {
            next: 0,
            active: HashMap::new(),
        }
    }
}
impl<T> Handles<T> {
    fn insert(&mut self, value: T) -> u32 {
        let Some(id) = self.next.checked_add(1) else {
            return 0;
        };
        self.next = id;
        self.active.insert(id, value);
        id
    }
}
thread_local! {
    static POOLS: RefCell<Handles<ShopPool>> = RefCell::default();
    static TIMERS: RefCell<Handles<TimerQueue>> = RefCell::default();
}

#[unsafe(no_mangle)]
pub extern "C" fn ash_match_abi() -> u32 {
    2
}

#[unsafe(no_mangle)]
/// # Safety
/// `times` must reference `n` writable, aligned f64 slots without aliasing another thread.
pub unsafe extern "C" fn ash_status_prefix(times: *mut f64, n: u32, dt: f64) -> i32 {
    if times.is_null() || n > i32::MAX as u32 || !dt.is_finite() || dt < 0.0 {
        return -1;
    }
    let slice = unsafe { std::slice::from_raw_parts_mut(times, n as usize) };
    ash_sim::status::advance_prefix(slice, dt) as i32
}

#[unsafe(no_mangle)]
/// # Safety
/// `out` must refer to two writable, aligned f64 slots for the duration of this call.
pub unsafe extern "C" fn ash_skill_recharge(
    out: *mut [f64; 2],
    max: u32,
    cost: f64,
    gain: f64,
    normalize: u8,
) -> i32 {
    if out.is_null() || normalize > 1 {
        return -1;
    }
    let gain = (normalize == 0).then_some(gain);
    if ash_sim::skill::recharge(unsafe { &mut *out }, max, cost, gain) {
        0
    } else {
        -1
    }
}

#[unsafe(no_mangle)]
/// # Safety
/// `out` must refer to four writable, aligned f64 slots for the duration of this call.
pub unsafe extern "C" fn ash_skill_begin(
    out: *mut [f64; 4],
    max: u32,
    kind: u8,
    free: u8,
    duration: f64,
    ammo: f64,
) -> i32 {
    if out.is_null() || free > 1 {
        return -1;
    }
    if ash_sim::skill::begin_cast(unsafe { &mut *out }, max, kind, free == 1, duration, ammo) {
        0
    } else {
        -1
    }
}

#[unsafe(no_mangle)]
/// # Safety
/// The caller supplies separate aligned arrays of `n` f64 coordinate pairs and `n`
/// five-i16 output rows. Both allocations must cover the entire slice.
pub unsafe extern "C" fn ash_collider_tiles(
    xy: *const [f64; 2],
    out: *mut [i16; 5],
    n: u32,
) -> i32 {
    if xy.is_null() || out.is_null() {
        return -1;
    }
    let positions = unsafe { std::slice::from_raw_parts(xy, n as usize) };
    let rows = unsafe { std::slice::from_raw_parts_mut(out, n as usize) };
    for (&point, row) in positions.iter().zip(rows) {
        *row = ash_sim::grid::collider_tiles(point);
    }
    0
}

#[unsafe(no_mangle)]
/// # Safety
/// `xy` and `out` reference nonoverlapping arrays of `n` aligned input and output rows.
pub unsafe extern "C" fn ash_collider_tiles_simd(
    xy: *const [f64; 2],
    out: *mut [i16; 5],
    n: u32,
) -> i32 {
    if xy.is_null() || out.is_null() {
        return -1;
    }
    let positions = unsafe { std::slice::from_raw_parts(xy, n as usize) };
    let rows = unsafe { std::slice::from_raw_parts_mut(out, n as usize) };
    ash_sim::grid::batch_colliders(positions, rows);
    0
}

#[unsafe(no_mangle)]
/// # Safety
/// `out` must reference `len` writable i16 elements, aligned for i16.
pub unsafe extern "C" fn ash_block_neighbors(out: *mut i16, len: u32, flying: u8) -> i32 {
    use ash_sim::grid::{BLOCK_NEIGHBORS, block_neighbors};
    if out.is_null() || len as usize != AREA * BLOCK_NEIGHBORS || flying > 1 {
        return -1;
    }
    let table = block_neighbors(flying != 0);
    unsafe { std::ptr::copy_nonoverlapping(table.as_flattened().as_ptr(), out, len as usize) };
    0
}

#[unsafe(no_mangle)]
/// # Safety
/// The caller supplies a NUL-terminated UTF-8 JSON array for the duration of this call.
pub unsafe extern "C" fn ash_shop_open(json: *const c_char) -> u32 {
    if json.is_null() {
        return 0;
    }
    let Ok(rows) = serde_json::from_slice(unsafe { CStr::from_ptr(json) }.to_bytes()) else {
        return 0;
    };
    let Ok(pool) = ShopPool::from_live_catalog(rows) else {
        return 0;
    };
    POOLS.with_borrow_mut(|p| p.insert(pool))
}

#[unsafe(no_mangle)]
pub extern "C" fn ash_timers_open() -> u32 {
    TIMERS.with_borrow_mut(|p| p.insert(TimerQueue::default()))
}
#[unsafe(no_mangle)]
pub extern "C" fn ash_timers_close(id: u32) {
    TIMERS.with_borrow_mut(|p| {
        p.active.remove(&id);
    });
}
#[unsafe(no_mangle)]
pub extern "C" fn ash_timers_push(id: u32, at: f64, sequence: u32, timer: u32) -> bool {
    TIMERS.with_borrow_mut(|p| {
        let Some(q) = p.active.get_mut(&id) else {
            return false;
        };
        q.schedule(at, sequence, timer);
        true
    })
}
#[unsafe(no_mangle)]
pub extern "C" fn ash_timers_first(id: u32, remove: u8) -> u32 {
    TIMERS.with_borrow_mut(|p| p.active.get_mut(&id).map_or(0, |q| q.first(remove != 0)))
}

#[unsafe(no_mangle)]
/// # Safety
/// JS supplies four aligned mutable f64 balances throughout this call.
pub unsafe extern "C" fn ash_funds(state: *mut [f64; 4], n: f64, spend: u8) -> f64 {
    unsafe { state.as_mut() }.map_or(f64::NAN, |s| funds(s, n, spend != 0))
}

#[unsafe(no_mangle)]
/// # Safety
/// For this synchronous call, rows contains n aligned rows of four i32 values,
/// and out has room for n u32 indices. The buffers are disjoint.
pub unsafe extern "C" fn ash_equipment(
    rows: *const [i32; 4],
    n: u32,
    tier: i32,
    out: *mut u32,
) -> u32 {
    if rows.is_null() || out.is_null() || n == 0 {
        return 0;
    }
    let rows = unsafe { std::slice::from_raw_parts(rows, n as usize) };
    let out = unsafe { std::slice::from_raw_parts_mut(out, n as usize) };
    equip_candidates(rows, tier, out) as u32
}

#[unsafe(no_mangle)]
pub extern "C" fn ash_shop_close(id: u32) {
    POOLS.with_borrow_mut(|p| {
        p.active.remove(&id);
    });
}

#[unsafe(no_mangle)]
pub extern "C" fn ash_shop_change(id: u32, idx: u32, count: u32, op: u32) -> i64 {
    POOLS.with_borrow_mut(|p| match p.active.get_mut(&id) {
        None => -1,
        Some(pool) => match op {
            0 | 1 => pool.take(idx as usize, count, op == 1).into(),
            2 => pool.give(idx as usize, count).into(),
            _ => -1,
        },
    })
}

fn tiers(code: i32) -> (u8, Option<u8>) {
    if code < 0 {
        (6, Some(code.unsigned_abs().min(255) as u8))
    } else {
        (code.min(6) as u8, None)
    }
}

#[unsafe(no_mangle)]
pub extern "C" fn ash_shop_total(id: u32, code: i32) -> f64 {
    let (max, exact) = tiers(code);
    POOLS.with_borrow(|p| {
        p.active
            .get(&id)
            .map_or(-1.0, |s| s.eligible_total(max, exact) as f64)
    })
}

#[unsafe(no_mangle)]
pub extern "C" fn ash_shop_select(id: u32, code: i32, draw: f64) -> i32 {
    let (max, exact) = tiers(code);
    POOLS.with_borrow(|p| {
        p.active
            .get(&id)
            .and_then(|s| s.select_weight(max, exact, draw))
            .map_or(-1, |i| i as i32)
    })
}

#[unsafe(no_mangle)]
/// # Safety
/// The caller supplies five aligned, initialized f64s (hp and four cumulative owner slots).
pub unsafe extern "C" fn ash_boss_hit(state: *mut BossPool, slot: u32, amount: f64) -> f64 {
    let Some(pool) = (unsafe { state.as_mut() }) else {
        return 0.0;
    };
    pool.damage(
        u8::try_from(slot).ok().and_then(|i| Seat::try_from(i).ok()),
        amount,
    )
}

#[unsafe(no_mangle)]
pub extern "C" fn ash_item_tier(id: u32, max: u8, draw: f64) -> i32 {
    POOLS.with_borrow(|p| {
        p.active
            .get(&id)
            .map_or(-1, |s| s.item_tier(max, draw) as i32)
    })
}

#[unsafe(no_mangle)]
/// # Safety
/// Buffers are non-overlapping typed arrays of exactly AREA, AREA, and 7*AREA entries.
/// Node owns and keeps all three alive through the synchronous call.
pub unsafe extern "C" fn ash_ground_field(
    terrain: *const [u8; AREA],
    obstacle: *const [u8; AREA],
    out: *mut [[i32; AREA]; 7],
    key: u32,
) -> i32 {
    let (Some(terrain), Some(obstacle), Some(out)) =
        (unsafe { (terrain.as_ref(), obstacle.as_ref(), out.as_mut()) })
    else {
        return -1;
    };
    let dest = (key >> 2) as usize;
    if dest >= AREA {
        return -1;
    }
    GroundGrid::from_layers(*terrain, *obstacle).write_field(
        [(dest / 21) as i32, (dest % 21) as i32],
        key & 1 != 0,
        key & 2 != 0,
        out,
    );
    0
}

#[unsafe(no_mangle)]
/// # Safety
/// The caller supplies a writable, aligned Int32Array of four entries. -1 means inactive.
pub unsafe extern "C" fn ash_split_lp(total: f64, seats: *mut [i32; 4]) -> i32 {
    let Some(seats) = (unsafe { seats.as_mut() }) else {
        return -1;
    };
    let Ok(shares) = split_team_lp(total, seats.map(|v| u32::try_from(v).ok())) else {
        return -1;
    };
    if shares.iter().flatten().any(|&n| n > i32::MAX as u32) {
        return -1;
    }
    *seats = shares.map(|s| s.map_or(-1, |v| v as i32));
    0
}
