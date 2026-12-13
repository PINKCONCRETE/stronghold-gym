//! Copied only into the offline, single-battle profiling build.
use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering::Relaxed};
use std::sync::{Arc, mpsc};
use std::time::{Duration, Instant};

const ID_MASK: u64 = 0xffff;
static PATH: AtomicU64 = AtomicU64::new(0);
static COUNTING: AtomicBool = AtomicBool::new(false);
static ALLOCS: [AtomicU64; NAMES.len()] = [const { AtomicU64::new(0) }; NAMES.len()];
static BYTES: [AtomicU64; NAMES.len()] = [const { AtomicU64::new(0) }; NAMES.len()];
struct Counter;

fn allocated(size: usize) {
    if COUNTING.load(Relaxed) {
        let id = (PATH.load(Relaxed) & ID_MASK) as usize;
        ALLOCS[id].fetch_add(1, Relaxed);
        BYTES[id].fetch_add(size as u64, Relaxed);
    }
}

unsafe impl GlobalAlloc for Counter {
    unsafe fn alloc(&self, l: Layout) -> *mut u8 {
        allocated(l.size());
        unsafe { System.alloc(l) }
    }
    unsafe fn alloc_zeroed(&self, l: Layout) -> *mut u8 {
        allocated(l.size());
        unsafe { System.alloc_zeroed(l) }
    }
    unsafe fn dealloc(&self, p: *mut u8, l: Layout) {
        unsafe { System.dealloc(p, l) }
    }
    unsafe fn realloc(&self, p: *mut u8, l: Layout, n: usize) -> *mut u8 {
        allocated(n);
        unsafe { System.realloc(p, l, n) }
    }
}
#[global_allocator]
static HEAP: Counter = Counter;

pub struct Scope(u64);
#[inline(always)]
pub fn enter(id: u16) -> Scope {
    let parent = PATH.load(Relaxed);
    PATH.store((parent << 16) | u64::from(id), Relaxed);
    Scope(parent)
}
impl Drop for Scope {
    #[inline(always)]
    fn drop(&mut self) {
        PATH.store(self.0, Relaxed);
    }
}

pub fn measure(mode: &str, load: impl FnOnce() -> crate::field::Field) -> (Vec<u8>, serde_json::Value) {
    let running = Arc::new(AtomicBool::new(true));
    let flag = running.clone();
    let (tx, rx) = mpsc::sync_channel(0);
    let sampler = if mode == "sample" {
        Some(std::thread::spawn(move || {
            let mut samples = Vec::with_capacity(200_000);
            tx.send(()).unwrap();
            let mut offset = 0u32;
            while flag.load(Relaxed) {
                let start = Instant::now();
                samples.push(PATH.load(Relaxed));
                offset = offset.wrapping_mul(1664525).wrapping_add(1013904223);
                let interval = Duration::from_nanos(24000 + u64::from(offset >> 17));
                while start.elapsed() < interval {
                    std::hint::spin_loop();
                }
            }
            samples
        }))
    } else {
        None
    };
    if sampler.is_some() {
        rx.recv().unwrap();
    }
    COUNTING.store(mode == "alloc", Relaxed);
    let t = Instant::now();
    let field = load();
    let loaded = t.elapsed();
    let bytes = field.run_battle().unwrap();
    let total = t.elapsed();
    COUNTING.store(false, Relaxed);
    running.store(false, Relaxed);
    let mut stacks = std::collections::BTreeMap::new();
    if let Some(worker) = sampler {
        for mut path in worker.join().unwrap() {
            let mut frames = Vec::new();
            while path != 0 {
                frames.push(NAMES[(path & ID_MASK) as usize]);
                path >>= 16;
            }
            frames.reverse();
            *stacks.entry(frames.join(";")).or_insert(0u64) += 1;
        }
    }
    let mut heap = std::collections::BTreeMap::new();
    for (id, name) in NAMES.iter().enumerate() {
        let count = ALLOCS[id].swap(0, Relaxed);
        if count != 0 {
            heap.insert(*name, (count, BYTES[id].swap(0, Relaxed)));
        }
    }
    (
        bytes,
        serde_json::json!({"importNs":loaded.as_nanos() as u64,"totalNs":total.as_nanos() as u64,"stacks":stacks,"heap":heap}),
    )
}
