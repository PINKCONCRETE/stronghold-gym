//! Translation of server/sim/rng.js. The seed-zero substitution applies only on construction.
#[derive(Clone, Copy, serde::Serialize, serde::Deserialize)]
pub struct Rng(u32);

impl Rng {
    pub fn from_state(state: u32) -> Self {
        Self(state)
    }
    pub fn new(seed: u32) -> Self {
        Self(if seed == 0 { 0x9e37_79b9 } else { seed })
    }

    pub fn state(&self) -> u32 {
        self.0
    }

    pub fn next_u32(&mut self) -> u32 {
        self.0 = self.0.wrapping_add(0x6d2b_79f5);
        let mut t = self.0;
        t = (t ^ (t >> 15)).wrapping_mul(t | 1);
        t ^= t.wrapping_add((t ^ (t >> 7)).wrapping_mul(t | 61));
        t ^ (t >> 14)
    }

    pub fn next_f64(&mut self) -> f64 {
        f64::from(self.next_u32()) / 4294967296.0
    }

    pub fn int(&mut self, n: usize) -> usize {
        (self.next_f64() * n as f64) as usize
    }

    pub fn range(&mut self, a: f64, b: f64) -> f64 {
        a + self.next_f64() * (b - a)
    }

    pub fn chance(&mut self, p: f64) -> bool {
        self.next_f64() < p
    }

    pub fn pick<'a, T>(&mut self, values: &'a [T]) -> Option<&'a T> {
        if values.is_empty() {
            return None;
        }
        values.get(self.int(values.len()))
    }

    pub fn shuffle<T>(&mut self, values: &mut [T]) {
        for i in (1..values.len()).rev() {
            values.swap(i, self.int(i + 1));
        }
    }

    pub fn weighted<'a, T>(
        &mut self,
        values: &'a [T],
        weight: impl Fn(&T) -> f64,
    ) -> Option<&'a T> {
        let total: f64 = values.iter().map(|v| weight(v).max(0.0)).sum();
        if total <= 0.0 {
            return None;
        }
        let mut threshold = self.next_f64() * total;
        for value in values {
            threshold -= weight(value).max(0.0);
            if threshold < 0.0 {
                return Some(value);
            }
        }
        values.last()
    }
}

pub fn derive_seed(seed: u32, salt: &str) -> u32 {
    let mut hash = seed ^ 0x85eb_ca6b;
    for code in salt.encode_utf16() {
        hash = (hash ^ u32::from(code)).wrapping_mul(0x9e37_79b1);
        hash ^= hash >> 13;
    }
    hash
}
