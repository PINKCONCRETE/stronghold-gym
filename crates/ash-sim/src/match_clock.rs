//! Ordering of virtual multiplayer timers. JS retains the callbacks and cancellation handles.
use std::{cmp::Ordering, collections::BinaryHeap};

#[derive(Debug, PartialEq)]
struct Timer {
    at: f64,
    sequence: u32,
    id: u32,
}
impl Eq for Timer {}
impl Ord for Timer {
    fn cmp(&self, other: &Self) -> Ordering {
        other
            .at
            .total_cmp(&self.at)
            .then_with(|| other.sequence.cmp(&self.sequence))
            .then_with(|| other.id.cmp(&self.id))
    }
}
impl PartialOrd for Timer {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

#[derive(Default)]
pub struct TimerQueue(BinaryHeap<Timer>);
impl TimerQueue {
    pub fn schedule(&mut self, at: f64, sequence: u32, id: u32) {
        self.0.push(Timer { at, sequence, id });
    }
    pub fn first(&mut self, remove: bool) -> u32 {
        if remove {
            self.0.pop().map_or(0, |e| e.id)
        } else {
            self.0.peek().map_or(0, |e| e.id)
        }
    }
}
