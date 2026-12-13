//! Advance an ordered prefix whose timers have no JS tick callback.
//! Expiration can add or remove arbitrary statuses; leave that timer and the suffix untouched.
pub fn advance_prefix(times: &mut [f64], dt: f64) -> usize {
    for (index, time) in times.iter_mut().enumerate() {
        if *time == f64::INFINITY {
            continue;
        }
        let next = *time - dt;
        if next <= 1e-9 {
            return index;
        }
        *time = next;
    }
    times.len()
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn expiration_preserves_the_entire_remaining_suffix() {
        let mut times = [f64::INFINITY, 2.0, 0.5 + 1e-10, 4.0];
        assert_eq!(advance_prefix(&mut times, 0.5), 2);
        assert_eq!(times, [f64::INFINITY, 1.5, 0.5 + 1e-10, 4.0]);
    }
}
