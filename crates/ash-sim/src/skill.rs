//! Numeric transitions shared by frozen skill kinds. Callbacks stay at their original boundaries.
const EPS: f64 = 1e-9;

/// Resource slots contain current SP and completed charges. The caller checks skill and SP locks.
pub fn recharge(state: &mut [f64; 2], max: u32, cost: f64, gain: Option<f64>) -> bool {
    let [mut sp, mut charges] = *state;
    if !(1..=64).contains(&max)
        || !sp.is_finite()
        || !charges.is_finite()
        || charges.fract() != 0.0
        || charges < 0.0
        || charges > max as f64
        || !cost.is_finite()
        || cost < 0.0
        || gain.is_some_and(|g| !g.is_finite() || g <= 0.0)
    {
        return false;
    }
    let limit = f64::from(max);
    if cost == 0.0 {
        if gain.is_none() && sp > 0.0 {
            *state = [0.0, limit];
        }
        return true;
    }
    if let Some(amount) = gain {
        sp += amount;
    }
    while sp > cost - EPS && charges < limit {
        charges += 1.0;
        sp = if charges < limit {
            (sp - cost).max(0.0)
        } else {
            cost
        };
    }
    if sp > cost || (gain.is_some() && charges >= limit) {
        sp = cost;
    }
    *state = [sp, charges];
    true
}

/// Start a cast on an eligible, deployed unit. Slots 2–3 hold the duration and ammo after the cast.
pub fn begin_cast(
    state: &mut [f64; 4],
    max: u32,
    kind: u8,
    free: bool,
    duration: f64,
    ammo: f64,
) -> bool {
    let [sp, charges, ..] = *state;
    if !(1..=64).contains(&max)
        || !sp.is_finite()
        || !charges.is_finite()
        || charges.fract() != 0.0
        || charges < 0.0
        || charges > max as f64
        || (!free && charges < 1.0)
        || kind > 3
        || !duration.is_finite()
        || !ammo.is_finite()
    {
        return false;
    }
    if !free {
        state[1] -= 1.0;
        if max == 1 || charges >= max as f64 {
            state[0] = 0.0;
        }
    }
    if kind != 0 {
        state[2] = match kind {
            1 => duration.max(0.01),
            2 if duration > 0.0 => duration,
            _ => f64::INFINITY,
        };
        state[3] = if kind == 2 { ammo.max(1.0) } else { 0.0 };
    }
    true
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fractional_recovery_and_cost_normalization() {
        let mut state = [0.0, 0.0];
        for _ in 0..300 {
            assert!(recharge(&mut state, 2, 10.0, Some(1.0 / 30.0)));
        }
        assert_eq!(state, [0.0, 1.0]);
        assert!(recharge(&mut state, 2, 10.0, Some(40.0)));
        assert_eq!(state, [10.0, 2.0]);
        assert!(recharge(&mut state, 2, 0.0, None));
        assert_eq!(state, [0.0, 2.0]);
        assert!(!recharge(&mut state, 2, 1.0, Some(f64::NAN)));
        assert_eq!(state, [0.0, 2.0]);
    }

    #[test]
    fn free_and_paid_ammo_casts_preserve_partial_charges() {
        let mut state = [2.5, 1.0, 0.0, 0.0];
        assert!(begin_cast(&mut state, 2, 2, true, 0.0, 0.0));
        assert_eq!(state, [2.5, 1.0, f64::INFINITY, 1.0]);
        assert!(begin_cast(&mut state, 2, 2, false, 2.0, 5.0));
        assert_eq!(state, [2.5, 0.0, 2.0, 5.0]);
        assert!(!begin_cast(&mut state, 2, 2, false, 2.0, 5.0));
        assert_eq!(state, [2.5, 0.0, 2.0, 5.0]);
    }
}
