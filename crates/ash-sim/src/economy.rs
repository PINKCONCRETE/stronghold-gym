//! Per-seat accounting and equipment eligibility in the frozen match.

/// Columns are funds, lifetime funds gained, lifetime gold spent and current round spend.
/// Returns NaN for a rejected payment. JS dispatches onSpend only after its enclosing action.
pub fn funds(state: &mut [f64; 4], amount: f64, spend: bool) -> f64 {
    let n = if amount.is_finite() {
        amount.trunc()
    } else {
        0.0
    };
    if spend {
        let cost = n.max(0.0);
        if cost > state[0] {
            return f64::NAN;
        }
        state[0] -= cost;
        state[2] += cost;
        state[3] += cost;
        cost
    } else {
        let prev = state[0];
        state[0] = (prev + n).max(0.0);
        state[1] += n.max(0.0);
        state[0] - prev
    }
}

/// Rows are in frozen catalog order: tier, cap (-1 when unlimited), held, preferred.
/// The official shop only displays base (single-copy) equipment.
pub fn equip_candidates(rows: &[[i32; 4]], tier: i32, out: &mut [u32]) -> usize {
    let mut best = (i32::MAX, true);
    let mut count = 0;
    for (i, &[t, cap, held, preferred]) in rows.iter().enumerate() {
        if cap >= 0 && held >= cap {
            continue;
        }
        let rank = (
            if t <= tier { tier - t } else { 6 + t - tier },
            preferred == 0,
        );
        if rank < best {
            best = rank;
            count = 0;
        }
        if rank == best {
            out[count] = i as u32;
            count += 1;
        }
    }
    count
}
