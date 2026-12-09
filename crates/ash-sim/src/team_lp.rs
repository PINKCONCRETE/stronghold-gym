//! End-of-boss public LP shares from the frozen MatchBoss._syncTeamLp.

/// Slots are indexed by seat. Pass None for eliminated seats or missing entry LP.
/// A zero allocation leaves the participant alive. The match owns elimination.
pub fn split_team_lp(
    remaining: f64,
    entry: [Option<u32>; 4],
) -> Result<[Option<u32>; 4], &'static str> {
    if !remaining.is_finite() || remaining > f64::from(u32::MAX) {
        return Err("invalid remaining team LP");
    }
    let total = remaining.max(0.0).round() as u32;
    let count = entry.iter().flatten().count();
    let mut result = [None; 4];
    if count == 0 {
        return Ok(result);
    }
    let base: f64 = entry.iter().flatten().copied().map(f64::from).sum();
    let mut fractions = Vec::with_capacity(count);
    let mut allocated = 0;
    for (seat, weight) in entry.into_iter().enumerate() {
        if let Some(weight) = weight {
            let value = if base > 0.0 {
                f64::from(total) * f64::from(weight) / base
            } else {
                f64::from(total) / count as f64
            };
            let whole = (value + 1e-9).floor() as u32;
            result[seat] = Some(whole);
            allocated += whole;
            fractions.push((seat, value - f64::from(whole)));
        }
    }
    fractions.sort_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
    for (seat, _) in fractions.into_iter().take((total - allocated) as usize) {
        *result[seat].as_mut().unwrap() += 1;
    }
    Ok(result)
}
