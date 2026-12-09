//! Match-owned Final Assault pool and field-local handover cursor (frozen finalAssault.js).

/// Seat indices are validated when the match roster is constructed.
#[derive(Clone, Copy, Debug)]
pub struct Seat(u8);

impl TryFrom<u8> for Seat {
    type Error = &'static str;
    fn try_from(index: u8) -> Result<Self, Self::Error> {
        (index < 4)
            .then_some(Self(index))
            .ok_or("invalid boss damage seat")
    }
}

#[derive(Clone, Debug)]
pub struct BossPool {
    hp: f64,
    by_seat: [f64; 4],
}

impl BossPool {
    pub fn new(max_hp: f64) -> Self {
        Self {
            hp: max_hp.max(1.0),
            by_seat: [0.0; 4],
        }
    }

    pub fn hp(&self) -> f64 {
        self.hp
    }
    pub fn by_seat(&self) -> &[f64; 4] {
        &self.by_seat
    }

    /// Returns actual credited damage. The final sub-1 HP remainder belongs to this hit.
    pub fn damage(&mut self, seat: Option<Seat>, amount: f64) -> f64 {
        if !amount.is_finite() || amount <= 0.0 || self.hp <= 0.0 {
            return 0.0;
        }
        let dealt = if self.hp - amount < 1.0 {
            self.hp
        } else {
            amount
        };
        self.hp -= dealt;
        if let Some(seat) = seat {
            self.by_seat[usize::from(seat.0)] += dealt;
        }
        dealt
    }
}

/// One per replayed field. Other fields continue to damage the same match pool.
#[derive(Clone, Debug)]
pub struct CreditCursor {
    acknowledged: f64,
    cumulative: f64,
}

impl CreditCursor {
    pub fn new(acknowledged: f64) -> Self {
        Self {
            acknowledged: acknowledged.max(0.0),
            cumulative: 0.0,
        }
    }

    pub fn damage(&mut self, pool: &mut BossPool, seat: Option<Seat>, amount: f64) -> f64 {
        if !amount.is_finite() || amount <= 0.0 {
            return 0.0;
        }
        let before = self.cumulative;
        self.cumulative += amount;
        pool.damage(
            seat,
            (self.cumulative - before.max(self.acknowledged)).max(0.0),
        )
    }
}
