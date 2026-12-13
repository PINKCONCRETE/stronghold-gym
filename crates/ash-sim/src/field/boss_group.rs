//! Server-authoritative FieldRunner sweep. Only the match clock can force a
//! still-live boss field when team LP reaches zero with boss HP remaining.
use super::boss_settlement::FinalAssault;
use super::{Field, Result};
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

#[derive(Deserialize, Serialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
struct Clock {
    team_lp: f64,
    combat_time_scale: f64,
    overtime_after_real: f64,
    overtime_drain_per_sec: f64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    seat_entry_lp: Option<[Option<u32>; 4]>,
}

#[derive(Deserialize)]
#[serde(deny_unknown_fields)]
struct Checkpoint {
    entry: String,
    state: Field,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
struct Input {
    config: Clock,
    #[serde(default)]
    final_assault: Option<FinalAssault>,
    fields: Vec<Checkpoint>,
    #[serde(default)]
    tick: u32,
    #[serde(default)]
    overtime_applied: f64,
}

pub struct BossGroup {
    clock: Clock,
    final_assault: Option<FinalAssault>,
    hidden: bool,
    fields: Vec<Field>,
    tick: u32,
    due: f64,
    hp: f64,
    shares: Value,
    sequences: [u64; 3],
}

impl BossGroup {
    pub fn load(reader: impl std::io::Read) -> Result<Self> {
        let input: Input = serde_json::from_reader(reader).map_err(|e| e.to_string())?;
        if let Some(match_state) = &input.final_assault {
            match_state.validate()?;
        }
        let clock = input.config;
        if let Some(entry) = clock.seat_entry_lp {
            crate::team_lp::split_team_lp(clock.team_lp, entry)?;
        }
        if input.fields.is_empty()
            || clock.team_lp < 0.0
            || clock.combat_time_scale <= 0.0
            || clock.overtime_after_real < 0.0
            || clock.overtime_drain_per_sec < 0.0
            || input.overtime_applied < 0.0
        {
            return Err("invalid boss runner clock or roster".into());
        }
        let mut fields = Vec::with_capacity(input.fields.len());
        let mut shared = None;
        for checkpoint in input.fields {
            if checkpoint.entry != "tick" {
                return Err("boss runner requires tick checkpoints".into());
            }
            let field = Field::from_state(checkpoint.state)?;
            let life = field.lifecycle.as_ref().ok_or("missing boss lifecycle")?;
            if !field.shared_boss
                || !matches!(life["kind"].as_str(), Some("boss" | "hidden"))
                || field.dt != 1.0 / 30.0
                || field.tick > input.tick
                || (life["finished"] != true && field.tick != input.tick)
            {
                return Err("inconsistent boss field membership or clock".into());
            }
            let pool = &life["settlement"];
            let hp = pool["bossHp"].as_f64().ok_or("missing shared boss HP")?;
            let max = pool["bossMaxHp"]
                .as_f64()
                .ok_or("missing shared maximum HP")?;
            if hp < 0.0 || hp > max || max <= 0.0 || !pool["bossShares"].is_array() {
                return Err("invalid shared boss pool".into());
            }
            let identity = (
                hp,
                max,
                pool["bossShares"].clone(),
                Self::sequences(&field)?,
                life["kind"] == "hidden",
            );
            if shared.as_ref().is_some_and(|s| s != &identity) {
                return Err("fields were not captured on the same pool boundary".into());
            }
            shared = Some(identity);
            fields.push(field);
        }
        let (hp, _, shares, sequences, hidden) = shared.unwrap();
        Ok(Self {
            clock,
            final_assault: input.final_assault,
            hidden,
            fields,
            tick: input.tick,
            due: input.overtime_applied,
            hp,
            shares,
            sequences,
        })
    }

    fn sequences(field: &Field) -> Result<[u64; 3]> {
        let life = field.lifecycle.as_ref().ok_or("missing boss lifecycle")?;
        Ok([
            field.next_buff_seq,
            life["schedulerSeq"]
                .as_u64()
                .ok_or("invalid scheduler cursor")?,
            life["projectileSeq"]
                .as_u64()
                .ok_or("invalid projectile cursor")?,
        ])
    }

    fn set_shared(field: &mut Field, hp: f64, shares: &Value, sequences: [u64; 3]) {
        field.next_buff_seq = sequences[0];
        let life = field.lifecycle.as_mut().unwrap();
        for (key, seq) in [
            ("schedulerSeq", sequences[1]),
            ("projectileSeq", sequences[2]),
        ] {
            if life[key].as_u64() != Some(seq) {
                life[key] = json!(seq);
            }
        }
        let pool = &mut life["settlement"];
        if pool["bossHp"].as_f64() != Some(hp) {
            pool["bossHp"] = json!(hp);
        }
        if &pool["bossShares"] != shares {
            pool["bossShares"] = shares.clone();
        }
    }

    fn sweep(&mut self) -> Result<()> {
        self.sweep_with(|_, s| s.advance_in_place(|_, _, _| Ok(())))
    }

    /// Inspect the next sweep in the real scheduler, retaining pool, LP and counters between fields.
    pub fn audit_pool_sweep(
        &mut self,
        mut emit: impl FnMut(usize, &str, Option<u64>, &Field) -> Result<()>,
    ) -> Result<()> {
        self.sweep_with(|idx, f| {
            f.audit_pool_hit = true;
            f.advance_in_place(|at, seq, s| {
                if matches!(at, "enemySpawn" | "poolHit" | "tickEnd") {
                    emit(idx, at, seq, s)?;
                }
                Ok(())
            })
        })
    }

    fn sweep_with(&mut self, mut step: impl FnMut(usize, &mut Field) -> Result<()>) -> Result<()> {
        self.tick = self
            .tick
            .checked_add(1)
            .ok_or("boss runner tick overflow")?;
        for (index, field) in self.fields.iter_mut().enumerate() {
            if field.progress().2 {
                continue;
            }
            Self::set_shared(field, self.hp, &self.shares, self.sequences);
            field.match_lp = Some(self.clock.team_lp);
            if let Some(m) = self.final_assault.as_mut() {
                field.match_players = Some(std::mem::take(&mut m.players));
            }
            field
                .run_frames(Some(1), |s| step(index, s), |_| Ok(()))
                .map_err(|e| format!("field {index}: {e}"))?;
            self.clock.team_lp = field.match_lp.take().unwrap();
            if let Some(m) = self.final_assault.as_mut() {
                m.players = field.match_players.take().unwrap();
            }
            self.sequences = Self::sequences(field)?;
            let pool = &field.lifecycle.as_ref().unwrap()["settlement"];
            self.hp = pool["bossHp"].as_f64().ok_or("invalid post-step boss HP")?;
            if self.shares != pool["bossShares"] {
                self.shares = pool["bossShares"].clone();
            }
        }
        let time = f64::from(self.tick) * self.fields[0].dt;
        let over = time / self.clock.combat_time_scale - self.clock.overtime_after_real;
        let due = if over >= 1.0 {
            over.floor() * self.clock.overtime_drain_per_sec
        } else {
            0.0
        };
        if due > self.due {
            self.clock.team_lp = (self.clock.team_lp - (due - self.due)).max(0.0);
            self.due = due;
        }
        // All views now point at the last write to the same pool. Local boss
        // entities only synchronize in their own battle phase.
        for field in &mut self.fields {
            Self::set_shared(field, self.hp, &self.shares, self.sequences);
            if self.clock.team_lp <= 0.0 && self.hp > 0.0 && !field.progress().2 {
                field.settle_field("forced")?;
            }
        }
        Ok(())
    }

    pub fn run(
        &mut self,
        limit: Option<u32>,
        mut observe: impl FnMut(&Self) -> Result<()>,
    ) -> Result<()> {
        let mut completed = 0;
        while limit.is_none_or(|n| completed < n) && self.fields.iter().any(|f| !f.progress().2) {
            self.sweep()?;
            observe(self)?;
            completed += 1;
        }
        Ok(())
    }

    pub fn frame(&self) -> Value {
        let mut frame = json!({"at":"sweep","tick":self.tick,"teamLp":self.clock.team_lp,"hp":self.hp,
            "shares":self.shares,"overtimeApplied":self.due,"fields":self.fields});
        if let Some(seats) = self.seat_lp() {
            frame["seatLp"] = json!(seats);
        }
        if let Some(m) = &self.final_assault {
            frame["matchPlayers"] = json!(m.players);
        }
        frame
    }

    fn seat_lp(&self) -> Option<[Option<u32>; 4]> {
        self.clock.seat_entry_lp.map(|entry|
            // Entry weights and the opening LP range are validated upon import.
            crate::team_lp::split_team_lp(self.clock.team_lp, entry).expect("validated team LP"))
    }

    pub fn snapshot(&self) -> Value {
        let fields: Vec<_> = self
            .fields
            .iter()
            .map(|field| json!({"entry":"tick","state":field}))
            .collect();
        let mut snapshot = json!({"config":self.clock,"tick":self.tick,"overtimeApplied":self.due,"fields":fields});
        if let Some(m) = &self.final_assault {
            snapshot["finalAssault"] = json!(m);
        }
        snapshot
    }

    pub fn resolve(mut self) -> Result<Vec<u8>> {
        self.run(None, |_| Ok(()))?;
        let seats = self.seat_lp();
        let match_result = self
            .final_assault
            .as_ref()
            .map(|m| m.outcome(self.hidden, self.hp, self.clock.team_lp))
            .transpose()?;
        let mut receipts = Vec::with_capacity(self.fields.len());
        for field in self.fields {
            receipts.push(field.terminal_value()?);
        }
        let mut outcome = json!({"ticks":self.tick,"teamLp":self.clock.team_lp,"hp":self.hp,
            "shares":self.shares,"overtimeApplied":self.due,"receipts":receipts});
        if let Some(seats) = seats {
            outcome["seatLp"] = json!(seats);
        }
        if let Some(result) = match_result {
            outcome["matchOutcome"] = result;
        }
        serde_json::to_vec(&outcome).map_err(|e| e.to_string())
    }
}

impl Field {
    pub(super) fn debit_match_lp(&mut self, amount: f64) {
        if let Some(lp) = self.match_lp.as_mut()
            && amount.is_finite()
            && amount > 0.0
        {
            *lp = (*lp - amount).max(0.0);
        }
    }
}
