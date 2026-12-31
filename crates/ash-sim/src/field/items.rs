//! Each installed glove has one battle-clock timer. Both callbacks refer to
//! that timer so duplicate copies and saved battles keep independent state.
use super::{Field, Result, Rule};
use serde_json::json;

impl Field {
    pub(super) fn reset_glove(&mut self, i: usize, seq: u64, damaged: bool) -> Result<()> {
        let id = self.units[i].id;
        let timer = self
            .timers
            .iter_mut()
            .find(|t| t.seq == seq && t.owner == Some(id))
            .ok_or("missing glove timer")?;
        let Rule::Glove {
            key,
            layers,
            broken,
            ..
        } = &mut timer.rule
        else {
            return Err("invalid glove timer".into());
        };
        if damaged && *broken {
            return Ok(());
        }
        *layers = 0;
        *broken = damaged;
        let key = key.clone();
        self.remove_layer_buff(i, &key)
    }

    pub(super) fn glove_tick(&mut self, timer: usize) -> Result<()> {
        let i = self.lookup(self.timers[timer].owner.ok_or("missing glove owner")?)?;
        let unit = &self.units[i];
        if !unit.active() || unit.hidden || unit.removed {
            return Ok(());
        }
        let Rule::Glove {
            key,
            step,
            cap,
            layers,
            broken,
        } = &mut self.timers[timer].rule
        else {
            return Err("invalid glove state".into());
        };
        if *broken || *layers >= *cap {
            return Ok(());
        }
        *layers += 1;
        let aspd = *step * f64::from(*layers);
        let key = key.clone();
        self.indefinite_buff(i, &key, json!({"aspd":aspd}), true)
    }
}
