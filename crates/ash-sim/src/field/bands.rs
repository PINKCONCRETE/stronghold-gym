//! Battle-local command effects. Only a new visible status emits an event.
use super::{Field, Result};
use serde_json::{Value, json};

impl Field {
    pub(super) fn redeploy_command(
        &mut self,
        i: usize,
        player: &str,
        key: &str,
        mul: f64,
    ) -> Result<()> {
        let u = &self.units[i];
        if u.kind != "op" || u.owner.as_deref() != Some(player) {
            return Ok(());
        }
        // addBuff consumes a sequence even on a stack refresh. The old buff
        // keeps its identity and its place among the other modifiers.
        if let Some(n) = u.buffs.iter().position(|b| b.key == key) {
            self.next_buff_seq = self
                .next_buff_seq
                .checked_add(1)
                .ok_or("buff sequence overflow")?;
            let u = &mut self.units[i];
            let b = &mut u.buffs[n];
            if b.mods["redeployMul"].as_f64() != Some(mul)
                || !b
                    .details
                    .as_ref()
                    .is_some_and(|d| d["refresh"] == "stack" && d["persist"] == true)
            {
                return Err(format!("conflicting command buff {key}"));
            }
            b.stacks += 1.;
            u.invalidate_stats();
        } else {
            self.indefinite_buff(i, key, json!({"redeployMul":mul}), true)?;
            let b = self.units[i].buffs.last_mut().unwrap();
            let details = b.details.as_mut().ok_or("missing command buff metadata")?;
            details["refresh"] = json!("stack");
            details["maxStacks"] = Value::Null;
        }
        Ok(())
    }

    pub(super) fn ally_fall_command(
        &mut self,
        victim: usize,
        player: &str,
        key: &str,
        step: f64,
        cap: f64,
    ) -> Result<()> {
        let d = &self.units[victim];
        if d.kind != "op"
            || d.owner.as_deref() != Some(player)
            || !d
                .extras
                .as_ref()
                .is_some_and(|e| e["removedReason"] == "killed")
        {
            return Ok(());
        }
        for n in 0..self.allies.len() {
            let id = self.allies[n];
            let i = self.lookup(id)?;
            let u = &self.units[i];
            if i == victim
                || !u.active()
                || u.kind == "device"
                || u.owner.as_deref() != Some(player)
            {
                continue;
            }
            let cur = u.buffs.iter().find(|b| b.key == key);
            let fresh = cur.is_none();
            let stacks = (cur
                .and_then(|b| b.data.as_ref()?.get("n")?.as_f64())
                .unwrap_or(0.)
                + 1.)
                .min(cap);
            self.indefinite_buff(i, key, json!({"atkPct":step * stacks}), false)?;
            let b = self.units[i]
                .buffs
                .iter_mut()
                .find(|b| b.key == key)
                .unwrap();
            b.data = Some(json!({"n":stacks}));
            b.visible = true;
            if fresh {
                self.event(json!(["status", id, key, 1]));
            }
        }
        Ok(())
    }
}
