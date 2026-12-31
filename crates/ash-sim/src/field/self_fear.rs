//! A flying enemy can scare itself once below half HP. With no external
//! source the destination set is empty, so each point is in its current tile.
use super::{EPS, Field, Result, js_round};
use serde_json::{Value, json};

pub(super) const FACTORY: &str = "1e195af2da8b59f7adfd040f48f5a03d7a2fda7ff0082653c316373676959ff5";
pub(super) const TAKEN: &str = "411e9d69cf5dae26310e7b3e5cbd8a2901a67f06ca8a3441c8c15efef48b7220";

#[derive(Debug, Default)]
pub(super) struct Flutter {
    goal: Option<[f64; 2]>,
}

impl Field {
    pub(super) fn trigger_self_fear(&mut self, i: usize) -> Result<()> {
        let u = &mut self.units[i];
        if u.enemy_ability["list"][0]["done"] == true {
            return Ok(());
        }
        u.read_stats()?;
        let max = u.cached_max.ok_or("missing self-fear max HP")?;
        if u.hp >= max * 0.5 {
            return Ok(());
        }
        u.enemy_ability["list"][0]["done"] = json!(true);
        let bb = &u.enemy_ability["t"];
        let fear = bb["SelfFear.fear"].as_f64().unwrap_or(0.);
        let factor = bb["SelfFear.move_speed"].as_f64().unwrap_or(0.);
        let duration = bb["SelfFear.speed_duration"].as_f64().unwrap_or(0.);
        if fear > 0. {
            self.enemy_status(Some(i), i, "fear", fear, false)?;
        }
        if duration > 0. && factor > 0. {
            self.replace(i, "ab:fearRun", duration, None, json!({"moveMul":factor}))?;
            let b = self.units[i]
                .buffs
                .iter_mut()
                .find(|b| b.key == "ab:fearRun")
                .unwrap();
            b.flags = json!({"unblockable":true});
        }
        Ok(())
    }

    pub(super) fn stamp_self_fear(&mut self, i: usize) -> Result<()> {
        self.fear_seq = self.fear_seq.checked_add(1).ok_or("fear stamp overflow")?;
        let u = &mut self.units[i];
        let [x, y] = u.position;
        let b = u
            .buffs
            .iter_mut()
            .find(|b| b.key == "fear")
            .ok_or("missing fear buff")?;
        b.data =
            Some(json!({"fear":{"seq":self.fear_seq,"hx":x,"hy":y,"self":true,"sx":x,"sy":y}}));
        u.act_mut().flutter = Some(Flutter::default());
        Ok(())
    }

    pub(super) fn move_self_feared(&mut self, i: usize) -> Result<()> {
        let u = &mut self.units[i];
        let mut state = u.act_mut().flutter.take().ok_or("unmapped fear movement")?;
        u.act_mut().fear_move = true;
        // A WAIT checkpoint keeps counting, but walking must replan afterwards.
        if let Some(n) = u.route["legIdx"].as_u64()
            && u.route["legs"][n as usize]["t"] == "wait"
        {
            let left = u.route["waitLeft"]
                .as_f64()
                .or_else(|| u.route["legs"][n as usize]["time"].as_f64())
                .ok_or("missing fear wait duration")?
                - self.dt;
            if left <= EPS {
                u.route["waitLeft"] = Value::Null;
                u.route["legIdx"] = json!(n + 1);
            } else {
                u.route["waitLeft"] = json!(left);
            }
        }
        u.route["pts"] = Value::Null;
        let mut pos = u.position;
        let mut budget = u.movement_speed()? * 0.5 * self.dt;
        let mut moved = false;
        for _ in 0..8 {
            if budget <= EPS {
                break;
            }
            let point = state.goal.get_or_insert_with(|| {
                let mut tile = pos;
                self.spawn_config.clamp_position(&mut tile);
                tile.map(|x| js_round(x) + (self.draw() - 0.5) * 0.5)
            });
            let dx = point[0] - pos[0];
            let dy = point[1] - pos[1];
            let d = (dx * dx + dy * dy).sqrt();
            moved |= d > EPS;
            if d > budget {
                pos[0] += dx / d * budget;
                pos[1] += dy / d * budget;
                break;
            }
            pos = *point;
            budget -= d;
            state.goal = None;
        }
        self.units[i].position = pos;
        let action = self.units[i].act_mut();
        action.moving = moved;
        action.flutter = Some(state);
        Ok(())
    }
}
