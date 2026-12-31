//! Stage obstacles are installed before the operator deployment order is computed.
use super::{AttackProfile, Field, FieldObserver, Result, Rule, Unit, movement::Action, summons};
use crate::{grid::Obstacle, raw_field::FieldCatalog};
use serde_json::{Value, json};

const CRATE: &str = "trap_1105_accrate";
// Format 5 exports the one-shot callback fingerprint without its two captures.
pub(super) const BREAK: &str = "d79b7130e0d785e520e9556f03b0c5abfc3f08ad51411b383aa4c0b00725c8fb";

impl Unit {
    pub(super) fn is_stage_crate(&self) -> bool {
        self.kind == "device" && self.side == "ally" && self.def_id == CRATE
    }
}

impl Field {
    pub(super) fn set_obstacle(
        &mut self,
        tile: [i32; 2],
        kind: Obstacle,
        active: bool,
    ) -> Result<()> {
        if !self.spawn_config.contains(tile) {
            return Err("obstacle outside the battle rectangle".into());
        }
        let board = self.board.as_mut().ok_or("missing obstacle grid")?;
        let cell = (tile[0] * 21 + tile[1]) as usize;
        let old = board.obstacles[cell];
        let mask = kind as u8;
        let new = if active { old | mask } else { old & !mask };
        if old != new {
            board.version = board
                .version
                .checked_add(1)
                .ok_or("grid version overflow")?;
            board.obstacles[cell] = new;
        }
        Ok(())
    }

    pub(super) fn clear_crate_tile(&mut self, tile: [i32; 2]) -> Result<()> {
        self.set_obstacle(tile, Obstacle::Crate, false)
    }

    pub(super) fn spawn_stage_devices(
        &mut self,
        rules: &Value,
        observe: &mut FieldObserver<'_>,
    ) -> Result<()> {
        for d in rules["devices"].as_array().ok_or("missing stage devices")? {
            let role = d["role"].as_str();
            if matches!(role, Some("coldWind" | "blower")) {
                continue;
            }
            let tile: [i32; 2] = serde_json::from_value(json!([d["row"], d["col"]]))
                .map_err(|_| "invalid device position")?;
            match (role, d["key"].as_str()) {
                // Enemy devices spawn at battleStart, after operator deployment.
                (Some("cannon"), Some(super::salt_cannon::KEY)) => {}
                (Some("mireController"), Some("trap_098_mire"))
                    if self.obstacle_terrain.has_mire() =>
                {
                    // This controller supplies tile effects, without an entity on the board.
                }
                (Some("crate"), Some(CRATE)) => {
                    if self.spawn_config.contains(tile) && !self.occupied_by_other(tile, 0)? {
                        self.spawn_crate(tile, observe)?;
                    }
                }
                (Some("platform"), Some("trap_1106_achplat")) => {
                    if self.spawn_config.contains(tile) {
                        self.set_obstacle(tile, Obstacle::Block, true)?;
                        // Clear the effective low-ground bit, preserving the underlying layer.
                        let cell = (tile[0] * 21 + tile[1]) as usize;
                        self.board.as_mut().unwrap().layers[cell] &= !32;
                    }
                }
                _ => return Err(format!("stage device {}", d["key"])),
            }
        }
        Ok(())
    }

    fn spawn_crate(&mut self, [r, c]: [i32; 2], observe: &mut FieldObserver<'_>) -> Result<()> {
        let def = FieldCatalog::pinned()?
            .obstacle_devices
            .get(CRATE)
            .ok_or("missing crate definition")?;
        let hp = def["hp"]
            .as_f64()
            .filter(|hp| *hp > 0.)
            .ok_or("invalid crate HP")?;
        let name = def["name"].as_str().ok_or("missing crate name")?;
        let id = self.entity_seq.checked_add(1).ok_or("entity ID overflow")?;
        let seq = self
            .deploy_seq
            .checked_add(1)
            .ok_or("deploy sequence overflow")?;
        let pos = [f64::from(c), f64::from(r)];
        let mut action = Action::default();
        action.origin = pos;
        action.ground = true;
        action.target_spec = json!({"maxTargets":0}).into();
        let mut extras = summons::ally_extras("RIGHT", &json!([]), &json!([]), None, false);
        extras["combat"] = json!({"noAttack":true,"maxTargets":0});
        let mut unit = Unit {
            id,
            kind: "device".into(),
            def_id: CRATE.into(),
            side: "ally".into(),
            alive: true,
            deployed: true,
            deployed_at: Some(self.time),
            deploy_seq: seq,
            tile: [r, c],
            position: pos,
            hp,
            dirty: true,
            aura_ratio: 0.1,
            terrain_mem: json!({}).into(),
            base: json!({"maxHp":hp,"atk":0,"def":0,"res":0,"aspd":100,"bat":1,"blockCnt":99,
                "moveSpeed":0,"spRecovery":0,"tauntLevel":-1,"massLevel":0,"hpRecoveryPerSec":0,
                "cost":0,"respawnTime":0,"rangeRadius":0}),
            action: Some(action),
            extras: Some(extras),
            skill: Some(Self::inert_skill(id, &Value::Null)?),
            attack_profile: Some(AttackProfile {
                no_attack: true,
                ..Default::default()
            }),
            ..Unit::default()
        };
        unit.read_stats()?;
        let rate = unit.interval();
        unit.extras.as_mut().unwrap()["rateSent"] = json!(rate);
        self.entity_seq = id;
        self.deploy_seq = seq;
        let i = self.units.len();
        self.units.push(unit);
        self.index.insert(id, i);
        self.allies.push(id);
        self.board.as_mut().unwrap().occupants[(r * 21 + c) as usize] = Some(id);
        self.set_obstacle([r, c], Obstacle::Crate, true)?;
        self.event(
            json!(["spawn",{"id":id,"kind":"device","side":"ally","ownerId":null,
            "defId":CRATE,"name":name,"tier":0,"golden":false,"atkInterval":rate,"spine":CRATE,
            "avatar":CRATE,"x":c,"y":r,"facing":1,"dir":"RIGHT","maxHp":hp}]),
        );
        self.operator_deploy_hooks(i, false, None, observe)
    }

    pub(super) fn schedule_crate_break(&mut self, enemy: usize, blocker: usize) -> Result<()> {
        self.units[enemy].read_stats()?;
        let delay = self.units[enemy].interval().clamp(0.1, 10.);
        let seq = self.schedule_after(
            None,
            delay,
            Rule::Unknown {
                symbol: BREAK.into(),
            },
        )?;
        self.crate_breaks
            .insert(seq, (self.units[blocker].id, self.units[enemy].id));
        Ok(())
    }

    pub(super) fn break_blocking_crate(&mut self, seq: u64) -> Result<()> {
        let (id, enemy) = self
            .crate_breaks
            .remove(&seq)
            .ok_or("missing crate break captures, replay from before the block")?;
        let i = self.lookup(enemy)?;
        let j = self.lookup(id)?;
        if self.units[j].alive && self.units[i].alive && self.units[i].act().blocked_by == Some(id)
        {
            let [x, y] = self.units[j].position;
            self.event(json!(["fx","crateBreak",x,y,{"id":id}]));
            self.units[j].hp = 0.;
            self.remove_ally(i, j, "killed", false, &mut |_, _, _| Ok(()))?;
        }
        Ok(())
    }
}
