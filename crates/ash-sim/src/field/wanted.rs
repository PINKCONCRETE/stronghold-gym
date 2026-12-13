//! Lemuen's wanted timer, per-source marks and derived range.
use super::{EntityId, Field, Result, Unit, js_round, selection::BodyRect};
use crate::grid::collider_tiles;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

#[derive(Serialize, Deserialize)]
struct WantedState {
    owners: Vec<EntityId>,
    sources: Vec<WantedSource>,
}
#[derive(Serialize, Deserialize)]
struct WantedSource {
    owner: EntityId,
    elapsed: Vec<(EntityId, f64)>,
    marks: Vec<EntityId>,
}
fn live(u: &Unit) -> bool {
    u.active() && !u.removed && !u.hidden
}
fn faction(lem: &Unit, u: &Unit) -> bool {
    u.bonds.iter().any(|b| b == "lateranoShip")
        || (lem.extras.as_ref().unwrap()["memory"]["wantedSelfAdd"]
            .as_f64()
            .unwrap_or(0.0)
            > 0.0
            && u.nation.as_deref() == Some("laterano"))
}
impl Field {
    pub(super) fn wanted_multiplier(&self, src: usize, target: usize) -> Result<f64> {
        let (s, t) = (&self.units[src], &self.units[target]);
        if s.side != "ally"
            || t.side != "enemy"
            || !t.buffs.iter().any(|b| b.key == "lemuen:wanted")
        {
            return Ok(1.0);
        }
        let mut value = 1.0_f64;
        let owners = self.lifecycle.as_ref().unwrap()["wanted"]["owners"]
            .as_array()
            .ok_or("missing wanted talent owners")?;
        for owner in owners {
            let id = EntityId::try_from(owner.as_u64().ok_or("invalid wanted owner")?)
                .map_err(|_| "invalid wanted owner")?;
            let u = &self.units[self.lookup(id)?];
            if live(u) && faction(u, s) {
                let m = &u.extras.as_ref().unwrap()["memory"];
                let base = m["wantedScale"].as_f64().ok_or("missing wanted scale")?;
                let add = if id == s.id {
                    m["wantedSelfAdd"]
                        .as_f64()
                        .ok_or("missing personal wanted scale")?
                } else {
                    0.0
                };
                value = value.max(base + add);
            }
        }
        Ok(value)
    }
    pub(super) fn wanted_timer(&mut self) -> Result<()> {
        let encoded = &self.lifecycle.as_ref().unwrap()["wanted"];
        let mut state: WantedState = serde_json::from_value(encoded.clone())
            .map_err(|_| "wanted timer requires exported per-source elapsed time and marks")?;
        let active = state
            .owners
            .iter()
            .copied()
            .filter(|id| live(&self.units[self.index[id]]))
            .collect::<Vec<_>>();
        state.sources.retain(|s| active.contains(&s.owner));
        for id in active {
            let i = self.lookup(id)?;
            let lem = &self.units[i];
            let interval = lem.extras.as_ref().unwrap()["memory"]["wantedInterval"]
                .as_f64()
                .ok_or("missing wanted interval")?;
            let ranges = self
                .allies
                .iter()
                .map(|id| &self.units[self.index[id]])
                .filter(|a| live(a) && a.kind == "op" && faction(lem, a))
                .flat_map(|a| a.range.iter().copied())
                .collect::<std::collections::HashSet<_>>();
            let slot = if let Some(n) = state.sources.iter().position(|s| s.owner == id) {
                n
            } else {
                state.sources.push(WantedSource {
                    owner: id,
                    elapsed: vec![],
                    marks: vec![],
                });
                state.sources.len() - 1
            };
            let src = &mut state.sources[slot];
            src.marks.retain(|id| self.units[self.index[id]].alive);
            for n in 0..self.enemies.len() {
                let eid = self.enemies[n];
                let e = &mut self.units[self.index[&eid]];
                if !e.alive
                    || src.marks.contains(&eid)
                    || !(e.leader
                        || matches!(
                            self.spawn_config
                                .defs
                                .get(&e.def_id)
                                .and_then(|d| d["rank"].as_str()),
                            Some("ELITE" | "BOSS")
                        ))
                {
                    continue;
                }
                let overlaps = if e.has_body_rect {
                    BodyRect::from_unit(e, &self.spawn_config.defs)?
                        .keys()
                        .any(|k| ranges.contains(&i32::from(k)))
                } else {
                    collider_tiles(e.position)[1..]
                        .iter()
                        .any(|&k| k >= 0 && ranges.contains(&i32::from(k)))
                };
                if e.hidden || !overlaps {
                    src.elapsed.retain(|r| r.0 != eid);
                    continue;
                }
                let t = if let Some(r) = src.elapsed.iter_mut().find(|r| r.0 == eid) {
                    r.1 += 0.25;
                    r.1
                } else {
                    if !e.selectable(&json!({"canHitFly":true}))? {
                        continue;
                    }
                    src.elapsed.push((eid, 0.25));
                    0.25
                };
                if t >= interval - super::EPS {
                    src.marks.push(eid);
                }
            }
            src.elapsed.sort_by_key(|r| self.index[&r.0]);
        }
        self.reconcile_wanted(state)
    }
    pub(super) fn wanted_death(&mut self, i: usize) -> Result<()> {
        let encoded = &self.lifecycle.as_ref().unwrap()["wanted"];
        let mut state: WantedState = serde_json::from_value(encoded.clone())
            .map_err(|_| "missing wanted sources on death")?;
        let id = self.units[i].id;
        if !state.owners.contains(&id) {
            return Ok(());
        }
        state.sources.retain(|s| s.owner != id);
        self.reconcile_wanted(state)
    }
    fn reconcile_wanted(&mut self, state: WantedState) -> Result<()> {
        for n in 0..self.enemies.len() {
            let id = self.enemies[n];
            let j = self.index[&id];
            let marked = state.sources.iter().any(|s| s.marks.contains(&id));
            let had = self.units[j].buffs.iter().any(|b| b.key == "lemuen:wanted");
            if marked && self.units[j].alive && !had {
                self.indefinite_buff(j, "lemuen:wanted", Value::Null, false)?;
                self.units[j]
                    .buffs
                    .iter_mut()
                    .find(|b| b.key == "lemuen:wanted")
                    .unwrap()
                    .visible = true;
                let [x, y] = self.units[j].position;
                self.event(json!(["status", id, "lemuen:wanted", 1]));
                self.event(json!(["fx","wanted",js_round(x*100.0)/100.0,js_round(y*100.0)/100.0,{"id":id}]));
            } else if !marked && had {
                self.units[j].buffs.retain(|b| b.key != "lemuen:wanted");
                self.units[j].invalidate_stats();
                self.event(json!(["status", id, "lemuen:wanted", 0]));
            }
        }
        for id in &state.owners {
            self.refresh_wanted_range(self.lookup(*id)?, false)?;
        }
        self.lifecycle.as_mut().unwrap()["wanted"] =
            serde_json::to_value(state).map_err(|e| e.to_string())?;
        Ok(())
    }
}
