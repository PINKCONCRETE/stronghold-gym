//! Per-seat additions to the original template. Paired Boss fields retain their
//! shared base list and route each owner's additions to that owner's half.
use super::{Wave, WaveMode, round_mods};
use crate::data::Error;
use serde::Deserialize;
use serde_json::{Value, json};
use std::collections::HashMap;

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
pub struct BountySeat {
    pub player_id: String,
    #[serde(default)]
    pub bounties: Vec<Value>,
}

fn route(routes: &[Value], preferred: Option<usize>, fly: bool, side: Option<bool>) -> usize {
    let motion = |r: &Value| {
        if fly {
            r["motion"] == "FLY"
        } else {
            r["motion"] != "FLY" && r["motion"] != "E_NUM"
        }
    };
    let matches = |r: &Value| {
        motion(r)
            && side.is_none_or(|right| {
                r["end"][1]
                    .as_i64()
                    .is_some_and(|col| if right { col > 10 } else { col < 10 })
            })
    };
    preferred
        .filter(|i| routes.get(*i).is_some_and(matches))
        .or_else(|| routes.iter().position(matches))
        .or_else(|| routes.iter().position(motion))
        .unwrap_or(0)
}

impl WaveMode<'_> {
    pub fn field_spawns(
        &self,
        round: usize,
        wave: &Wave<'_>,
        seats: &[BountySeat],
        boss: bool,
    ) -> Result<Vec<Value>, Error> {
        if seats.len() != 1 && !(boss && seats.len() == 2) {
            return Err("expected a single normal seat or one or two Boss seats".into());
        }
        let tpl = self
            .book
            .templates
            .get(wave.template_id)
            .ok_or("missing bounty host template")?;
        let hosts = tpl["spawns"].as_array().ok_or("missing bounty hosts")?;
        let leader = matches!(tpl["kind"].as_str(), Some("boss" | "hidden"));
        let scale = self
            .scale_source
            .and_then(|m| m.enemy_scale.get(&round))
            .or_else(|| self.mode.enemy_scale.get(&round));
        let mut added = Vec::new();
        let mut retimed: HashMap<usize, Vec<(f64, usize, f64)>> = HashMap::new();
        for (i, seat) in seats.iter().enumerate() {
            let side = boss.then_some(i != 0);
            // A host first encountered later must not move ahead of an earlier group.
            let mut groups: Vec<(Option<usize>, Vec<usize>)> = Vec::new();
            for (j, bounty) in seat.bounties.iter().enumerate() {
                let card = &bounty["card"];
                let Some(e) = card["enemyKey"]
                    .as_str()
                    .and_then(|k| self.book.enemies.get(k))
                else {
                    continue;
                };
                let slot = if e.is_fly_enemy { "NF" } else { "N" };
                let want = &self.book.factions.template_slots[slot];
                let mut entries = hosts.iter().enumerate().filter(|(_, h)| {
                    h["action"]
                        .as_str()
                        .is_none_or(|kind| kind.is_empty() || kind.eq_ignore_ascii_case("spawn"))
                });
                let host = entries
                    .clone()
                    .find(|(_, h)| h["key"].as_str().or(h["enemyKey"].as_str()) == Some(want))
                    .or_else(|| entries.next())
                    .map(|(n, _)| n);
                let group = if let Some(n) = groups.iter().position(|(h, _)| *h == host) {
                    &mut groups[n].1
                } else {
                    groups.push((host, Vec::new()));
                    &mut groups.last_mut().unwrap().1
                };
                let n = card["count"].as_i64().unwrap_or(1).clamp(1, 20) as usize;
                group.extend(std::iter::repeat_n(j, n));
            }
            for (host, cards) in groups {
                let h = host.and_then(|n| hosts.get(n));
                let start = h
                    .map(|v| v["time"].as_f64().unwrap_or(0.).max(0.))
                    .unwrap_or(4.);
                let window = h
                    .map(|v| {
                        v["count"].as_i64().unwrap_or(1).max(1) as f64
                            * v["interval"].as_f64().unwrap_or(0.).max(0.)
                    })
                    .unwrap_or_default();
                let own = host
                    .and_then(|id| wave.actions.iter().find(|a| a["index"] == id))
                    .filter(|a| a["valid"] == true && a["server"] != false)
                    .and_then(|a| a["count"].as_u64())
                    .unwrap_or_default()
                    .min(50) as usize;
                let mut slots = vec![None; own];
                let count = cards.len();
                for (k, card) in cards.into_iter().enumerate() {
                    let pos = if own == 0 {
                        slots.len()
                    } else {
                        (k + 1) * slots.len() / (count + 1)
                    };
                    slots.insert(pos, Some(card));
                }
                let interval = (window / slots.len() as f64).max(0.05 * window);
                let mut offset = 0;
                for run in slots.chunk_by(|a, b| a == b) {
                    let time = start + offset as f64 * interval;
                    offset += run.len();
                    let step = if run.len() > 1 { interval } else { 0. };
                    let Some(card_idx) = run[0] else {
                        if seats.len() == 1
                            && let Some(id) = host
                        {
                            retimed.entry(id).or_default().push((time, run.len(), step));
                        }
                        continue;
                    };
                    let b = &seat.bounties[card_idx];
                    let c = &b["card"];
                    let e = &self.book.enemies[c["enemyKey"].as_str().unwrap()];
                    let r = route(
                        wave.routes,
                        h.and_then(|v| v["routeIndex"].as_u64()).map(|n| n as usize),
                        e.is_fly_enemy,
                        side,
                    );
                    let mut mods = round_mods(scale, false);
                    mods["slot"] = json!(e.slot());
                    if let Some(id) = b.get("id") {
                        mods["bountyId"] = id.clone();
                    }
                    let mut spec = json!({"time":time,"enemyKey":c["enemyKey"],"routeIndex":r,"count":run.len(),
                        "interval":step,"mods":mods,"tag":"bounty","ownerPlayerId":seat.player_id,
                        "preview":e.preview(wave.routes.get(r),false,Some(leader))});
                    if let Some(id) = host {
                        spec["actionIndex"] = json!(id);
                    }
                    if c["payout"] != "perfect"
                        && let Some(coins) = c["coin"].as_f64().filter(|v| *v > 0.)
                    {
                        spec["bounty"] =
                            json!({"coins": coins.trunc() as i64,"ownerPlayerId":seat.player_id});
                    }
                    added.push(spec);
                }
            }
        }
        let mut out = Vec::with_capacity(wave.spawns.len() + added.len());
        for s in &wave.spawns {
            if s["tag"] != "bounty"
                && let Some(runs) = s["actionIndex"]
                    .as_u64()
                    .and_then(|i| retimed.get(&(i as usize)))
            {
                for (time, count, interval) in runs {
                    let mut run = s.clone();
                    run["time"] = json!(time);
                    run["count"] = json!(count);
                    run["interval"] = json!(interval);
                    out.push(run);
                }
            } else {
                out.push(s.clone());
            }
        }
        out.extend(added);
        Ok(out)
    }
}
