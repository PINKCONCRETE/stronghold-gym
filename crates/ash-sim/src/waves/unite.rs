use super::WaveBook;
use crate::data::Error;
use serde_json::{Value, json};

/// Owners and hosts are small insertion-ordered lists. Their order breaks equal-time ties.
struct Host<'a> {
    index: usize,
    owners: Vec<(Option<&'a str>, Vec<&'a Value>)>,
}

impl WaveBook {
    pub(crate) fn max_helpers(&self) -> Result<usize, Error> {
        self.config.unite["maxHelpers"]
            .as_u64()
            .map(|n| n as usize)
            .ok_or_else(|| "missing unite helper limit".into())
    }
    /// Re-enter the leaks from independent normal fields, carrying attribution into the helper field.
    pub fn unite(&self, helpers: usize, leaked: &[Value]) -> Result<Value, Error> {
        let id = self.config.unite["templates"][helpers.to_string()]
            .as_str()
            .ok_or("unsupported helper count")?;
        let tpl = self.templates.get(id).ok_or("missing unite template")?;
        let routes = tpl["routes"].as_array().ok_or("missing unite routes")?;
        let actions = tpl["spawns"]
            .as_array()
            .filter(|s| !s.is_empty())
            .ok_or("missing unite hosts")?;
        let mut groups: Vec<Host<'_>> = Vec::new();
        for l in leaked {
            let Some(enemy) = l["enemyKey"].as_str().and_then(|k| self.enemies.get(k)) else {
                continue;
            };
            let slot = match (enemy.is_fly_enemy, enemy.token_only || l["isToken"] == true) {
                (false, false) => "N",
                (true, false) => "NF",
                (false, true) => "T",
                (true, true) => "TF",
            };
            let key = self
                .factions
                .template_slots
                .get(slot)
                .ok_or("missing host key")?;
            let index = actions.iter().position(|a| a["key"] == *key).unwrap_or(0);
            let host = if let Some(i) = groups.iter().position(|g| g.index == index) {
                &mut groups[i]
            } else {
                groups.push(Host {
                    index,
                    owners: Vec::new(),
                });
                groups.last_mut().unwrap()
            };
            let owner = l["sourcePlayerId"].as_str().filter(|s| !s.is_empty());
            if let Some((_, entries)) = host.owners.iter_mut().find(|(id, _)| *id == owner) {
                entries.push(l);
            } else {
                host.owners.push((owner, vec![l]));
            }
        }
        let mut spawns = Vec::with_capacity(leaked.len());
        for host in groups {
            let a = &actions[host.index];
            let start = a["time"].as_f64().unwrap_or(0.).max(0.);
            let window = (a["count"].as_i64().unwrap_or(1).max(1) as f64)
                * a["interval"].as_f64().unwrap_or(0.).max(0.);
            let longest = host.owners.iter().map(|(_, v)| v.len()).max().unwrap_or(1);
            let step = (window / longest as f64).max(0.05 * window).min(5.0);
            let route = a["routeIndex"]
                .as_u64()
                .filter(|&n| n < routes.len() as u64)
                .unwrap_or(0) as usize;
            for (k, (_, units)) in host.owners.into_iter().enumerate() {
                for (i, l) in units.into_iter().enumerate() {
                    let key = l["enemyKey"].as_str().unwrap();
                    let enemy = &self.enemies[key];
                    let t = (start + (k as f64) * 0.5) + (i as f64) * step;
                    let mods = l["mods"]
                        .as_object()
                        .map(|v| Value::Object(v.clone()))
                        .unwrap_or_else(|| json!({"slot":enemy.slot()}));
                    let mut spec = json!({"time":t,"enemyKey":key,"routeIndex":route,"count":1,"interval":0,
                        "mods":mods,"preview":enemy.preview(routes.get(route),false,None),"actionIndex":host.index});
                    if let Some(owner) = l.get("sourcePlayerId") {
                        spec["sourcePlayerId"] = owner.clone();
                    }
                    if l["tag"] == "bounty" {
                        spec["tag"] = json!("bounty");
                    }
                    if l["bounty"]["coins"].as_f64().is_some_and(|v| v > 0.) {
                        let mut bounty = json!({"coins":l["bounty"]["coins"]});
                        if let Some(owner) = l["bounty"]
                            .get("ownerPlayerId")
                            .filter(|v| !v.is_null())
                            .or_else(|| l.get("sourcePlayerId"))
                        {
                            bounty["ownerPlayerId"] = owner.clone();
                        }
                        spec["bounty"] = bounty;
                    }
                    spawns.push(spec);
                }
            }
        }
        spawns.sort_by(|a, b| {
            a["time"]
                .as_f64()
                .unwrap()
                .total_cmp(&b["time"].as_f64().unwrap())
        });
        Ok(json!({"templateId":id,"spawns":spawns,"routes":routes}))
    }
}
