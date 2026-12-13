//! Battle-wide support grant. All players are known before subscriptions are installed.
use super::{list, operators::Roster, FieldCatalog, Result, Stage};
use serde_json::{json, Map, Value};
use std::collections::BTreeSet;

impl FieldCatalog {
    pub(super) fn install_map_medics(
        &self,
        spec: &Value,
        stage: &Stage,
        roster: &Roster,
        hooks: &mut Value,
    ) -> Result<()> {
        let players = list(spec, "players")?;
        let mut holders = Vec::new();
        let mut keys = BTreeSet::new();
        for p in players {
            let bands = list(&p["contentInfo"], "matchBands")?;
            let receives = if bands.is_empty() {
                players.iter().any(|q| {
                    q["bandId"]
                        .as_str()
                        .is_some_and(|k| self.medic_variants.contains_key(k))
                })
            } else {
                bands.iter().any(|b| {
                    b.as_str()
                        .is_some_and(|k| self.medic_variants.contains_key(k))
                })
            };
            if !receives {
                continue;
            }
            let key = p["bandId"]
                .as_str()
                .filter(|k| self.medic_variants.contains_key(*k))
                .unwrap_or("band_amedic");
            let variants = self
                .medic_variants
                .get(key)
                .ok_or("missing 外勤医疗 slot selection rules")?;
            let offset = if p["coords"] == "field" {
                0
            } else {
                p["colOffset"].as_i64().unwrap_or(0)
            };
            // Current raw fields are normal and unite, neither mirrors its board.
            holders.push(
                json!({"pid":p["playerId"],"columns":[2+offset,10+offset],"variants":variants}),
            );
            for v in variants
                .as_array()
                .ok_or("invalid 外勤医疗 slot selection")?
            {
                for id in list(v, "chars")? {
                    keys.insert(id.as_str().ok_or("invalid medical token ID")?);
                }
            }
        }
        if holders.is_empty() {
            return Ok(());
        }
        let defs = keys
            .iter()
            .map(|&id| {
                self.medic_defs
                    .get(id)
                    .map(|v| (id.to_owned(), v.clone()))
                    .ok_or_else(|| format!("missing map token definition {id}"))
            })
            .collect::<Result<Map<_, _>>>()?;
        let slots = stage
            .medic_slots
            .iter()
            .filter(|s| s["key"].as_str().is_some_and(|k| keys.contains(k)))
            .collect::<Vec<_>>();
        let elites = roster
            .units
            .iter()
            .filter(|u| {
                roster.pieces[&u["id"].as_u64().unwrap().to_string()]["visual"]["golden"] == true
            })
            .map(|u| &u["id"])
            .collect::<Vec<_>>();
        let entry = json!({"owner":null,"once":false,"rule":{"kind":"map_medics","slots":slots,"holders":holders,"defs":defs,"elites":elites}});
        if hooks["battleStart"].is_null() {
            hooks["battleStart"] = json!([]);
        }
        hooks["battleStart"].as_array_mut().unwrap().push(entry);
        Ok(())
    }
}
