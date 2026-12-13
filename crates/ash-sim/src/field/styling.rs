use super::{Field, Hook, Result, Rule, coverage::DeployTalent};
use serde_json::{Value, json};

impl Field {
    fn free_device_tile(&self, owner: usize) -> Result<Option<([i32; 2], &'static str)>> {
        let unit = &self.units[owner];
        let dir = unit
            .extras
            .as_ref()
            .and_then(|e| e["dir"].as_str())
            .ok_or("missing craftsman facing")?;
        for (dr, dc) in [(0, -1), (0, 1), (1, 0), (-1, 0)] {
            let (rr, cc) = match dir {
                "UP" => (dc, -dr),
                "LEFT" => (-dr, -dc),
                "DOWN" => (-dc, dr),
                "RIGHT" => (dr, dc),
                _ => return Err(format!("unknown craftsman facing {dir}")),
            };
            let tile = [unit.tile[0] + rr, unit.tile[1] + cc];
            if !self.spawn_config.contains(tile) || self.occupied_by_other(tile, 0)? {
                continue;
            }
            let mut reserved = false;
            for &id in &self.allies {
                let u = &self.units[self.lookup(id)?];
                if !u.alive
                    && !u.removed
                    && matches!(u.kind.as_str(), "token" | "op")
                    && u.rest_tile()? == tile
                {
                    reserved = true;
                    break;
                }
            }
            if !reserved {
                let facing = match (rr, cc) {
                    (1, 0) => "DOWN",
                    (-1, 0) => "UP",
                    (0, 1) => "LEFT",
                    (0, -1) => "RIGHT",
                    _ => unreachable!(),
                };
                return Ok(Some((tile, facing)));
            }
        }
        Ok(None)
    }

    pub(super) fn stylist_deploy(
        &mut self,
        owner: usize,
        capacity: u32,
        token: Option<&Value>,
        opening: bool,
        observe: &mut super::FieldObserver<'_>,
    ) -> Result<()> {
        let owner_id = self.units[owner].id;
        let pid = self.units[owner]
            .owner
            .clone()
            .ok_or("craftsman without player")?;
        let mem = &mut self.units[owner]
            .extras
            .as_mut()
            .ok_or("craftsman without memory")?["memory"];
        let limit = mem["robrtaField"].as_u64().filter(|n| *n != 0).unwrap_or(1);
        if mem["craftsman"].is_null() {
            mem["craftsman"] = json!({"cap":0,"stock":0,"devices":{"$set":[]}});
        }
        let ids = mem["craftsman"]["devices"]["$set"]
            .as_array()
            .ok_or("invalid craftsman device set")?
            .clone();
        let mut active = 0;
        for entry in ids {
            let id = entry["$entity"]
                .as_u64()
                .and_then(|n| u32::try_from(n).ok())
                .ok_or("invalid craftsman device reference")?;
            if self.units[self.lookup(id)?].active() {
                active += 1;
            }
        }
        let state = &mut self.units[owner].extras.as_mut().unwrap()["memory"]["craftsman"];
        if active == 0 {
            state["cap"] = json!(capacity);
            state["stock"] = json!(capacity);
        }
        let stock = state["stock"].as_u64().ok_or("invalid craftsman stock")?;
        if stock == 0 || active >= limit {
            return Ok(());
        }
        let Some((tile, facing)) = self.free_device_tile(owner)? else {
            return Ok(());
        };
        // An absent/unproducible token definition makes spawnToken return null and refunds the stock.
        let Some(def) = token else { return Ok(()) };
        self.units[owner].extras.as_mut().unwrap()["memory"]["craftsman"]["stock"] =
            json!(stock - 1);
        let key = def["key"]
            .as_str()
            .ok_or("missing styling device definition ID")?;
        let j = self.allocate_summon(
            &pid,
            super::summons::SummonSource::Operator(owner_id),
            key,
            tile,
            facing,
            def,
        )?;
        let id = self.units[j].id;
        let sk = &def["skill"];
        if sk["duration"].as_f64().is_some_and(|v| v > 0.0)
            || sk["spCost"].as_f64().is_some_and(|v| v > 0.0)
            || sk["initSp"].as_f64().is_some_and(|v| v > 0.0)
            || sk["maxCharges"].as_f64().is_some_and(|v| v > 1.0)
            || sk["bb"].as_object().is_some_and(|bb| !bb.is_empty())
            || sk["trigger"]["rule"]
                .as_str()
                .is_some_and(|s| s != "DEFAULT")
            || !sk["trigger"]["grid"].is_null()
        {
            return Err(format!("unsupported custom device skill {sk}"));
        }
        self.install_inert_token(j, def)?;
        for _ in 0..(1 + u8::from(def["untargetable"] == true)) {
            self.indefinite_buff(j, "trait:untargetable", Value::Null, true)?;
            self.units[j]
                .buffs
                .iter_mut()
                .find(|b| b.key == "trait:untargetable")
                .unwrap()
                .flags = json!({"untargetable":true});
        }
        let gift: DeployTalent = serde_json::from_value(def["gift"].clone())
            .map_err(|e| format!("invalid styling gift: {e}"))?;
        let hooks = self.hooks.entry("deploy".into()).or_default();
        let at = hooks.partition_point(|h| h.priority.unwrap_or(0.0) >= 0.0);
        hooks.insert(
            at,
            Hook {
                priority: None,
                once: false,
                owner: Some(id),
                rule: Rule::DeployTalent(gift),
            },
        );
        let mut visual = def["visual"].clone();
        visual["id"] = json!(id);
        visual["dir"] = json!(facing);
        visual["facing"] = json!(if facing == "LEFT" { -1 } else { 1 });
        let recipe = json!({"pieces":{id.to_string():{"visual":visual,"grid":def["grid"]}}});
        self.deploy_operator(j, tile, Some(&recipe), false, &mut |name, seq, f| {
            if name != "initialDeploy" || opening {
                observe(name, seq, f)
            } else {
                Ok(())
            }
        })?;
        self.units[owner].extras.as_mut().unwrap()["memory"]["craftsman"]["devices"]["$set"]
            .as_array_mut()
            .ok_or("invalid craftsman device list")?
            .push(json!({"$entity":id}));
        self.event(json!(["fx","summon",tile[1],tile[0],{"id":id,"src":owner_id}]));
        Ok(())
    }
}
