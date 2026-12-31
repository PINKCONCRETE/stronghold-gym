//! Keep generated shots in a compact queue. A serialized or callback-edited
//! flight retains its original representation through arrival or removal.
use super::{Field, Result};
use serde_json::{Value, json};

const ENEMY_IMPACT: &str = "292514078d237f33861ce0a95fb42c8a29d8cc2f1d7f5d1f9e345a8fb094c3c9";
const NORMAL_IMPACT: &str = "44c2581d6c088a7f162d3c24c072095cbc83d72ca4d13fffe009453cdd2f8789";
pub(super) fn number(p: &Value, k: &str) -> Result<f64> {
    p[k].as_f64()
        .ok_or_else(|| format!("missing projectile {k}"))
}
fn entity(p: &Value, k: &str) -> Result<u32> {
    p[k]["$entity"]
        .as_u64()
        .and_then(|n| u32::try_from(n).ok())
        .ok_or_else(|| format!("invalid projectile {k}"))
}

// Runtime-created, unmodified shots have fixed wire fields. Keep them
// compact until the first callback that wants the mutable JSON list.
// Never decode or normalize a shot imported from a snapshot.
#[derive(Debug, serde::Deserialize)]
#[serde(transparent)]
pub(super) struct Lifecycle {
    raw: Value,
    #[serde(skip)]
    flights: Vec<Flight>,
}

impl std::ops::Deref for Lifecycle {
    type Target = Value;

    fn deref(&self) -> &Value {
        &self.raw
    }
}

impl std::ops::DerefMut for Lifecycle {
    fn deref_mut(&mut self) -> &mut Value {
        &mut self.raw
    }
}

impl serde::Serialize for Lifecycle {
    fn serialize<S: serde::Serializer>(&self, s: S) -> std::result::Result<S::Ok, S::Error> {
        if self.flights.is_empty() {
            return self.raw.serialize(s);
        }
        // Only the queue changes representation. Leave all other keys
        // (including extensions and explicit nulls) in their original order.
        use serde::ser::SerializeMap;
        let entries = self.raw.as_object().expect("validated lifecycle");
        let mut map = s.serialize_map(Some(entries.len()))?;
        for (name, value) in entries {
            if name == "projectiles" {
                map.serialize_entry(name, &self.flights)?;
            } else {
                map.serialize_entry(name, value)?;
            }
        }
        map.end()
    }
}

impl Lifecycle {
    fn push(&mut self, flight: Flight) -> Result<()> {
        let raw = self
            .raw
            .get_mut("projectiles")
            .and_then(Value::as_array_mut)
            .ok_or("missing projectile list")?;
        // Use exactly one queue until it drains. A shot spawned by an
        // impact must follow every shot still in flight.
        if raw.is_empty() {
            self.flights.push(flight);
        } else {
            debug_assert!(self.flights.is_empty());
            raw.push(flight.wire());
        }
        Ok(())
    }

    /// Give callbacks access to the original mutable wire list, including
    /// all in-flight shots. Future updates preserve any fields they add.
    pub(super) fn materialize(&mut self) -> &mut Value {
        if !self.flights.is_empty() {
            self.raw["projectiles"] = Value::Array(self.flights.iter().map(Flight::wire).collect());
            self.flights.clear();
        }
        &mut self.raw
    }

    pub(super) fn clear_shots(&mut self) {
        self.flights.clear();
        self.raw["projectiles"] = json!([]);
    }
}

#[derive(Debug, Default)]
struct Flight {
    id: u64,
    pos: [f64; 2],
    target: Option<u32>,
    tseq: u32,
    dest: [f64; 2],
    source: u32,
    hit_dead: bool,
    speed: i32,
    visual: String,
    age: Option<f64>,
    impact: Option<Impact>,
}

#[derive(Debug)]
struct Impact {
    profile: std::sync::Arc<Value>,
    energy: u64,
    index: usize,
    attack: Value,
}

impl serde::Serialize for Flight {
    fn serialize<S: serde::Serializer>(&self, s: S) -> std::result::Result<S::Ok, S::Error> {
        serde::Serialize::serialize(&self.wire(), s)
    }
}

impl Flight {
    fn wire(&self) -> Value {
        let target = self.target.map(|id| json!({"$entity":id}));
        let callback = if self.impact.is_none() {
            ENEMY_IMPACT
        } else {
            NORMAL_IMPACT
        };
        let impact = self.impact.as_ref().map(|v| {
            json!({"prof":v.profile,"info":{
                "isSkill":v.profile["isSkill"]==true,"index":v.index,"attackId":v.attack,"fortressMelee":false,"energy":v.energy
            }})
        });
        json!({
            "id":self.id,"x":self.pos[0],"y":self.pos[1],"target":target,"tseq":self.tseq,
            "tx":self.dest[0],"ty":self.dest[1],"source":{"$entity":self.source},
            "hitDead":self.hit_dead,"data":null,"age":self.age.map_or(json!(0), Value::from),
            "maxAge":10,"speed":self.speed,"visual":self.visual,"speedChangeable":true,
            "removable":true,"onHit":{"$callback":callback},"impact":impact
        })
    }
}

/// The raw representation must retain exact JSON numbers on landing.
/// Both storage paths share the same displacement and timeout rules.
fn next_position(
    [x, y]: [f64; 2],
    to: [f64; 2],
    step: f64,
    expired: impl FnOnce() -> Result<bool>,
) -> Result<Option<[f64; 2]>> {
    let dx = to[0] - x;
    let dy = to[1] - y;
    let d = (dx * dx + dy * dy).sqrt();
    if d <= step || expired()? {
        Ok(None)
    } else {
        Ok(Some([x + dx / d * step, y + dy / d * step]))
    }
}

enum Landed {
    Local(Flight),
    Wire(Value),
}

pub(super) struct NormalHit<'a> {
    pub(super) id: Value,
    pub(super) source: usize,
    pub(super) target: Option<usize>,
    pub(super) profile: &'a Value,
    pub(super) energy: u64,
    pub(super) skill: bool,
    pub(super) melee: bool,
    pub(super) center: Result<[f64; 2]>,
}

impl Field {
    pub(super) fn launch_shot(&mut self, i: usize, j: usize, n: usize, vis: &str) -> Result<()> {
        self.launch_charged_shot(i, j, n, vis, 0)
    }

    pub(super) fn launch_charged_shot(
        &mut self,
        i: usize,
        j: usize,
        n: usize,
        vis: &str,
        energy: u64,
    ) -> Result<()> {
        let (s, t) = (&self.units[i], &self.units[j]);
        let speed = match vis {
            "arrow" => 14,
            "bolt" => 11,
            "bomb" | "lob" => 8,
            "orb" | "enemy" => 10,
            "drone" => 16,
            "droneBomb" => 5,
            "boomerang" => return Err("boomerang outward/return".into()),
            _ => 12,
        };
        let life = self.lifecycle.as_mut().ok_or("missing lifecycle")?;
        let seq = life["projectileSeq"]
            .as_u64()
            .ok_or("missing projectile sequence")?
            .checked_add(1)
            .ok_or("projectile sequence overflow")?;
        let enemy = s.side == "enemy";
        let hit_dead = s.side == "ally"
            && s.extras.as_ref().unwrap()["combat"]["splashRadius"]
                .as_f64()
                .is_some_and(|r| r > 0.0);
        let p = Flight {
            id: seq,
            pos: s.position,
            target: Some(t.id),
            tseq: t.deploy_seq,
            dest: t.position,
            source: s.id,
            hit_dead,
            speed,
            visual: vis.to_owned(),
            age: None,
            impact: (!enemy).then(|| Impact {
                profile: s.extras.as_ref().unwrap().combat_profile(),
                energy,
                index: n,
                attack: life["attackSeq"].clone(),
            }),
        };
        super::write_slot(life, "projectileSeq", seq);
        life.push(p)
    }

    fn target_position(
        &self,
        id: u32,
        same_deployment: impl FnOnce(u32) -> bool,
    ) -> Result<Option<[f64; 2]>> {
        let t = &self.units[self.lookup(id)?];
        Ok((t.alive && !t.hidden && same_deployment(t.deploy_seq)).then_some(t.position))
    }

    fn advance_flights(&mut self) -> Result<Vec<Landed>> {
        let mut flying = std::mem::take(&mut self.lifecycle.as_mut().unwrap().flights);
        let mut arrived = Vec::new();
        let mut write = 0;
        for k in 0..flying.len() {
            let p = &mut flying[k];
            let age = p.age.unwrap_or(0.0) + self.dt;
            p.age = Some(age);
            if let Some(id) = p.target {
                if let Some(pos) = self.target_position(id, |seq| seq == p.tseq)? {
                    p.dest = pos;
                } else if !p.hit_dead {
                    continue;
                } else {
                    p.target = None;
                }
            }
            let step = f64::from(p.speed) * self.dt;
            if let Some(pos) = next_position(p.pos, p.dest, step, || Ok(age >= 10.0))? {
                p.pos = pos;
                flying.swap(write, k);
                write += 1;
            } else {
                p.pos = p.dest;
                arrived.push(Landed::Local(std::mem::take(p)));
            }
        }
        flying.truncate(write);
        self.lifecycle.as_mut().unwrap().flights = flying;
        Ok(arrived)
    }

    fn advance_wire(&mut self) -> Result<Vec<Landed>> {
        let life = self.lifecycle.as_mut().ok_or("missing lifecycle")?;
        let shots = life
            .get_mut("projectiles")
            .and_then(Value::as_array_mut)
            .ok_or("missing projectile list")?;
        if shots.is_empty() {
            return Ok(Vec::new());
        }
        let mut moving = std::mem::take(shots);
        let mut removed = false;
        let mut arrived = Vec::new();
        for p in &mut moving {
            let age = number(p, "age")? + self.dt;
            super::write_slot(p, "age", age);
            if !p["target"].is_null() {
                let id = entity(p, "target")?;
                if let Some([x, y]) = self.target_position(id, |seq| p["tseq"] == seq)? {
                    super::write_slot(p, "tx", x);
                    super::write_slot(p, "ty", y);
                } else if p["hitDead"] != true {
                    *p = Value::Null;
                    removed = true;
                    continue;
                } else {
                    p["target"] = Value::Null;
                }
            }
            let start = [number(p, "x")?, number(p, "y")?];
            let end = [number(p, "tx")?, number(p, "ty")?];
            let step = number(p, "speed")? * self.dt;
            let next = next_position(start, end, step, || Ok(age >= number(p, "maxAge")?))?;
            if let Some([x, y]) = next {
                super::write_slot(p, "x", x);
                super::write_slot(p, "y", y);
            } else {
                // Preserve the imported JSON number representation on impact.
                let (x, y) = (p["tx"].clone(), p["ty"].clone());
                super::write_slot(p, "x", x);
                super::write_slot(p, "y", y);
            }
            for h in self.hooks.get("projectileStep").into_iter().flatten() {
                let is_wall = matches!(&h.rule,super::Rule::Unknown{symbol} if !h.once && symbol=="7deb680a80f087e6b81920e3e1246102df424af5a9eafc39d044d0196561c5bd");
                if !is_wall {
                    return Err(format!("projectileStep: {:?}", h.rule));
                }
                let owner = &self.units[self.lookup(h.owner.ok_or("missing firewall caster")?)?];
                if !owner.active()
                    || owner.removed
                    || owner.hidden
                    || owner.extras.as_ref().unwrap()["memory"]["yuWall"].is_null()
                    || p["removable"] != true
                    || step <= 0.
                    || p["source"].is_null()
                {
                    continue;
                }
                if self.units[self.lookup(entity(p, "source")?)?].side == "enemy" {
                    return Err("active firewall projectile crossing".into());
                }
            }
            if next.is_none() {
                arrived.push(Landed::Wire(p.take()));
                removed = true;
            }
        }
        // A stationary or moving shot keeps its allocation and original order.
        // Install the survivors before impacts can enqueue additional shots.
        if removed {
            moving.retain(|p| !p.is_null());
        }
        super::write_slot(
            self.lifecycle.as_mut().unwrap(),
            "projectiles",
            Value::Array(moving),
        );
        Ok(arrived)
    }
    fn enemy_impact(&mut self, i: usize, j: usize) -> Result<()> {
        let ty = self.units[i]
            .act()
            .damage
            .clone()
            .ok_or("missing enemy shot damage type")?;
        let scale = self.units[i].extras.as_ref().unwrap()["enemyProfile"]["atkScale"]
            .as_f64()
            .unwrap_or(1.);
        let amount = self.units[i].attack()? * scale;
        self.direct_hit(i, j, &ty, amount)?;
        Ok(())
    }
    pub(super) fn projectile_phase(&mut self) -> Result<()> {
        let life = self.lifecycle.as_mut().ok_or("missing lifecycle")?;
        if self
            .hooks
            .get("projectileStep")
            .is_some_and(|v| !v.is_empty())
        {
            life.materialize();
        }
        let arrived = if life.flights.is_empty() {
            self.advance_wire()?
        } else {
            self.advance_flights()?
        };
        for hit in arrived {
            let (id, i, target, prof, attack, energy, skill, melee, center) = match &hit {
                Landed::Local(p) => {
                    let i = self.lookup(p.source)?;
                    let target = p.target.map(|v| self.lookup(v)).transpose()?;
                    let Some(impact) = &p.impact else {
                        self.enemy_impact(i, target.ok_or("invalid projectile target")?)?;
                        continue;
                    };
                    let target = target
                        .filter(|&j| self.units[j].alive && p.tseq == self.units[j].deploy_seq);
                    (
                        Value::from(p.id),
                        i,
                        target,
                        impact.profile.as_ref(),
                        impact.attack.as_u64(),
                        impact.energy,
                        impact.profile["isSkill"] == true,
                        false,
                        Ok(p.pos),
                    )
                }
                Landed::Wire(p) => {
                    if p["onHit"].is_null() {
                        continue;
                    }
                    if p["onHit"]["$callback"] == super::salt_cannon::IMPACT {
                        let i = self.lookup(entity(p, "source")?)?;
                        self.salt_impact(i, p)?;
                        continue;
                    }
                    if p["onHit"]["$callback"] == ENEMY_IMPACT {
                        let i = self.lookup(entity(p, "source")?)?;
                        let j = self.lookup(entity(p, "target")?)?;
                        self.enemy_impact(i, j)?;
                        continue;
                    }
                    if p["onHit"]["$callback"] == super::hunter::IMPACT {
                        let i = self.lookup(entity(p, "source")?)?;
                        let j = self.lookup(entity(p, "target")?)?;
                        self.hunter_impact(i, j)?;
                        continue;
                    }
                    if p["onHit"]["$callback"] != NORMAL_IMPACT || p["impact"].is_null() {
                        return Err(format!("projectile {} impact {:?}", p["id"], p["onHit"]));
                    }
                    let i = self.lookup(entity(p, "source")?)?;
                    let target = (!p["target"].is_null())
                        .then(|| self.lookup(entity(p, "target")?))
                        .transpose()?
                        .filter(|&j| self.units[j].alive && p["tseq"] == self.units[j].deploy_seq);
                    let center = number(p, "x").and_then(|x| number(p, "y").map(|y| [x, y]));
                    let info = &p["impact"]["info"];
                    (
                        p["id"].clone(),
                        i,
                        target,
                        &p["impact"]["prof"],
                        info["attackId"].as_u64(),
                        info["energy"].as_u64().ok_or("missing projectile energy")?,
                        info["isSkill"] != false,
                        info["fortressMelee"] == true,
                        center,
                    )
                }
            };
            self.tier_one.impact = attack.map(|a| (i, a));
            let result = self.normal_impact(NormalHit {
                id,
                source: i,
                target,
                profile: prof,
                energy,
                skill,
                melee,
                center,
            });
            self.tier_one.impact = None;
            result?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::field::stats::Extras;
    use std::sync::Arc;

    fn example(id: u64) -> Flight {
        Flight {
            id,
            pos: [0.25, 8.0],
            target: Some(17),
            tseq: 2,
            dest: [4.25, 8.0],
            source: 3,
            hit_dead: true,
            speed: 8,
            visual: "orb".into(),
            age: None,
            impact: Some(Impact {
                profile: Arc::new(json!({"atkScale": 0.8})),
                energy: 0,
                index: 2,
                attack: json!(123),
            }),
        }
    }

    #[test]
    fn flight_snapshots_and_callback_edits_keep_one_ordered_list() {
        let initial = json!({"projectiles": [], "extension": {"id": 42}, "nullable": null});
        let mut life: Lifecycle = serde_json::from_value(initial.clone()).unwrap();
        let mut older = example(8);
        older.target = None;
        older.age = Some(0.5);
        life.push(older).unwrap();
        let mut enemy = example(9);
        enemy.impact = None;
        enemy.hit_dead = false;
        life.push(enemy).unwrap();
        let saved = serde_json::to_value(&life).unwrap();
        assert_eq!(life.flights.len(), 2);
        assert_eq!(saved["extension"], initial["extension"]);
        let ally = &saved["projectiles"][0];
        assert_eq!(ally["target"], Value::Null);
        assert_eq!(ally["age"], 0.5);
        assert_eq!(ally["onHit"]["$callback"], NORMAL_IMPACT);
        assert_eq!(ally["impact"]["info"]["attackId"], 123);
        assert_eq!(ally["impact"]["info"]["index"], 2);
        let enemy = &saved["projectiles"][1];
        assert_eq!(enemy["impact"], Value::Null);
        assert_eq!(enemy["target"], json!({"$entity":17}));
        assert_eq!(enemy["onHit"]["$callback"], ENEMY_IMPACT);
        assert_eq!(enemy["age"].as_u64(), Some(0));
        assert_eq!(life.materialize(), &saved);
        assert!(life.flights.is_empty());
        life.materialize()["projectiles"][1]["extension"] = json!({"added":true});
        let edited = serde_json::to_value(&life).unwrap();
        let mut imported: Lifecycle = serde_json::from_value(edited.clone()).unwrap();
        for state in [&mut life, &mut imported] {
            state.push(example(10)).unwrap();
            assert!(state.flights.is_empty());
            let visible = serde_json::to_value(&*state).unwrap();
            let list = visible["projectiles"].as_array().unwrap();
            assert_eq!(list.len(), 3);
            assert_eq!(list[0], edited["projectiles"][0]);
            assert_eq!(list[1], edited["projectiles"][1]);
            assert_eq!(list[2], example(10).wire());
            state.clear_shots();
            assert_eq!(serde_json::to_value(&*state).unwrap(), initial);
            state.push(example(11)).unwrap();
            assert_eq!(state.flights.len(), 1);
            state.clear_shots();
            assert_eq!(serde_json::to_value(&*state).unwrap(), initial);
        }
    }

    #[test]
    fn in_flight_profiles_are_immutable_across_nested_edits() {
        let raw = json!({"other": null, "combat":{"funnel":{"init":1}}});
        let mut extras = Extras::from(raw.clone());
        let original = extras.combat_profile();
        assert!(Arc::ptr_eq(&original, &extras.combat_profile()));
        let mut p = example(4);
        p.impact.as_mut().unwrap().profile = original.clone();
        extras["combat"]["funnel"]["init"] = json!(2);
        let second = extras.combat_profile();
        extras.get_mut("combat").unwrap()["funnel"]["init"] = json!(3);
        let third = extras.combat_profile();
        extras.set("combat", Value::Null);
        assert_eq!(p.wire()["impact"]["prof"], raw["combat"]);
        assert_eq!(second["funnel"]["init"], 2);
        assert_eq!(third["funnel"]["init"], 3);
        assert_eq!(
            serde_json::to_value(&extras).unwrap(),
            json!({"other":null,"combat":null})
        );
        let mut empty = Extras::from(json!({"other":null}));
        assert!(empty.get("combat").is_none());
        assert!(empty.combat_profile().is_null());
        assert_eq!(serde_json::to_value(&empty).unwrap(), json!({"other":null}));
        empty.set("combat", raw["combat"].clone());
        assert_eq!(serde_json::to_value(empty).unwrap(), raw);
    }

    #[test]
    fn arrival_uses_the_original_distance_and_lazy_timeout() {
        let from = [0.0, 0.0];
        let to = [3.0, 4.0];
        assert_eq!(
            next_position(from, to, 5.0, || panic!("no timeout read on landing")),
            Ok(None)
        );
        assert_eq!(
            next_position(from, to, 2.5, || Ok(false)),
            Ok(Some([1.5, 2.0]))
        );
        assert_eq!(next_position(from, to, 2.5, || Ok(true)), Ok(None));
        assert!(next_position(from, to, 2.5, || Err("invalid lifetime".into())).is_err());
    }
}
