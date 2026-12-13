//! Decode the current waypoint once per route change. The live position is
//! never cached: movement, displacement and targeting can interleave in a tick.
use super::Result;
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::ops::{Deref, DerefMut};

#[derive(Clone, Copy, Debug)]
pub(super) struct Waypoint {
    version: u64,
    pub(super) leg: usize,
    pub(super) index: usize,
    pub(super) target: [f64; 2],
}

#[derive(Clone, Copy, Debug)]
struct Distance {
    version: u64,
    tail: f64,
    segment: Option<([f64; 2], f64)>,
}

impl Distance {
    fn at(self, [x, y]: [f64; 2]) -> f64 {
        let Some(([tx, ty], suffix)) = self.segment else {
            return self.tail;
        };
        let dx = tx - x;
        let dy = ty - y;
        // Preserve the reference addition order, including the final suffix.
        self.tail + ((dx * dx + dy * dy).sqrt() + suffix)
    }
}

#[derive(Debug, Default, Deserialize, Serialize)]
#[serde(transparent)]
pub(super) struct RouteState {
    state: Value,
    #[serde(skip)]
    waypoint: Option<Waypoint>,
    #[serde(skip)]
    distance: Option<Distance>,
}

impl From<Value> for RouteState {
    fn from(state: Value) -> Self {
        Self {
            state,
            ..Self::default()
        }
    }
}

impl Deref for RouteState {
    type Target = Value;
    fn deref(&self) -> &Value {
        &self.state
    }
}

impl DerefMut for RouteState {
    fn deref_mut(&mut self) -> &mut Value {
        self.waypoint = None;
        self.distance = None;
        &mut self.state
    }
}

impl RouteState {
    pub(super) fn cached_waypoint(&self, version: u64) -> Option<Waypoint> {
        self.waypoint.filter(|p| p.version == version)
    }

    // Called only after validating the move leg and, if necessary, replanning.
    pub(super) fn read_waypoint(&mut self, version: u64, leg: usize) -> Result<Option<Waypoint>> {
        let index = self.state["ptIdx"]
            .as_u64()
            .ok_or("invalid waypoint index")? as usize;
        let points = self.state["pts"].as_array().ok_or("invalid waypoints")?;
        let Some(p) = points.get(index) else {
            return Ok(None);
        };
        let target = [
            p["x"].as_f64().ok_or("missing waypoint x")?,
            p["y"].as_f64().ok_or("missing waypoint y")?,
        ];
        self.waypoint = Some(Waypoint {
            version,
            leg,
            index,
            target,
        });
        Ok(self.waypoint)
    }

    pub(super) fn cached_remaining(&self, version: u64, position: [f64; 2]) -> Option<f64> {
        self.distance
            .filter(|d| d.version == version)
            .map(|d| d.at(position))
    }

    // Ranking can run before movement. Use the leg goal when there is no
    // waypoint and never force a path plan or validate a suffix in that case.
    pub(super) fn read_remaining(&mut self, version: u64, position: [f64; 2]) -> Result<f64> {
        let r = &self.state;
        let n = r["legIdx"].as_u64().ok_or("missing leg index")? as usize;
        let tail = r["tail"][(n + 1).to_string()].as_f64().unwrap_or(0.0);
        let leg = &r["legs"][n];
        let segment = if leg["t"] == "move" {
            let k = r["ptIdx"].as_u64().unwrap_or(0) as usize;
            let p = &r["pts"][k];
            let (x, y, suffix) = if !p.is_null() {
                (
                    &p["x"],
                    &p["y"],
                    r["suffix"][k.to_string()]
                        .as_f64()
                        .ok_or("missing waypoint suffix")?,
                )
            } else {
                (&leg["c"], &leg["r"], 0.0)
            };
            Some((
                [x.as_f64().ok_or("bad x")?, y.as_f64().ok_or("bad y")?],
                suffix,
            ))
        } else {
            None
        };
        let distance = Distance {
            version,
            tail,
            segment,
        };
        self.distance = Some(distance);
        Ok(distance.at(position))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn position_is_live_and_writes_invalidate_both_views() {
        let wire = json!({
            "legs":[{"t":"move","r":2,"c":5}], "legIdx":0, "ptIdx":0,
            "pts":[{"x":3,"y":4}], "suffix":{"0":2.0}, "tail":{"1":1.5}
        });
        let mut route: RouteState = serde_json::from_value(wire.clone()).unwrap();
        assert_eq!(
            route.read_waypoint(5, 0).unwrap().unwrap().target,
            [3.0, 4.0]
        );
        assert_eq!(route.read_remaining(5, [0.0; 2]).unwrap(), 8.5);
        assert_eq!(route.cached_remaining(5, [3.0, 3.0]), Some(4.5));
        assert!(route.cached_remaining(6, [0.0; 2]).is_none());
        assert!(route.cached_waypoint(6).is_none());
        assert_eq!(serde_json::to_value(&route).unwrap(), wire);
        route["pts"][0]["x"] = json!(0);
        assert!(route.cached_remaining(5, [0.0; 2]).is_none());
        assert!(route.cached_waypoint(5).is_none());
        assert_eq!(route.read_remaining(5, [0.0; 2]).unwrap(), 7.5);
        route["pts"] = Value::Null;
        assert_eq!(route.read_remaining(5, [5.0, 2.0]).unwrap(), 1.5);
    }
}
