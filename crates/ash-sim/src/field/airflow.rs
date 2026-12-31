use serde::{Deserialize, Serialize, Serializer};
use serde_json::Value;
use std::collections::BTreeMap;

#[derive(Debug)]
pub(super) struct FlowCell {
    direction: Option<String>,
    ally_atk: [f64; 3],
    pub(super) fx: Option<f64>,
    pub(super) fy: Option<f64>,
    downwind: f64,
    upwind: f64,
}
impl FlowCell {
    fn read(v: &Value) -> Self {
        let value = |k: &str| v["bb"][k].as_f64().unwrap_or(0.0);
        Self {
            direction: v["dir"].as_str().map(str::to_owned),
            ally_atk: [
                value("blower_s_character[equal].atk"),
                value("blower_s_character[opposite].atk"),
                value("blower_s_character[vertical].atk"),
            ],
            fx: v["fx"].as_f64(),
            fy: v["fy"].as_f64(),
            downwind: value("blower_s_enemy[equal].move_speed"),
            upwind: value("blower_s_enemy[opposite].move_speed"),
        }
    }
    pub(super) fn attack(&self, facing: Option<&str>) -> f64 {
        let flow = self.direction.as_deref();
        let i = if facing == flow {
            0
        } else if matches!(
            (facing, flow),
            (Some("LEFT"), Some("RIGHT"))
                | (Some("RIGHT"), Some("LEFT"))
                | (Some("UP"), Some("DOWN"))
                | (Some("DOWN"), Some("UP"))
        ) {
            1
        } else {
            2
        };
        self.ally_atk[i]
    }
    pub(super) fn speed(&self, dot: f64) -> f64 {
        if dot > 0.7 {
            (1.0 + self.downwind).max(0.0)
        } else if dot < -0.7 {
            (1.0 + self.upwind).max(0.0)
        } else {
            1.0
        }
    }
}

#[derive(Debug, Deserialize)]
#[serde(from = "BTreeMap<String, Value>")]
pub(super) struct FlowGrid {
    raw: BTreeMap<String, Value>,
    cells: Vec<Option<FlowCell>>,
    other: BTreeMap<i32, FlowCell>,
}
impl From<BTreeMap<String, Value>> for FlowGrid {
    fn from(raw: BTreeMap<String, Value>) -> Self {
        let mut cells = Vec::new();
        let mut other = BTreeMap::new();
        for (key, v) in &raw {
            if let Ok(k) = key.parse::<i32>()
                && k.to_string() == *key
            {
                if (0..19 * 21).contains(&k) {
                    if cells.len() <= k as usize {
                        cells.resize_with(k as usize + 1, || None);
                    }
                    cells[k as usize] = Some(FlowCell::read(v));
                } else {
                    other.insert(k, FlowCell::read(v));
                }
            }
        }
        Self { raw, cells, other }
    }
}
impl FlowGrid {
    pub(super) fn get(&self, key: i32) -> Option<&FlowCell> {
        if (0..19 * 21).contains(&key) {
            return self.cells.get(key as usize)?.as_ref();
        }
        self.other.get(&key)
    }
}
impl Serialize for FlowGrid {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        self.raw.serialize(serializer)
    }
}

/// Keep unknown snapshot fields as imported. The four airflow values are updated in place.
/// Rendering a checkpoint materializes the changed values, including signed zero.
#[derive(Debug, Deserialize)]
#[serde(from = "Value")]
pub(super) struct TerrainMemory {
    raw: Value,
    pub(super) immune: Option<bool>,
    pub(super) terrain: Option<u64>,
    pub(super) attack: f64,
    pub(super) speed: f64,
    pub(super) previous_x: Option<f64>,
    pub(super) previous_y: f64,
    changes: u8,
}
impl Default for TerrainMemory {
    fn default() -> Self {
        Self::from(Value::Null)
    }
}
impl From<Value> for TerrainMemory {
    fn from(raw: Value) -> Self {
        Self {
            immune: None,
            terrain: raw["terrain"].as_u64(),
            attack: raw["airAtk"].as_f64().unwrap_or(0.0),
            speed: raw["airMul"].as_f64().unwrap_or(1.0),
            previous_x: raw["airPx"].as_f64(),
            previous_y: raw["airPy"].as_f64().unwrap_or(0.0),
            raw,
            changes: 0,
        }
    }
}
impl TerrainMemory {
    const POSITION: u8 = 1;
    const ATTACK: u8 = 2;
    const SPEED: u8 = 4;

    pub(super) fn enter(&mut self, code: u8) {
        self.raw["terrain"] = Value::from(code);
        self.terrain = Some(code.into());
    }

    pub(super) fn moved(&mut self, x: f64, y: f64) {
        self.previous_x = Some(x);
        self.previous_y = y;
        self.changes |= Self::POSITION;
    }
    pub(super) fn set_attack(&mut self, value: f64) {
        self.attack = value;
        self.changes |= Self::ATTACK;
    }
    pub(super) fn set_speed(&mut self, value: f64) {
        self.speed = value;
        self.changes |= Self::SPEED;
    }

    /// Redeploying resets four fields. In particular an existing airPy survives.
    pub(super) fn deploy(&mut self, atk: f64) {
        if self.changes & Self::POSITION != 0 {
            self.raw["airPy"] = Value::from(self.previous_y);
        }
        self.enter(0);
        self.raw["airAtk"] = Value::from(atk);
        self.raw["airMul"] = Value::from(1);
        self.raw["airPx"] = Value::Null;
        self.attack = atk;
        self.speed = 1.0;
        self.previous_x = None;
        self.changes = 0;
    }
}
impl Serialize for TerrainMemory {
    fn serialize<S: Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        if self.changes == 0 {
            return self.raw.serialize(serializer);
        }
        let mut out = self.raw.clone();
        if self.changes & Self::POSITION != 0 {
            out["airPx"] = Value::from(self.previous_x);
            out["airPy"] = Value::from(self.previous_y);
        }
        if self.changes & Self::ATTACK != 0 {
            out["airAtk"] = Value::from(self.attack);
        }
        if self.changes & Self::SPEED != 0 {
            out["airMul"] = Value::from(self.speed);
        }
        out.serialize(serializer)
    }
}
