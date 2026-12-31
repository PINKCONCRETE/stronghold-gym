//! Construct a battle from the match's Battle options and immutable pinned content.
use crate::{data::REVISION, field::Field};
use serde::Deserialize;
use serde_json::{Map, Value, json};
use std::{collections::BTreeMap, sync::OnceLock};
mod bodies;
mod bonds;
mod garrisons;
mod hooks;
mod map_medics;
mod operators;
mod queue;
pub(crate) use queue::route as normalize_battle_route;
type Result<T> = std::result::Result<T, String>;

#[derive(Deserialize)]
pub struct FieldCatalog {
    revision: String,
    items: BTreeMap<String, Value>,
    garrisons: BTreeMap<String, Value>,
    bonds: BTreeMap<String, Value>,
    summons: Value,
    operators: BTreeMap<String, Value>,
    #[serde(rename = "enemyAnger")]
    pub(crate) enemy_anger: crate::field::caledo::EnemyAnger,
    #[serde(rename = "obstacleDevices")]
    pub(crate) obstacle_devices: BTreeMap<String, Value>,
    bodies: bodies::BodyCatalog,
    cultivation: Vec<Value>,
    enemies: BTreeMap<String, Value>,
    stages: BTreeMap<String, Stage>,
    exclusions: BTreeMap<String, Vec<String>>,
    bands: BTreeMap<String, Vec<Value>>,
    commands: BTreeMap<String, Vec<Value>>,
    #[serde(rename = "medicVariants")]
    medic_variants: BTreeMap<String, Value>,
    #[serde(rename = "medicDefs")]
    medic_defs: BTreeMap<String, Value>,
    #[serde(rename = "noStack")]
    no_stack: Vec<String>,
}
#[derive(Deserialize)]
struct Stage {
    layers: Vec<u8>,
    terrain: Vec<u8>,
    special: BTreeMap<String, Vec<[i32; 2]>>,
    devices: Vec<Value>,
    #[serde(default, rename = "obstacleTerrain")]
    obstacle_terrain: crate::field::stage_terrain::Parameters,
    #[serde(rename = "medicSlots")]
    medic_slots: Vec<Value>,
}
#[derive(Deserialize, serde::Serialize, Copy, Clone)]
struct Rect {
    r0: i32,
    r1: i32,
    c0: i32,
    c1: i32,
}
impl Rect {
    fn contains(self, [r, c]: [i32; 2]) -> bool {
        (self.r0..=self.r1).contains(&r) && (self.c0..=self.c1).contains(&c)
    }
}
fn list<'a>(v: &'a Value, key: &str) -> Result<&'a [Value]> {
    if v[key].is_null() {
        return Ok(&[]);
    }
    v[key]
        .as_array()
        .map(Vec::as_slice)
        .ok_or_else(|| format!("{key} must be an array"))
}
fn has_values(v: &Value) -> bool {
    match v {
        Value::Null => false,
        Value::Array(a) => !a.is_empty(),
        Value::Object(m) => !m.is_empty(),
        _ => true,
    }
}
fn rect(spec: &Value, kind: &str) -> Rect {
    let full: Option<Rect> = serde_json::from_value(spec["rect"].clone()).ok();
    full.filter(|r| {
        r.r0 >= 0 && r.r1 < 19 && r.c0 >= 0 && r.c1 < 21 && r.r0 <= r.r1 && r.c0 <= r.c1
    })
    .unwrap_or(match kind {
        "unite" => Rect {
            r0: 9,
            r1: 12,
            c0: 0,
            c1: 20,
        },
        "boss" | "hidden" => Rect {
            r0: 0,
            r1: 5,
            c0: 0,
            c1: 20,
        },
        _ => Rect {
            r0: 9,
            r1: 12,
            c0: 0,
            c1: 10,
        },
    })
}

impl FieldCatalog {
    fn source() -> Result<&'static str> {
        #[cfg(not(ash_preview))]
        {
            Ok(include_str!(concat!(
                env!("OUT_DIR"),
                "/field_catalog.json"
            )))
        }
        #[cfg(ash_preview)]
        {
            Err("preview has no verified field catalog".into())
        }
    }

    /// The shipped catalog contains only normalized season definitions.
    pub fn pinned() -> Result<&'static Self> {
        crate::data::require_combat()?;
        static PINNED: OnceLock<Result<FieldCatalog>> = OnceLock::new();
        PINNED
            .get_or_init(|| {
                let data: Self =
                    serde_json::from_str(Self::source()?).map_err(|e| e.to_string())?;
                if data.revision != REVISION {
                    return Err("field catalog revision mismatch".into());
                }
                Ok(data)
            })
            .as_ref()
            .map_err(Clone::clone)
    }
    /// Inspect the same native setup calls used at construction, before global domain subscribers install.
    pub fn register_prefix(&self, spec: &Value, limit: usize) -> Result<Value> {
        let bodies = self.allocate_rosters(spec)?;
        if limit > bodies.len() {
            return Err("registration limit exceeds board roster".into());
        }
        let mut reg = operators::Roster::default();
        for p in list(spec, "players")? {
            for piece in list(p, "units")?.iter().chain(list(p, "commandReserves")?) {
                let i = reg.units.len();
                if i == limit {
                    break;
                }
                reg.register(self, &bodies[i], piece)?;
            }
        }
        let hooks = reg.take_registrations(json!({}));
        Ok(
            json!({"units":reg.units,"pieces":reg.pieces,"hooks":hooks,"nextBuffSeq":reg.buff_seq,"timers":reg.timers,"schedulerSeq":reg.timers.len()}),
        )
    }
    // Format 5 stores only device identity and position in the opening. Resolve
    // those against the same pinned catalog for raw battles and frame replays.
    pub(crate) fn salt_cannon(&self, tile: [i32; 2]) -> Result<&Value> {
        let mut matches = self.stages.values().flat_map(|s| &s.devices).filter(|d| {
            d["active"] == true
                && d["key"] == crate::field::salt_cannon::KEY
                && d["row"] == tile[0]
                && d["col"] == tile[1]
        });
        let def = matches.next().ok_or("missing salt cannon definition")?;
        if matches.any(|other| other != def) {
            return Err("ambiguous salt cannon definition".into());
        }
        Ok(def)
    }

    /// Fail at the first unsupported registration before exposing a usable field.
    pub fn construct(&self, bytes: &[u8]) -> Result<Field> {
        self.construct_impl(bytes, false)
    }
    /// Match-owned native options enter the same constructor as imported fixtures.
    pub fn construct_value(&self, spec: &Value) -> Result<Field> {
        self.construct_options(spec, false)
    }
    /// Diagnostic value after bonds.install. An intermediate field cannot enter the training runtime.
    pub fn inspect_bonds(&self, bytes: &[u8]) -> Result<Value> {
        serde_json::to_value(self.construct_impl(bytes, true)?).map_err(|e| e.to_string())
    }
    fn construct_impl(&self, bytes: &[u8], after_bonds: bool) -> Result<Field> {
        let spec: Value =
            serde_json::from_slice(bytes).map_err(|e| format!("invalid Battle options: {e}"))?;
        self.construct_options(&spec, after_bonds)
    }
    fn construct_options(&self, spec: &Value, after_bonds: bool) -> Result<Field> {
        let obj = spec.as_object().ok_or("expected Battle options")?;
        for k in obj.keys() {
            if !matches!(
                k.as_str(),
                "seed"
                    | "kind"
                    | "modeId"
                    | "fieldId"
                    | "round"
                    | "stageId"
                    | "rect"
                    | "timeLimit"
                    | "spawns"
                    | "routes"
                    | "players"
                    | "sharedBoss"
                    | "flags"
                    | "enemyOverrides"
                    | "resourceNumbers"
                    | "content"
                    | "waveId"
                    | "autoFinish"
                    | "recordEvents"
                    | "devices"
            ) {
                return Err(format!("unmapped Battle option {k}"));
            }
        }
        let kind = spec["kind"].as_str().unwrap_or("normal");
        if !matches!(kind, "normal" | "unite") || !spec["sharedBoss"].is_null() {
            return Err("raw shared Boss initialization".into());
        }
        if spec["content"].as_str().unwrap_or("full") != "full" {
            return Err("raw constructor requires full content".into());
        }
        let stage_id = spec["stageId"].as_str().ok_or("missing stageId")?;
        let stage = self
            .stages
            .get(stage_id)
            .ok_or_else(|| format!("unknown stage {stage_id}"))?;
        let salt_cannon = stage
            .devices
            .iter()
            .any(|d| d["key"] == crate::field::salt_cannon::KEY);
        let bounds = rect(spec, kind);
        let flags = &spec["flags"];
        for k in flags.as_object().into_iter().flat_map(|o| o.keys()) {
            if !matches!(
                k.as_str(),
                "dpInit" | "dpMax" | "dpPerSec" | "startOpCooldown" | "layerGainsEnabled"
            ) {
                return Err(format!("unmapped battle flag {k}"));
            }
        }
        let number =
            |k: &str, default: f64| flags[k].as_f64().filter(|n| *n >= 0.).unwrap_or(default);
        let mut players = Vec::new();
        let mut opening_bands = Vec::new();
        let mut roster = operators::Roster::default();
        let body_rows = self.allocate_rosters(spec)?;
        let mut bodies = body_rows.iter();
        let mut rosters = Map::new();
        let mut mirrors = Vec::new();
        for p in list(spec, "players")? {
            for key in p.as_object().ok_or("invalid player options")?.keys() {
                // Reprise sends a read-only first-promotion counter to the UI.
                // Its extra reward is granted by the match, not the Battle.
                // Other progress types still need an explicit audit.
                if key == "bandProgress"
                    && p["bandId"] == "band_bonus"
                    && p["commandEffectId"] == "aceffect_band_76"
                    && matches!(p[key]["progress"]["current"].as_u64(), Some(0 | 1))
                    && p[key]
                        == json!({
                            "progressType":"promotion",
                            "progress":{"current":p[key]["progress"]["current"],"total":1}
                        })
                {
                    continue;
                }
                if !matches!(
                    key.as_str(),
                    "playerId"
                        | "seat"
                        | "side"
                        | "colOffset"
                        | "rowOffset"
                        | "coords"
                        | "units"
                        | "commandReserves"
                        | "playerEffects"
                        | "commandMarks"
                        | "deviceOverrides"
                        | "bondEffectOverrides"
                        | "tempLayers"
                        | "bandId"
                        | "commandEffectId"
                        | "bonds"
                        | "contentInfo"
                        | "lpForBoss"
                ) {
                    return Err(format!("unmapped player option {key}"));
                }
            }
            let id = p["playerId"].as_str().ok_or("missing playerId")?;
            if rosters.insert(id.into(), json!([])).is_some() {
                return Err(format!("duplicate player {id}"));
            }
            for piece in list(p, "units")? {
                let row = roster.register(
                    self,
                    bodies.next().ok_or("missing allocated chess body")?,
                    piece,
                )?;
                rosters[id].as_array_mut().unwrap().push(row);
            }
            if !list(p, "commandReserves")?.is_empty() {
                return Err("raw command reserve construction".into());
            }
            for k in [
                "playerEffects",
                "commandMarks",
                "deviceOverrides",
                "bondEffectOverrides",
                "tempLayers",
            ] {
                if has_values(&p[k]) {
                    return Err(format!("raw player {id}: {k} registration"));
                }
            }
            let band = p["bandId"].as_str();
            let command = p["commandEffectId"].as_str();
            let effects = match (command, band) {
                (Some(key), _) => Some(
                    self.commands
                        .get(key)
                        .ok_or_else(|| format!("unknown command {key}"))?,
                ),
                (_, Some(key)) => Some(
                    self.bands
                        .get(key)
                        .ok_or_else(|| format!("unknown band {key}"))?,
                ),
                _ => None,
            };
            // Amiya applies a synchronous buff when the active-bond threshold is met.
            // Active bonds are rejected below until their complete rules are installed.
            let medic_band = band.is_some_and(|id| self.medic_variants.contains_key(id));
            if let Some(b) = effects.and_then(|rows| {
                rows.iter().find(|b| {
                    b["key"] != "act1autochess_band2_buff"
                        && b["key"] != "act2autochess_band3_buff"
                        && !(b["key"] == "auto_chess_change_map" && medic_band)
                })
            }) {
                return Err(format!("raw band registration {}", b["key"]));
            }
            for effect in effects
                .into_iter()
                .flatten()
                .filter(|b| b["key"] == "act2autochess_band3_buff")
            {
                let atk = effect["params"]["atk_per_cnt"].as_f64().unwrap_or(0.);
                let hp = effect["params"]["max_hp_per_cnt"].as_f64().unwrap_or(0.);
                if atk > 0. || hp > 0. {
                    opening_bands.push(json!({"kind":"elite_command","player":id,"key":format!("band:{}",band.unwrap_or("null")),"atk":atk,"hp":hp}));
                }
            }
            for other in list(&p["contentInfo"], "matchBands")? {
                let key = other.as_str().ok_or("invalid teammate band")?;
                let effects = self
                    .bands
                    .get(key)
                    .ok_or_else(|| format!("unknown teammate band {key}"))?;
                if !self.medic_variants.contains_key(key)
                    && effects.iter().any(|b| b["key"] == "auto_chess_change_map")
                {
                    return Err(format!("raw match band {key} map overrides"));
                }
            }
            let mut bonds = p["bonds"].as_object().cloned().unwrap_or_default();
            for (key, bond) in &mut bonds {
                if bond["active"] == true
                    && !after_bonds
                    && effects.is_some_and(|rows| {
                        rows.iter().any(|r| r["key"] == "act1autochess_band2_buff")
                    })
                {
                    return Err("raw band threshold buff registration".into());
                }
                if self.no_stack.contains(key) && bond.is_object() {
                    bond["layers"] = json!(0);
                }
            }
            let half = if p["colOffset"].as_f64().unwrap_or(0.) >= 8. {
                "R"
            } else {
                "L"
            };
            let mut player = json!({"id":id,"half":half,"dp":number("dpInit",10.),"total":0,"healing":0,
              "counters":{"killed":0,"leaked":[],"perfect":true,"killedInTotal":0,"leakedInTotal":0,
              "layerGains":{},"coins":0,"damageDealt":0,"bossDamage":0,"deaths":0,"unitsEnd":[],"unitStats":[]}});
            player["counters"]["bonds"] = Value::Object(bonds);
            players.push(player);
            mirrors.push(false);
        }
        let special = |k: &str| {
            stage.special[k]
                .iter()
                .copied()
                .filter(|p| bounds.contains(*p))
                .collect::<Vec<_>>()
        };
        let starts = special("start");
        let ends = special("end");
        let routes = list(spec, "routes")?
            .iter()
            .map(queue::route)
            .collect::<Result<Vec<_>>>()?;
        let queue = self.queue(spec, &routes, starts.first(), &mut players)?;
        let map = |layer: &[u8]| {
            layer
                .iter()
                .enumerate()
                .map(|(i, &v)| {
                    if bounds.contains([(i / 21) as i32, (i % 21) as i32]) {
                        v
                    } else {
                        0
                    }
                })
                .collect::<Vec<_>>()
        };
        let layers = map(&stage.layers);
        let mut codes = map(&stage.terrain);
        if codes.iter().all(|v| *v == 0) {
            codes.clear();
        }
        let portals = special("telin");
        let exits = if portals.is_empty() {
            Vec::new()
        } else {
            special("telout")
        };
        let mut cells = Map::new();
        let mut devices = Vec::new();
        for d in stage.devices.iter().filter(|d| d["active"] == true) {
            if spec["devices"] != false {
                devices
                    .push(json!({"key":d["key"],"row":d["row"],"col":d["col"],"role":d["role"]}));
            }
            if d["role"] == "blower" {
                let (fx, fy) = match d["dir"].as_str() {
                    Some("UP") => (0, 1),
                    Some("DOWN") => (0, -1),
                    Some("LEFT") => (-1, 0),
                    Some("RIGHT") => (1, 0),
                    _ => continue,
                };
                for tile in list(d, "tiles")? {
                    let p: [i32; 2] =
                        serde_json::from_value(tile.clone()).map_err(|e| e.to_string())?;
                    if bounds.contains(p) {
                        cells.insert(
                            (p[0] * 21 + p[1]).to_string(),
                            json!({"fx":fx,"fy":fy,"dir":d["dir"],"bb":d["bb"]}),
                        );
                    }
                }
            }
        }
        let flow = !cells.is_empty();
        let terrain_active = flow || !codes.is_empty();
        // Move the already assembled JSON trees. Passing them through json!
        // would recursively serialize and allocate every key and array again.
        let mut config = json!({"rect":bounds,"start":starts.first(),"end":ends.first()});
        config["routes"] = Value::Array(routes);
        config["defs"] = Value::Object(queue.defs);
        config["exclusions"] = Value::Object(queue.exclusions);
        config["overrides"] = spec
            .get("enemyOverrides")
            .cloned()
            .unwrap_or_else(|| json!({}));
        let seed = match spec.get("seed") {
            None => 1,
            Some(value) => value
                .as_u64()
                .and_then(|n| u32::try_from(n).ok())
                .ok_or("expected uint32 seed")?
                .max(1),
        };
        let mut domain_hooks = hooks::install(terrain_active, salt_cannon);
        let installed = self.install_bonds(spec, &mut roster, &mut domain_hooks, bounds)?;
        if installed.lethania {
            config["summons"] = self.summons.clone();
        }
        let layer_gains = flags["layerGainsEnabled"]
            .as_bool()
            .unwrap_or(kind == "normal");
        let domains = if !after_bonds {
            self.install_remaining(spec, &mut roster, &mut domain_hooks, layer_gains)?
        } else {
            garrisons::Domains {
                opening: json!({}),
                ..Default::default()
            }
        };
        if !after_bonds {
            for rule in opening_bands {
                bonds::global(&mut domain_hooks, "battleStart", 0, rule);
            }
            self.install_map_medics(spec, stage, &roster, &mut domain_hooks)?;
        }
        let hooks = roster.take_registrations(domain_hooks);
        let mut opening = json!({
            "mirrors":mirrors, "rowBottomUp":false, "startCooldown":number("startOpCooldown",3.)
        });
        opening["pieces"] = Value::Object(roster.pieces);
        opening["openingLists"] = domains.opening;
        opening["garrisons"] = Value::Array(domains.rows);
        opening["devices"] = Value::Array(devices);
        let mut lifecycle = json!({
            "layerGains":layer_gains, "schedulerSeq":roster.timers.len(), "projectileSeq":0,
            "projectiles":[], "finished":false, "reason":null,
            "timeLimit":spec["timeLimit"].as_f64().filter(|x|*x>0.).unwrap_or(60.),
            "started":false, "autoFinish":spec["autoFinish"]!=false, "killed":0, "resolved":0,
            "errors":0, "lastOperator":{}, "resourceNumbers":spec["resourceNumbers"]==true,
            "settlement":{"lpLoss":0,"bossHp":null,"unspawned":[],"result":null},
            "chalices":0, "deathWatch":[], "leakedCount":0, "killedInTotal":0, "leakedInTotal":0,
            "drainEvery":3, "release":[], "attackSeq":0, "kind":kind
        });
        lifecycle["settlement"]["rosters"] = Value::Object(rosters);
        lifecycle["itemField"] = domains.items;
        lifecycle["hitBonds"] = Value::Array(installed.hit);
        if !domains.caps.is_empty() {
            lifecycle["garrisonCaps"] = Value::Array(domains.caps);
        }
        if let Some(layers) = domains.layers {
            lifecycle["layerState"] = layers;
        }
        let mut state = json!({
            "format":5, "revision":REVISION, "tick":0, "time":0, "dt":1./30., "rng":seed,
            "terrain":{"codes":codes,"flow":flow,"turrets":0,"platformOn":[],"platformOff":[]},
            "entitySeq":roster.units.len(), "deploySeq":0, "spawnSeq":queue.entries.len(),
            "total":queue.total, "sharedBoss":false, "nextBuffSeq":roster.buff_seq,
            "dpMax":number("dpMax",99.), "dpPerSec":number("dpPerSec",1.),
            "recordEvents":spec["recordEvents"]!=false, "events":[], "attackCommit":null,
            "allies":roster.ids, "enemies":[]
        });
        state["opening"] = opening;
        state["lifecycle"] = lifecycle;
        state["terrain"]["cells"] = Value::Object(cells);
        state["spawnConfig"] = config;
        state["pending"] = Value::Array(queue.entries);
        state["units"] = Value::Array(roster.units);
        state["players"] = Value::Array(players);
        state["timers"] = Value::Array(roster.timers);
        state["hooks"] = hooks;
        let mut field = Field::with_empty_board(state, layers, portals, exits, ends)?;
        field.obstacle_terrain = stage.obstacle_terrain;
        Ok(field)
    }
}
