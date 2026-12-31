//! Season wave construction. Catalogs are shared; only the schedule and the RNG belong to a match.
use crate::{
    data::{Error, verify_protocol},
    rng::{Rng, derive_seed},
};
use serde::{
    Deserialize, Deserializer, Serialize,
    de::{MapAccess, Visitor},
};
use serde_json::{Value, json};
use std::{
    collections::{BTreeMap, HashMap},
    fmt, fs,
    path::Path,
};

mod bounties;
mod unite;
pub use bounties::BountySeat;

const ACLOON: &str = "enemy_9012_acloon";

// Object.entries in the frozen rules follows file order. In particular, boss_11
// must not precede boss_2 when subtracting the weights from the RNG threshold.
#[derive(Default)]
struct Weights(Vec<(String, f64)>);
impl<'de> Deserialize<'de> for Weights {
    fn deserialize<D: Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        struct Pairs;
        impl<'de> Visitor<'de> for Pairs {
            type Value = Weights;
            fn expecting(&self, f: &mut fmt::Formatter) -> fmt::Result {
                f.write_str("an ordered weight table")
            }
            fn visit_map<M: MapAccess<'de>>(self, mut map: M) -> Result<Weights, M::Error> {
                let mut rows = Vec::new();
                while let Some(row) = map.next_entry()? {
                    rows.push(row);
                }
                Ok(Weights(rows))
            }
        }
        d.deserialize_map(Pairs)
    }
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct Mode {
    #[serde(rename = "type")]
    kind: String,
    stages: Vec<String>,
    boss_weights: Weights,
    hidden_boss_weights: Weights,
    boss_round: usize,
    hidden_round: Option<usize>,
    inactive_enemy_keys: Vec<String>,
    rounds: HashMap<usize, Value>,
    enemy_scale: HashMap<usize, Value>,
}
#[derive(Deserialize)]
struct Config {
    modes: BTreeMap<String, Mode>,
    version: Value,
    unite: Value,
}
#[derive(Deserialize)]
struct Stage {
    active: bool,
    weight: f64,
}
#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct Enemy {
    attr_power: f64,
    be_factor: f64,
    is_fly_enemy: bool,
    token_only: bool,
    rank: String,
}

impl Enemy {
    fn slot(&self) -> &'static str {
        match (self.is_fly_enemy, self.rank.as_str()) {
            (true, "ELITE") => "EF",
            (true, _) => "NF",
            (false, "ELITE") => "E",
            _ => "N",
        }
    }
    fn preview(&self, route: Option<&Value>, boss: bool, leader: Option<bool>) -> Value {
        let start = route.map(|r| &r["start"]).unwrap_or(&Value::Null);
        let upper = start[0]
            .as_i64()
            .is_some_and(|r| r + if leader.unwrap_or(r <= 8) { 13 } else { 6 } >= 18);
        json!({"gate":if upper {"upper"}else{"lower"},"start":start,"fly":self.is_fly_enemy,"elite":self.rank!="NORMAL","boss":boss})
    }
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct FactionType {
    #[serde(rename = "type")]
    id: String,
    involve_random: bool,
    sort_id: i32,
    count: i32,
    count_single: Option<i32>,
}
#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct Entry {
    key: String,
    #[serde(rename = "type")]
    kind: String,
    weight: f64,
    first_half: bool,
    fly: bool,
    #[serde(rename = "N")]
    normal: Vec<Value>,
    #[serde(rename = "E")]
    elite: Vec<Value>,
}
#[derive(Deserialize)]
struct Placeholder {
    cls: String,
    slot: String,
    fly: bool,
}
#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct Generation {
    special_enemy_num: usize,
    special_enemy_num_single: usize,
    max_level_cnt: usize,
    fill_type: String,
    first_half_max_round: usize,
    placeholders: HashMap<String, Placeholder>,
    min_replaced_enemy_count: u32,
    max_replaced_enemy_count: u32,
}
#[derive(Deserialize)]
struct Factions {
    #[serde(rename = "templateSlots")]
    template_slots: HashMap<String, String>,
    types: BTreeMap<String, FactionType>,
    entries: BTreeMap<String, Entry>,
    generation: Generation,
}

#[derive(Debug, Serialize, Clone)]
#[serde(rename_all = "camelCase")]
pub struct Pick<'a> {
    pub round: usize,
    #[serde(rename = "type")]
    pub kind: &'a str,
    pub key: &'a str,
    pub normal: Option<&'a str>,
    pub elite: Option<&'a str>,
    pub fly: bool,
    pub first_half: bool,
}

#[derive(Debug, Serialize)]
#[serde(rename_all = "camelCase")]
pub struct Schedule<'a> {
    pub stage_id: &'a str,
    pub factions: Vec<&'a str>,
    pub boss_id: Option<&'a str>,
    pub hidden_boss_id: Option<&'a str>,
    pub type_slots: Vec<&'a str>,
    pub picks: Vec<Option<Pick<'a>>>,
}

pub struct WaveBook {
    config: Config,
    stages: HashMap<String, Stage>,
    enemies: HashMap<String, Enemy>,
    factions: Factions,
    templates: HashMap<String, Value>,
}

fn attached<'a>(rng: &mut Rng, list: &'a [Value]) -> Option<&'a str> {
    rng.pick(list)
        .and_then(|entry| entry.as_str().or_else(|| entry["key"].as_str()))
}

impl WaveBook {
    pub fn load(protocol: &Path) -> Result<Self, Error> {
        verify_protocol(protocol)?;
        let dir = protocol.join("data/versions/act3autochess-v3_1_1");
        let read = |name: &str| fs::read(dir.join(format!("{name}.json")));
        Self::from_tables(
            &read("config")?,
            &read("bosses")?,
            &read("enemies")?,
            &read("factions")?,
            &read("stages")?,
            &read("waves")?,
        )
    }

    /// The sealed runtime uses the same tables as the offline verifier, without inspecting Git at startup.
    pub(crate) fn embedded() -> Result<Self, Error> {
        macro_rules! table {
            ($name:literal) => {
                include_bytes!(concat!(
                    env!("ASH_COMPILED_PROTOCOL"),
                    "/data/versions/act3autochess-v3_1_1/",
                    $name,
                    ".json"
                ))
            };
        }
        Self::from_tables(
            table!("config"),
            table!("bosses"),
            table!("enemies"),
            table!("factions"),
            table!("stages"),
            table!("waves"),
        )
    }

    fn from_tables(
        config: &[u8],
        bosses: &[u8],
        enemies: &[u8],
        factions: &[u8],
        stages: &[u8],
        waves: &[u8],
    ) -> Result<Self, Error> {
        let mut config: Config = serde_json::from_slice(config)?;
        let bosses: HashMap<String, serde::de::IgnoredAny> = serde_json::from_slice(bosses)?;
        for m in config.modes.values_mut() {
            for weights in [&mut m.boss_weights, &mut m.hidden_boss_weights] {
                weights
                    .0
                    .retain(|(id, w)| *w > 0.0 && bosses.contains_key(id));
            }
        }
        let enemies: HashMap<String, Enemy> = serde_json::from_slice(enemies)?;
        let mut factions: Factions = serde_json::from_slice(factions)?;
        for entry in factions.entries.values_mut() {
            for list in [&mut entry.normal, &mut entry.elite] {
                list.retain(|v| {
                    v.as_str()
                        .or_else(|| v["key"].as_str())
                        .is_some_and(|k| k != ACLOON && enemies.contains_key(k))
                });
            }
        }
        Ok(Self {
            config,
            stages: serde_json::from_slice(stages)?,
            enemies,
            factions,
            templates: serde_json::from_slice(waves)?,
        })
    }
    pub fn modes(&self) -> impl Iterator<Item = &str> {
        self.config.modes.keys().map(String::as_str)
    }

    pub fn for_mode(&self, id: &str) -> Result<WaveMode<'_>, Error> {
        let mode = self.config.modes.get(id).ok_or("unknown wave mode")?;
        let stage_pool = mode
            .stages
            .iter()
            .filter_map(|id| {
                let s = self.stages.get(id)?;
                (s.active && s.weight > 0.0).then_some((id.as_str(), s.weight))
            })
            .collect();
        let mut by_type: HashMap<(&str, bool), Vec<&Entry>> = HashMap::new();
        for e in self.factions.entries.values() {
            if e.weight > 0.0
                && e.key != ACLOON
                && self.enemies.contains_key(&e.key)
                && !mode.inactive_enemy_keys.contains(&e.key)
            {
                by_type.entry((&e.kind, e.first_half)).or_default().push(e);
            }
        }
        let scale_source = if id == "mode_single_20" {
            self.config.version["rules"]["solo20EnemyScaleSource"]
                .as_str()
                .and_then(|key| self.config.modes.get(key))
        } else {
            None
        };
        Ok(WaveMode {
            book: self,
            mode,
            stage_pool,
            by_type,
            scale_source,
        })
    }
}

pub struct WaveMode<'a> {
    book: &'a WaveBook,
    mode: &'a Mode,
    stage_pool: Vec<(&'a str, f64)>,
    by_type: HashMap<(&'a str, bool), Vec<&'a Entry>>,
    scale_source: Option<&'a Mode>,
}

impl<'a> WaveMode<'a> {
    pub fn boss_round(&self) -> usize {
        self.mode.boss_round
    }
    pub fn hidden_round(&self) -> Option<usize> {
        self.mode.hidden_round
    }
    pub fn setup(&self, rng: &mut Rng) -> Result<Schedule<'a>, Error> {
        let stage_id = rng
            .weighted(&self.stage_pool, |row| row.1)
            .map(|row| row.0)
            .or_else(|| {
                self.book
                    .stages
                    .iter()
                    .filter(|(_, s)| s.active)
                    .map(|(id, _)| id.as_str())
                    .min()
            })
            .ok_or("no active stage")?;
        let f = &self.book.factions;
        let g = &f.generation;
        let solo = self.mode.kind == "SINGLE";
        let mut chosen: Vec<_> = f.types.values().filter(|t| t.involve_random).collect();
        chosen.sort_by_key(|t| &t.id);
        rng.shuffle(&mut chosen);
        chosen.truncate(if solo && g.special_enemy_num_single > 0 {
            g.special_enemy_num_single
        } else {
            g.special_enemy_num
        });
        let mut boss = |w: &'a Weights| rng.weighted(&w.0, |row| row.1).map(|row| row.0.as_str());
        let boss_id = boss(&self.mode.boss_weights);
        let hidden_boss_id = self
            .mode
            .hidden_round
            .and_then(|_| boss(&self.mode.hidden_boss_weights));
        let mut srng = Rng::new(derive_seed(rng.state(), "waves:schedule"));
        let mut type_slots = Vec::with_capacity(g.max_level_cnt);
        for t in &chosen {
            let n = if solo {
                t.count_single.filter(|n| *n > 0).unwrap_or(t.count)
            } else {
                t.count
            };
            type_slots.extend(std::iter::repeat_n(
                t.id.as_str(),
                (n.max(0) as usize).min(g.max_level_cnt - type_slots.len()),
            ));
        }
        type_slots.resize(g.max_level_cnt, &g.fill_type);
        srng.shuffle(&mut type_slots);
        let mut picks = Vec::with_capacity(1 + type_slots.len());
        picks.push(None);
        for (i, ty) in type_slots.iter().enumerate() {
            let first_half = i < g.first_half_max_round;
            let pool = self
                .by_type
                .get(&(*ty, first_half))
                .or_else(|| self.by_type.get(&("SPECIAL", first_half)));
            picks.push(
                pool.and_then(|list| srng.weighted(list, |e| e.weight))
                    .map(|&e| Pick {
                        round: i + 1,
                        kind: &e.kind,
                        key: &e.key,
                        normal: attached(&mut srng, &e.normal),
                        elite: attached(&mut srng, &e.elite),
                        fly: e.fly,
                        first_half,
                    }),
            );
        }
        chosen.sort_by_key(|t| t.sort_id);
        Ok(Schedule {
            stage_id,
            factions: chosen.iter().map(|t| t.id.as_str()).collect(),
            boss_id,
            hidden_boss_id,
            type_slots,
            picks,
        })
    }

    /// One field's spawn plan, before per-player bounty insertion. All geometry stays in the catalog.
    pub fn field(
        &self,
        setup: &Schedule<'_>,
        round: usize,
        solo_field: bool,
    ) -> Result<Wave<'a>, Error> {
        let rc = self
            .mode
            .rounds
            .get(&round)
            .ok_or("round outside this regulation")?;
        let boss = round == self.boss_round() || Some(round) == self.hidden_round();
        let mut template = if boss {
            let id = if Some(round) == self.hidden_round() {
                setup.hidden_boss_id
            } else {
                setup.boss_id
            };
            let map = &rc["bossTemplates"];
            id.and_then(|key| map[key].as_str())
                .ok_or("boss template missing for this draw")?
        } else {
            rc["template"].as_str().ok_or("missing normal template")?
        };
        if boss {
            if solo_field && !template.ends_with("_s") {
                if let Some((id, _)) = self.book.templates.get_key_value(&format!("{template}_s")) {
                    template = id;
                }
            } else if !solo_field
                && let Some(base) = template.strip_suffix("_s")
                && self.book.templates.contains_key(base)
            {
                template = base;
            }
        }
        let tpl = self
            .book
            .templates
            .get(template)
            .ok_or("missing template data")?;
        let wave_kind = tpl["kind"].as_str();
        let leader = matches!(wave_kind, Some("boss" | "hidden"));
        let routes = tpl["routes"].as_array().ok_or("missing routes")?;
        let scale = self
            .scale_source
            .and_then(|m| m.enemy_scale.get(&round))
            .or_else(|| self.mode.enemy_scale.get(&round));
        let pick = setup
            .picks
            .get(round)
            .ok_or("round outside the schedule")?
            .as_ref();
        let mut spawns = Vec::new();
        let mut actions = Vec::new();
        for (index, s) in tpl["spawns"]
            .as_array()
            .ok_or("missing spawns")?
            .iter()
            .enumerate()
        {
            let Some(key0) = s["key"].as_str() else {
                continue;
            };
            if key0 == ACLOON {
                continue;
            }
            let tag = s["tag"].as_str();
            let is_boss = tag == Some("boss");
            let is_part = tag == Some("part");
            let n = s["count"].as_u64().unwrap_or(1).clamp(1, 50) as u32;
            let time = s["time"].as_f64().unwrap_or(0.0).max(0.0);
            let mut interval = s["interval"].as_f64().unwrap_or(0.0).max(0.0);
            let window = f64::from(n) * interval;
            let route_index = s["routeIndex"].as_u64().unwrap_or(0) as usize;
            let mut key = key0;
            let mut count = n;
            let slot = s["slot"].as_str();
            if !is_boss
                && !is_part
                && let Some(ph) = self.book.factions.generation.placeholders.get(key0)
            {
                let replacement = pick.and_then(|p| match ph.cls.as_str() {
                    "special" => Some(p.key),
                    "elite" => p.elite,
                    _ => p.normal,
                });
                let Some((id, enemy)) = replacement
                    .and_then(|id| self.book.enemies.get_key_value(id))
                    .filter(|(_, e)| e.is_fly_enemy == ph.fly)
                else {
                    actions.push(json!({"index":index,"key":null,"tplKey":key0,"slot":ph.slot,"time":time,"count":0,"tplCount":n,
                        "window":window,"routeIndex":route_index,"valid":false,"server":false}));
                    continue;
                };
                let base = self
                    .book
                    .enemies
                    .get(key0)
                    .ok_or("missing placeholder enemy")?;
                let origin =
                    (f64::from((f64::from(n) * base.attr_power) as f32) / base.be_factor) as f32;
                let unit = (enemy.attr_power / enemy.be_factor) as f32;
                let g = &self.book.factions.generation;
                count = if unit > 0.0 {
                    ((origin / unit).round_ties_even() as u32)
                        .clamp(g.min_replaced_enemy_count, g.max_replaced_enemy_count)
                } else {
                    g.min_replaced_enemy_count
                };
                interval = (window / f64::from(count)).max(0.05 * window);
                key = id;
            }
            let Some(enemy) = self.book.enemies.get(key) else {
                continue;
            };
            let mut mods = round_mods(scale, is_boss);
            mods["slot"] = json!(slot.unwrap_or_else(|| enemy.slot()));
            let preview = enemy.preview(routes.get(route_index), is_boss, Some(leader));
            let mut spec = json!({"time":time,"enemyKey":key,"routeIndex":route_index,"count":count,
                "interval":if count>1{interval}else{0.0},"mods":mods,"actionIndex":index,"preview":preview});
            if let Some(tag) = tag {
                spec["tag"] = json!(tag);
            }
            if is_part || s["unharmful"] == true {
                spec["countInTotal"] = json!(false);
            }
            spawns.push(spec);
            actions.push(json!({"index":index,"key":key,"tplKey":key0,"slot":slot,"time":time,"count":count,"tplCount":n,
                "window":window,"routeIndex":route_index,"valid":true,"server":!is_boss && s["group"].as_str().is_none_or(str::is_empty)}));
        }
        Ok(Wave {
            template_id: template,
            spawns,
            routes,
            extra_routes: &tpl["extraRoutes"],
            overrides: &tpl["overrides"],
            actions,
            time_limit: if boss {
                None
            } else {
                Some(rc["combatTimeLimit"].as_f64().unwrap_or(60.0) * 2.0)
            },
        })
    }
}

fn round_mods(scale: Option<&Value>, leader: bool) -> Value {
    let e = scale.unwrap_or(&Value::Null);
    let mut mods = json!({"atkMul":e["atk"].as_f64().unwrap_or(1.0).max(0.0),
        "speedMul":e["speed"].as_f64().unwrap_or(1.0).max(0.01)});
    if !leader {
        mods["hpMul"] = json!(e["hp"].as_f64().unwrap_or(1.0).max(0.01));
        if let Some(v) = e["supplyHp"].as_f64().filter(|v| *v > 0.0 && *v != 1.0) {
            mods["supplyHpMul"] = json!(v);
        }
    }
    if let Some(v) = e["aspdAdd"].as_f64().filter(|v| *v != 0.0) {
        mods["aspdAdd"] = json!(v);
    }
    if let Some(v) = e["excludeEffect"].as_str() {
        mods["roundEnemyExcludeEffect"] = json!(v);
    }
    mods
}

#[derive(Serialize)]
#[serde(rename_all = "camelCase")]
pub struct Wave<'a> {
    pub template_id: &'a str,
    pub spawns: Vec<Value>,
    pub routes: &'a [Value],
    pub extra_routes: &'a Value,
    pub overrides: &'a Value,
    pub actions: Vec<Value>,
    pub time_limit: Option<f64>,
}
