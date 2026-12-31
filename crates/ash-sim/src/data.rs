//! Load immutable inputs for the bounded early-wave simulator from the release tables.
use crate::grid::{Stage, Tile};
use crate::rng::derive_seed;
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::{fs, path::Path};

pub const REVISION: &str = env!("ASH_COMPILED_REVISION");
pub const TRACK: &str = env!("ASH_COMPILED_TRACK");
pub fn require_combat() -> Result<(), &'static str> {
    if cfg!(ash_preview) {
        Err("preview supports opening and wave setup only; combat timing awaits parity")
    } else {
        Ok(())
    }
}
pub const VERSION: &str = "act3autochess@V3_1_1";
pub const STAGE: &str = "act3autochess_m12";
pub const OPERATOR: &str = "chess_char_1_06_a";
const MODE: &str = "mode_single_5";
pub const SEEDS: [u32; 3] = [67, 43, 362];
pub const ENEMIES: [&str; 4] = [
    "enemy_1007_slime",
    "enemy_1071_dftman",
    "enemy_1010_demon",
    "enemy_1005_yokai",
];
pub const POSITION: Tile = [9, 8];
pub type Error = Box<dyn std::error::Error>;

#[derive(Deserialize, Serialize, Clone, Copy)]
#[serde(rename_all = "camelCase")]
pub(crate) struct Stats {
    pub(crate) max_hp: f64,
    pub(crate) atk: f64,
    pub(crate) def: f64,
    pub(crate) res: f64,
    pub(crate) bat: f64,
    pub(crate) aspd: f64,
    pub(crate) block_cnt: u32,
    pub(crate) move_speed: f64,
}
impl Stats {
    pub(crate) fn interval(self) -> f64 {
        (self.bat * 100.0) / self.aspd
    }
}
#[derive(Serialize, Clone, Copy)]
pub(crate) struct EnemyDef {
    pub(crate) flying: bool,
    pub(crate) stats: Stats,
    pub(crate) wind: f64,
    pub(crate) rest: f64,
}
#[derive(Serialize, Clone, Copy)]
pub(crate) struct Yak {
    pub(crate) stats: Stats,
    pub(crate) bonus_res: f64,
    pub(crate) hp_pct: f64,
    pub(crate) def_pct: f64,
    pub(crate) skill_res: f64,
    pub(crate) cost: f64,
    pub(crate) duration: f64,
    pub(crate) recovery: f64,
}
#[derive(Serialize, Clone, Copy)]
pub(crate) struct Spawn {
    pub(crate) time: f64,
    pub(crate) kind: usize,
}
#[derive(Serialize)]
pub struct Case {
    pub(crate) scenario: (usize, u32),
    pub(crate) seed: u32,
    pub(crate) yak: Yak,
    pub(crate) enemies: [EnemyDef; ENEMIES.len()],
    pub(crate) air_path: Vec<Tile>,
    pub(crate) spawns: Vec<Spawn>,
    pub(crate) start: Tile,
    pub(crate) path: Vec<Tile>,
    pub(crate) suffix: Vec<f64>,
    pub(crate) limit: f64,
    pub(crate) speed_tiles: [[bool; 11]; 4],
    pub(crate) speed_mul: f64,
    pub(crate) dp_init: f64,
    pub(crate) dp_rate: f64,
    pub(crate) dp_max: f64,
}

fn number(v: &Value, key: &str) -> Result<f64, Error> {
    v[key]
        .as_f64()
        .ok_or_else(|| format!("missing numeric {key}").into())
}

/// Immutable rule inputs shared while constructing all scenarios of a native pool.
pub struct CaseCatalog {
    book: crate::waves::WaveBook,
    scales: Value,
    stage: Stage,
    speed_mul: f64,
    yak: Yak,
    enemies: [Value; ENEMIES.len()],
    dp: [f64; 3],
}

impl CaseCatalog {
    pub fn load(protocol: &Path) -> Result<Self, Error> {
        require_combat()?;
        let book = crate::waves::WaveBook::load(protocol)?;
        let dir = protocol.join("data/versions/act3autochess-v3_1_1");
        let table = |name: &str| -> Result<Value, Error> {
            Ok(serde_json::from_slice(&fs::read(
                dir.join(format!("{name}.json")),
            )?)?)
        };
        let cfg = table("config")?;
        if cfg["version"]["id"] != VERSION {
            return Err("unexpected regulation".into());
        }
        let stages = table("stages")?;
        let stage: Stage = serde_json::from_value(stages[STAGE].clone())?;
        let chess = table("chess")?;
        let op = &chess[OPERATOR];
        if op["skill"]["skillId"] != "skchr_yak_2" {
            return Err("unsupported skill".into());
        }
        let stats: Stats = serde_json::from_value(op["stats"].clone())?;
        let skill = &op["skill"];
        let mods = &skill["bb"];
        let yak = Yak {
            stats,
            bonus_res: number(&op["talents"][0]["bb"], "magic_resistance")?,
            hp_pct: number(mods, "max_hp")?,
            def_pct: number(mods, "def")?,
            skill_res: number(mods, "magic_resistance")?,
            cost: number(skill, "spCost")?,
            duration: number(skill, "duration")?,
            recovery: number(&op["stats"], "spRecovery")?,
        };
        let enemy_table = table("enemies")?;
        Ok(Self {
            book,
            stage,
            yak,
            scales: cfg["modes"][MODE]["enemyScale"].clone(),
            speed_mul: number(&stages[STAGE]["special"]["speedup"], "move_speed")?,
            enemies: ENEMIES.map(|key| enemy_table[key].clone()),
            dp: [
                number(&cfg["dp"], "init")?,
                number(&cfg["dp"], "perSec")?,
                number(&cfg["dp"], "max")?,
            ],
        })
    }
}

impl Case {
    pub fn load(protocol: &Path, round: usize, seed: Option<u32>) -> Result<Self, Error> {
        Self::from_catalog(&CaseCatalog::load(protocol)?, round, seed)
    }
    pub fn from_catalog(
        catalog: &CaseCatalog,
        round: usize,
        seed: Option<u32>,
    ) -> Result<Self, Error> {
        let fixture_seed = *round
            .checked_sub(1)
            .and_then(|i| SEEDS.get(i))
            .ok_or("supported rounds: 1, 2, 3")?;
        let seed = seed.unwrap_or(fixture_seed);
        let scale = &catalog.scales[round.to_string()];
        let stage = &catalog.stage;
        let mut defs = Vec::new();
        for def in &catalog.enemies {
            let mut stats: Stats = serde_json::from_value(def["stats"].clone())?;
            stats.max_hp *= number(scale, "hp")?;
            stats.atk *= number(scale, "atk")?;
            stats.move_speed *= number(scale, "speed")?;
            let anim = &def["attackAnim"];
            let dur = number(anim, "dur")?;
            let hit = number(anim, "hit")?;
            let speed = (dur / stats.interval()).max(1.0);
            defs.push(EnemyDef {
                flying: def["isFlyEnemy"] == true,
                stats,
                wind: hit / speed,
                rest: (dur - hit) / speed,
            });
        }
        let mode_waves = catalog.book.for_mode(MODE)?;
        let setup = mode_waves.setup(&mut crate::rng::Rng::new(seed))?;
        if setup.stage_id != STAGE {
            return Err(format!("unsupported stage {}", setup.stage_id).into());
        }
        let draw = setup.picks[round].as_ref().ok_or("missing round pick")?;
        let air_wave = round == 1
            && draw.fly
            && draw.normal == Some(ENEMIES[3])
            && draw.elite == Some("enemy_1005_yokai_2");
        if !air_wave
            && (draw.fly || (draw.normal, draw.elite) != (Some(ENEMIES[1]), Some(ENEMIES[2])))
        {
            return Err("unsupported wave draw for this battle runtime".into());
        }
        let wave = mode_waves.field(&setup, round, true)?;
        if wave.overrides.as_object().is_some_and(|v| !v.is_empty()) {
            return Err("unsupported wave overrides".into());
        }
        let mut spawns = Vec::new();
        let mut route = None;
        let mut air_path = Vec::new();
        let mut air_start = None;
        for group in &wave.spawns {
            let kind = ENEMIES
                .iter()
                .position(|k| group["enemyKey"] == *k)
                .ok_or("unsupported enemy for this battle runtime")?;
            let count = group["count"].as_u64().ok_or("missing spawn count")?;
            let interval = number(group, "interval")?;
            let time = number(group, "time")?;
            for i in 0..count {
                spawns.push(Spawn {
                    time: time + (i as f64) * interval,
                    kind,
                });
            }
            let path = &wave.routes[group["routeIndex"].as_u64().ok_or("missing route")? as usize];
            if defs[kind].flying {
                if path["motion"] != "FLY" || !air_path.is_empty() {
                    return Err("unsupported flight route".into());
                }
                air_start = Some(serde_json::from_value::<Tile>(path["start"].clone())?);
                air_path = serde_json::from_value::<Vec<Tile>>(path["checkpoints"].clone())?;
                air_path.push(serde_json::from_value(path["end"].clone())?);
                continue;
            }
            if path["motion"] != "WALK"
                || path["checkpoints"].as_array().is_none_or(|v| !v.is_empty())
            {
                return Err("unsupported route legs".into());
            }
            let lane: (Tile, Tile) = (
                serde_json::from_value(path["start"].clone())?,
                serde_json::from_value(path["end"].clone())?,
            );
            if route.replace(lane).is_some_and(|old| old != lane) {
                return Err("multiple ground lanes".into());
            }
        }
        spawns.sort_by(|a, b| a.time.total_cmp(&b.time));
        let (start, end) = route.ok_or("no ground wave")?;
        if air_start.is_some_and(|tile| tile != start) {
            return Err("unsupported separate air entrance".into());
        }
        let path = stage.waypoints(start, end)?;
        let mut suffix = vec![0.0; path.len()];
        for i in (1..path.len()).rev() {
            let dx = f64::from(path[i][1] - path[i - 1][1]);
            let dy = f64::from(path[i][0] - path[i - 1][0]);
            suffix[i - 1] = suffix[i] + (dx * dx + dy * dy).sqrt();
        }
        Ok(Self {
            scenario: (round, seed),
            seed: derive_seed(seed, &format!("n:{round}:0")),
            yak: catalog.yak,
            enemies: defs.try_into().map_err(|_| "enemy count")?,
            spawns,
            air_path,
            start,
            path,
            suffix,
            limit: wave
                .time_limit
                .ok_or("normal field requires a time limit")?,
            speed_tiles: stage.speed_tiles(),
            speed_mul: catalog.speed_mul,
            dp_init: catalog.dp[0],
            dp_rate: catalog.dp[1],
            dp_max: catalog.dp[2],
        })
    }
}

pub(crate) fn verify_protocol(protocol: &Path) -> Result<(), Error> {
    let revision = std::process::Command::new("git")
        .arg("-C")
        .arg(protocol)
        .args(["rev-parse", "HEAD"])
        .output()?;
    let actual = std::str::from_utf8(&revision.stdout)?.trim();
    if !revision.status.success() || actual != REVISION {
        return Err(format!("unsupported engine revision {actual:?}; expected {REVISION}").into());
    }
    let clean = std::process::Command::new("git")
        .arg("-C")
        .arg(protocol)
        .args(["diff", "--quiet", "HEAD", "--", "data", "server", "shared"])
        .status()?;
    if !clean.success() {
        return Err("the pinned protocol data or engine has local modifications".into());
    }
    Ok(())
}
