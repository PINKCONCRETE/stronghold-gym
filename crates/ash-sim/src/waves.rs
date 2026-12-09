//! Solo normal-wave draws from server/match/waves.js. The setup stream and
//! round schedule stream are independent of the field's combat stream.
use crate::{
    data::Error,
    rng::{Rng, derive_seed},
};
use serde_json::Value;

fn list(value: &Value) -> Result<&Vec<Value>, Error> {
    value.as_array().ok_or_else(|| "expected array".into())
}
fn id(value: &Value) -> Result<&str, Error> {
    value.as_str().ok_or_else(|| "missing id".into())
}

pub struct Draw<'a> {
    pub stage: &'a str,
    pub normal: &'a str,
    pub elite: &'a str,
    pub flying: bool,
}

pub fn draw<'a>(
    seed: u32,
    round: usize,
    mode: &'a Value,
    stages: &Value,
    factions: &'a Value,
    enemies: &Value,
) -> Result<Draw<'a>, Error> {
    let mut setup = Rng::new(seed);
    let stages: Vec<_> = list(&mode["stages"])?
        .iter()
        .filter_map(|key| {
            let key = key.as_str()?;
            let weight = stages[key]["weight"].as_f64()?;
            (stages[key]["active"] != false && weight > 0.0).then_some((key, weight))
        })
        .collect();
    let stage = setup
        .weighted(&stages, |row| row.1)
        .ok_or("empty stage pool")?
        .0;
    let types = &factions["types"];
    let mut random_types: Vec<_> = types
        .as_object()
        .ok_or("missing faction types")?
        .values()
        .filter(|t| t["involveRandom"] == true)
        .map(|t| id(&t["type"]))
        .collect::<Result<_, _>>()?;
    random_types.sort_unstable();
    setup.shuffle(&mut random_types);
    let generation = &factions["generation"];
    let chosen = generation["specialEnemyNumSingle"]
        .as_u64()
        .ok_or("missing solo type count")? as usize;
    // Each nonempty boss pool consumes one weighted draw. Its selected ID affects
    // boss fields only. The normal-field schedule depends on the advanced state.
    for pool in ["bossWeights", "hiddenBossWeights"] {
        if mode[pool]
            .as_object()
            .is_some_and(|m| m.values().any(|v| v.as_f64().unwrap_or(0.0) > 0.0))
            && (pool == "bossWeights" || mode["hiddenRound"].as_u64().unwrap_or(0) > 0)
        {
            setup.next_u32();
        }
    }
    let mut schedule = Rng::new(derive_seed(setup.state(), "waves:schedule"));
    let max = generation["maxLevelCnt"]
        .as_u64()
        .ok_or("missing round count")? as usize;
    let mut slots = Vec::new();
    for key in random_types.into_iter().take(chosen) {
        let row = &types[key];
        let count = row["countSingle"]
            .as_u64()
            .filter(|n| *n > 0)
            .or(row["count"].as_u64())
            .ok_or("missing slot count")?;
        slots.extend(std::iter::repeat_n(key, count as usize));
    }
    slots.resize(max, id(&generation["fillType"])?);
    schedule.shuffle(&mut slots);
    let entries = factions["entries"]
        .as_object()
        .ok_or("missing faction entries")?;
    let inactive = list(&mode["inactiveEnemyKeys"])?;
    let mut pick = None;
    for (i, ty) in slots.into_iter().take(round).enumerate() {
        let half = (i + 1)
            <= generation["firstHalfMaxRound"]
                .as_u64()
                .ok_or("missing half")? as usize;
        let eligible = |ty: &str| {
            let mut values: Vec<_> = entries
                .values()
                .filter(|e| {
                    e["type"] == ty
                        && e["weight"].as_f64().unwrap_or(1.0) > 0.0
                        && e["firstHalf"] == half
                        && e["key"] != "enemy_9012_acloon"
                        && !inactive.contains(&e["key"])
                        && e["key"].as_str().is_some_and(|k| !enemies[k].is_null())
                })
                .collect();
            values.sort_by_key(|e| e["key"].as_str());
            values
        };
        let mut values = eligible(ty);
        if values.is_empty() {
            values = eligible("SPECIAL");
        }
        let entry = *schedule
            .weighted(&values, |v| v["weight"].as_f64().unwrap_or(1.0))
            .or(values.first())
            .ok_or("empty faction pool")?;
        let mut attach = |name: &str| -> Result<&str, Error> {
            let ids: Vec<_> = list(&entry[name])?
                .iter()
                .filter_map(|v| v.as_str().or(v["key"].as_str()))
                .filter(|k| *k != "enemy_9012_acloon" && !enemies[*k].is_null())
                .collect();
            Ok(schedule.pick(&ids).copied().unwrap_or(""))
        };
        let flying = entry["fly"].as_bool().unwrap_or_else(|| {
            entry["key"]
                .as_str()
                .is_some_and(|k| enemies[k]["isFlyEnemy"] == true)
        });
        pick = Some((attach("N")?, attach("E")?, flying));
    }
    let (normal, elite, flying) = pick.ok_or("no round pick")?;
    Ok(Draw {
        stage,
        normal,
        elite,
        flying,
    })
}
