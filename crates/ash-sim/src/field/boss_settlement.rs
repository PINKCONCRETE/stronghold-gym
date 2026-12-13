//! Match-owned state shared by successive leader fields. Field counters use local
//! health deltas, whereas the result screen credits each callback's pool portion.
use super::Result;
use serde::{Deserialize, Serialize};
use serde_json::{Value, json};

#[derive(Debug, Deserialize, Serialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub(super) struct MatchPlayer {
    pub(super) player_id: String,
    seat: usize,
    alive: bool,
    pub(super) boss_damage: f64,
}

#[derive(Deserialize, Serialize)]
#[serde(rename_all = "camelCase", deny_unknown_fields)]
pub(super) struct FinalAssault {
    hidden_boss_id: Option<String>,
    hidden_round: Option<u32>,
    difficulty: String,
    difficulties: Vec<String>,
    solo: bool,
    single: f64,
    multi: f64,
    min_team_lp_exclusive: f64,
    layer_sum: f64,
    pub(super) players: Vec<MatchPlayer>,
}

impl FinalAssault {
    pub(super) fn validate(&self) -> Result<()> {
        if self.players.is_empty() || self.players.len() > 4 {
            return Err("invalid final assault roster".into());
        }
        for (i, player) in self.players.iter().enumerate() {
            if player.seat != i
                || player.boss_damage < 0.0
                || player.player_id.is_empty()
                || self.players[..i]
                    .iter()
                    .any(|p| p.player_id == player.player_id)
            {
                return Err("invalid player in final assault roster".into());
            }
        }
        Ok(())
    }

    pub(super) fn outcome(&self, hidden: bool, hp: f64, lp: f64) -> Result<Value> {
        let cleared = hp <= 0.0;
        let eligible = self
            .hidden_boss_id
            .as_ref()
            .is_some_and(|id| !id.is_empty())
            && self.hidden_round.is_some_and(|r| r > 0)
            && self.difficulties.contains(&self.difficulty)
            && self.layer_sum > if self.solo { self.single } else { self.multi }
            && lp > self.min_team_lp_exclusive;
        if !hidden && cleared && eligible {
            return Ok(
                json!({"phase":"hidden","round":self.hidden_round,"teamLp":lp,
                "players":self.players}),
            );
        }
        let victory = hidden || cleared;
        let mut result = json!({"phase":"result","victory":victory,
            "reason":if victory {"victory"} else {"defeat"}});
        if hidden {
            result["hiddenCleared"] = json!(cleared);
        }
        // Match.results rounds every seat before the tactical frame is scored.
        let damage: Vec<_> = self.players.iter().map(|p| p.boss_damage.round()).collect();
        let total: f64 = damage.iter().sum();
        if total >= 2f64.powi(52) || !total.is_finite() {
            return Err("personal damage exceeds the tactical outcome wire range".into());
        }
        result["seats"] = Value::Array(self.players.iter().zip(&damage).map(|(p, &d)| {
            json!({"alive":p.alive,"reached_boss":p.alive || d > 0.0,"damage":d as u64,
                "total_damage":total as u64,"rank":1+damage.iter().filter(|&&other| other>d).count()})
        }).collect());
        Ok(result)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hidden_unlock_uses_exclusive_thresholds_and_carries_the_damage_ledger() {
        let m: FinalAssault = serde_json::from_value(json!({
            "hiddenBossId":"leader","hiddenRound":15,"difficulty":"HARD","difficulties":["HARD"],
            "solo":false,"single":350,"multi":1200,"minTeamLpExclusive":1,"layerSum":1201,
            "players":[{"playerId":"p","seat":0,"alive":true,"bossDamage":2.5}]
        }))
        .unwrap();
        assert_eq!(m.outcome(false, 0., 2.).unwrap()["phase"], "hidden");
        assert_eq!(m.outcome(false, 0., 1.).unwrap()["seats"][0]["damage"], 3);
        assert_eq!(m.outcome(true, 4., 0.).unwrap()["hiddenCleared"], false);
        assert_eq!(m.outcome(true, 4., 0.).unwrap()["victory"], true);
        let mut m = m;
        m.layer_sum = 1200.;
        assert_eq!(m.outcome(false, 0., 2.).unwrap()["phase"], "result");
    }
}
