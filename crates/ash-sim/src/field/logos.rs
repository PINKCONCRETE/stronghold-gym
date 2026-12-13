use super::{Field, Result, js_round, strike::HitOrigin};
use serde_json::json;

pub(super) struct Lexicon {
    pub chance: f64,
    pub scale: f64,
    pub sluggish: f64,
    pub elem: f64,
    pub emit: u32,
}
impl Field {
    pub(super) fn lexicon(
        &mut self,
        i: usize,
        Lexicon {
            chance,
            scale,
            sluggish,
            elem,
            emit,
        }: Lexicon,
        observe: &mut impl FnMut(&str, Option<u64>, &Self) -> Result<()>,
    ) -> Result<()> {
        if chance <= 0.0 || scale <= 0.0 {
            return Ok(());
        }
        for _ in 0..emit {
            if !self.units[i].active() || self.draw() >= chance {
                continue;
            }
            let u = &self.units[i];
            let board = self.board.as_ref().ok_or("missing range buckets")?;
            let buckets = if u.extras.as_ref().unwrap()["combat"]["rangeTiles"] == true {
                &board.tile_buckets
            } else {
                &board.buckets
            };
            let mut ids = Vec::new();
            for key in &u.range {
                if let Some(row) = buckets.get(*key) {
                    for &id in row {
                        if !ids.contains(&id) {
                            ids.push(id);
                        }
                    }
                }
            }
            let mut targets = Vec::new();
            let profile = json!({"canHitFly":true});
            for id in ids {
                let j = self.lookup(id)?;
                if self.units[j].alive && self.units[j].selectable(&profile)? {
                    targets.push(j);
                }
            }
            if targets.is_empty() {
                continue;
            }
            let j = targets[(self.draw() * targets.len() as f64) as usize];
            let [x, y] = self.units[j].position;
            self.event(json!(["fx","logosLexicon",js_round(x*100.0)/100.0,js_round(y*100.0)/100.0,{"id":self.units[i].id,"target":self.units[j].id}]));
            self.units[i].read_stats()?;
            let amount = self.units[i].attack()? * scale;
            self.hit_damage(i, j, "arts", amount, HitOrigin::Precomputed, observe)?;
            if self.units[j].alive && sluggish > 0.0 {
                self.enemy_status(Some(i), j, "sluggish", sluggish, false)?;
            }
            if elem > 0.0
                && self.units[j].alive
                && self.units[j].hp > 0.0
                && self.units[j]
                    .buffs
                    .iter()
                    .any(|b| b.key == "apoptosisBurst")
            {
                return Err("Lexicon elemental HP damage during apoptosis burst".into());
            }
        }
        Ok(())
    }
}
