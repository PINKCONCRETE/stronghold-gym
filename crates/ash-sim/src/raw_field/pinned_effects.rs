//! Build the supported second-round kits from the same revision as the field.
use super::{FieldCatalog, Result};
use serde_json::{Value, json};

struct FixedKit {
    id: &'static str,
    builder: Value,
    grid: Value,
    garrisons: Value,
    skill: Value,
    talent: Value,
    traits: Value,
    variants: Value,
}

impl FixedKit {
    // Accept only the skill, module and potential checked against the upstream battle.
    fn read(
        catalog: &mut FieldCatalog,
        id: &'static str,
        skill: &str,
        slot: u32,
        trigger: &str,
        expected: Option<&str>,
    ) -> Result<Self> {
        let input = catalog.take_kit(id)?;
        let raw = &input["skill"];
        let module = &input["module"];
        if raw["skillId"] != skill
            || raw["index"] != slot
            || raw["trigger"]["rule"] != trigger
            || module["active"] != expected.is_some()
            || expected.is_some_and(|id| module["id"] != id)
        {
            return Err(format!("unverified fixed loadout {id}"));
        }
        let mut variants = serde_json::Map::new();
        let index = slot.to_string();
        for k in ["-", index.as_str()] {
            for m in std::iter::once("-").chain(expected) {
                for p in ["-", "6"] {
                    variants.insert(format!("{k}/{m}/{p}"), json!(0));
                }
            }
        }
        Ok(Self {
            id,
            builder: input["charId"].clone(),
            grid: input["rangeGrid"].clone(),
            garrisons: input["garrisonIds"].clone(),
            skill: selected_skill(raw)?,
            talent: input["talents"][0]["bb"].clone(),
            traits: input["trait"]["bb"].clone(),
            variants: Value::Object(variants),
        })
    }

    fn register(self, catalog: &mut FieldCatalog, mut spec: Value) {
        spec["grid"] = self.grid;
        spec["skillDuration"] = if spec["skillKind"] == "instant" {
            json!(0)
        } else {
            self.skill["duration"].clone()
        };
        spec["skill"] = self.skill;
        spec["profile"]["tb"] = self.traits;
        let ground = spec["profile"]["attack"] == "melee";
        let battle: Vec<_> = self
            .garrisons
            .as_array()
            .into_iter()
            .flatten()
            .filter_map(Value::as_str)
            .filter(|id| {
                catalog.garrisons.get(*id).is_some_and(|g| {
                    g["record"]["eventType"] == "IN_BATTLE" && g["record"]["effectKey"] != "NONE"
                })
            })
            .collect();
        catalog.operators.insert(self.id.into(), json!({
            "builder":self.builder,"ground":ground,"tags":[],"immune":[],
            "garrisons":self.garrisons,"battleGarrisons":battle,"specs":[spec],"variants":self.variants
        }));
    }
}

fn selected_skill(raw: &Value) -> Result<Value> {
    if raw["skillId"] == "skchr_gravel_1"
        && raw["skillType"] == "PASSIVE"
        && raw["spType"] == "ON_DEPLOY"
    {
        return Ok(
            json!({"id":raw["skillId"],"index":raw["index"],"skillType":"PASSIVE",
            "trigger":{"rule":"NEVER","grid":null},"spType":"none","initSp":raw["initSp"],
            "spCost":0,"maxCharges":1,"duration":raw["bb"]["duration"],"bb":raw["bb"]}),
        );
    }
    let sp = match raw["spType"].as_str() {
        Some("INCREASE_WITH_TIME") => "time",
        Some("INCREASE_WHEN_ATTACK") => "attack",
        other => return Err(format!("unknown pinned SP source {other:?}")),
    };
    let mut skill = raw.clone();
    skill["id"] = raw["skillId"].clone();
    skill["trigger"]["grid"] = raw["trigger"]["customRangeGrid"].clone();
    skill["spType"] = json!(sp);
    skill["maxCharges"] = raw["maxChargeTime"].clone();
    Ok(skill)
}

impl FieldCatalog {
    pub(super) fn with_pinned_effects(mut self) -> Result<Self> {
        self.install_cloud_trail()?;
        self.install_elite_lords()?;
        self.install_tinman()?;
        self.install_utage()?;
        self.install_blue_poison()?;
        self.install_aosta()?;
        self.install_kaitou()?;
        self.install_bubble()?;
        self.install_rosesa()?;
        self.install_combat_variants()?;
        self.install_melee_variants()?;
        if !self.kit_inputs.is_empty() {
            return Err("unused second-round kit inputs".into());
        }
        Ok(self)
    }

    fn take_kit(&mut self, id: &str) -> Result<Value> {
        self.kit_inputs
            .remove(id)
            .ok_or_else(|| format!("missing combat kit {id}"))
    }

    fn install_melee_variants(&mut self) -> Result<()> {
        use crate::field::gravel;
        let kit = FixedKit::read(
            self,
            "chess_char_2_18_a",
            "skchr_astesi_2",
            1,
            "DEFAULT",
            None,
        )?;
        if !kit.traits["damage_scale"].is_null() {
            return Err("unsupported Astesia fragility module".into());
        }
        let bb = &kit.skill["bb"];
        let spec = json!({
            "profile":{"sub":"artsfghter","attack":"melee","projectile":"none","dmgType":"arts",
                "canHitFly":false,"maxTargets":1,"hitAllBlocked":false,"allInRange":false,
                "groundOnly":false,"hits":1,"noHeal":false,"blockFly":false},
            "memory":{"astesiN":0,"astesiAcc":0},
            "program":[
                {"op":"on","event":"deploy","rule":{"kind":"deploy_talent","effect":"astesia_reset"}},
                {"op":"on","event":"tick","rule":{"kind":"astesia_growth",
                    "max":kit.talent["max_stack_cnt"],"interval":kit.talent["interval"],"step":kit.talent["attack_speed"]}}
            ],
            "mods":{"atkPct":bb["atk"],"defPct":bb["def"],"blockCnt":bb["block_cnt"]},
            "window":{"attack":{"hitAllBlocked":true},"targeting":{"$undefined":true}},
            "skillKind":"duration","heal":false,"hasAttack":true
        });
        kit.register(self, spec);

        let kit = FixedKit::read(
            self,
            "chess_char_2_06_a",
            "skchr_gravel_1",
            0,
            "DEFAULT",
            None,
        )?;
        if !kit.talent["def"].is_null() || kit.skill["spType"] != "none" {
            return Err("unsupported Gravel aura or skill".into());
        }
        let spec = json!({
            "profile":{"sub":"executor","attack":"melee","projectile":"none","dmgType":"phys",
                "canHitFly":false,"maxTargets":1,"hitAllBlocked":false,"allInRange":false,
                "groundOnly":false,"hits":2,"hitDmgMul":0.5,"noHeal":false,"blockFly":false},
            "program":[],"deploymentCostDelta":kit.talent["cost"],
            "skillKind":"duration","heal":false,"hasAttack":false,"activateOnDeploy":true,
            "onStart":gravel::START,"onEnd":gravel::END
        });
        kit.register(self, spec);
        Ok(())
    }

    fn install_combat_variants(&mut self) -> Result<()> {
        let kit = FixedKit::read(
            self,
            "chess_char_2_07_a",
            "skchr_liesel_2",
            1,
            "DEFAULT",
            None,
        )?;
        let spec = json!({
            "profile":{"sub":"splashcaster","attack":"ranged","dmgType":"arts","projectile":"bolt",
                "canHitFly":true,"maxTargets":1,"hitAllBlocked":false,"allInRange":false,
                "splashRadius":1.1,"splashScale":1,"splashOthersOnly":false,
                "groundOnly":false,"hits":1,"blockFly":false,"noHeal":false},
            "program":[
                {"op":"on","event":"beforeAttack","priority":0,"rule":{"kind":"liesel_blast","minimum":kit.talent["min_target_cnt"]}},
                {"op":"on","event":"hit","priority":0,"rule":{"kind":"guarded_hit","guard":"liesel","effect":{"boost":kit.talent["damage_scale"]}}}
            ],
            "captures":{"talent":kit.talent},"skillKind":"instant","heal":false,"hasAttack":false,
            "onStart":crate::field::liesel::START
        });
        kit.register(self, spec);

        // The base profession supplies only the ordinary attack, never its
        // skill, permanent stats or deployment program.
        let profile = |catalog: &Self, name: &str, sub: &str| -> Result<Value> {
            let def = catalog
                .operators
                .get(name)
                .ok_or("missing base profession")?;
            let idx = def["variants"]["-/-/6"]
                .as_u64()
                .ok_or("missing base loadout")?;
            let profile = &def["specs"][idx as usize]["profile"];
            if profile["sub"] != sub {
                return Err(format!("unexpected profession for {name}"));
            }
            Ok(profile.clone())
        };
        let kit = FixedKit::read(
            self,
            "chess_char_2_24_a",
            "skchr_bdhkgt_1",
            0,
            "DEFAULT",
            None,
        )?;
        let bb = &kit.skill["bb"];
        let spec = json!({
            "profile":profile(self,"chess_char_1_17_a","aoesniper")?,
            "program":[{"op":"on","event":"deploy","priority":0,
                "rule":{"kind":"deploy_talent","effect":"first_attack","atk":kit.talent["atk"]}}],
            "mods":{"atkPct":bb["atk"],"aspd":bb["attack_speed"]},
            "skillKind":"duration","heal":false,"hasAttack":false
        });
        kit.register(self, spec);

        let kit = FixedKit::read(
            self,
            "chess_char_2_12_a",
            "skchr_snakek_2",
            1,
            "TAKE_DAMAGE",
            None,
        )?;
        let bb = &kit.skill["bb"];
        let spec = json!({
            "profile":profile(self,"chess_char_1_06_a","protector")?,
            "program":[{"op":"stat","key":"talent:snakek_def","mods":{"defPct":kit.talent["def"]}}],
            "mods":{"defPct":bb["def"],"blockCnt":bb["block_cnt"],"hpRegenRatio":bb["hp_recovery_per_sec_by_max_hp_ratio"]},
            "skillKind":"duration","heal":false,"hasAttack":true,
            "window":{"attack":{"noAttack":true},"targeting":{"$undefined":true}}
        });
        kit.register(self, spec);

        let kit = FixedKit::read(
            self,
            "chess_char_1_11_b",
            "skchr_quercu_2",
            1,
            "DEFAULT",
            Some("uniequip_002_quercu"),
        )?;
        let base = self
            .operators
            .get("chess_char_1_11_a")
            .ok_or("missing base Quercus")?;
        let idx = base["variants"]["1/-/6"]
            .as_u64()
            .ok_or("missing Quercus S2")?;
        let mut spec = base["specs"][idx as usize].clone();
        if spec["skill"]["id"] != kit.skill["id"] || spec["profile"]["sub"] != "blessing" {
            return Err("unverified Quercus template".into());
        }
        spec["captures"]["talent"] = kit.talent.clone();
        spec["window"]["attack"]["healScale"] = kit.traits["heal_scale"].clone();
        spec["mods"] = json!({"aspd":kit.skill["bb"]["attack_speed"]});
        kit.register(self, spec);
        let kit = FixedKit::read(
            self,
            "chess_char_2_23_a",
            "skcom_atk_up[3]",
            0,
            "DEFAULT",
            None,
        )?;
        let spec = json!({
            "profile":{"sub":"longrange","attack":"ranged","dmgType":"phys","projectile":"arrow",
                "canHitFly":true,"maxTargets":1,"priority":"lowDef","hitAllBlocked":false,
                "allInRange":false,"groundOnly":false,"hits":1,"blockFly":false,"noHeal":false},
            "program":[{"op":"every","interval":0.5,"due":0,
                "rule":{"kind":"abyssal_aura","aspd":kit.talent["attack_speed"]}}],
            "mods":{"atkPct":kit.skill["bb"]["atk"]},
            "skillKind":"duration","heal":false,"hasAttack":false
        });
        kit.register(self, spec);
        Ok(())
    }

    fn install_rosesa(&mut self) -> Result<()> {
        let id = "chess_char_2_19_a";
        let mut kit = self.take_kit(id)?;
        let raw = kit["skill"].take();
        let talents = kit["talents"].take();
        let grid = kit["rangeGrid"].take();
        let gids = kit["garrisonIds"].take();
        let module = kit["module"].take();
        let stats = kit["stats"].take();
        if raw["skillId"] != "skchr_rosesa_2"
            || raw["index"] != 1
            || raw["trigger"]["rule"] != "DEFAULT"
            || module["active"] != false
        {
            return Err("unverified Rosesa loadout".into());
        }
        let skill = selected_skill(&raw)?;
        let t = &talents[0]["bb"];
        let bb = &raw["bb"];
        let bat = stats["bat"]
            .as_f64()
            .filter(|v| *v > 0.)
            .ok_or("missing Rosesa base interval")?;
        let delta = bb["base_attack_time"]
            .as_f64()
            .ok_or("missing Rosesa interval change")?;
        let profile = json!({"sub":"ringhealer","attack":"ranged","projectile":"orb","dmgType":"heal",
            "canHitFly":false,"maxTargets":1,"hitAllBlocked":false,"allInRange":false,"groundOnly":false,
            "hits":1,"noHeal":false,"blockFly":false,"heal":{"mode":"multi","count":3}});
        let program = json!([
            {"op":"stat","key":"rosesa:t1","mods":{"atkPct":t["atk"]}},
            {"op":"every","interval":0.2,"due":0.2,"rule":{"kind":"herbalist","multiplier":t["heal_scale"]}},
            {"op":"on","event":"hit","priority":-5,"rule":{"kind":"salt_ward","scale":bb["attack@damage_scale"],
                "duration":bb["attack@final_duration"],"interval":bb["attack@interval"]}}]);
        let spec = json!({"grid":grid,"profile":profile,"program":program,"skill":skill,
            "skillKind":"duration","skillDuration":raw["duration"],"heal":true,"hasAttack":false,
            "mods":{"batPct":(delta/bat).max(-0.9)},"onStart":crate::field::rosesa::START,
            "targeting":false,"changesRange":false});
        self.operators.insert(
            id.into(),
            json!({"builder":"chess_char_4_08_a","ground":false,
            "tags":[],"immune":[],"battleGarrisons":gids,"garrisons":gids,"specs":[spec],
            "variants":{"-/-/-":0,"-/-/6":0,"1/-/-":0,"1/-/6":0}}),
        );
        Ok(())
    }

    fn install_bubble(&mut self) -> Result<()> {
        use crate::field::bubble::{END, SPIKE, START};
        let id = "chess_char_2_03_a";
        let mut kit = self.take_kit(id)?;
        let raw = kit["skill"].take();
        let talents = kit["talents"].take();
        let grid = kit["rangeGrid"].take();
        let gids = kit["garrisonIds"].take();
        let traits = kit["trait"].take();
        if raw["skillId"] != "skchr_bubble_2"
            || raw["index"] != 1
            || raw["trigger"]["rule"] != "TAKE_DAMAGE"
            || !traits["bb"]["def"].is_null()
        {
            return Err("unverified Bubble loadout".into());
        }
        let skill = selected_skill(&raw)?;
        let t = &talents[0]["bb"];
        let bb = &raw["bb"];
        let profile = json!({"sub":"protector","attack":"melee","projectile":"none","dmgType":"phys",
            "canHitFly":false,"maxTargets":1,"hitAllBlocked":false,"allInRange":false,"groundOnly":false,
            "hits":1,"noHeal":false,"blockFly":false});
        let program =
            json!([{"op":"observe_injury","key":"bubble:spikeObserver","callback":SPIKE}]);
        let spec = json!({"grid":grid,"profile":profile,"program":program,"skill":skill,"captures":{"talent":t},
            "skillKind":"duration","skillDuration":raw["duration"],"heal":false,"hasAttack":true,
            "mods":{"defPct":bb["def"],"taunt":bb["taunt_level"]},"onStart":START,"onEnd":END,
            "window":{"attack":{"noAttack":true}},"targeting":false,"changesRange":false});
        self.operators.insert(
            id.into(),
            json!({"builder":"chess_char_2_08_a","ground":true,
            "tags":[],"immune":[],"battleGarrisons":gids,"garrisons":gids,"specs":[spec],
            "variants":{"-/-/-":0,"-/-/6":0,"1/-/-":0,"1/-/6":0}}),
        );
        Ok(())
    }

    fn install_aosta(&mut self) -> Result<()> {
        let id = "chess_char_2_08_a";
        let mut kit = self.take_kit(id)?;
        let raw = kit["skill"].take();
        let talents = kit["talents"].take();
        let grid = kit["rangeGrid"].take();
        let gids = kit["garrisonIds"].take();
        let traits = kit["trait"].take();
        let stats = kit["stats"].take();
        if raw["skillId"] != "skchr_aosta_2"
            || raw["index"] != 1
            || raw["trigger"]["rule"] != "DEFAULT"
            || !traits["rangeGrid"].is_array()
        {
            return Err("unverified Aosta loadout".into());
        }
        let skill = selected_skill(&raw)?;
        let t = &talents[0]["bb"];
        let bb = &raw["bb"];
        let bat = stats["bat"]
            .as_f64()
            .filter(|v| *v > 0.)
            .ok_or("missing Aosta base interval")?;
        let delta = bb["base_attack_time"]
            .as_f64()
            .ok_or("missing Aosta interval change")?;
        let profile = json!({"sub":"reaperrange","attack":"ranged","projectile":"arrow","dmgType":"phys",
            "canHitFly":true,"maxTargets":1,"hitAllBlocked":false,"allInRange":true,"groundOnly":false,
            "hits":1,"noHeal":false,"blockFly":false,"frontGrid":traits["rangeGrid"],"frontScale":traits["bb"]["atk_scale"],
            "dmgMul":{"$callback":crate::field::tier_one::AOSTA_FRONT}});
        let program = json!([{"op":"on","event":"hit","priority":0,"rule":{"kind":"guarded_hit","guard":"source",
            "effect":{"name":"bleed","duration":t["duration"],"scale":t["atk_scale"]}}}]);
        let spec = json!({"grid":grid,"profile":profile,"program":program,"skill":skill,"captures":{"talent":t},
            "skillKind":"duration","skillDuration":raw["duration"],"heal":false,"hasAttack":true,
            "mods":{"atkPct":bb["atk"],"batPct":(delta/bat).max(-0.9)},
            "window":{"attack":{"onHit":{"$callback":crate::field::tier_one::AOSTA_HIT}}},
            "targeting":false,"changesRange":false});
        self.operators.insert(
            id.into(),
            json!({"builder":"char_346_aosta","ground":false,
            "tags":[],"immune":[],"battleGarrisons":[],"garrisons":gids,"specs":[spec],
            "variants":{"-/-/-":0,"-/-/6":0,"1/-/-":0,"1/-/6":0}}),
        );
        Ok(())
    }

    fn install_kaitou(&mut self) -> Result<()> {
        let id = "chess_char_2_01_a";
        let mut kit = self.take_kit(id)?;
        let raw = kit["skill"].take();
        let talents = kit["talents"].take();
        let grid = kit["rangeGrid"].take();
        let gids = kit["garrisonIds"].take();
        let traits = kit["trait"].take();
        if raw["skillId"] != "skchr_kaitou_2"
            || raw["index"] != 1
            || raw["trigger"]["rule"] != "DEFAULT"
            || !raw["bb"]["attack@ep_damage_ratio"].is_null()
            || !traits["bb"]["damage_scale"].is_null()
        {
            return Err("unverified Kaitou loadout".into());
        }
        let skill = selected_skill(&raw)?;
        let t = &talents[0]["bb"];
        let profile = json!({"sub":"primcaster","attack":"ranged","projectile":"bolt","dmgType":"arts",
            "canHitFly":true,"maxTargets":1,"hitAllBlocked":false,"allInRange":false,"groundOnly":false,
            "hits":1,"noHeal":false,"blockFly":false});
        let mut program = Vec::new();
        for event in ["tick", "battleStart", "deploy"] {
            program.push(json!({"op":"on","event":event,"priority":0,"rule":{
                "kind":"conditional_stat","key":"kaitou:warn","condition":"apoptosis_in_range",
                "mods":{"atkPct":t["atk"]},"gate":null,"flags":null}}));
        }
        program.push(json!({"op":"on","event":"hit","priority":0,"rule":{"kind":"guarded_hit","guard":"source",
            "effect":{"name":"apoptosis_bonus","scale":raw["bb"]["attack@extra_ep_damage_scale"]}}}));
        let spec = json!({"grid":grid,"profile":profile,"program":program,"skill":skill,
            "captures":{"targeting":{"maxTargets":2}},"mods":{"aspd":raw["bb"]["attack_speed"]},
            "skillKind":"duration","skillDuration":raw["duration"],"heal":false,"hasAttack":false,
            "targeting":true,"changesRange":false});
        self.operators.insert(
            id.into(),
            json!({"builder":"char_499_kaitou","ground":false,
            "tags":[],"immune":[],"battleGarrisons":[],"garrisons":gids,"specs":[spec],
            "variants":{"-/-/-":0,"-/-/6":0,"1/-/-":0,"1/-/6":0}}),
        );
        Ok(())
    }

    fn install_blue_poison(&mut self) -> Result<()> {
        let id = "chess_char_2_02_a";
        let mut kit = self.take_kit(id)?;
        let raw = kit["skill"].take();
        let talents = kit["talents"].take();
        let grid = kit["rangeGrid"].take();
        let gids = kit["garrisonIds"].take();
        let module = kit["module"].take();
        if raw["skillId"] != "skchr_bluep_1"
            || raw["index"] != 0
            || raw["spType"] != "INCREASE_WHEN_ATTACK"
            || raw["skillType"] != "AUTO"
            || module["active"] != false
            || raw["trigger"]["rule"] != "DEFAULT"
        {
            return Err("unverified Blue Poison loadout".into());
        }
        let skill = selected_skill(&raw)?;
        let t = &talents[0]["bb"];
        let profile = json!({"sub":"fastshot","attack":"ranged","projectile":"arrow","dmgType":"phys",
            "canHitFly":true,"maxTargets":1,"hitAllBlocked":false,"allInRange":false,"groundOnly":false,
            "hits":1,"noHeal":false,"blockFly":false,"priority":"fly","flyScale":1,
            "dmgMul":{"$callback":crate::field::tier_one::FASTSHOT}});
        let program = json!([{"op":"on","event":"hit","priority":0,"rule":{"kind":"guarded_hit","guard":"source",
            "effect":{"name":"poison","duration":t["duration"],"damage":t["poison_damage"]}}}]);
        // The default S1 adds a second target to one shot. Poison belongs
        // to the talent and is not tied to the lifetime of this attack window.
        let window =
            json!({"targeting":{"maxTargets":2},"attack":{"atkScale":raw["bb"]["atk_scale"]}});
        let spec = json!({"grid":grid,"profile":profile,"program":program,"skill":skill,"captures":window,
            "skillKind":"instant","skillDuration":0,"heal":false,"hasAttack":true,
            "window":window,
            "targeting":true,"changesRange":false});
        self.operators.insert(
            id.into(),
            json!({"builder":"char_129_bluep","ground":false,
            "tags":[],"immune":[],"battleGarrisons":gids,"garrisons":gids,"specs":[spec],
            "variants":{"-/-/-":0,"-/-/6":0,"0/-/-":0,"0/-/6":0}}),
        );
        Ok(())
    }

    fn install_utage(&mut self) -> Result<()> {
        let id = "chess_char_2_16_a";
        let mut kit = self.take_kit(id)?;
        let raw = kit["skill"].take();
        let talents = kit["talents"].take();
        let traits = kit["trait"].take();
        let grid = kit["rangeGrid"].take();
        let gids = kit["garrisonIds"].take();
        let t = &talents[0]["bb"];
        let bb = &raw["bb"];
        if raw["skillId"] != "skchr_utage_2"
            || raw["index"] != 1
            || raw["spType"] != "ON_DEPLOY"
            || raw["skillType"] != "PASSIVE"
            || !t["damage_resistance"].is_null()
            || !t["min_hp_ratio"].as_f64().is_some_and(|r| r < 1.)
        {
            return Err("unverified Utage loadout".into());
        }
        let skill = json!({"id":raw["skillId"],"index":1,"spType":"none","spCost":0,"initSp":raw["initSp"],
            "skillType":raw["skillType"],"trigger":{"rule":"NEVER","grid":null},"bb":bb,"maxCharges":1});
        let profile = json!({"sub":"musha","attack":"melee","projectile":"none","dmgType":"phys",
            "canHitFly":false,"maxTargets":1,"hitAllBlocked":false,"allInRange":false,"groundOnly":false,
            "hits":1,"noHeal":true,"blockFly":false,"tb":traits["bb"]});
        let program = json!([
            {"op":"on","event":"damageOutput","priority":-10,"rule":{"kind":"musha_recovery","amount":traits["bb"]["value"]}},
            {"op":"on","event":"hit","priority":0,"rule":{"kind":"guarded_hit","guard":"source","effect":{"name":"breach"}}},
            {"op":"on","event":"tick","priority":0,"rule":{"kind":"serious_mode","max":t["min_attack_speed"],"threshold":t["min_hp_ratio"]}}]);
        let spec = json!({"grid":grid,"profile":profile,"program":program,"skill":skill,
            "skillKind":"duration","skillDuration":bb["duration"],"heal":false,"hasAttack":false,
            "mods":{"atkPct":bb["atk"]},"activateOnDeploy":true,"onStart":crate::field::musha::START,
            "targeting":false,"changesRange":false});
        self.operators.insert(
            id.into(),
            json!({"builder":"chess_char_1_18_a","ground":true,
            "tags":[],"immune":[],"battleGarrisons":[],"garrisons":gids,"specs":[spec],
            "variants":{"-/-/-":0,"-/-/6":0,"1/-/-":0,"1/-/6":0}}),
        );
        Ok(())
    }

    fn install_tinman(&mut self) -> Result<()> {
        let id = "chess_char_2_15_a";
        let mut kit = self.take_kit(id)?;
        let raw = kit["skill"].take();
        let talents = kit["talents"].take();
        let module = kit["module"].take();
        let grid = kit["rangeGrid"].take();
        let gids = kit["garrisonIds"].take();
        // Only the base kit. Elite Wither and the active SP module both
        // change zone semantics and cannot use this registration.
        if raw["skillId"] != "skchr_tinman_2"
            || raw["index"] != 1
            || raw["trigger"]["rule"] != "DEFAULT"
            || raw["maxChargeTime"] != 1
            || module["active"] != false
            || !talents[1]["bb"]["skill@damage_scale"].is_null()
        {
            return Err("unverified Tin Man kit".into());
        }
        let skill = selected_skill(&raw)?;
        let profile = json!({"sub":"alchemist","attack":"ranged","projectile":"arrow","dmgType":"phys",
            "canHitFly":true,"maxTargets":1,"hitAllBlocked":false,"allInRange":false,"groundOnly":false,
            "hits":1,"noHeal":false,"blockFly":false});
        let spec = json!({"grid":grid,"profile":profile,"program":[],"skill":skill,"captures":{},
            "skillKind":"instant","skillDuration":0,"heal":false,"hasAttack":false,
            "targeting":false,"changesRange":false,"onStart":crate::field::tinman::START});
        self.operators.insert(
            id.into(),
            json!({"builder":"chess_char_2_19_a","ground":false,
            "tags":[],"immune":[],"battleGarrisons":[],"garrisons":gids,"specs":[spec],
            "variants":{"-/-/-":0,"-/-/6":0,"1/-/-":0,"1/-/6":0}}),
        );
        Ok(())
    }

    fn install_elite_lords(&mut self) -> Result<()> {
        for (id, base) in [
            ("chess_char_1_13_b", "chess_char_1_13_a"),
            ("chess_char_1_18_b", "chess_char_1_18_a"),
        ] {
            let kit = self.take_kit(id)?;
            let skill = &kit["skill"];
            let gids = &kit["garrisonIds"];
            let talents = &kit["talents"];
            let traits = &kit["trait"];
            let module = &kit["module"];
            let original = self.operators.get(base).ok_or("missing base lord kit")?;
            let index = original["variants"]["1/-/6"]
                .as_u64()
                .ok_or("missing base lord loadout")?;
            let mut spec = original["specs"][index as usize].clone();
            let mut variants = serde_json::Map::new();
            let module_id = module["id"].as_str().ok_or("missing lord module ID")?;
            if skill["skillId"] != spec["skill"]["id"]
                || skill["index"] != 1
                || skill["trigger"]["rule"] != "DEFAULT"
                || !skill["rangeGrid"].is_null()
                || module["type"] != "LOR-X"
                || module["active"] != true
                || !spec["program"].as_array().is_some_and(Vec::is_empty)
            {
                return Err(format!("unverified elite lord loadout {id}"));
            }
            for slot in ["-", "1"] {
                for m in ["-", module_id] {
                    for potential in ["-", "6"] {
                        variants.insert(format!("{slot}/{m}/{potential}"), json!(0));
                    }
                }
            }
            let talent = &talents[0]["bb"];
            let scale = traits["bb"]["atk_scale_m"]
                .as_f64()
                .ok_or("missing lord module scale")?;
            spec["skill"] = selected_skill(&skill)?;
            spec["skillDuration"] = skill["duration"].clone();
            spec["captures"]["talent"] = talent.clone();
            spec["profile"]["tb"] = traits["bb"].clone();
            spec["profile"]["rangedScale"] = traits["bb"]["atk_scale"].clone();
            match skill["skillId"].as_str() {
                Some("skchr_whitew_2") => {
                    spec["profile"]["onHitStatus"]["duration"] = talent["duration"].clone();
                    spec["mods"] = json!({"atkPct":skill["bb"]["atk"]});
                    spec["program"] = json!([{"op":"on","event":"damageCalculate","priority":0,"rule":{"kind":"lord_arts","scale":scale}}]);
                }
                Some("skchr_frostl_2") => {
                    let stats = &kit["stats"];
                    let bat = stats["bat"]
                        .as_f64()
                        .filter(|v| *v > 0.)
                        .ok_or("missing Frostleaf base interval")?;
                    let extra = talent["base_attack_time"]
                        .as_f64()
                        .ok_or("missing Frostleaf interval change")?;
                    spec["grid"] = talents[0]["rangeGrid"].clone();
                    spec["mods"] = json!({"aspd":skill["bb"]["attack_speed"]});
                    spec["program"] = json!([
                        {"op":"stat","key":"frostl:bat","mods":{"batPct":(extra/bat).max(-0.9)}},
                        {"op":"on","event":"hit","priority":0,"rule":{"kind":"guarded_hit","guard":"source",
                         "effect":{"name":"frostleaf_arts","scale":scale}}}]);
                }
                _ => return Err(format!("unexpected elite lord skill {id}")),
            }
            self.operators.insert(id.into(),json!({"builder":original["builder"],"ground":true,
                "tags":[],"immune":[],"battleGarrisons":[],"garrisons":gids,"specs":[spec],"variants":variants}));
        }
        Ok(())
    }

    fn install_cloud_trail(&mut self) -> Result<()> {
        use crate::field::skywalker::{END, HIT, START};
        let id = "chess_char_2_11_a";
        let mut kit = self.take_kit(id)?;
        let skill = kit["skill"].take();
        let grid = kit["rangeGrid"].take();
        let talents = kit["talents"].take();
        let gids = kit["garrisonIds"].take();
        if skill["skillId"] != "skchr_ctrail_2"
            || skill["index"] != 1
            || skill["trigger"]["rule"] != "ACTIVE_RANGE"
            || skill["spType"] != "INCREASE_WITH_TIME"
            || skill["maxChargeTime"] != 1
            || skill["skillType"] != "MANUAL"
        {
            return Err("unverified Cloud Trail loadout".into());
        }
        let talent = &talents[0]["bb"];
        let bb = &skill["bb"];
        let mut program = Vec::new();
        for event in ["tick", "battleStart", "deploy"] {
            program.push(json!({"op":"on","event":event,"priority":0,"rule":{
                "kind":"conditional_stat","key":"ctrail:ground","condition":"grounded",
                "mods":{"defPct":talent["def"]},"gate":null,"flags":null}}));
        }
        program.push(json!({"op":"on","event":"hit","priority":0,"rule":{
            "kind":"guarded_hit","guard":"source","effect":{"name":"air_attack","scale":talent["atk_scale"]}}}));
        // The kit removes the profession's permanent blockFly before deployment.
        let profile = json!({"sub":"skywalker","attack":"melee","projectile":"none","dmgType":"phys",
            "canHitFly":true,"maxTargets":1,"hitAllBlocked":false,"allInRange":false,"groundOnly":false,
            "hits":1,"noHeal":false,"blockFly":false});
        let selected = selected_skill(&skill)?;
        let spec = json!({"grid":grid,"profile":profile,"program":program,"skill":selected,
            "skillKind":"duration","skillDuration":skill["duration"],"heal":false,"hasAttack":true,
            "mods":{"atkPct":bb["atk"]},"flags":{"liftoff":true,"blockFly":true},
            "targeting":true,"changesRange":true,"onStart":START,"onEnd":END,
            "window":{"targeting":{"rangeGrid":skill["rangeGrid"],"maxTargets":bb["attack@max_target"]},
                      "attack":{"onHit":{"$callback":HIT}}}});
        self.operators.insert(
            id.into(),
            json!({"builder":"char_4165_ctrail","ground":true,"immune":[],
            "tags":[],"battleGarrisons":gids,"garrisons":gids,"specs":[spec],
            "variants":{"-/-/-":0,"-/-/6":0,"1/-/-":0,"1/-/6":0}}),
        );
        Ok(())
    }
}
