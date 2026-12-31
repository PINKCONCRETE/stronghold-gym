//! _createAllyFromInput, Unit initialization and declarative operator skills.
//! Construct fresh counters, identities, buffs and skill clocks for each battle.
use super::{FieldCatalog, Result, has_values, list};
use crate::field::caledo;
use serde_json::{Map, Value, json};

#[derive(Default)]
pub(super) struct Roster {
    pub units: Vec<Value>,
    pub ids: Vec<usize>,
    pub pieces: Map<String, Value>,
    pub buff_seq: usize,
    abyssal: Vec<usize>,
    callbacks: Vec<(String, Value)>,
    pub timers: Vec<Value>,
}

fn skill_state(id: usize, spec: &Value) -> Value {
    let skill = &spec["skill"];
    let never = json!({"$number":"-Infinity"});
    let window = &spec["window"];
    let targeting = spec["targeting"] == true;
    let mut state = json!({
        "id":skill["id"],"kind":spec["skillKind"],"spType":skill["spType"],"rule":skill["trigger"]["rule"],
        "noSkill":false,"active":false,"pending":false,"sp":0,"charges":0,"maxCharges":skill["maxCharges"],
        "baseSpCost":skill["spCost"],"_spCostMul":1,"timeLeft":0,"duration":spec["skillDuration"],
        "ammoLeft":0,"ammoMax":0,"ammo":0,"opReadyAt":never,"nextCastAt":never,"lastStart":never,
        "manual":skill["skillType"]=="MANUAL","triggerAllies":false,"healSkill":spec["heal"],"triggerRanges":[],
        "bb":skill["bb"],"_trigKeys":null,"_trigSet":null,"activations":0,"initSp":skill["initSp"],
        "triggerEnemies":false,"triggerHpAtMost":1,"triggerGrid":skill["trigger"]["grid"],
        "attackTriggerRanges":{"$set":[]},"_buffKey":format!("skill:{id}"),"hasAttack":spec["hasAttack"],
        "onHit":spec["onHit"],"onAttack":null,"onTick":spec["onTick"],
        "endRules":{"onEnd":spec["onEnd"],"baseProfile":spec["profile"],"changesRange":spec["changesRange"]==true,"grid":spec["grid"],"extraKeys":[]},
        "startRules":{"onStart":spec["onStart"],"params":spec["params"],"mods":spec["mods"],"flags":spec["flags"],"targeting":targeting},
        "skillAnimUntil":null,"activateOnDeploy":spec["activateOnDeploy"]==true
    });
    // The format-5 exporter omits a targeting-only DEFAULT cast's window.
    if !window.is_null() && (spec["hasAttack"] == true || skill["trigger"]["rule"] != "DEFAULT") {
        state["startRules"]["window"] = window.clone();
    }
    state
}

pub(super) fn stat_talent(key: &str, mods: Value, seq: usize) -> Value {
    json!({"key":key,"details":{"maxStacks":1,"refresh":"replace","injury":null,"observeInjury":null,
        "damageReduction":null,"reductionGroup":null,"tags":["talent"],"shield":0,"shieldHits":0,
        "keepEmptyShield":false,"injuryPriority":0,"shieldType":null,"persist":true},
        "data":{},"source":null,"duration":null,"timeLeft":null,"mods":mods,"flags":null,"stacks":1,
        "seq":seq,"visible":false,"status":null,"interval":0,"acc":0,"onTick":null,"onExpire":null,"onRemove":null})
}

impl Roster {
    fn on(&mut self, event: &str, id: usize, priority: i32, rule: Value) {
        let mut h = json!({"owner":id,"once":false,"rule":rule});
        if priority != 0 {
            h["priority"] = json!(priority);
        }
        self.callbacks.push((event.into(), h));
    }
    pub(super) fn take_registrations(&mut self, domain: Value) -> Value {
        // Resolve the aura after the last holder has been registered. A
        // later seat or a duplicate can be a recipient at any deployment.
        for t in &mut self.timers {
            if t["rule"]["kind"] == "abyssal_aura" {
                t["members"] = json!(self.abyssal);
            }
        }
        let mut result = json!({});
        for (event, h) in self.callbacks.drain(..) {
            if result[&event].is_null() {
                result[&event] = json!([]);
            }
            result[&event].as_array_mut().unwrap().push(h);
        }
        let Value::Object(domain) = domain else {
            unreachable!()
        };
        for (name, list) in domain {
            if result[&name].is_null() {
                result[&name] = list;
                continue;
            }
            let Value::Array(rows) = list else {
                unreachable!()
            };
            result[&name].as_array_mut().unwrap().extend(rows);
        }
        for list in result.as_object_mut().unwrap().values_mut() {
            list.as_array_mut()
                .unwrap()
                .sort_by_key(|h| -h["priority"].as_i64().unwrap_or(0));
        }
        result
    }
    fn funnel(&mut self, id: usize, spec: &Value, kjera: bool) -> Value {
        let deploy = |description: Value| json!({"kind":"deploy_filter","filter":"owner","descriptor":description});
        self.on("deploy",id,0,deploy(json!({"symbol":"b1f654dd1f6d8b7ee0ffbd3cf3a21562c212fd3b8f47cea024b1b0e3f49e442f"})));
        let state = json!({"funnelTarget":null,"funnelScale":spec["profile"]["funnel"]["init"].as_f64().unwrap_or(0.2)});
        if !kjera {
            return state;
        }
        let mut talent = spec["talent"].clone();
        talent["symbol"] =
            json!("ef9c3ab01b7437a67fd341c09a1856c5c8d591412d3b2504a7e4d307eb49a2b0");
        self.on("deploy", id, 0, deploy(talent));
        self.on(
            "beforeAttack",
            id,
            -100,
            json!({"kind":"combat_guard","guard":"funnel_target"}),
        );
        self.on("damaged",id,0,json!({"kind":"damage_filter","filter":"requires_attack","symbol":"a724fb7a879ebd69f181d01d4fe1f1e7b6badea45cfad353c7ee13ff54177403"}));
        state
    }
    fn run_program(&mut self, id: usize, spec: &Value, buffs: &mut Vec<Value>) -> Result<()> {
        for instruction in list(spec, "program")? {
            let mut rule = instruction["rule"].clone();
            if let Some(prefix) = rule["key"]["ownerKey"].as_str() {
                rule["key"] = json!(format!("{prefix}{id}"));
            }
            match instruction["op"].as_str() {
                Some("observe_injury")=>{
                    self.buff_seq+=1;
                    let mut b=stat_talent(instruction["key"].as_str().ok_or("missing observer name")?,Value::Null,self.buff_seq);
                    b["details"]["tags"]=json!([]);
                    b["details"]["observeInjury"]=json!({"$callback":instruction["callback"]});
                    buffs.push(b);
                }
                Some("stat") => {
                    self.buff_seq += 1;
                    buffs.push(stat_talent(instruction["key"].as_str().ok_or("invalid talent buff key")?,
                        instruction["mods"].clone(), self.buff_seq));
                }
                Some("minos") => {
                    let source = json!([id, instruction["scale"]]);
                    if let Some((_, hook)) = self.callbacks.iter_mut().find(|(e,h)| e == "hit" && h["rule"]["kind"] == "minos_peak") {
                        hook["rule"]["sources"].as_array_mut().unwrap().push(source);
                    } else {
                        self.callbacks.push(("hit".into(), json!({"owner":null,"once":false,"rule":{"kind":"minos_peak","sources":[source]}})));
                    }
                }
                Some("on")=>self.on(instruction["event"].as_str().ok_or("invalid event")?,id,
                    instruction["priority"].as_i64().unwrap_or(0) as i32,rule),
                Some("every")=>self.timers.push(json!({"seq":self.timers.len()+1,"owner":id,
                    "interval":instruction["interval"],"due":instruction["due"],"count":0,"members":instruction["members"],
                    "cancelled":false,"rule":rule})),
                other=>return Err(format!("unsupported operator registration {other:?}")),
            }
        }
        Ok(())
    }
    /// 凛御银灰. Bind the selected skill, deployment/death talents, and the ticking Kjerag aura.
    fn silverash(&mut self, id: usize, spec: &Value, skill: &mut Value) -> Value {
        let t = &spec["talent"];
        let unknown = |symbol: &str| json!({"kind":"unknown","symbol":symbol});
        let deployment = |descriptor: Value| json!({"kind":"deploy_filter","filter":"operator","descriptor":descriptor});
        self.on(
            "battleStart",
            id,
            0,
            unknown("4cb1b914b9da7324e28cff2de0e174ddf56aa0a6f6a6a3a4ca067b01dd19eab7"),
        );
        self.on("deploy",id,0,deployment(json!({"symbol":"7c87376fc448e01fc21eab8c90b2a198388127fd0f62e32993e9c0a64c078c1d","sp":t["sp"],"atk":t["atk"]})));
        self.on(
            "death",
            id,
            0,
            json!({"kind":"redeploy_talent","mul":t["mul"]}),
        );
        let iv = &t["interval"];
        self.timers.push(json!({"seq":self.timers.len()+1,"owner":id,"interval":iv,"due":iv,"count":0,"members":null,
            "cancelled":false,"rule":{"kind":"faction_aura","key":"svash2:snow","bond":"kjeragShip","nation":"kjerag",
                "after":t["after"],"duration":t["duration"],"mods":{"defFlat":t["def"],"hpRegenRatio":t["regen"]}}}));
        self.on(
            "beforeStatus",
            id,
            0,
            unknown("f1b10265eb51391a9e6508d90859f4c74e0e9f0317f259f8f20d1391214310ec"),
        );
        if skill["id"] == "skchr_svash2_3" {
            skill["triggerRanges"] = json!([{"$callback":"5142372a68f9746a6ba408784d77b7b8b133001553216f21c099b4e5609055d3"}]);
            self.on(
                "beforeAttack",
                id,
                10,
                json!({"kind":"combat_guard","guard":"counsellor_line"}),
            );
        }
        self.on("deploy",id,0,deployment(json!({"symbol":"9bcbfd0cbc6954d79e24a09236be86626cbe1d37b33bd3d54b8b05ae3a7c3c00"})));
        json!({"eyeCost":spec["eyeCost"]})
    }
    pub fn register(
        &mut self,
        catalog: &FieldCatalog,
        body: &Value,
        piece: &Value,
    ) -> Result<Value> {
        let key = piece["chessId"].as_str().unwrap_or("");
        let uid = &piece["uid"];
        let definition = if piece["kind"].as_str().unwrap_or("chess") == "chess" {
            catalog.operators.get(key)
        } else {
            None
        }
        .ok_or_else(|| {
            format!(
                "raw {} construction for {} (uid {})",
                piece["kind"].as_str().unwrap_or("chess"),
                piece
                    .get("chessId")
                    .or(piece.get("tokenId"))
                    .unwrap_or(&Value::Null),
                uid
            )
        })?;
        for k in piece.as_object().ok_or("invalid board piece")?.keys() {
            if !matches!(
                k.as_str(),
                "uid"
                    | "kind"
                    | "chessId"
                    | "row"
                    | "col"
                    | "dir"
                    | "abs"
                    | "skin"
                    | "items"
                    | "skillIndex"
                    | "moduleId"
                    | "potential"
                    | "cultivate"
                    | "garrisonTags"
                    | "carryState"
            ) {
                return Err(format!("raw {key}: unsupported piece field {k}"));
            }
        }
        let items = list(piece, "items")?;
        let tags = &piece["garrisonTags"];
        if has_values(tags) {
            for tag in tags.as_object().ok_or("invalid garrison tags")?.keys() {
                if !definition["garrisons"]
                    .as_array()
                    .unwrap()
                    .iter()
                    .any(|g| g == tag)
                {
                    return Err(format!("raw battle garrison {tag}"));
                }
            }
        }
        let index = |k: &str| {
            if piece[k].is_null() {
                "-".to_owned()
            } else {
                piece[k].to_string()
            }
        };
        let variant = format!(
            "{}/{}/{}",
            index("skillIndex"),
            piece["moduleId"].as_str().unwrap_or("-"),
            index("potential")
        );
        let variant_id = definition["variants"]
            .get(&variant)
            .and_then(Value::as_u64)
            .ok_or_else(|| format!("raw {key}: unsupported loadout {variant}"))?;
        let spec = &definition["specs"][variant_id as usize];
        let id = body["id"].as_u64().ok_or("missing body id")? as usize;
        let owner = &body["owner"];
        let row = &body["home"][0];
        let col = &body["home"][1];
        let dir = body["dir"].as_str().ok_or("missing facing")?;
        let cultivation = &body["cultivation"];
        let profile = &spec["profile"];
        let base = &body["base"];
        let mut buffs = Vec::new();
        if definition["builder"] == "chess_char_1_02_a"
            && spec["resFlat"].as_f64().is_some_and(|n| n != 0.)
        {
            self.buff_seq += 1;
            buffs.push(stat_talent(
                "talent:yak",
                json!({"resFlat":spec["resFlat"]}),
                self.buff_seq,
            ));
        }
        let target: Map<_, _> = [
            "hitSleep",
            "canHitFly",
            "dollHitsFly",
            "groundOnly",
            "skipEnemy",
            "fortress",
            "attackRangeRadius",
            "strictAttackRange",
            "priority",
            "hitAllBlocked",
            "maxTargets",
            "rangeTiles",
        ]
        .into_iter()
        .filter_map(|k| {
            profile
                .get(k)
                .filter(|v| !v.is_null())
                .map(|v| (k.into(), v.clone()))
        })
        .collect();
        let action = json!({"targetSpec":target,"birthCell":null,"birthIds":null,"birthLocal":false,"blockedBy":null,
            "blocking":[],"moving":false,"swing":false,"swingTargets":null,"stand":null,"cut":null,"pause":null,
            "unbalance":null,"carried":false,"fly":false,"ground":false,"pursuit":false,"blockFly":profile["blockFly"]==true,
            "melee":profile["melee"]==true,"damage":profile["dmgType"],"anim":null,"attackMoves":false,"canTarget":null,
            "blockFree":false,"speedFloor":0,"fearMove":false,"origin":[col,row]});
        let trait_state = match definition["builder"].as_str() {
            Some("chess_char_3_11_a") => json!({"ammo":profile["ammoMax"],"reloadAcc":0}),
            Some("chess_char_1_17_a") => json!({"stored":0}),
            Some("chess_char_3_20_a") => self.funnel(id, spec, true),
            Some("char_328_cammou") => self.funnel(id, spec, false),
            _ => json!({}),
        };
        if definition["builder"] == "char_4169_caledo" {
            for (event, symbol) in [("elementBurst", caledo::BURST), ("tick", caledo::CRAFT)] {
                self.on(event, id, 0, json!({"kind":"unknown","symbol":symbol}));
            }
        }
        let mut skill = skill_state(id, spec);
        let memory = if definition["builder"] == "chess_char_5_14_a" {
            self.silverash(id, spec, &mut skill)
        } else {
            spec["memory"]
                .as_object()
                .cloned()
                .unwrap_or_default()
                .into()
        };
        self.run_program(id, spec, &mut buffs)?;
        // The versioned hunter group includes Andreana. Faction and active
        // bond are both broader than the group selected by the talent.
        if matches!(
            body["charId"].as_str(),
            Some(
                "char_143_ghost"
                    | "char_263_skadi"
                    | "char_474_glady"
                    | "char_4145_ulpia"
                    | "char_1023_ghost2"
                    | "char_218_cuttle"
            )
        ) {
            self.abyssal.push(id);
        }
        let mut snow = spec["snowConfig"].clone();
        if snow.is_object() {
            for (k, v) in [
                ("acc", json!(0)),
                ("dotAcc", json!(0)),
                ("snow", json!([])),
                ("last", json!([])),
            ] {
                snow[k] = v;
            }
        }
        let motes = spec["motes"]
            .as_u64()
            .map(|n| vec![Value::Null; n as usize]);
        let mut extras = json!({"immune":definition["immune"],"defTags":definition["tags"],"enemyProfile":null,"removedReason":null,
            "cachedStats":null,"combat":profile,"dmg":0,"kills":0,"attacks":0,
            "elem":{"burn":0,"neural":0,"necrosis":0,"apoptosis":0,"anger":0,"erosion":0},
            "burstPending":null,"trait":trait_state,"memory":memory,"ownerUnit":null,"countdown":null,"deathAt":null,"dir":dir,"redist":null,
            "noInspire":memory["noInspire"]==true,"terrainImmune":false,"snow":snow,"snowS2":null,"rangeExtend":null,"baseExtend":null,
            "respawnAt":null,"rateSent":null,"rateDirty":false,"cachedInterval":null,"lastAttack":null,"hadEnemies":null,"emptyInit":null});
        if spec["skill"]["id"] == "skchr_wildmn_2" {
            extras["wildManeDeploys"] = json!(0);
        }
        let mut unit = json!({"id":id,"kind":"op","side":"ally","defId":key,"owner":owner,"alive":false,"action":action,
            "skill":skill,"deployment":{"home":[row,col],"body":null,"downAtHome":false,"profession":body["profession"],
            "persist":{"redeployMul":1,"freeRedeploys":0},"aggro":0,"uid":uid},"extras":extras,"route":null,"spawnSeq":0,"deploySeq":0,
            "spawnMeta":null,"terrainMem":{},"deployed":false,"removed":false,"hidden":false,"deployedAt":null,"nation":body["nation"],
            "bonds":body["bonds"],"tile":[row,col],"position":[col,row],"range":[],"auraRatio":0.1,"attackCd":0,"hadTarget":null,
            "attackProfile":{"noAttack":profile["noAttack"]==true,"noAttackUnlessSkill":profile["noAttackUnlessSkill"]==true,
            "heal":!profile["heal"].is_null(),"dmgType":profile["dmgType"],"allInRange":profile["allInRange"]==true,"rangeAoe":profile["rangeAoe"]==true,"canAttack":profile["canAttack"]["$callback"],
            "active":false,"overrides":{}},"hasBodyRect":false,"practice":false,"enemyAbility":null,"leader":false,"taken":0,"lastHit":null,
            "skillActive":false,"chargeTimes":motes,"base":base,"cultivation":cultivation,"hp":base["maxHp"],"dirty":true,"cachedMax":null,
            "bossPool":false,"heal":0,"customHealThrough":false,"regenAcc":null,"buffs":buffs});
        if let Some(delta) = spec["deploymentCostDelta"].as_f64() {
            let cost = base["cost"]
                .as_f64()
                .ok_or("missing base deployment cost")?;
            unit["base"]["cost"] = json!((cost + delta).max(0.));
        }
        let mut visual = json!({"id":id,"kind":"op","side":"ally","ownerId":owner,"defId":key,"name":body["name"],
            "tier":body["tier"],"golden":body["golden"],"spine":body["spine"],"avatar":body["avatar"],
            "facing":if dir=="LEFT"{-1}else{1},"dir":dir,"skillIndex":spec["skill"]["index"]});
        if !items.is_empty() {
            visual["items"] = json!(items);
        }
        if body["golden"] == true && body["moduleId"].is_string() {
            visual["moduleId"] = body["moduleId"].clone();
        }
        if piece["potential"]
            .as_u64()
            .is_some_and(|p| (1..6).contains(&p))
        {
            visual["potential"] = piece["potential"].clone();
        }
        for k in ["uid", "skin", "garrisonTags", "cultivate"] {
            if !piece[k].is_null() {
                visual[k] = piece[k].clone();
            }
        }
        self.pieces.insert(id.to_string(),json!({"visual":visual,"bonds":body["bonds"],"carry":piece["carryState"],"defer":false}));
        self.ids.push(id);
        self.units.push(unit);
        Ok(json!([id, uid, body["name"]]))
    }
}

impl FieldCatalog {
    pub(crate) fn operator_captures(
        &self,
        key: &str,
        visual: &Value,
        skill: &str,
    ) -> Option<&Value> {
        let def = self.operators.get(key)?;
        let index = visual["skillIndex"]
            .as_u64()
            .map_or_else(|| "-".into(), |v| v.to_string());
        let potential = visual["potential"].as_u64().unwrap_or(6);
        let module = visual["moduleId"].as_str().unwrap_or("-");
        let variant = def["variants"][format!("{index}/{module}/{potential}")].as_u64()?;
        let spec = &def["specs"][variant as usize];
        (spec["skill"]["id"] == skill)
            .then(|| spec.get("captures"))
            .flatten()
    }

    pub(crate) fn craft_ratios(&self, key: &str, potential: u64) -> Result<[f64; 2]> {
        let def = self.operators.get(key).ok_or("missing Caledo definition")?;
        let index = def["variants"][format!("-/-/{potential}")]
            .as_u64()
            .ok_or("unmapped Caledo talent variant")?;
        serde_json::from_value(def["specs"][index as usize]["craft"].clone())
            .map_err(|e| format!("invalid Caledo talent: {e}"))
    }
}
