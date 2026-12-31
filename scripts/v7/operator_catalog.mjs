// Lower declarations only. Profile/talent/install callbacks are bound and registered in Rust.
import assert from 'node:assert/strict';
import {ELEMENT} from '../../third_party/stronghold-protocol/server/sim/constants.js';
import {resolveProfile} from '../../third_party/stronghold-protocol/server/sim/professions.js';
import {KITS,officialKitKey,selectSkillSpec} from '../../third_party/stronghold-protocol/server/sim/content/index.js';
import {AURA_IV,AURA_DUR,talent,talentRec} from '../../third_party/stronghold-protocol/server/sim/content/kits/shared/tier5.js';
import {operatorProgram} from './operator_program.mjs';
import {fingerprint} from './closure_rules.mjs';

const callback=v=>v?fingerprint(v):null;
const rules=(v)=>typeof v==='function'?{$callback:fingerprint(v)}:Array.isArray(v)?v.map(rules):
  v && typeof v==='object'?Object.fromEntries(Object.entries(v).map(([k,x])=>[k,rules(x)])):v;

export function operatorCatalog(data, ds) {
  const operators={};
  for(const id of Object.keys(data.chess).sort()){
    const base=ds.getChess(id);
    if(!base || base.standInFor)continue;
    const builder=officialKitKey(base,data);
    if(base.golden && builder==='chess_char_1_02_a')continue;
    const caledo=builder==='char_4169_caledo' && !base.golden;
    if(!caledo && !['chess_char_1_02_a','chess_char_2_07_a','char_4166_varkis','chess_char_1_12_a','char_325_bison','chess_char_3_20_a','chess_char_5_14_a','chess_char_2_05_a','chess_char_1_11_a','chess_char_6_19_a','chess_char_6_02_a','chess_char_3_14_a','chess_char_4_25_a'].includes(builder))continue;
    const garrisons=Object.values(data.garrisons).filter(g=>g.owners?.includes(id));
    const battleGarrisons=(base.raw.garrisonIds??[]).filter(id=>data.garrisons[id]?.eventType==='IN_BATTLE');
    const variants={},specs=[],bySpec=new Map();
    const modules=[...new Set([null,...(base.raw.modules??[]).map(m=>m.uniEquipId),...(base.raw.modules?.length?['none']:[])])];
    for (const potential of [null,1,2,3,4,5,6]) for (const skillIndex of [null,...(base.raw.skills??[]).map(s=>s.index)]) for(const moduleId of modules) {
      const d=ds.getChess(id,{skillIndex,...(potential ? {potential} : {}),moduleId});
      if(caledo && (d.skill.id!=='skchr_caledo_2'||d.raw.trait?.bb?.ep_damage_scale>1))continue;
      const bb=d.skill.bb;
      const k=selectSkillSpec(KITS[builder](bb,d.raw,d),bb,d.raw,d);
      const skill=k.skill;
      if(builder==='chess_char_5_14_a' && (d.skill.id!=='skchr_svash2_3'||talent(d.raw,-1).value))continue;
      const program=operatorProgram(builder,d);
      if(!program)continue;
      assert.equal(skill.kind,'duration');
      if(skill.id)assert.equal(skill.id,d.skill.id);
      assert.ok(Object.keys(skill).every(x=>['id','kind','mods','flags','onStart','onEnd','onTick','targeting','attack','duration','heal','onHit'].includes(x)));
      const key=[skillIndex??'-',moduleId??'-',potential??'-'].join('/');
      const profile=resolveProfile(d,k.trait??null);
      const t=talent(d.raw,0), t1=talent(d.raw,1);
      const eyeId=d.raw.skill?.overrideTokenKey??talentRec(d.raw,0)?.tokenKey??'token_10057_svash2_eagle2';
      const desc={...program,skill:d.skill,skillDuration:skill.duration??d.skill.duration,heal:skill.heal??(profile.dmgType==='heal'&&!!profile.heal),onHit:callback(skill.onHit),mods:skill.mods,...(skill.flags?{flags:skill.flags}:{}),profile:rules(profile),grid:d.rangeGrid,
        resFlat:t.magic_resistance??0,onStart:callback(skill.onStart),onEnd:callback(skill.onEnd),onTick:callback(skill.onTick),
        ...(skill.targeting||skill.attack?{window:rules({targeting:skill.targeting??{$undefined:true},attack:skill.attack??{$undefined:true}}),targeting:!!skill.targeting,
          changesRange:!!(skill.targeting?.rangeGrid||skill.targeting?.rangeExtend||skill.targeting?.noRangeExtend)}:{}),hasAttack:!!skill.attack,
        ...(caledo?{craft:[t.hp_ratio_1,t.hp_ratio_2]}:{}),
        ...(builder==='chess_char_5_14_a'?{eyeCost:ds.getToken(eyeId,id,d.loadout)?.stats?.cost??14,
          talent:{sp:t.sp??0,atk:t.atk??0,mul:t.respawn_time??1,interval:AURA_IV,duration:AURA_DUR,
            def:t1.def??0,regen:t1.hp_recovery_per_sec_by_max_hp_ratio??0,after:t1.interval??15}}:{}),
        ...(builder==='chess_char_3_20_a'?{talent:{threshold:t.cnt??2,atk:t.atk??0,high:t['kjera_t_1[high].atk']??t.atk??0},
          params:skill.onStart?{n:1+Math.max(0,Math.floor(bb['attack@cnt']??0)),restart:false,announce:false}:null}:{})};
      const signature=JSON.stringify(desc);
      if(!bySpec.has(signature)){bySpec.set(signature,specs.length);specs.push(desc);}
      variants[key]=bySpec.get(signature);
    }
    operators[id]={builder,ground:base.position==='MELEE',battleGarrisons,garrisons:garrisons.map(g=>g.garrisonId),variants,specs,immune:[...(base.immune??[])],tags:base.tags??[]};
  }
  const {duration,enemyAspd,enemyBase,enemyStep}=ELEMENT.anger;
  return {operators,enemyAnger:{duration,enemyAspd,enemyBase,enemyStep},cultivation:Array.from({length:4},(_,i)=>ds.cultivateMul(i))};
}
