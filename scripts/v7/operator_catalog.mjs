// Lower declarations only. Profile/talent/install callbacks are bound and registered in Rust.
import assert from 'node:assert/strict';
import {ELEMENT,PALSY_MAX} from '../../third_party/stronghold-protocol/server/sim/constants.js';
import {resolveProfile} from '../../third_party/stronghold-protocol/server/sim/professions.js';
import {KITS,officialKitKey,selectSkillSpec} from '../../third_party/stronghold-protocol/server/sim/content/index.js';
import {AURA_IV,AURA_DUR,talent,talentRec} from '../../third_party/stronghold-protocol/server/sim/content/kits/shared/tier5.js';
import {operatorProgram} from './operator_program.mjs';
import {fingerprint} from './closure_rules.mjs';

const callback=v=>v?fingerprint(v):null;
const rules=(v)=>typeof v==='function'?{$callback:fingerprint(v)}:Array.isArray(v)?v.map(rules):
  v && typeof v==='object'?Object.fromEntries(Object.entries(v).map(([k,x])=>[k,rules(x)])):v;

// Kit keys are resolved via the versioned character, not the shop slot.
// The instant attack overrides are closure data, absent from format 5's startRules.
const stockSkills = new Map([
  ['chess_char_1_15_a', ['skchr_pithst_1', 'duration']],
  ['char_618_acrbot', ['skchr_acrbot_1', 'duration']],
  ['char_219_meteo', ['skchr_meteo_1', 'instant']],
  ['char_4041_chnut', ['skchr_chnut_1', 'instant']],
  ['char_185_frncat', ['skchr_frncat_1', 'instant']],
  ['char_193_frostl', ['skchr_frostl_2', 'duration']],
  ['char_367_swllow', ['skchr_swllow_2', 'duration']],
  ['chess_char_1_17_a', ['skchr_indigo_2', 'duration']],
  ['char_328_cammou', ['skchr_cammou_2', 'duration']],
  ['char_347_jaksel', ['skchr_jaksel_1', 'instant']],
  ['char_492_quercu', ['skchr_quercu_2', 'duration']],
  ['chess_char_1_19_a', ['skchr_wildmn_2', 'duration']],
  ['chess_char_2_17_a', ['skchr_branch_2', 'duration']],
  ['chess_char_2_16_a', ['skchr_whitew_2', 'duration']],
  ['char_194_leto', ['skchr_leto_2', 'duration']],
  ['chess_char_3_11_a', ['skchr_snhunt_2', 'instant']],
  ['chess_char_1_13_a', ['skchr_podego_2', 'instant']],
  ['char_4198_christ', ['skchr_christ_2', 'duration']],
  ['char_195_glassb', ['skchr_glassb_2', 'duration']],
  ['char_135_halo', ['skchr_halo_1', 'instant']],
  ['chess_char_2_06_a', ['skchr_papyrs_1', 'charges']],
  ['char_1027_greyy2', ['skchr_greyy2_2', 'charges']],
]);

// Whitelist the resolved module, not just a gold piece's shop ID. Its
// attributes, profile, skill level and charges all come from the same loadout.
const eliteModules = new Map([
  ['chess_char_1_02_a', 'uniequip_002_yak'],
  ['chess_char_1_17_a', 'uniequip_002_indigo'],
  ['chess_char_1_19_a', 'uniequip_002_wildmn'],
  ['chess_char_2_17_a', 'uniequip_002_branch'],
  ['char_219_meteo', 'uniequip_002_meteo'],
  ['char_185_frncat', 'uniequip_002_frncat'],
  ['char_4169_caledo', 'uniequip_002_caledo'],
  ['char_328_cammou', 'uniequip_002_cammou'],
  ['char_367_swllow', 'uniequip_002_swllow'],
  ['char_4041_chnut', 'uniequip_002_chnut'],
]);

export function operatorCatalog(data, ds) {
  const operators={};
  // The pinned Leto talent checks the character, independently of the skill
  // selected on a piece. Resolve its membership to this version's shop IDs.
  const students=new Set(['char_196_sunbr','char_115_headbr','char_194_leto','char_405_absin',
    'char_195_glassb','char_197_poca','char_1051_headb2']);
  const studentIds=Object.keys(data.chess).filter(id=>students.has(data.chess[id].charId));
  for(const id of Object.keys(data.chess).sort()){
    const base=ds.getChess(id);
    if(!base || base.standInFor)continue;
    const builder=officialKitKey(base,data);
    const caledo=builder==='char_4169_caledo';
    const tier=stockSkills.get(builder);
    const elite=base.golden && (tier || caledo || builder==='chess_char_1_02_a');
    if(elite && !eliteModules.has(builder))continue;
    if(!tier && !caledo && !['chess_char_1_02_a','chess_char_2_07_a','char_4166_varkis','chess_char_1_12_a','char_325_bison','chess_char_3_20_a','chess_char_5_14_a','chess_char_2_05_a','chess_char_1_11_a','chess_char_6_19_a','chess_char_6_02_a','chess_char_3_14_a','chess_char_4_25_a'].includes(builder))continue;
    const garrisons=Object.values(data.garrisons).filter(g=>g.owners?.includes(id));
    const battleGarrisons=(base.raw.garrisonIds??[]).filter(id=>data.garrisons[id]?.eventType==='IN_BATTLE');
    const variants={},specs=[],bySpec=new Map();
    const modules=[...new Set([null,...(base.raw.modules??[]).map(m=>m.uniEquipId),...(base.raw.modules?.length?['none']:[])])];
    for (const potential of [null,1,2,3,4,5,6]) for (const skillIndex of [null,...(base.raw.skills??[]).map(s=>s.index)]) for(const moduleId of modules) {
      const d=ds.getChess(id,{skillIndex,...(potential ? {potential} : {}),moduleId});
      if(tier && d.skill.id!==tier[0])continue;
      if(elite){
        const expected=eliteModules.get(builder);
        if(d.loadout.moduleId!==expected || (moduleId!==null && moduleId!==expected))continue;
        if(builder==='chess_char_1_02_a' && d.skill.id!=='skchr_yak_2')continue;
      }else if(tier && (moduleId!==null || d.loadout.moduleId!=null))continue;
      if(caledo && d.skill.id!=='skchr_caledo_2')continue;
      const bb=d.skill.bb;
      const k=selectSkillSpec(KITS[builder](bb,d.raw,d),bb,d.raw,d);
      const skill=k.skill;
      if(builder==='chess_char_5_14_a' && (d.skill.id!=='skchr_svash2_3'||talent(d.raw,-1).value))continue;
      const program=operatorProgram(builder,d);
      if(!program)continue;
      const chargedHeal=d.skill.id==='skchr_chnut_1' && d.skill.maxCharges>1;
      assert.equal(skill.kind,chargedHeal?'charges':tier?.[1]??'duration');
      if(skill.id)assert.equal(skill.id,d.skill.id);
      const triggerOverride=builder==='char_618_acrbot';
      if(triggerOverride)assert.equal(skill.trigger,'DEFAULT');
      assert.ok(Object.keys(skill).every(x=>['id','kind','mods','flags','onStart','onEnd','onTick','targeting','attack','duration','heal','onHit'].includes(x)||(triggerOverride&&x==='trigger')));
      const key=[skillIndex??'-',moduleId??'-',potential??'-'].join('/');
      const profile=resolveProfile(d,k.trait??null);
      const t=talent(d.raw,0), t1=talent(d.raw,1);
      const eyeId=d.raw.skill?.overrideTokenKey??talentRec(d.raw,0)?.tokenKey??'token_10057_svash2_eagle2';
      const selected=triggerOverride?{...d.skill,trigger:{...d.skill.trigger,rule:skill.trigger}}:d.skill;
      const desc={...program,skill:selected,skillKind:skill.kind,skillDuration:skill.duration??d.skill.duration,heal:skill.heal??(profile.dmgType==='heal'&&!!profile.heal),onHit:callback(skill.onHit),mods:skill.mods,...(skill.flags?{flags:skill.flags}:{}),profile:rules(profile),grid:d.rangeGrid,
        resFlat:t.magic_resistance??0,onStart:callback(skill.onStart),onEnd:callback(skill.onEnd),onTick:callback(skill.onTick),
        ...(tier?{captures:{talent:t,attack:['instant','charges'].includes(skill.kind)?rules(skill.attack):undefined,
          skillGrid:d.skill.id==='skchr_branch_2'?d.skill.rangeGrid:undefined,
          students:d.skill.id==='skchr_leto_2'?studentIds:undefined,
          targeting:skill.kind==='instant'||['skchr_leto_2','skchr_pithst_1'].includes(d.skill.id)?rules(skill.targeting):undefined}}:{}),
        ...(skill.kind==='duration' && (skill.targeting||skill.attack)?{window:rules({targeting:skill.targeting??{$undefined:true},attack:skill.attack??{$undefined:true}}),targeting:!!skill.targeting,
          changesRange:!!(skill.targeting?.rangeGrid||skill.targeting?.rangeExtend||skill.targeting?.noRangeExtend)}:{}),hasAttack:!!skill.attack,
        ...(builder==='chess_char_2_05_a'?{captures:{talent:t}}:{}),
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
  return {operators,enemyAnger:{duration,enemyAspd,enemyBase,enemyStep},allyBurn:ELEMENT.burn.ally,
    enemyNeural:{...ELEMENT.neural.enemy,cap:PALSY_MAX},
    cultivation:Array.from({length:4},(_,i)=>ds.cultivateMul(i))};
}
