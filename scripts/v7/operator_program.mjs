// Compile frozen talent/profession registration into owner-independent instructions.
// IDs, subscriber order, timer sequence and per-battle memory are supplied by Rust.
import {talent} from '../../third_party/stronghold-protocol/server/sim/content/kits/shared/tier5.js';
import {ABNORMAL,moduleBb as tier6Module,tbb,textCount} from '../../third_party/stronghold-protocol/server/sim/content/kits/shared/tier6.js';
import {moduleBb as tier4Module} from '../../third_party/stronghold-protocol/server/sim/content/kits/shared/tier4.js';
import {onDefaultSkill} from '../../third_party/stronghold-protocol/server/sim/content/kits/shared/tier2.js';
import {moduleBb,skillRec,talentBb,talentGrid,traitBb} from '../../third_party/stronghold-protocol/server/sim/content/kits/shared/tier1.js';
import {gridOf} from '../../third_party/stronghold-protocol/server/sim/content/kits/shared/version.js';

const unknown=symbol=>({kind:'unknown',symbol});
const owner=(symbol,params={})=>({kind:'deploy_filter',filter:'owner',descriptor:{symbol,...params}});

export function operatorProgram(builder,d) {
  const out=[],bb=d.skill.bb,s=d.skill.id;
  const t0=talent(d.raw,0),t1=talent(d.raw,1);
  const on=(event,rule,priority=0)=>out.push({op:'on',event,priority,rule});
  const every=(interval,rule,{due=interval,members=null}={})=>out.push({op:'every',interval,due,members,rule});
  let params=null,memory=null,snowConfig=null,motes=null;
  const toggle=(key,condition,gate,mods)=>{
    for(const event of ['tick','battleStart','deploy'])on(event,{kind:'conditional_stat',key,condition,gate,mods,flags:null});
  };
  if(builder==='char_1027_greyy2'){
    if(traitBb(d.raw)['attack@enable_third_attack'])return null;
    const prob=t0['attack@prob'],duration=t0['attack@sluggish'];
    if(prob>0 && duration>0)on('hit',{kind:'guarded_hit',guard:'source',effect:{name:'main_sluggish',prob,duration}});
  }
  if(builder==='char_219_meteo'){
    const pen=traitBb(d.raw).def_penetrate_fixed;
    if(pen!=null)out.push({op:'stat',key:'meteo:pierce',mods:{defIgnoreFlat:pen}});
    if(t0.prob>0 && t0.atk>0)on('hit',{kind:'guarded_hit',guard:'source',effect:{
      name:'unknown',symbol:'8bcfe1fdee0ca448bc8ad119a1e89c660a30449d83daa6e6036b9afc0c24fa86'}});
  }
  if(builder==='char_4041_chnut')on('heal',unknown('6ba1bd6ce1b6a6be680ad247f2e54f1db5cc4993c3f71162256a0eb814907bfd'));
  if(builder==='chess_char_3_11_a'){
    const tb=traitBb(d.raw);
    if(s!=='skchr_snhunt_2'||tb.extra_add>0)return null;
    const shots=textCount(d.skill.description,/(\d+|[一二两三四五])连击/,2,'combo');
    params={shots,s1:bb.atk_scale_1??1,s2:bb.atk_scale_2??bb.atk_scale_1??1,talent:{atk:t0.atk_scale??1,cold:t0.cold??3}};
    // The profession reload runs before the kit's empty-magazine cast.
    on('tick',unknown('5c15bfcad21621828eea8affea60d6fb7cae5060cd374f1e76bf9962127bff5e'));
    on('deploy',owner('a532dd321476571bb7fb9c6337d036b3bf5ce603b31614430489d500025fa3c5',
      {assignment:{object:'trait',key:'ammo',value:tb.value??8}}));
    on('skillStart',unknown('6c2266b41a1a1f937a1c6fd53e0b05f5e87c3e9e4ba327c991885c7dad2526ee'));
    on('tick',unknown('1d81f69d8323969f32efa9aa1ab6cd8fba901bd67f8c47d1779b1f6ce594df8b'));
  }
  if(builder==='chess_char_1_13_a'){
    if(s!=='skchr_podego_2'||moduleBb(d.raw).sp_recovery_per_sec)return null;
    const strength=t0.atk??0;
    if(strength)every(.5,{kind:'profession_aura',key:'talent:podego',profession:'SUPPORT',
      mods:{atkPct:strength},strength,interval:.5},{due:0});
  }
  if(builder==='char_4198_christ'){
    if(traitBb(d.raw).damage_scale>1)return null;
    if(t0.atk_scale>0)on('statusApplied',{kind:'palsy_feast',scale:t0.atk_scale});
  }
  if(builder==='char_195_glassb'){
    out.push({op:'stat',key:'glassb:talent',mods:{defPct:t0.def??0,aspd:t0.attack_speed??0}});
  }
  if(builder==='char_135_halo' && t0.attack_speed>0 && (t0.interval??15)>0){
    on('deploy',owner('45bf62a2ede8bd70ce206cb32dcdfbbf327ccc5f76ce8a90f7314b28439e4026'));
    on('tick',{kind:'halo_growth',interval:t0.interval??15,step:t0.attack_speed,max:t0.max_stack_cnt??5});
  }
  if(builder==='chess_char_1_15_a'){
    const t=tbb(d,0);
    if(t.ep_damage_ratio>0)on('damaged',{kind:'pithst_elements',normal:t.ep_damage_ratio,elite:t.ep_damage_ratio_boss??t.ep_damage_ratio});
  }
  if(builder==='char_618_acrbot'){
    const trait=traitBb(d.raw),chief=talentBb(d.raw,1),blast=talentBb(d.raw,0);
    if(trait.damage_scale>0 && trait.damage_scale<1)return null;
    out.push({op:'stat',key:'acrbot:chief',mods:{rangeExtend:chief.ability_range_forward_extend??0,blockCnt:chief.block_cnt??0}});
    on('beforeStatus',{kind:'acrbot_immunity',statuses:[...ABNORMAL]});
    on('beforeAttack',{kind:'acrbot_rage'});
    on('tick',{kind:'acrbot_rage'});
    on('death',{kind:'acrbot_explosion',scale:blast.atk_scale??1,stun:blast.stun??0,radius:blast.projectile_range??1.7});
  }
  if(builder==='chess_char_1_17_a'){
    on('deploy',unknown('03e7b2a8d6aa1b50293d26115ab3448c98ebdac8a06dabea3430676c7a209998'));
    on('beforeAttack',unknown('37c4596a64dbfd3b57fc5b59a19422a4d9735c334dff3e071a64edfca42d9a45'));
  }
  if(builder==='char_328_cammou'){
    if(t0.attack_speed)out.push({op:'stat',key:'cammou:sync',mods:{aspd:t0.attack_speed}});
    on('hit',unknown('a7f77f69aa0f8eff9ca3461cbd2ae329ffc80de64ccb2aea4e217bfbc20d8a7d'));
  }
  if(builder==='char_185_frncat' && traitBb(d.raw).attack_speed>0)
    toggle('frncat:open','unblocked',null,{aspd:traitBb(d.raw).attack_speed});
  if(builder==='char_4169_caledo' && traitBb(d.raw).ep_damage_scale>1)
    on('elementHit',{kind:'blocking_element_scale',scale:traitBb(d.raw).ep_damage_scale});
  if(builder==='chess_char_2_06_a' && t0['attack@scale']>0)
    on('heal',{kind:'heal_talent',effect:'shield',scale:t0['attack@scale'],
      boost:bb.shield_scale_skill??1,duration:t0['attack@shield_duration']??8},-10);
  if(builder==='chess_char_1_19_a'){
    on('kill',unknown('777b3bd7df5abdb357239044dc644482b3e0cb7801bc2e64b457132840360a76'));
    on('deploy',{kind:'deploy_talent',effect:'waiting_cost',cut:Math.abs(t0.value??-1),
      cap:t0.max_stack_cnt??1,every:t0.flag===1});
  }
  if(builder==='chess_char_2_17_a'){
    if(!d.skill.rangeGrid)return null;
    const factor=traitBb(d.raw).damage_scale;
    if(factor!=null)on('hit',{kind:'guarded_hit',guard:'target',effect:{name:'blocked_source',factor}});
    if(t0.hp_ratio>0)on('skillEnd',unknown('da50c204cccefb80153c3e37cc6e12a6ae5f9657ee18c1165c5dd536b25e0c45'));
  }
  if(builder==='char_347_jaksel'){
    if(traitBb(d.raw).prob>0)return null;
    if(t0.prob>0)out.push({op:'stat',key:'jaksel:talentDodge',mods:{dodgePhys:t0.prob}});
    on('dodge',unknown('0d1451c018a1d66101d222f639b9d65f8b326b811ea4fa617e7842d400d33465'));
    on('dodge',unknown('6e6f642a2e09478c641ebccc2eada73dba0584a2931e5ed2b281939fd2ef1240'));
  }
  if(builder==='char_492_quercu' && t0.damage_resistance>0)
    every(.5,unknown('95bfa5390c4986790e776faad36585dadf07d0f4b645bec726d9dd87fb6491bf'),{due:0});
  if(builder==='char_193_frostl' && talentGrid(d.raw,0))return null;
  if(builder==='chess_char_2_16_a' && traitBb(d.raw).atk_scale_m>0)return null;
  if(builder==='char_194_leto' && t0.attack_speed>0)
    every(.25,unknown('f44ebd9ce9f831cf8cd29ec30447292dc4f68719ab8f3457a508d7ebcddd858f'));
  if(builder==='char_367_swllow'){
    if(t0.attack_speed)out.push({op:'stat',key:'swllow:wind',mods:{aspd:t0.attack_speed}});
    const aspd=moduleBb(d.raw).attack_speed;
    if(aspd>0)every(.1,{kind:'swallow_ground',aspd});
  }
  if(builder==='chess_char_2_07_a'){
    const t=talentBb(d.raw,0);
    if(s!=='skcom_atk_up[3]')return null;
    const mods=Object.fromEntries(Object.entries({hpPct:t.max_hp,hpRegenRatio:t.hp_recovery_per_sec_by_max_hp_ratio})
      .filter(([,v])=>Number.isFinite(v) && v!==0));
    if(Object.keys(mods).length)out.push({op:'stat',key:'talent:ghost',mods});
    const factor=traitBb(d.raw).atk_scale??1;
    if(factor!==1)on('hit',{kind:'guarded_hit',guard:'source',effect:{name:'attack_blocked_target',factor}});
  }
  if(builder==='char_4166_varkis'){
    if(s!=='skchr_varkis_2')return null;
    const scale=talentBb(d.raw,0).talent_atk_scale??1,trait=traitBb(d.raw);
    if(scale>0)out.push({op:'minos',scale});
    if(trait.hp_ratio!=null && trait.damage_resistance>0)toggle('varkis:guard','hp_above',trait.hp_ratio,{physTakenMul:1-trait.damage_resistance});
  }
  if(builder==='char_325_bison'){
    const flat=talentBb(d.raw,0).def??0, behind=talentGrid(d.raw,0), trait=traitBb(d.raw);
    const s2=skillRec(d.raw,'skchr_bison_2'),grid=gridOf(s2),pct=s2?.bb?.['bison_s_2[ally].def']??0;
    const aura=(key,grid,professions,skill,mods,value)=>every(.5,{kind:'grid_aura',grid,professions,skill,key,mods,strength:Math.abs(value)+1,interval:.5},{due:0});
    if(flat)toggle('bison:self','always',null,{defFlat:flat});
    if(flat && behind)aura('bison:behind',behind,['PIONEER','WARRIOR'],null,{defFlat:flat},flat);
    if(trait.def)toggle('bison:module','blocking',null,{defPct:trait.def});
    if(grid && pct)aura('bison:s2',grid,[],'skchr_bison_2',{defPct:pct},pct);
  }
  if(builder==='chess_char_1_12_a'){
    on('death',{kind:'nearby_death_heal',grid:talentGrid(d.raw),ratio:talentBb(d.raw).hp_ratio??0});
    if(traitBb(d.raw).damage_resistance!=null)
      on('hit',{kind:'guarded_hit',guard:'target',effect:{name:'unknown',symbol:'0f9ef48efb0252c4f6a5d7ae7b11076118122cd8238b157e5c4964803562b917'}});
  }
  if(builder==='chess_char_2_05_a'){
    if(onDefaultSkill(d.raw))on('beforeAttack',{kind:'combat_guard',guard:'medic_priority'});
    if(t0.ep_damage_resistance>0)on('elementHit',unknown('8b158c0731ee36ff12473d8c6e7196fa9ac28967463eec5c502bffda43511a0c'),20);
  }
  if(builder==='chess_char_1_11_a' && s!=='skcom_atk_up[2]')return null;
  if(builder==='chess_char_6_19_a'){
    const t=tbb(d,0),legend=tbb(d,1),tb=d.traitBb??{};
    if(s!=='skchr_blkkgt_3'||tb.def_penetrate_fixed||tb.damage_scale>1||legend.atk||legend.not_combat)return null;
    const prob=t.prob??0;
    on('hit',{kind:'tremble_hit',prob,active_prob:bb.prob??prob,penetration:legend.def_penetrate??0,scale:t.atk_scale??1,duration:t.not_combat??0});
    on('beforeStatus',unknown('badcecc11613b499b1e8524d584a599abe53eed28dbecc7629c811f14efbfc32'));
    params={slashes:Math.max(1,textCount(d.skill.description,/总计(\d+)次/,10,'total-times')),iv:Math.max(0.05,bb.d_hit_interval??0.3)};
  }
  if(builder==='chess_char_6_02_a'){
    if(s!=='skchr_sbell2_3'||tier6Module(d.raw).damage_scale>0)return null;
    snowConfig={ivN:t0.interval??5.5,ivS:bb.interval??t0.interval??5.5,slow:t0.move_speed??0,scale:t0.talent_magic_scale??0,
      maxL:Math.max(1,Math.floor(t0.max_cast_cnt??5)),iceId:(d.raw.tokens??[]).find(k=>/icetgt/.test(String(k)))??'token_10058_sbell2_icetgt'};
    const guard='f84943d176c45e634688aa326294888355b5c5fd39a3bf462e02814d4ffae7db';
    on('deploy',owner(guard));on('skillStart',unknown(guard));on('skillEnd',unknown(guard));
    on('deploy',owner('79cbfd170e997966f2421e4b3c80af47b8e524b49b94b4679a7b5c901da26fe8',{firstSnow:t0.first_snow??0}));
    on('tick',{kind:'area_layers'});
    on('deploy',owner('03ad537ee3600ea7624611e1b25e7e811152aca09f1b73012c534320c0185f18'));
    on('damaged',{kind:'damage_filter',filter:'requires_enemy_source_on_owner',symbol:'49d22d39cf709a9528ecffeb4e416014c7a08e2b70d8fe7283c2682e665da4b6'});
    on('fatal',{kind:'combat_guard',guard:'fatal_owner'},-50);
  }
  if(builder==='chess_char_3_14_a'){
    if(s!=='skchr_slbell_2')return null;
    const interval=0.1;
    every(interval,{kind:'enemy_aura',key:'talent:weak_fragile',threshold:t0.hp_ratio??0.4,duration:Math.max(interval*2,0.1)+0.05,mods:{dmgTakenMul:t0.damage_scale??1}},{due:0,members:[]});
  }
  if(builder==='chess_char_4_25_a'){
    if(s!=='skchr_cetsyr_3'||tier4Module(d).atk)return null;
    const key={ownerKey:'cetsyr:mote:'},cd=t0.cooldown??6;
    every(0.25,{kind:'range_regen',duration:0.5});
    every(0.25,{kind:'radius_mark',key,radius:t0.range_radius??1.15,duration:t0.talent_duration??6,cooldown:cd,active_cooldown:cd,keep_active:true,alternate_active:false,heal_scale:t0.heal_scale??0});
    on('bardRegen',{kind:'scale_marked',key,factor:t0['attack@trait_mul']??1.5});
    on('hit',{kind:'sarkaz_ward',resistance:t1.damage_resistance??0.1});
    motes=Math.max(0,Math.floor(t0.cnt??3));
    memory={noInspire:true};
  }
  return {program:out,params,memory,snowConfig,motes};
}
