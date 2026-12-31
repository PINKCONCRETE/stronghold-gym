// Build-time mode rules. All random draws and every match-owned object are created by Rust.
import {rev} from './catalog_source.mjs';
import {writeFileSync} from 'node:fs';
import {getVersionData} from '../../third_party/stronghold-protocol/server/data.js';
import {GameData} from '../../third_party/stronghold-protocol/server/match/gamedata.js';
import {commandBondOverrides} from '../../third_party/stronghold-protocol/server/match/bandCommands.js';
import {openingGeometry} from './opening_geometry.mjs';
import {officialModeId} from '../../third_party/stronghold-protocol/shared/versions.js';
import {bandMetaHandler} from '../../third_party/stronghold-protocol/server/sim/content/bands/meta.js';
import {buffsOf} from '../../third_party/stronghold-protocol/server/sim/content/support/index.js';
import {GARRISON_HOOK} from '../../third_party/stronghold-protocol/server/match/effectsMeta.js';
import {HANDLERS,requireActiveOf} from '../../third_party/stronghold-protocol/server/sim/content/garrisons/meta.js';
import {attackRangeGrid,loadoutRecord} from '../../third_party/stronghold-protocol/shared/loadoutRecord.js';
import {resolveLoadout} from '../../third_party/stronghold-protocol/shared/protocol.js';
import {cultivationOf} from '../../third_party/stronghold-protocol/shared/potential.js';
import {positionClass} from '../../third_party/stronghold-protocol/server/match/board.js';
import {meleeOnHighGround} from '../../third_party/stronghold-protocol/shared/highGround.js';
import {thresholdsOf} from '../../third_party/stronghold-protocol/server/match/bondsMeta.js';
import {hasShowTag} from '../../third_party/stronghold-protocol/server/match/showTags.js';

const data=getVersionData('act3autochess@V3_1_1',{log:{}});
const catalogs=[];
function stockCatalog(gd) {
  const rows=gd.visibleChess.map(id=>{
    const rec=gd.chess(id), bonds=rec.bonds??[];
    const core=gd.regulationBondDraw ? bonds.filter(b=>gd.bond(b)?.isCore) : [];
    return [id,gd.tierOf(id),gd.poolCopies(id),core.length?core:bonds];
  });
  const json=JSON.stringify(rows);
  let idx=catalogs.findIndex(v=>JSON.stringify(v)===json);
  if(idx<0){idx=catalogs.length;catalogs.push(rows);}
  return idx;
}
const modes={};
const stageFacts=Object.fromEntries(Object.entries(data.stages).map(([id,s])=>[id,openingGeometry(s)]));
const gd0=new GameData(data,Object.keys(data.config.modes)[0]);
function stageRules(id,rec){
  const round=[],prep=[],price=[],devices=[],purchase=[],refresh=[],sale=[],upgrade=[];
  for(const [i,v] of buffsOf(rec).entries()){
    const hooks=bandMetaHandler(id,{buffs:[rec.buffs[i]]})??{};
    if(hooks.onRoundStart)round.push([v.key,v.p]);
    if(hooks.onPrepStart||v.key==='prep_start_random_equip_in_round')prep.push([v.key,v.p]);
    if(hooks.onRefresh||hooks.onSpend)refresh.push([v.key,v.p]);
    if(hooks.onSold||v.key==='sell_char_swap_shop_char')sale.push(v.key);
    if(hooks.onLevelUp||hooks.onSpend)upgrade.push(v.key);
    if(hooks.onPrice)price.push([v.key,v.p]);
    if(hooks.onBuy||hooks.onGain||hooks.onSpend||['gain_bond_cnt_shop_up_discount','skill_cost_reduce_on_buy_bond','buy_bond_char_cnt_gain_equip'].includes(v.key))purchase.push([v.key,v.p]);
    if(v.key==='auto_chess_change_map')devices.push(...Object.entries(v.p)
      .filter(([alias])=>alias.startsWith('trap_')&&alias.includes('#')).map(([alias,x])=>[alias,!!x]));
  }
  return {round,prep,price,devices,purchase,refresh,sale,upgrade,buffs:buffsOf(rec).map(b=>[b.key,b.p]),merge:buffsOf(rec).filter((b,i)=>bandMetaHandler(id,{buffs:[rec.buffs[i]]})?.onMerge).map(b=>b.key),endHooks:buffsOf(rec).filter((b,i)=>bandMetaHandler(id,{buffs:[rec.buffs[i]]})?.onPrepEnd).map(b=>b.key),
    commandDraft:buffsOf(rec).some(b=>b.key==='gain_band_skill_from_pool_in_prep')};
}
const grant=data.bonds.deputShip?.buffs?.find(b=>b.key==='bond_activated_add_layer')?.bb;
const deputLayers=grant?[grant.layer,grant.more_layer??grant.layer]:null;
const skillfulRefresh=data.bonds.skillfulShip?.buffs?.find(b=>b.key==='bond_layer_refresh_shop_award_equip');
const awardLayer={...skillfulRefresh?.bb,...skillfulRefresh?.bbStr}.layer;
const skillfulRefreshThreshold=Number.isFinite(awardLayer)?awardLayer:null;
const bondFacts=gd0.bondIds.map(id=>{
  const b=gd0.bond(id);
  return {id,core:!!b.isCore,faction:!!b.isFaction,thresholds:b.thresholds??[],noStack:!!b.noStack,deck:b.countMode==='BOARD_AND_DECK',
    tierAt:thresholdsOf(b),downMax:b.thresholdTemplate==='count_threshold_downward'?(b.maxCount??thresholdsOf(b)[0]):null,
    allGolden:b.countMode==='BOARD_ALL_CHESS'||b.thresholdTemplate==='count_threshold_upward_golden'};
});
const bandFacts=Object.fromEntries(Object.entries(data.bands).map(([id,b])=>{
  const overrides=commandBondOverrides({gd:gd0,bandId:id});
  const mappedBonds=gd0.bondIds.filter(key=>data.effects[overrides[gd0.bond(key)?.effectId]]);
  return [id,{hp:b.totalHp||28,skill:!!b.skills?.length,mappedBonds}];
}));
const bandOpening=Object.fromEntries(Object.entries(data.bands).map(([id,b])=>{
  const income=buffsOf(b).filter((v,i)=>bandMetaHandler(id,{buffs:[b.buffs[i]]})?.onIncome)
    .map(v=>[v.key,v.p]);
  return [id,{income,first:b.skills?.[0]?.effectId??null,effects:stageRules(id,b)}];
}));
const skills=Object.fromEntries(Object.entries(data.bands).flatMap(([id,b])=>(b.skills??[]).map(s=>[s.effectId,
  {cost:s.cost,next:s.next??null,unlock:s.unlockType??null,params:s.unlockParam??[],effects:stageRules(id,s)} ])));
const prices=[];
// Keep the same order as the rules table. Weighted and tier pools use
// different selection semantics and must not fall back to a uniform draw.
function uniformGarrisonItems(g) {
  if(g.effectKey!=='SERVER_POOL_EQUIP') return;
  const p=data.choices?.pools?.[g.bbStr?.pool];
  if(p?.kind!=='equip'||!Array.isArray(p.items)||p.weighted?.length||p.goldenWeights?.length||p.also?.length)return;
  return [...new Set(p.items.filter(id=>gd0.item(id)))];
}
function equipRule(item) {
  if(item.itemType!=='EQUIP'||item.canFuse||item.canGiveBond||item.isGolden)return;
  const buffs=item.buffs??[];
  if(String(item.kind).startsWith('consume_on_equip')){
    if(buffs.length===1&&['equip_destory_gain_random_coin','use_equip_bond_layer','use_equip_next_gold'].includes(buffs[0].key)){
      return {key:buffs[0].key,params:item.params};
    }
  }else if(buffs.length&&buffs.every(buff=>buff.key==='env_gbuff_new_with_verify')){
    return {key:'passive'};
  }
}
// EffectsMeta._garrisonHooks overrides the record's nominal event for
// deferred effects such as temporary Ursus layer conversion.
function eventFor(g) {
  const hooks = HANDLERS[g.effectKey]?.garrisonHooks?.(g)
  if (hooks?.length > 1) throw new Error('multiple native hooks for '+g.garrisonId)
  return hooks?.[0] ?? GARRISON_HOOK[g.eventType]
}
const cardStats=Object.fromEntries(Object.entries({...data.chess,...data.items}).map(([id,c])=>{
  const s=c.stats??{};
  const isChess=!!data.chess[id];
  const cv=isChess?cultivationOf(c,{}):null;
  const loadout=isChess?{...resolveLoadout({},c,id=>gd0.chess(id)),potential:cv?.potential??null,cultivate:cv?.cultivate??null}:null;
  const worn=isChess?loadoutRecord(c,loadout):c;
  const garrisons=(c.garrisonIds??[]).map(x=>data.garrisons[x]).filter(x=>x&&(['onGain','onPrice','onRefresh','onRoundStart','onPrepStart','onPrepEnd','onBattleResult','onSold','onMerge'].includes(eventFor(x))||hasShowTag(x.descRaw||x.desc))).map(g=>({
    id:g.garrisonId,uniformItems:uniformGarrisonItems(g),tag:hasShowTag(g.descRaw||g.desc),event:eventFor(g),key:g.effectKey,bb:g.bb??{},str:g.bbStr??{},requireActive:requireActiveOf(g),
    covered:(c.garrisonIds??[]).map(x=>data.garrisons[x]).filter(other=>other!==g&&other?.effectType==='SERVER_ADD_MULTIPLE_BOND'&&other.eventType===g.eventType&&other.desc===g.desc).flatMap(other=>(other.bbStr?.bond??'').split(',').map(x=>x.trim()))}));
  const traitEvents=Object.values(data.garrisons).filter(g=>g.operatorTrait?.charId===c.charId&&g.operatorTrait&&g.operatorTrait.elite===!!c.isGolden).flatMap(g=>(g.operatorTrait.spec.meta?.on??[]).map(v=>v.when));
  return [id,{tier:c.tier??1,prof:c.profession??'',pos:c.position??'',fly:!!c.canHitFly,
    damage:c.dmgType??'',hp:s.maxHp??0,atk:s.atk??0,def:s.def??0,res:s.res??0,block:s.blockCnt??0,bat:s.bat||1,
    unit:{s:worn?.stats??{},range:isChess?(attackRangeGrid(worn)??worn?.rangeGrid??[[0,0]]):[],pos:worn?.position,
      prof:worn?.profession,fly:!!worn?.canHitFly,damage:worn?.dmgType,high:!!worn&&(worn.position==='RANGED'||worn.position==='ALL'||meleeOnHighGround(worn)),
      placement:positionClass(c),slots:gd0.equipSlots(id),base:gd0.baseIdOf(id),gold:!!worn?.isGolden},garrisons,traitEvents,mergeCount:gd0.mergeCount(id),goldenId:isChess?gd0.goldenIdOf(id):undefined,
    fieldLoadout:isChess?loadout:null,placeableTokens:isChess?gd0.placeableTokens(id,loadout):[],
    sellPrice:isChess?gd0.sellPrice(id):undefined,
    equip:isChess?undefined:equipRule(c),
    needsBench:(c.garrisonIds??[]).some(id=>['act3autochess_gar_effect_switchcharinhand[trigger]','act3autochess_gar_effect_switchhand_triggergar'].includes(data.garrisons[id]?.effectKey)),
    bonds:c.bonds??[],giveBond:!!c.giveBondId}];
}));
const enemyStats=Object.fromEntries(Object.entries(data.enemies).map(([id,e])=>{
  const s=e.stats??{};
  return [id,{hp:s.maxHp||1000,atk:s.atk||200,def:s.def||0,res:s.res||0,spd:s.moveSpeed||1,
    fly:!!e.isFlyEnemy||s.motion==='FLY',rank:e.rank,lpr:s.lpr??0}];
}));
for(const id of Object.keys(data.config.modes)){
  const gd=new GameData(data,id);
  const normalRounds=Array.from({length:gd.bossRound},(_,i)=>i+1);
  const scales=normalRounds.map(r=>{
    const v=gd.enemyScale(r);
    return id==='mode_multi_abyss'||/^mode_single_\d+$/.test(id)
      ?[v?.hpMul??1,v?.atkMul??1,v?.speedMul??1]:[1,1,1];
  });
  const goods={chess:Object.fromEntries(gd.visibleChess.map(id=>[id,gd.chessPrice(id)])),
      items:Object.fromEntries(Object.values(gd.shopItemsByTier).flat().map(id=>[id,{tier:gd.item(id).tier,
        bond:gd.item(id).giveBondId??null,price:gd.itemPrice(id),cap:gd.itemPoolCopies(id)??null}]))};
  let priceBook=prices.findIndex(p=>JSON.stringify(p)===JSON.stringify(goods));
  if(priceBook<0){priceBook=prices.length;prices.push(goods);}
  const eligible=gd.bondIds.filter(b=>gd.bond(b)?.weight>0&&!gd.modeInactiveBonds.has(b));
  const bands=gd.bandIds().map(id=>[id,gd.startLp(id)]);
  modes[id]={solo:gd.isSolo,groups:gd.regulationBondDraw&&gd.isSolo,
    roundOne:{priceBook,reward:gd.rewardOffer(),goldenCopies:gd.goldenCopies,levels:Array.from({length:gd.maxShopLevel},(_,idx)=>({layout:gd.shopSlots(idx+1),upgrade:gd.upgradeBase(idx+1)??0})),
      income:gd.income(1),hasDiyBring:!!gd.diyBringLimits,
      r1Draft:gd.spRounds().includes(1),draftRounds:gd.spRounds(),incomes:normalRounds.map(r=>gd.income(r)),maxLevel:gd.maxShopLevel,lpCap:gd.lpCapPerRound,dp:gd.dp},
    core:eligible.filter(b=>gd.bond(b).isCore),addon:eligible.filter(b=>!gd.bond(b).isCore),
    off:[...gd.modeInactiveBonds].filter(b=>gd.bond(b)).sort(),
    bans:gd.bans(gd.difficulty),skips:gd.bandDraft.skipsPerPlayer,stock:stockCatalog(gd),bands,
    visible:{abyss:gd.difficulty==='ABYSS',bossRound:gd.bossRound,deployCap:gd.deployCap,
      upgrade:gd.maxShopLevel>1?gd.upgradeBase(1)??0:0,refresh:gd.refreshPrice||1,
      scales}};
}
const aliases={};
const difficulties={fast:'FAST',standard:'FUNNY',hazard:'NORMAL',extreme:'HARD',ultimate:'ABYSS'};
for(const fmt of ['alliance','solo_rapid','solo_standard']){
  for(const [name,difficulty] of Object.entries(difficulties)){
    const id=fmt==='solo_rapid'&&modes.mode_single_funny?'mode_single_funny':
      officialModeId(data.config,fmt==='alliance'?'coop':'solo',difficulty);
    if(id)aliases[fmt+'/'+name]=id;
  }
}
writeFileSync(process.argv[2]??'crates/ash-sim/src/opening_catalog.json',JSON.stringify({revision:rev,catalogs,modes,aliases,stageFacts,bondFacts,bandFacts,
  roundRules:{bandOpening,skills,prices,entries:data.factions.entries,cardStats,enemyStats,deputLayers,skillfulRefreshThreshold}})+'\n');
