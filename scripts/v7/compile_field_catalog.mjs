// Offline compiler. Its only inputs are pinned version tables and static rule registries.
// No Battle, Unit, match, dynamic field state or random generator is constructed.
import {rev} from './catalog_source.mjs';
import {writeFileSync} from 'node:fs';
import {getVersionData, setData} from '../../third_party/stronghold-protocol/server/data.js';
import {rememberOfficialBounds} from '../../third_party/stronghold-protocol/shared/plugins/officialBounds.js';
import {DataSource} from '../../third_party/stronghold-protocol/server/sim/simdata.js';
import {Grid} from '../../third_party/stronghold-protocol/server/sim/grid.js';
import {OBSTACLE_DEVICES} from '../../third_party/stronghold-protocol/server/sim/constants.js';
import {fieldDomains} from './garrison_catalog.mjs';
import {bondCatalog} from './bond_catalog.mjs';
import {bodyCatalog} from './body_catalog.mjs';
import {operatorCatalog} from './operator_catalog.mjs';
import {fingerprint} from './closure_rules.mjs';
import {resolveProfile} from '../../third_party/stronghold-protocol/server/sim/professions.js';

const data = getVersionData('act3autochess@V3_1_1',{log:{}});
setData(data);
rememberOfficialBounds(data);
const ds = new DataSource(data,null);
const {KITS} = await import('../../third_party/stronghold-protocol/server/sim/content/enemies.js');
const {REGULATION_KITS} = await import('../../third_party/stronghold-protocol/server/sim/content/enemies/regulation.js');
const {splitRegistrations}=await import('./split_enemy_rules.mjs');
const split=await splitRegistrations(KITS,REGULATION_KITS);
const {BOSS_KITS} = await import('../../third_party/stronghold-protocol/server/sim/content/bosses.js');
const {REGULATION_BOSS_KITS} = await import('../../third_party/stronghold-protocol/server/sim/content/regulation-bosses.js');
const {TERRAIN} = await import('../../third_party/stronghold-protocol/server/sim/content/devices.js');
const {BATTLE_BUFF_KEYS,isMapCharBuff,AMEDIC_BAND,amedicVariants} = await import('../../third_party/stronghold-protocol/server/sim/content/bands/battle.js');
const {buffsOf} = await import('../../third_party/stronghold-protocol/server/sim/content/support/index.js');
const medicVariants=Object.fromEntries(Object.entries(data.bands).filter(([id,b])=>(b.effectRef??id)===AMEDIC_BAND)
  .map(([id,b])=>[id,amedicVariants(b.effectRef===AMEDIC_BAND?id:AMEDIC_BAND)]));
const medicKeys=new Set(Object.values(medicVariants).flatMap(rows=>rows.flatMap(v=>v.chars)));
function staticValue(v){
  if(typeof v==='function')return {$callback:fingerprint(v)};
  if(v===undefined)return {$undefined:true};
  if(typeof v==='number' && !Number.isFinite(v))return {$number:String(v)};
  if(Array.isArray(v))return v.map(staticValue);
  if(v instanceof Set)return {$set:[...v].map(staticValue)};
  if(v instanceof Map)return {$map:[...v].map(([k,x])=>[staticValue(k),staticValue(x)])};
  return v&&typeof v==='object'?Object.fromEntries(Object.entries(v).map(([k,x])=>[k,staticValue(x)])):v;
}
const medicDefs=Object.fromEntries([...medicKeys].map(key=>{
  const d=ds.getToken(key);
  return [key,{skill:d.skill,profile:staticValue(resolveProfile(d,{})),talents:d.talents,immune:[...d.immune],tags:d.tags??[]}];
}));
function enemy(key) {
  const d=ds.getEnemy(key);
  const pick=(o,keys)=>Object.fromEntries(keys.filter(k=>o[k]!=null).map(k=>[k,o[k]]));
  const e=pick(d,['key','name','rank','spine','avatar','voice','golden','tier','motion','dmgType','applyWay','attackAnim','attackMoves','tags','maxHp','atk','def','res','aspd','bat','moveSpeed','tauntLevel','massLevel','hpRecoveryPerSec','rangeRadius','blockCnt','lpr','notCountInTotal','hitArea']);
  const builderKey=d.raw?.effectRef??key;
  const builder=KITS[builderKey]??REGULATION_KITS[builderKey];
  const factory=builder?fingerprint(builder):null;
  return {...e,staticBody:!!d.staticBody,immune:[...d.immune],ability:{factory,...split.get(builder),
    ...(factory==='ec99c80f86c0fe51e1e41790ac8af684934d48601e8d5a743a4f701466285416'?{rawRangeRadius:d.raw?.stats?.rawRangeRadius??null}:{}),
    bossFactory:!!(BOSS_KITS[key]||REGULATION_BOSS_KITS[key]),talents:d.talent,strings:d.raw?.talents?.bbStr??{},
    skills:d.skills.map(s=>s&&Object.fromEntries(['prefabKey','cooldown','initCooldown','spCost','priority','bb','bbStr'].filter(k=>k in s).map(k=>[k,s[k]])))}};
}
function stage(id) {
  const s=ds.getStage(id);
  const g=new Grid(s,{r0:0,r1:18,c0:0,c1:20});
  const devices=s.devices.map(d=>({role:d.role,key:d.key,row:d.row,col:d.col,dir:d.dir,
    active:typeof d.raw.active==='boolean'?d.raw.active:!d.hidden&&d.active!==false,
    ...(d.role==='cannon' && d.key==='trap_196_cnnon'?{name:d.name,cannon:d.raw.cannon,stats:d.raw.stats}:{}),
    ...(d.role==='blower'?{tiles:d.raw.rangeTiles??[],bb:d.raw.skill?.bb??s.special?.blower?.bb??{}}:{})}));
  return {layers:g.tiles.map((t,k)=>(t.pass==='ALL'?1:0)|(g.unblockable[k]?2:0)|(g.deepWater[k]?4:0)|
    (t.pass!=='NONE'?8:0)|(t.terrain==='infection'?16:0)|(t.height==='LOW'?96:0)),terrain:g.tiles.map(t=>TERRAIN[t.terrain]??0),
    special:Object.fromEntries(['start','end','telin','telout'].map(k=>[k,g.specialTiles(k)])),devices,
    ...(s.special?.speedup || devices.some(d=>d.active && d.role==='crate' && d.key==='trap_1105_accrate') ? {
      obstacleTerrain:{mire:s.special?.mire,infection:s.special?.infection?.bb,duelGrass:s.special?.duelGrass,speedup:s.special?.speedup}
    } : {}),
    medicSlots:(s.raw?.mapChars??s.mapChars??[]).filter(m=>medicKeys.has(m.key)&&Array.isArray(m.pos))
      .map(m=>({key:m.key,pos:m.pos,dir:m.dir??'RIGHT',multi_only:/multi_only/.test(String(m.alias))}))};
}
const transform=(o,f)=>Object.fromEntries(Object.keys(o).sort().map(k=>[k,f(k,o[k])]));
const combatBuffs=o=>buffsOf(o).filter(b=>BATTLE_BUFF_KEYS.includes(b.bbKey)||b.key==='auto_chess_change_map'||isMapCharBuff(b))
  .map(b=>({key:b.key==='auto_chess_change_map'?b.key:b.bbKey??b.key,params:b.p}));
// These kits use native handlers. Keep only their inputs, and take them from
// the same validated data object as the rest of the field catalog.
const kitInputs = {};
for (const slot of ['1_11_b','1_13_b','1_18_b','2_01_a','2_02_a','2_03_a','2_06_a','2_07_a','2_08_a','2_11_a','2_12_a','2_15_a','2_16_a','2_18_a','2_19_a','2_23_a','2_24_a']) {
  const id = 'chess_char_' + slot;
  const {charId, skill, garrisonIds, talents, trait, module, stats, rangeGrid} = data.chess[id];
  if (!skill || !garrisonIds || !talents) throw new Error('Missing operator parameters for ' + id);
  kitInputs[id] = {charId, skill, garrisonIds, talents, trait, module, stats, rangeGrid};
}
const catalog={revision:rev,kitInputs,medicVariants,medicDefs,obstacleDevices:OBSTACLE_DEVICES,...fieldDomains(data),...bondCatalog(data,ds),...operatorCatalog(data,ds),bodies:bodyCatalog(data,ds),enemies:transform(data.enemies,enemy),stages:transform(data.stages,stage),
  exclusions:Object.fromEntries(Object.entries(data.effects).flatMap(([id,e])=>e.buffs?.[0]?.bbStr?.enemy_exclude?[[id,e.buffs[0].bbStr.enemy_exclude.split('|')]]:[])),
  bands:transform(data.bands,(_k,b)=>combatBuffs(b)),commands:transform(Object.fromEntries(Object.entries(data.effects).filter(([id])=>id.startsWith('aceffect_band_'))),(_k,e)=>combatBuffs(e)),
  noStack:Object.keys(data.bonds).filter(id=>data.bonds[id].noStack)};
const out=process.argv[2]??'crates/ash-sim/src/raw_field/catalog.json';
writeFileSync(out,JSON.stringify(catalog)+'\n');
