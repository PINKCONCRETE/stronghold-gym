// Offline preload for the frozen R13 policy tape. Snapshot constructor inputs before the first tick.
import {writeFileSync} from 'node:fs';
import {gzipSync} from 'node:zlib';
import {createHash} from 'node:crypto';
import {getVersionData,setData} from '../third_party/stronghold-protocol/server/data.js';
import {rememberOfficialBounds} from '../third_party/stronghold-protocol/shared/plugins/officialBounds.js';
const data=getVersionData('act3autochess@V3_1_1',{log:{}});
setData(data);
rememberOfficialBounds(data);
const {Match}=await import('../third_party/stronghold-protocol/server/match/Match.js');
const {Battle}=await import('../third_party/stronghold-protocol/server/sim/Battle.js');
const {SkillRuntime}=await import('../third_party/stronghold-protocol/server/sim/skills.js');
const rows=[], tracked=new WeakMap();
const create=Match.prototype.newBattle;
Match.prototype.newBattle=function(opts,flags){
  const field=create.call(this,opts,flags);
  if (!flags?.preview && !field.sharedBoss && ['normal','unite'].includes(opts.kind)) {
    const {data,logger,...input}=field.opts;
    const json=JSON.stringify(input,(_key,value)=>{
      if ((typeof value==='number' && !Number.isFinite(value)) || typeof value==='function')
        throw new Error('Non-serializable independent field');
      return value;
    });
    const rng=Object.fromEntries(['rngSetup','rngShop','rngWaves','rngDraft','rngBots','rngMeta'].map(k=>[k,this[k].state()]));
    const row={matchSeed:this.seed,round:this.round,fieldId:field.fieldId,initial:JSON.parse(json),
      matchRng:rng,initialFieldRng:field.rng.state(),actions:[],peakEntities:0,peakSummons:0,equippedCasts:0};
    rows.push(row);
    tracked.set(field,row);
  }
  return field;
};
const activate=SkillRuntime.prototype.activate;
SkillRuntime.prototype.activate=function(...args){
  const ok=activate.apply(this,args);
  const row=tracked.get(this.battle);
  if (ok && row && this.unit.items?.length) row.equippedCasts++;
  return ok;
};
const step=Battle.prototype.step;
Battle.prototype.step=function(...args){
  const result=step.apply(this,args);
  const row=tracked.get(this);
  if (row) {
    row.peakEntities=Math.max(row.peakEntities,this.units.length);
    row.peakSummons=Math.max(row.peakSummons,this.allyUnits.filter(u=>u.alive && u.kind==='token').length);
    if (this.finished) {
      row.ticks=this.tickCount;
      row.finalFieldRng=this.rng.state();
      row.terminalSha256=createHash('sha256').update(JSON.stringify(this.result())).digest('hex');
      row.errors=this.errorCount;
    }
  }
  return result;
};
process.on('exit',()=>{
  if (!rows.length || rows.some(r=>!r.terminalSha256 || r.errors)) throw new Error('Incomplete field capture');
  writeFileSync(process.env.ASH_V6_FIELDS,gzipSync(JSON.stringify(rows)),{flag:'wx'});
});
