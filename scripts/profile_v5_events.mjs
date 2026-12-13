// Digest actual ordered callback dispatches from the six R13/R14 fields, in a separate run.
import {writeFileSync} from 'node:fs';
import {createHash} from 'node:crypto';
import {getVersionData,setData} from '../third_party/stronghold-protocol/server/data.js';
import {rememberOfficialBounds} from '../third_party/stronghold-protocol/shared/plugins/officialBounds.js';
const data=getVersionData('act3autochess@V3_1_1',{log:{}});
setData(data);
rememberOfficialBounds(data);
if(process.env.ASH_MATCH_LIBRARY) await import('../src/ash_sim/node_worker/native_match.mjs');
const {skillCounts}=await import('../src/ash_sim/node_worker/skill_state.mjs');
const {buffCounts}=await import('../src/ash_sim/node_worker/battle_kernels.mjs');
const {Match}=await import('../third_party/stronghold-protocol/server/match/Match.js');
const {Battle}=await import('../third_party/stronghold-protocol/server/sim/Battle.js');
const {SkillRuntime}=await import('../third_party/stronghold-protocol/server/sim/skills.js');
const tracked=new WeakMap(), records=[];
const make=Match.prototype.newBattle;
Match.prototype.newBattle=function(opts, flags) {
  const b=make.call(this,opts,flags);
  if(this.round>=13){
    const row={round:this.round,kind:b.kind,field:b.fieldId,preview:!!flags?.preview,
      sha:createHash('sha256'),counts:{},skills:{},examples:[]};
    tracked.set(b,row);
    records.push(row);
  }
  return b;
};
function note(row, event) {
  row.sha.update(JSON.stringify(event)+'\n');
  row.counts[event[1]]=(row.counts[event[1]]??0)+1;
  if(row.examples.length<45 && event[1]!=='tick') row.examples.push(event);
}
const emit=Battle.prototype.emit;
Battle.prototype.emit=function(name,ctx){
  const row=tracked.get(this);
  if(row) note(row,[this.tickCount,name,this._emitDepth,ctx?.source?.id,ctx?.target?.id,
    ctx?.unit?.id,ctx?.enemy?.id,ctx?.blocker?.id,ctx?.killer?.id,ctx?.amount,ctx?.reason]);
  return emit.call(this,name,ctx);
};
const activate=SkillRuntime.prototype.activate;
SkillRuntime.prototype.activate=function(...args){
  const ok=activate.apply(this,args);
  const row=tracked.get(this.battle);
  if(ok && row){
    row.skills[this.id]=(row.skills[this.id]??0)+1;
    note(row,[this.battle.tickCount,'activated',this.unit.id,this.id,this.sp,this.charges]);
  }
  return ok;
};
process.on('exit',()=>{
  const rows=records.map(({sha,...fields})=>({...fields,sha256:sha.digest('hex')}));
  const arm=process.env.ASH_MATCH_LIBRARY?'hybrid':'node';
  writeFileSync(process.env.ASH_EVENT_PREFIX+'-'+arm+'.json',JSON.stringify(rows),{flag:'wx'});
  if(arm==='hybrid' && skillCounts)
    writeFileSync(process.env.ASH_EVENT_PREFIX+'-counts.json',JSON.stringify(skillCounts),{flag:'wx'});
  if(arm==='hybrid' && buffCounts)
    writeFileSync(process.env.ASH_EVENT_PREFIX+'-buff-counts.json',JSON.stringify(buffCounts),{flag:'wx'});
});
