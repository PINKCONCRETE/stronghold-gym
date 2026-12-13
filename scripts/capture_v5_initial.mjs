// Diagnostic preload used only on the frozen Node reference process.
import {appendFileSync} from 'node:fs';
import {getVersionData,setData} from '../third_party/stronghold-protocol/server/data.js';
import {rememberOfficialBounds} from '../third_party/stronghold-protocol/shared/plugins/officialBounds.js';
const data=getVersionData('act3autochess@V3_1_1',{log:{}});
setData(data);
rememberOfficialBounds(data);
const {Match}=await import('../third_party/stronghold-protocol/server/match/Match.js');
if (!process.env.ASH_MATCH_LIBRARY && process.env.ASH_INITIAL_OUT) {
  const start=Match.prototype.start;
  Match.prototype.start=function(...args) {
    const {data,log,scheduler,...options}=this.opts;
    const rng=Object.fromEntries(Object.entries(this).filter(([k,v])=>k.startsWith('rng')&&v?.state)
      .map(([k,v])=>[k,v.state()]));
    const players=this.order.map(p=>({seat:p.seat,view:p.privateView(),stats:p.stats}));
    const state={seed:this.seed,options,round:this.round,phase:this.phase,stage:this.stageId,
      boss:this.bossId,rng,players,wave:this.wave,pool:this.pool?.entries,itemDebt:this.itemPool?.debt,
      queue:this.sched._q?.map(({id,at,every,cancelled})=>({id,at,every,cancelled}))};
    appendFileSync(process.env.ASH_INITIAL_OUT,JSON.stringify(state,(_,v)=>
      v instanceof Map || v instanceof Set ? [...v] : v)+'\n');
    return start.apply(this,args);
  };
}
