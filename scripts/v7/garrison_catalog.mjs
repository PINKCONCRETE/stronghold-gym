import {registerHooks} from 'node:module';
import {buffParams,itemEffectKey,buffsOf} from '../../third_party/stronghold-protocol/server/sim/content/support/index.js';

// Read the frozen private range table and range-mode resolver as build-time constants.
const loader=registerHooks({load(url,context,next){
  const res=next(url,context);
  if(!url.endsWith('/garrisons/regulation.js?compile-bounds'))return res;
  return {...res,source:Buffer.from(res.source).toString()+
    '\nexport const fieldScope=it=>({mode:scopeMode(it),grid:GRIDS[it.bbStr.range_id]??[],excludeSelf:gridExcludesSelf(it)});'};
}});
const {fieldScope}=await import('../../third_party/stronghold-protocol/server/sim/content/garrisons/regulation.js?compile-bounds');
loader.deregister();
export function fieldDomains(data){
  const garrisons={};
  for(const [id,g] of Object.entries(data.garrisons)){
    if(g.eventType==='IN_BATTLE')garrisons[id]={record:g,...fieldScope({bb:g.bb??{},bbStr:g.bbStr??{},g})};
  }
  const items={};
  for(const [id,rec] of Object.entries(data.items)){
    if(itemEffectKey(id)!=='eff_acarm062')continue;
    const key='act1vautochess_equip_acarm003_global_buff';
    if(buffsOf(rec).some(b=>b.bbKey!==key))continue;
    const bb=buffParams(rec,key);
    if(bb && bb.prob>0 && bb.cold>0)items[id]={effect:'damaged_cold',prob:bb.prob,duration:bb.cold};
  }
  for (const id of ['chess_item_3_02_e_a', 'chess_item_2_10_e_a']) {
    const params = data.items[id]?.params;
    if (!params) throw new Error('Missing equipment parameters for ' + id);
    items[id] = params;
  }
  return {garrisons,items};
}
