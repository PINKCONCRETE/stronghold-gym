// Immutable tables used during native bond installation. No players or battle state here.
import {buffParams,isCoreBond} from '../../third_party/stronghold-protocol/server/sim/content/support/index.js';
import {normalizeToken} from '../../third_party/stronghold-protocol/server/sim/simdata.js';
import {resolveProfile} from '../../third_party/stronghold-protocol/server/sim/professions.js';
import {lethaniaSummon} from '../../third_party/stronghold-protocol/server/sim/content/bonds/lethania.js';
import {fingerprint} from './closure_rules.mjs';
export function bondCatalog(data,ds) {
  const ids={kjeragShip:'act1autochess_bond_eff_kjerag',lethaniaShip:'act3autochess_bond_eff_lethania',soloShip:'env_gbuff_new',suntShip:'env_gbuff_new',maniShip:'env_gbuff_new',steadShip:'env_gbuff_new',indomShip:'env_gbuff_new'};
  const bonds={};
  for(const [id,key] of Object.entries(ids)){
    const rec=data.bonds[id];
    bonds[id]={core:isCoreBond(id),thresholds:rec.thresholds,effect:rec.effectId,
      params:buffParams(rec,key)??buffParams(data.effects[rec.effectId],key)??{}};
  }
  const summons={};
  for(const key of ['enemy_9025_aclts','enemy_9026_acltm']) {
    const raw=ds.getEnemy(key)?.raw;
    if(!raw)continue;
    const opts=lethaniaSummon(key,raw),d=normalizeToken(key,opts.def);
    const profile=JSON.parse(JSON.stringify(resolveProfile(d,opts.kit.trait),(_k,v)=>typeof v==='function'?{$callback:fingerprint(v)}:v));
    summons[key]={name:d.name,tier:d.tier,spine:d.spine,avatar:d.avatar,stats:d.stats,overrides:opts.stats,profile,
      bleed:d.talents[0]?.bb?.['Bleeding.hp_ratio']??0,interval:d.talents[0]?.bb?.['Bleeding.interval']??1,
      damage:d.dmgType,abnormal:d.abnormal,untargetable:d.untargetable,skill:d.skill,immune:[...(d.immune??[])],tags:d.tags??[],nation:d.raw?.nationId??null,bonds:d.bonds??[]};
  }
  return {bonds,summons};
}
