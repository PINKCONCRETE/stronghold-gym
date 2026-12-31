// Immutable tables used during native bond installation. No players or battle state here.
import {buffParams,isCoreBond} from '../../third_party/stronghold-protocol/server/sim/content/support/index.js';
import {normalizeToken} from '../../third_party/stronghold-protocol/server/sim/simdata.js';
import {resolveProfile} from '../../third_party/stronghold-protocol/server/sim/professions.js';
import {lethaniaSummon} from '../../third_party/stronghold-protocol/server/sim/content/bonds/lethania.js';
import {fingerprint} from './closure_rules.mjs';

// Only the initial skill is audited here. Progress is a match view. The
// replacement table is indexed by effect id, not by the name of a bond.
function commandViews(data) {
  const views = {};
  for (const band of Object.values(data.bands)) {
    const effect = data.effects[band.effectId];
    const skill = band.skills?.find(s => s.effectId === band.effectId);
    if (!effect || !skill) continue;
    const overrides = {};
    let progress = null;
    if (skill.next && skill.unlockType === 'band_skill_load_by_coin_cost') {
      progress = ['spend', Number(skill.unlockParam[0])];
    }
    for (const {key, bb, bbStr} of [...band.buffs, ...effect.buffs]) {
      switch (key) {
        case 'auto_chess_effect_replace': Object.assign(overrides, bbStr); break;
        case 'gain_bond_cnt_shop_up_discount': progress = ['shop-discount', bb.count]; break;
        case 'buy_bond_char_cnt_gain_equip': progress = ['purchase', bb.count]; break;
        case 'buy_bond_char_gain_coin': progress = ['income', bb.max_count]; break;
        case 'n_round_refresh_cnt_gain_coin': progress = ['refresh-income', bb.refresh_count]; break;
        case 'round_buy_bond_char_price': progress = ['discount', 1]; break;
        case 'promote_equip_extra_award': progress = ['equipment-merge', bb.n]; break;
        case 'sell_char_swap_shop_char': progress = ['exchange', 1]; break;
        case 'refresh_shop_count_gain_coin_bond_char_chess':
          progress = {refreshes:bb.refresh_count, awards:bb.max_count};
          break;
        case 'shop_up_bond_refresh_once':
          progress = {upgrades:new Set(bbStr.lvlist.split(',').map(Number)).size};
          break;
      }
    }
    const targets = [];
    for (const [source, destination] of Object.entries(overrides)) {
      const ids = Object.keys(data.bonds).filter(id => data.bonds[id].effectId === source);
      if (!ids.length || !data.effects[destination]) throw new Error(`unknown bond replacement on ${band.bandId}`);
      targets.push(...ids);
    }
    if (progress || targets.length) views[band.bandId] = {command:band.effectId, progress, overrides, targets};
  }
  return views;
}

export function bondCatalog(data,ds) {
  const ids={kjeragShip:'act1autochess_bond_eff_kjerag',lethaniaShip:'act3autochess_bond_eff_lethania',
    soloShip:'env_gbuff_new',suntShip:'env_gbuff_new',maniShip:'env_gbuff_new',steadShip:'env_gbuff_new',
    indomShip:'env_gbuff_new',skillfulShip:'env_gbuff_new',swiftShip:'env_gbuff_new',deputShip:'env_gbuff_new',
    emptyShip:'env_gbuff_new'};
  const bonds={};
  for(const [id,key] of Object.entries(ids)){
    const rec=data.bonds[id];
    bonds[id]={core:isCoreBond(id),thresholds:rec.thresholds,effect:rec.effectId,
      params:buffParams(rec,key)??buffParams(data.effects[rec.effectId],key)??{}};
  }
  for (const id of ['arcaneShip', 'preciShip', 'docShip']) {
    const rec = data.bonds[id];
    if (!rec?.bb) throw new Error('Missing bond parameters for ' + id);
    bonds[id] = {core:isCoreBond(id), thresholds:rec.thresholds, effect:rec.effectId, params:rec.bb};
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
  return {bonds,summons,commandViews:commandViews(data)};
}
