import {getVersionData, setData} from '../../../third_party/stronghold-protocol/server/data.js';
import {rememberOfficialBounds} from '../../../third_party/stronghold-protocol/shared/plugins/officialBounds.js';
import {createRng} from '../../../third_party/stronghold-protocol/server/sim/rng.js';
import {SharedPool, SharedItemPool} from '../../../third_party/stronghold-protocol/server/match/pool.js';

const data = getVersionData('act3autochess@V3_1_1', {log:{}});
setData(data);
rememberOfficialBounds(data);
const {GameData} = await import('../../../third_party/stronghold-protocol/server/match/gamedata.js');
for (const mode of ['mode_multi_abyss', 'mode_single_20']) {
  const gd = new GameData(data, mode);
  for (const seed of [1, 22, 67, 603]) {
    const banned = gd.visibleChess.filter((_, i) => (seed+i) % 7 === 0);
    const pool = new SharedPool(gd, {banned});
    const ids = [...pool.entries.keys()];
    const counts = () => [...pool.entries.values()].map(e => e.left);
    const initial = counts();
    const driver = createRng(seed+170), shop = createRng(seed), equipment = createRng(seed+11);
    const itemIds = Object.values(gd.shopItemsByTier).flat();
    const bondIds = [...new Set(itemIds.map(id => gd.item(id).giveBondId).filter(Boolean))];
    const ops = [];
    for (let i = 0; i < 256; i++) {
      const id = Math.floor(driver()*ids.length);
      const count = 1+Math.floor(driver()*100);
      const kind = ['show', 'grant', 'give'][i%3];
      const changed = kind === 'give' ? pool.give(ids[id], count)
        : pool.take(ids[id], count, {overdraw:kind === 'show'});
      const level = i % 7, tier = i%5===0 ? i%8 : null;
      const rolled = pool.roll(shop, {maxTier:level, tier});
      const available = itemIds.filter((id, j) => i%13 !== 0 && (i+j)%5<2);
      const allowed = new Set(available);
      const stock = new SharedItemPool(gd, () => []);
      stock.canGain = id => allowed.has(id);
      const bias = i%2 && bondIds.length ? [bondIds[i%bondIds.length]] : [];
      const item = pool.rollItem(equipment,level,stock,new Set(bias));
      ops.push({kind,id,count,changed,raw:pool.entries.get(ids[id]).left,level,tier,
        rolled:rolled === null ? null : ids.indexOf(rolled),state:shop.state(),
        available,bias,item,item_state:equipment.state()});
    }
    console.log(JSON.stringify({mode,seed,banned,ids,initial,ops}));
  }
}
