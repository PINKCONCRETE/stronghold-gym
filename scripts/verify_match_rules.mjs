// Compare callback order, ownership gates and seat balances against the frozen implementations.
import assert from 'node:assert/strict';
import {resolve} from 'node:path';
import {getVersionData, setData} from '../third_party/stronghold-protocol/server/data.js';
import {rememberOfficialBounds} from '../third_party/stronghold-protocol/shared/plugins/officialBounds.js';
const data = getVersionData('act3autochess@V3_1_1',{log:{}});
setData(data);
rememberOfficialBounds(data);
const {VirtualScheduler} = await import('../third_party/stronghold-protocol/server/match/scheduler.js');
const {PlayerState} = await import('../third_party/stronghold-protocol/server/match/PlayerState.js');
const {SharedPool,SharedItemPool} = await import('../third_party/stronghold-protocol/server/match/pool.js');
const {createRng} = await import('../third_party/stronghold-protocol/server/sim/rng.js');

function timers() {
  const callbacks = [], snapshots = [];
  const s = new VirtualScheduler({start:43.5,onError:()=>{}});
  const view = () => snapshots.push([s.t,s.pending(),s._q.map(e=>[e.id,e.at,e.seq,e.cancelled])]);
  const timeout = (ms,name) => s.setTimeout(()=>callbacks.push(name),ms);
  let repeats = 0;
  const interval = s.setInterval(()=>{
    callbacks.push(++repeats);
    timeout(0,'nested');
    if (repeats === 3) s.clearInterval(interval);
  },2.5);
  s.clearTimeout(timeout(4,'cancelled'));
  for (const n of [NaN,Infinity,-5,0,0,2.5,7.5,2**31]) timeout(n,'t'+n);
  s.setTimeout(()=>{throw new Error('fixture');},5);
  view();
  while (s.nextAt() !== null) { view(); s.runNext(); view(); }
  s.setInterval(()=>{},1);
  s.dispose();
  view();
  return {callbacks,snapshots,errors:s.errors.map(e=>e.message),executed:s.executed};
}
function funds() {
  const s={funds:0,round:{spent:0},stats:{fundsGained:0,gold:0},writes:0,dirty(){this.writes++;}};
  const rows = [];
  for (const n of [21.8,-4.7,0,-0.1,2,-48,42,NaN,'8',Infinity,-Infinity]) {
    for (const key of ['addFunds','spend']) {
      const value=PlayerState.prototype[key].call(s,n);
      rows.push([key,value,s.funds,s.stats.fundsGained,s.stats.gold,s.round.spent,s.writes]);
    }
  }
  return rows;
}
function equipment() {
  // The shop has two equivalent tier-2 items, one tier-4 item and a private golden copy.
  const gd = {visibleChess:['x','y'],poolCopies:()=>8,tierOf:id=>id==='x'?2:4,
    baseIdOf:id=>id.replace(/\+$/,''), isGolden:id=>id.endsWith('+'),
    itemPoolCopies:id=>id==='b'?null:2, item:id=>({giveBondId:id==='b'?'heal':'guard'}),
    shopItemsByTier:{2:['a','b'],4:['c']}};
  const pool=new SharedPool(gd), seats=[0,1,2,3].map(()=>({hand:[],temp:[],board:new Map()}));
  const stock=new SharedItemPool(gd,()=>seats), rng=createRng(4351);
  const rows=[];
  for (let i=0;i<64;i++) {
    seats[0].temp = i%3 ? [{kind:'item',id:'a+'}] : [];
    seats[1].hand = i%4 ? [{kind:'item',id:'c'}] : [];
    seats[3].board.set('1,2',{kind:'chess',items:i%5 ? [{id:'c'}] : []});
    rows.push([pool.rollItem(rng,1+i%6,stock,i%2 ? new Set(['guard']) : null),rng.state()]);
  }
  return rows;
}
const reference=[timers(),funds(),equipment()];
process.env.ASH_MATCH_LIBRARY=resolve(process.argv[2]);
const {counts}=await import('../src/ash_sim/node_worker/native_match.mjs');
assert.deepEqual([timers(),funds(),equipment()],reference);
assert.equal(counts.equipment,64);
console.log(JSON.stringify({timer_callbacks:reference[0].executed,ledger_actions:reference[1].length,
  equipment_draws:reference[2].length,counts}));
