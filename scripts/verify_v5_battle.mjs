// Differential tile buckets, insertion order, block contact and buff callback mutation.
import assert from 'node:assert/strict';
import {dlopen} from 'node:ffi';
import {BattleQueries} from '../third_party/stronghold-protocol/server/sim/battle/queries.js';
import {BattleBlocking} from '../third_party/stronghold-protocol/server/sim/battle/blocking.js';
import {BattleStatus} from '../third_party/stronghold-protocol/server/sim/battle/status.js';
import {installColliderIndex} from '../src/ash_sim/node_worker/collider_index.mjs';
import {installBattleKernels, installNativeBuffs, tickBuffs} from '../src/ash_sim/node_worker/battle_kernels.mjs';

const sig = (...args) => ({return:'i32', arguments:args});
const {functions:native} = dlopen(process.argv[2], {
  ash_collider_tiles:sig('buffer','buffer','u32'),
  ash_collider_tiles_simd:sig('buffer','buffer','u32'),
  ash_block_neighbors:sig('buffer','u32','u8'),
  ash_status_prefix:sig('buffer','u32','f64'),
});
class Indexed extends BattleQueries {}
class Simd extends BattleQueries {}
class Blocked extends BattleBlocking {}
installColliderIndex(Indexed, native);
installColliderIndex(Simd, {ash_collider_tiles:native.ash_collider_tiles_simd});
installBattleKernels(Blocked, native);
function tiles(type) {
  return Object.assign(new type(), {_eb:Array.from({length:399},()=>[]),
    _et:Array.from({length:399},()=>[]), _ebUsed:[], _etUsed:[]});
}
const bucket = [BattleQueries, Indexed, Simd].map(tiles);
const offsets = [-0.6,-0.5,-0.4,-0.1,0,0.1,0.4-1e-9,0.4,0.4+1e-9,0.49,0.5,0.6];
let locations = 0, contacts = 0;
for (const y of [-1,0,1,9,17,18,19]) for (const x of [-1,0,1,10,19,20,21]) {
  const units = offsets.flatMap(dy=>offsets.map(dx=>({x:x+dx,y:y+dy,alive:true})));
  units.push({x,y,alive:false},{x,y,alive:true,hidden:true});
  for (const battle of bucket) {
    battle.enemies = units.map((e,id)=>({...e,id}));
    battle._buildEnemyIndex();
  }
  const compact = b => [b._ebUsed, b._etUsed, b._eb.map(a=>a.map(e=>e.id)),
    b._et.map(a=>a.map(e=>e.id)), b.enemies.map(e=>e._ebMulti)];
  for (const other of bucket.slice(1)) assert.deepEqual(compact(other),compact(bucket[0]));
  locations += units.length;
  const boards = [BattleBlocking, Blocked].map(Type => Object.assign(new Type(), {
    _occ:Array.from({length:399},(_,id)=>({id,mem:{},s:{blockRadiusScale:0.23},blocking:[]})),
    _hooks:{},_blockerFor:()=>true,
  }));
  for (const e of units) for (const fly of [false,true]) {
    const result = boards.map(b=>{
      const enemy = {...e,s:{flags:{}},isFlying:fly};
      return [b._checkBlock(enemy),enemy.blockedBy?.id,enemy.moving];
    });
    assert.deepEqual(result[0],result[1]); contacts++;
  }
}
function buffCase(fn) {
  const hits = [];
  const u = {alive:true,deployed:true,buffs:[],s:{hpRegen:1,maxHp:100},hp:99};
  const b = {units:[u],_safe:f=>f(),_removeBuffAt:(unit,i)=>unit.buffs.splice(i,1),
    heal:(a,t,amount)=>{hits.push(['heal',amount]);t.hp+=amount;}};
  const passive = {timeLeft:Infinity}, finite = {timeLeft:2.5};
  const later = {timeLeft:1, onTick:()=>hits.push('later')};
  const expire = {timeLeft:1, onExpire:()=>{hits.push('expire');u.buffs.push({timeLeft:3});}};
  const mutate = {timeLeft:1,interval:0.25,_acc:0,onTick:()=>{
    hits.push('tick');
    const i = u.buffs.indexOf(later);
    if (i>=0) u.buffs.splice(i,1);
  }};
  u.buffs.push(passive,finite,expire,mutate,later);
  for (let i=0;i<4;i++) fn.call(b,1);
  return [hits,u.hp,u.buffs.map(v=>v.timeLeft)];
}
assert.deepEqual(buffCase(tickBuffs),buffCase(BattleStatus.prototype._tickBuffs));
class Timed extends BattleStatus {}
installNativeBuffs(Timed,native);
assert.deepEqual(buffCase(Timed.prototype._tickBuffs),buffCase(BattleStatus.prototype._tickBuffs));
console.log(JSON.stringify({locations,contacts,buffMutation:true,nativeBuffTimers:true,scalarAndSimd:true}));
