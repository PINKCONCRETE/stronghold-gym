// Offline differential. Each response comes from a Rust process with no Node callbacks.
import assert from 'node:assert/strict';
import {spawn,spawnSync} from 'node:child_process';
import {createHash} from 'node:crypto';
import {createInterface} from 'node:readline';
import {once} from 'node:events';
import {fileURLToPath} from 'node:url';
import {getVersionData, setData} from '../../../third_party/stronghold-protocol/server/data.js';
import {GameData} from '../../../third_party/stronghold-protocol/server/match/gamedata.js';
import {setupMatchWaves, buildNormalWave, buildBossWave, buildUniteWave} from '../../../third_party/stronghold-protocol/server/match/waves.js';
import {createRng} from '../../../third_party/stronghold-protocol/server/sim/rng.js';

const data = getVersionData('act3autochess@V3_1_1', {log:{}});
setData(data);
const protocol = fileURLToPath(new URL('../../../third_party/stronghold-protocol',import.meta.url));
const proc = spawn(process.argv[2], ['wave-plans',protocol], {stdio:['pipe','pipe','inherit']});
const done = once(proc,'close');
const lines = createInterface({input:proc.stdout,crlfDelay:Infinity})[Symbol.asyncIterator]();
const seeds = [0, 1, 4294967295, 603, 97319, 97320, 88006];
const digest = createHash('sha256');
let matches = 0, waves = 0, actions = 0, units = 0;
try {
  for (const id of Object.keys(data.config.modes)) {
    const gd = new GameData(data,id);
    for (const seed of seeds) {
      proc.stdin.write(JSON.stringify([id,seed])+'\n');
      const rng=createRng(seed);
      const setup=setupMatchWaves(gd,rng);
      const arm=await lines.next();
      assert.equal(arm.done,false,`early EOF for ${id}/${seed}`);
      const actual=JSON.parse(arm.value);
      assert.deepEqual(actual.setup,JSON.parse(JSON.stringify(setup)),`setup ${id}/${seed}`);
      assert.equal(actual.rng,rng.state(),`rng ${id}/${seed}`);
      let i=0;
      for (let r=1;r<=(gd.hiddenRound ?? gd.bossRound);r++) {
        const bossId = r===gd.bossRound ? setup.bossId : r===gd.hiddenRound ? setup.hiddenBossId : null;
        for (const solo of (bossId ? [false,true] : [false])) {
          const w=bossId ? buildBossWave(gd,rng,setup,r,{bossId,solo}) : buildNormalWave(gd,rng,setup,r);
          const {pick,entries,...field}=w;
          assert.deepEqual(actual.waves[i++],JSON.parse(JSON.stringify(field)),`field ${id} seed ${seed} round ${r} solo ${solo}`);
          waves++;
          actions+=w.actions.length;
          units+=w.spawns.reduce((n,s)=>n+s.count,0);
        }
      }
      assert.equal(actual.waves.length,i);
      assert.equal(rng.state(),actual.rng);
      digest.update(arm.value+'\n');
      matches++;
    }
  }
  proc.stdin.end();
  assert.equal((await done)[0],0);
} finally {
  proc.kill();
}
console.log(JSON.stringify({modes:Object.keys(data.config.modes).length,seeds,matches,waves,actions,units,sha256:digest.digest('hex')}));

const gd=new GameData(data,'mode_multi_abyss');
const leaks=Object.keys(data.enemies).flatMap((enemyKey,i)=>[
  {enemyKey,sourcePlayerId:'s'+(i%4),mods:i%3?null:{hpMul:1.5},isToken:i%11===0},
  {enemyKey,sourcePlayerId:'s'+((3+i)%4),tag:'bounty',bounty:{coins:3,ownerPlayerId:'collector'}},
]);
const requests=[[],[...leaks].reverse(),leaks,[{enemyKey:'absent'},...leaks.slice(0,7)]]
  .flatMap(rows=>[1,2].map(helpers=>[helpers,rows]));
const replay=spawnSync(process.argv[2],['unite-plans',protocol],{
  input:requests.map(r=>JSON.stringify(r)).join('\n')+'\n',maxBuffer:64*1024*1024,encoding:'utf8'});
assert.equal(replay.status,0,replay.stderr);
const actual=replay.stdout.trim().split(/\r?\n/).map(row=>JSON.parse(row));
assert.equal(actual.length,requests.length);
let reentries=0;
for (const [i,[helpers,rows]] of requests.entries()) {
  const expected=buildUniteWave(gd,rows,helpers,120);
  assert.deepEqual(actual[i],JSON.parse(JSON.stringify(expected)));
  reentries+=expected.spawns.length;
}
console.log(JSON.stringify({uniteCases:requests.length,reentries}));
