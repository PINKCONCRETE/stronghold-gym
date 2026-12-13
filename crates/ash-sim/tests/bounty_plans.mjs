// Differential across full modes and both Boss formations, including flight, payout and count limits.
import assert from 'node:assert/strict';
import {spawn} from 'node:child_process';
import {once} from 'node:events';
import {createInterface} from 'node:readline';
import {fileURLToPath} from 'node:url';
import {getVersionData,setData} from '../../../third_party/stronghold-protocol/server/data.js';
import {GameData} from '../../../third_party/stronghold-protocol/server/match/gamedata.js';
import {setupMatchWaves,buildNormalWave,buildBossWave,withBounties,bossFieldSpawns} from '../../../third_party/stronghold-protocol/server/match/waves.js';
import {createRng} from '../../../third_party/stronghold-protocol/server/sim/rng.js';

const data=getVersionData('act3autochess@V3_1_1',{log:{}});
setData(data);
const protocol=fileURLToPath(new URL('../../../third_party/stronghold-protocol',import.meta.url));
const proc=spawn(process.argv[2],['bounty-plans',protocol],{stdio:['pipe','pipe','inherit']});
const exited=once(proc,'close');
const lines=createInterface({input:proc.stdout,crlfDelay:Infinity})[Symbol.asyncIterator]();
const keys=Object.keys(data.enemies);
let cases=0,units=0;
try {
  for (const id of Object.keys(data.config.modes)) {
    const gd=new GameData(data,id), seed=97319, rng=createRng(seed), setup=setupMatchWaves(gd,rng);
    for (let round=1;round<=(gd.hiddenRound??gd.bossRound);round++) {
      const bossId=round===gd.bossRound?setup.bossId:round===gd.hiddenRound?setup.hiddenBossId:null;
      const boss=!!bossId;
      for (const solo of (boss?[false,true]:[false])) {
        const wave=boss?buildBossWave(gd,rng,setup,round,{solo,bossId}):buildNormalWave(gd,rng,setup,round);
        const seats=Array.from({length:boss&&!solo?2:1},(_,i)=>({
          playerId:'p_'+i,bounties:['enemy_1005_yokai','enemy_1007_slime',keys[cases%keys.length], 'absent'].map((key,j)=>({
            id:'b'+j,card:{enemyKey:key,count:[3,21,0,1][j],coin: i===0?7.75:2,payout:j===1?'perfect':'kill'}
          }))
        }));
        proc.stdin.write(JSON.stringify([id,seed,round,solo,boss,seats])+'\n');
        const row=await lines.next();
        assert.equal(row.done,false);
        const expected=boss?bossFieldSpawns(gd,round,wave,seats):
          withBounties(gd,round,wave,seats[0].bounties,seats[0].playerId);
        assert.deepEqual(JSON.parse(row.value),JSON.parse(JSON.stringify(expected)),id+'/'+round+'/'+solo);
        cases++; units+=expected.reduce((n,s)=>n+s.count,0);
      }
    }
  }
  proc.stdin.end();
  assert.equal((await exited)[0],0);
} finally {proc.kill();}
console.log(JSON.stringify({cases,units,modes:Object.keys(data.config.modes).length}));
