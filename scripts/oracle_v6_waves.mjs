// Offline oracle preload. Only explicitly selected frozen match imports are redirected.
// The normal Gym worker never imports this harness.
import {registerHooks} from 'node:module';
import {spawnSync} from 'node:child_process';
import {fileURLToPath} from 'node:url';
import {writeFileSync} from 'node:fs';
import assert from 'node:assert/strict';
import * as frozen from '../third_party/stronghold-protocol/server/match/waves.js';
export * from '../third_party/stronghold-protocol/server/match/waves.js';

const protocol=fileURLToPath(new URL('../third_party/stronghold-protocol/',import.meta.url));
const plans=new WeakMap();
const scheduleSeeds=new WeakMap(), fields=new WeakMap(), clonedFields=new WeakMap();
const bountyCache=new WeakMap();
let oracleError;
function fieldKey(round,wave) {return JSON.stringify([round,wave.templateId,wave.actions,wave.spawns]);}
const uses={setup:0,normal:0,boss:0,hidden:0,unite:0,leaks:0,playerFields:0,bountyUnits:0};
const hosts=new Set(['Match.js','match/setupVote.js','match/phases.js','match/bossRounds.js','match/combat.js','unite.js']
  .map(rel=>new URL('../third_party/stronghold-protocol/server/match/'+rel,import.meta.url).href));
registerHooks({resolve(url,ctx,next) {
  if (hosts.has(ctx.parentURL) && url.endsWith('/waves.js')) return {url:import.meta.url,shortCircuit:true};
  return next(url,ctx);
}});

const plain=value=>JSON.parse(JSON.stringify(value));
function native(command,input) {
  const child=spawnSync(process.env.ASH_V6_SIM,[command,protocol],{
    input:JSON.stringify(input)+'\n',encoding:'utf8',maxBuffer:32*1024*1024});
  if (child.error) throw child.error;
  if (child.status!==0) throw new Error(child.stderr);
  return JSON.parse(child.stdout);
}
export function setupMatchWaves(gd,rng) {
  const seed=rng.state();
  const oracle=rng.clone();
  const expected=frozen.setupMatchWaves(gd,oracle);
  const {setup,rng:end,waves}=native('wave-plans',[gd.modeId,seed]);
  assert.deepEqual(setup,plain(expected));
  assert.equal(end,oracle.state());
  // Copy the consumed draw count onto the caller's stream. Later ban draws use this same object.
  const maxDraws=Object.keys(gd.factions.types).length+3;
  for(let i=0;i<maxDraws && rng.state()!==end;i++) rng();
  assert.equal(rng.state(),end);
  Object.defineProperty(setup.factions,'schedule',{value:{typeSlots:setup.typeSlots,picks:setup.picks}});
  const byRound=[];
  let i=0;
  for(let round=1;round<=(gd.hiddenRound??gd.bossRound);round++) {
    byRound[round]=[waves[i++]];
    if (round===gd.bossRound || round===gd.hiddenRound) byRound[round].push(waves[i++]);
  }
  plans.set(setup.factions,byRound);
  scheduleSeeds.set(setup.factions,seed);
  uses.setup++;
  return setup;
}

function restoreWave(gd,factions,round,solo) {
  const wave=structuredClone(plans.get(factions)[round][Number(solo)]);
  const pick=factions.schedule.picks[round];
  const entry=pick ? {...gd.factions.entries[pick.key],pick} : null;
  wave.timeLimit ??= Infinity;
  const result={...wave,pick,entries:{ground:pick?.fly?null:entry,fly:pick?.fly?entry:null}};
  const identity=[gd.modeId,scheduleSeeds.get(factions),round,solo];
  fields.set(result,identity);
  if (!clonedFields.has(gd)) clonedFields.set(gd,new Map());
  clonedFields.get(gd).set(fieldKey(round,result),identity);
  return result;
}
export function buildNormalWave(gd,rng,factions,round) {
  const wave=restoreWave(gd,factions,round,false);
  assert.deepEqual(wave,frozen.buildNormalWave(gd,rng.clone(),factions,round));
  uses.normal++;
  return wave;
}
export function buildBossWave(gd,rng,factions,round,options) {
  const wave=restoreWave(gd,factions,round,!!options.solo);
  assert.deepEqual(wave,frozen.buildBossWave(gd,rng.clone(),factions,round,options));
  uses[round===gd.hiddenRound?'hidden':'boss']++;
  return wave;
}
export function buildUniteWave(gd,leaks,helpers,limit) {
  const wave=native('unite-plans',[helpers,leaks]);
  assert.deepEqual(wave,plain(frozen.buildUniteWave(gd,leaks,helpers,limit)));
  uses.unite++;
  uses.leaks+=leaks.length;
  return wave;
}
function playerSpawns(gd,round,wave,players,boss,expected) {
  try {
    // Frozen Bot rehearsal uses structuredClone(wave), which loses object identity.
    const identity=fields.get(wave) ?? clonedFields.get(gd)?.get(fieldKey(round,wave));
    assert.ok(identity,'unregistered oracle field');
    const seats=players.map(({playerId,bounties})=>({playerId,bounties:bounties??[]}));
    const key=JSON.stringify([...identity,boss,seats]);
    if (!bountyCache.has(gd)) bountyCache.set(gd,new Map());
    const cache=bountyCache.get(gd);
    if (!cache.has(key)) cache.set(key,JSON.stringify(native('bounty-plans',[...identity,boss,seats])));
    const spawns=JSON.parse(cache.get(key));
    assert.deepEqual(spawns,plain(expected));
    uses.playerFields++;
    uses.bountyUnits+=spawns.reduce((sum,s)=>sum+(s.tag==='bounty'?s.count:0),0);
    return spawns;
  } catch (error) {
    // A rehearsal may discard errors. Any such difference invalidates the oracle run.
    oracleError??=error;
    throw error;
  }
}
export function withBounties(gd,round,wave,bounties,playerId,opts={}) {
  return playerSpawns(gd,round,wave,[{playerId,bounties}],!!opts.side,
    frozen.withBounties(gd,round,wave,bounties,playerId,opts));
}
export function bossFieldSpawns(gd,round,wave,players) {
  return playerSpawns(gd,round,wave,players,true,frozen.bossFieldSpawns(gd,round,wave,players));
}
process.on('exit',()=>{
  if (oracleError) throw oracleError;
  if (process.env.ASH_V6_WAVE_RECEIPT && uses.setup)
    writeFileSync(process.env.ASH_V6_WAVE_RECEIPT,JSON.stringify(uses),{flag:'wx'});
});
