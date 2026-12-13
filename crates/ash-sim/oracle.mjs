// SPDX-License-Identifier: GPL-3.0-or-later
// Diagnostic executable only. Import the release's real Battle and all default content.
import assert from 'node:assert/strict';
import { createHash } from 'node:crypto';
import { spawnSync } from 'node:child_process';
import { performance } from 'node:perf_hooks';
import { getVersionData, setData } from '../../third_party/stronghold-protocol/server/data.js';
import { GEO } from '../../third_party/stronghold-protocol/shared/constants.js';
import { rememberOfficialBounds } from '../../third_party/stronghold-protocol/shared/plugins/officialBounds.js';
import { createRng, deriveSeed } from '../../third_party/stronghold-protocol/server/sim/rng.js';

const data = getVersionData('act3autochess@V3_1_1', {log:{}});
setData(data);
rememberOfficialBounds(data);
const { GameData } = await import('../../third_party/stronghold-protocol/server/match/gamedata.js');
const { buildNormalWave, setupMatchWaves } = await import('../../third_party/stronghold-protocol/server/match/waves.js');
const { Battle } = await import('../../third_party/stronghold-protocol/server/sim/Battle.js');
const { DataSource } = await import('../../third_party/stronghold-protocol/server/sim/simdata.js');
const modeId = 'mode_single_5', stageId = 'act3autochess_m12';
const gd = new GameData(data, modeId);
const ds = new DataSource(data, null);
const seeds = [67, 43, 362];
// Digest of the ordered per-tick hashes from this particular oracle and projection.
const golden = [
  '5fe1d9d52ac3f51bca335c02916c48ccd2014760276f8e68f547be4ce314c1a6',
  'f25cc1321519bdeb0fb1f4998b834d2027ff18fc253fe9e4dfb75fcd47f8c859',
  '7a7bc8ad20e900ef90ecaadc48ad0403da5e63ca5de1f4ff025fd84f2b662b62',
];

function options(round, seed = seeds[round - 1]) {
  assert.ok(Number.isInteger(round) && round >= 1 && round <= 3, 'supported rounds: 1, 2, 3');
  assert.ok(Number.isInteger(seed) && seed >= 0 && seed <= 0xffffffff, 'expected a uint32 seed');
  const rng = createRng(seed);
  const setup = setupMatchWaves(gd, rng);
  assert.equal(setup.stageId, stageId);
  const wave = buildNormalWave(gd, rng, setup, round);
  if (wave.pick.fly) {
    assert.equal(round, 1);
    assert.equal(wave.pick.normal, 'enemy_1005_yokai');
    assert.equal(wave.pick.elite, 'enemy_1005_yokai_2');
  } else {
    assert.equal(wave.pick.normal, 'enemy_1071_dftman', 'unsupported normal enemy');
    assert.equal(wave.pick.elite, 'enemy_1010_demon', 'unsupported elite enemy');
  }
  return {kind:'normal', round, modeId, stageId, rect:GEO.NORMAL_RECT, seed:deriveSeed(seed, `n:${round}:0`),
    players:[{playerId:'p0', seat:0, units:[{uid:1, chessId:'chess_char_1_06_a', row:9, col:8, dir:'RIGHT'}]}],
    spawns:wave.spawns, routes:wave.routes, timeLimit:wave.timeLimit, waveId:wave.templateId,
    enemyOverrides:wave.overrides, flags:{layerGainsEnabled:true, ...gd.dp}, data:ds, quiet:true, recordEvents:false};
}

const word = Buffer.alloc(8);
function bits(x) { word.writeDoubleBE(x); return word.toString('hex'); }
function fighter(u) {
  return {hp:bits(u.hp),cd:bits(u.atkCd),dmg:bits(u.stats.dmg),taken:bits(u.stats.taken),
    attacks:u.stats.attacks,lastHit:bits(u.lastHitAt),lastAttack:bits(u.lastAttackAt)};
}
function state(b) {
  assert.equal(b.errorCount, 0);
  const u = b.allyUnits[0], sk = u.skill;
  assert.equal(b.allyUnits.length, 1);
  assert.ok(u.alive && u.deployed);
  const pp = b._perPlayer.p0;
  let result = null;
  if (b.finished) {
    const r = b.result(), p = r.perPlayer.p0, end = p.unitsEnd[0];
    result = {time:bits(r.time), total:r.total, resolved:r.resolved, creditedKills:p.creditedKills,
      perfect:p.perfect, hpPct:bits(end.hpPct), sp:bits(end.sp), skillActive:end.skillActive,
      damageDealt:bits(p.damageDealt), taken:p.unitStats[0].taken};
  }
  return {tick:b.tickCount,time:bits(b.time),rng:b.rng.state(),dp:bits(b.players[0].dp),
    pending:b._pending.map(p=>[bits(p.time),p.enemyKey]),killed:b.killed,leaked:b.leakedCount,reason:b.reason,
    leakOrder:pp.leaked.map(e=>e.enemyKey), result, charges:sk.charges,
    ally:fighter(u),maxHp:bits(u.s.maxHp),defense:bits(u.s.def),res:bits(u.s.res),
    sp:bits(sk.spTotal),skillLeft:bits(sk.timeLeft),activations:sk.activations,lastStart:bits(sk.lastStart),
    buffs:u.buffs.map(buff=>buff.key),
    enemies:b.units.slice(1).map(e=>({id:e.id,def:e.defId,alive:e.alive,moving:e.moving,blocked:e.blockedBy===u,
      x:bits(e.x),y:bits(e.y),waypoint:e.route.ptIdx,...(e.isFlying ? {airLeg:e.route.legIdx} : {}),
      speedup:!!e.findBuff('terrain:speedup'),swing:e.swing,stand:bits(e.atkStandUntil),body:fighter(e)}))};
}
function canonical(x) {
  if (Array.isArray(x)) return x.map(canonical);
  if (x && typeof x === 'object') return Object.fromEntries(Object.keys(x).sort().map(k=>[k,canonical(x[k])]));
  return x;
}
const hash = value => createHash('sha256').update(JSON.stringify(canonical(value))).digest();
function difference(a, b, path='') {
  if (Object.is(a,b)) return null;
  if (a && b && typeof a==='object' && typeof b==='object') {
    for (const k of new Set([...Object.keys(a), ...Object.keys(b)])) {
      const diff = difference(a[k], b[k], path ? path+'.'+k : k);
      if (diff) return diff;
    }
    return null;
  }
  return {path,node:a,rust:b};
}
function rust(binary, args) {
  const p = spawnSync(binary, args, {encoding:'utf8',maxBuffer:128*1024*1024});
  if (p.error) throw p.error;
  if (p.status !== 0) throw Error(p.stderr);
  return p.stdout.trimEnd().split(/\r?\n/);
}
function compareRng(binary) {
  const lines=rust(binary,['rng']);
  let i=0;
  for (const seed of [0,1,0xffffffff,0x92d4860b]) {
    const rng=createRng(seed);
    assert.equal(lines[i++],String(deriveSeed(seed,'波🌙')));
    for (let j=0;j<1024;j++) {
      const v=rng();
      assert.equal(lines[i++],rng.state()+' '+bits(v),`RNG seed ${seed} draw ${j}`);
    }
    const helper = createRng(seed);
    helper();
    const values = [helper.clone()()*4294967296, helper.int(0), helper.pick([]) ?? null,
      helper.weighted([-1,0], x=>x) ?? null, bits(helper.range(-3,4)), helper.chance(0.37),
      helper.shuffle([1,2,3,4,5]), helper.weighted([-1,0,1,3], x=>x), helper.state()];
    assert.deepEqual(JSON.parse(lines[i++]), values, `RNG helpers for seed ${seed}`);
  }
  assert.equal(i,lines.length);
  console.log('RNG: 4096 states and binary64 outputs, UTF-16 seed derivation and helpers match');
}
function compare(binary, round, seed = seeds[round-1]) {
  const lines=rust(binary,['trace',String(round),String(seed)]);
  const battle=new Battle(options(round, seed));
  const trajectory=createHash('sha256');
  const airLegs = new Set();
  for (const line of lines) {
    assert.ok(!battle.finished, 'Rust continued after JS finished');
    battle.step();
    const js=state(battle), rs=JSON.parse(line);
    const h=hash(js);
    if (!h.equals(hash(rs))) throw Error(JSON.stringify({round,seed,
      tick:battle.tickCount,first:difference(js,rs),node:js,rust:rs},null,2));
    for (const enemy of js.enemies) {
      if (enemy.airLeg !== undefined) {
        assert.ok(!enemy.blocked);
        airLegs.add(enemy.airLeg);
      }
    }
    trajectory.update(h);
  }
  assert.ok(battle.finished, 'Rust stopped before JS finished');
  const digest = trajectory.digest('hex');
  if (seed === seeds[round-1]) assert.equal(digest, golden[round-1], `v0.4.2 golden trajectory, round ${round}`);
  if (round === 1 && seed === 603) {
    assert.deepEqual([...airLegs].sort((a,b) => a-b), [0,1,2,3,4,5,6,7,8]);
    assert.equal(digest, 'ffbeb8a72fd19e313dc81169ccf6abd58bb565c173f45f197bedf0ffb58e2ed4');
  }
  console.log(JSON.stringify({round,seed,ticks:battle.tickCount,kills:battle.killed,
    leaks:battle.leakedCount,reason:battle.reason,sha256:digest}));
}

const [command,arg,n,seedArg] = process.argv.slice(2);
if (command==='check') {
  compareRng(arg);
  if (n === undefined) {
    for (let round=1;round<=3;round++) compare(arg,round);
    compare(arg,1,603);
  } else {
    compare(arg, Number(n), seedArg === undefined ? undefined : Number(seedArg));
  }
} else if (command==='bench') {
  const round=Number(arg), count=Number(n);
  assert.ok(Number.isInteger(count) && count>0);
  const opts=options(round, seedArg === undefined ? undefined : Number(seedArg));
  const run=()=>{
    const b=new Battle(opts);
    while (!b.finished) b.step();
    assert.equal(b.errorCount,0);
    return b.tickCount;
  };
  for(let i=0;i<12;i++) run();
  let ticks=0;
  const start=performance.now();
  for(let i=0;i<count;i++) ticks+=run();
  const seconds=(performance.now()-start)/1000;
  console.log(JSON.stringify({round,threads:1,battles:count,seconds,battles_per_second:count/seconds,ticks}));
} else {throw Error('usage: oracle.mjs check BINARY [ROUND [SEED]] | bench ROUND COUNT [SEED]');}
