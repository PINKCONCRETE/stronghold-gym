// Offline preload. Record coupled boss constructor inputs and the order in which the match advances them.
import {createHash} from 'node:crypto';
import {execFileSync} from 'node:child_process';
import {writeFileSync} from 'node:fs';
import {gzipSync} from 'node:zlib';
import {getVersionData, setData} from '../../third_party/stronghold-protocol/server/data.js';
import {rememberOfficialBounds} from '../../third_party/stronghold-protocol/shared/plugins/officialBounds.js';

const destination = process.env.ASH_V7_BOSS_CAPTURE;
if (!destination) throw new Error('Missing ASH_V7_BOSS_CAPTURE');
const protocol = 'third_party/stronghold-protocol';
assertFrozen();
function assertFrozen() {
  const head = execFileSync('git',['-C',protocol,'rev-parse','HEAD'],{encoding:'utf8'}).trim();
  if (head !== 'f25db97670dc3562e12d36600449f99dc8d8e020') throw new Error('Unexpected Oracle revision');
  execFileSync('git',['-C',protocol,'diff','--exit-code','HEAD','--','server','shared','data']);
}
const data = getVersionData('act3autochess@V3_1_1', {log:{}});
setData(data);
rememberOfficialBounds(data);
const {Match} = await import('../../third_party/stronghold-protocol/server/match/Match.js');
const pools = new Map();
const finish=Match.prototype.finish;
Match.prototype.finish=function(outcome) {
  const group=pools.get(this.bossPool);
  if(group) group.matchOutcome={phase:'result',...outcome};
  return finish.call(this,outcome);
};
function seats(match, key) {
  const values = [null,null,null,null];
  for (const p of match.alivePlayers().filter(p=>p.lpAtFinal!=null)) values[p.seat] = p[key];
  return values;
}
function matchPlayers(match) {
  return match.order.map(p=>({playerId:p.playerId,seat:p.seat,alive:p.alive,bossDamage:p.stats.bossDamage}));
}
function finalAssault(match) {
  const gd=match.gd;
  return {hiddenBossId:match.hiddenBossId ?? null,hiddenRound:gd.hiddenRound ?? null,
    difficulty:gd.difficulty,solo:gd.isSolo,...gd.hiddenCore,layerSum:match.hiddenLayerSum,
    players:matchPlayers(match)};
}
const originalBossTick = Match.prototype._bossTick;
Match.prototype._bossTick = function (runner) {
  const group = pools.get(this.bossPool);
  if (group && !group.config) {
    // Capturing in the first post-step hook would miss an LP loss on the first
    // sweep. The value at opening is read in newBattle below.
    group.config = {
      teamLp: group.openingLp,
      seatEntryLp: group.seatEntryLp,
      combatTimeScale: this.gd.combatTimeScale,
      overtimeAfterReal: this.bossOvertimeStartReal,
      overtimeDrainPerSec: this.gd.bossOvertimeDrainReal,
    };
    group.lpChanges = [];
    group.seatLpChanges = [];
    group.damageChanges = [];
  }
  const result = originalBossTick.call(this, runner);
  if (group) {
    const damage=matchPlayers(this).map(p=>p.bossDamage);
    const last=group.damageChanges.at(-1)?.[1] ?? group.finalAssault.players.map(p=>p.bossDamage);
    if(damage.some((v,i)=>v!==last[i])) group.damageChanges.push([runner.ticks,damage]);
  }
  if (group && this.teamLp !== (group.lpChanges.at(-1)?.[1] ?? group.openingLp)) {
    group.lpChanges.push([runner.ticks,this.teamLp]);
    group.seatLpChanges.push([runner.ticks,seats(this,'lp')]);
  }
  return result;
};
const create = Match.prototype.newBattle;
const copyInputs = value => JSON.parse(JSON.stringify(value, (_, v) => {
  if (typeof v === 'function') throw new Error('Unexpected callback in boss constructor inputs');
  if (typeof v === 'number' && !Number.isFinite(v)) return {$number:String(v)};
  return v;
}));
Match.prototype.newBattle = function(opts, flags) {
  const b = create.call(this, opts, flags);
  if (flags?.preview || !b.sharedBoss) return b;
  const pool = b.sharedBoss;
  if (!pools.has(pool)) pools.set(pool, {
    matchSeed:this.seed, round:this.round, hp:pool.hp, maxHp:pool.maxHp, openingLp:this.teamLp,seatEntryLp:seats(this,'lpAtFinal'),
    finalAssault:finalAssault(this), fields:[], firstSweep:[], firstDamage:null, steps:0, order:createHash('sha256')
  });
  const group = pools.get(pool);
  const {data,logger,sharedBoss,...initial} = b.opts;
  const field = {fieldId:b.fieldId, initial:copyInputs(initial), initialFieldRng:b.rng.state(), battle:b};
  group.fields.push(field);
  const step = b.step;
  b.step = function(...args) {
    const tick = b.tickCount, before = pool.hp;
    const sharesBefore = tick === 0 ? [...pool.byPlayer] : null;
    const out = step.apply(b,args);
    if (b.tickCount !== tick) {
      group.steps++;
      if (tick === 0) {
        group.firstSweep.push(b.fieldId);
        field.firstStep = {before, sharesBefore, after:pool.hp, sharesAfter:[...pool.byPlayer], rng:b.rng.state(),
          tick:b.tickCount, total:b.total, killed:b.killed, resolved:b.resolved, entities:b.units.length};
      }
      if (pool.hp !== before && !group.firstDamage)
        group.firstDamage = {step:group.steps, fieldId:b.fieldId, tick, before, after:pool.hp};
      group.order.update(JSON.stringify([b.fieldId,tick,b.rng.state(),before,pool.hp])+'\n');
    }
    return out;
  };
  return b;
};
process.on('exit', () => {
  if (!pools.size) return;
  const groups = Array.from(pools, ([pool,g]) => {
    const {order,fields,...header} = g;
    return {...header,orderSha256:order.digest('hex'),finalHp:pool.hp,byPlayer:[...pool.byPlayer],
      fields:fields.map(({battle,...f}) => {
        if (!battle.finished || battle.errorCount) throw new Error('Incomplete frozen boss field: '+f.fieldId);
        return {...f,ticks:battle.tickCount,rng:battle.rng.state(),result:battle.result()};
      })};
  });
  writeFileSync(destination,gzipSync(JSON.stringify(groups)),{flag:'wx'});
});
