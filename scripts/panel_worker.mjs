// One warmed Node process per backend. The base Match and its Bot are identical in both arms.
import readline from 'node:readline';
import {channel} from 'node:diagnostics_channel';
import {createHash} from 'node:crypto';
import {getVersionData, setData} from '../third_party/stronghold-protocol/server/data.js';
import {rememberOfficialBounds} from '../third_party/stronghold-protocol/shared/plugins/officialBounds.js';
const data = getVersionData('act3autochess@V3_1_1',{log:{}});
setData(data);
rememberOfficialBounds(data);
const counters = process.env.ASH_MATCH_LIBRARY ?
  (await import('../src/ash_sim/node_worker/native_match.mjs')).counts : {};
const {Match} = await import('../third_party/stronghold-protocol/server/match/Match.js');
const {measureFields} = await import('../src/ash_sim/node_worker/field_metrics.mjs');
const {Grid} = await import('../third_party/stronghold-protocol/server/sim/grid.js');
const {SharedPool} = await import('../third_party/stronghold-protocol/server/match/pool.js');
const {SharedBossPool} = await import('../third_party/stronghold-protocol/server/match/finalAssault.js');
const {runTeacher} = await import('./teacher_match.mjs');
const newBattle = Match.prototype.newBattle;
let fields;
let ruleTimes;
for (const [type,name] of [[Grid,'_buildField'],[SharedPool,'roll'],[SharedPool,'rollItem'],
  [SharedBossPool,'damage'],[Match,'_syncTeamLp']]) {
  const fn=type.prototype[name];
  type.prototype[name]=function (...args) {
    const start=process.hrtime.bigint();
    const result=fn.apply(this,args);
    const row=ruleTimes[name] ??= {calls:0,ns:0};
    row.calls++;
    row.ns+=Number(process.hrtime.bigint()-start);
    return result;
  };
}
const tracked = measureFields();
channel('ash_sim.measured_field').subscribe(({battle,metrics}) => {
  const row = tracked.get(battle);
  if (!row) throw new Error('Missing parent field for measured receipt');
  Object.assign(row, metrics);
  row.remote = true;
});
Match.prototype.newBattle = function (opts, flags) {
  const battle = newBattle.call(this, opts, flags);
  const stage = this.round === this.gd.hiddenRound ? 'hidden_boss' :
    this.round === this.gd.bossRound ? 'boss' : this.round <= 5 ? 'early' : this.round <= 10 ? 'mid' : 'late';
  const row = {stage, round:this.round, preview:!!flags?.preview, ticks:0, ns:0,
    equippedCasts:0};
  fields.push(row);
  tracked.set(battle, row);
  return battle;
};
for await (const line of readline.createInterface({input:process.stdin})) {
  const request=JSON.parse(line);
  fields=[];
  ruleTimes={};
  const before={...counters}, cpu=process.cpuUsage(), start=process.hrtime.bigint();
  const {header,rows}=runTeacher(request);
  const seconds=Number(process.hrtime.bigint()-start)/1e9;
  const used=process.cpuUsage(cpu);
  const digest=createHash('sha256').update(JSON.stringify(header));
  for (const {frame} of rows) digest.update(frame);
  const counts=Object.fromEntries(Object.entries(counters).map(([k,v])=>[k,v-before[k]]));
  process.stdout.write(JSON.stringify({seconds,cpu_s:(used.user+used.system)/1e6,
    peak_rss_kib:process.resourceUsage().maxRSS,labels:rows.length,counts,fields,ruleTimes,remoteFields:fields.filter(f=>f.remote).length,
    hash:digest.digest('hex'),tape:header.rows,hidden:header.settlement.hiddenReached})+'\n');
}
