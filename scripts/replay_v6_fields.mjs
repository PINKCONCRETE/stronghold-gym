// Independent reconstruction verifies that a captured field can stand alone.
import assert from 'node:assert/strict';
import {readFileSync} from 'node:fs';
import {gunzipSync} from 'node:zlib';
import {createHash} from 'node:crypto';
import {getVersionData,setData} from '../third_party/stronghold-protocol/server/data.js';
import {rememberOfficialBounds} from '../third_party/stronghold-protocol/shared/plugins/officialBounds.js';
const data=getVersionData('act3autochess@V3_1_1',{log:{}});
setData(data); rememberOfficialBounds(data);
const {Battle}=await import('../third_party/stronghold-protocol/server/sim/Battle.js');
const {DataSource}=await import('../third_party/stronghold-protocol/server/sim/simdata.js');
const {runNormalField}=await import('../src/ash_sim/node_worker/normal_field_trace.mjs');
const ds=new DataSource(data,null);
const rows=JSON.parse(gunzipSync(readFileSync(process.argv[2])));
for (const [index,row] of rows.entries()) {
  const b=new Battle({...row.initial,data:ds,logger:{}});
  assert.equal(b.rng.state(),row.initialFieldRng);
  const start=performance.now(), receipt=runNormalField(b), ms=performance.now()-start;
  const hash=createHash('sha256').update(JSON.stringify(receipt.result)).digest('hex');
  assert.deepEqual([hash,b.rng.state(),b.tickCount,b.errorCount],
    [row.terminalSha256,row.finalFieldRng,row.ticks,0],`field ${index}: ${row.round}/${row.fieldId}`);
  console.log(JSON.stringify({index,seed:row.matchSeed,round:row.round,id:row.fieldId,kind:b.kind,
    ticks:b.tickCount,ms,peakEntities:row.peakEntities,peakSummons:row.peakSummons,
    equippedCasts:row.equippedCasts,terminalSha256:hash}));
}
