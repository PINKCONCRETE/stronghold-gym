// Offline benchmark of one prepared field. Emit the terminal receipt outside the timing window.
import assert from 'node:assert/strict';
import {createHash} from 'node:crypto';
import {execFileSync} from 'node:child_process';
import {existsSync, readFileSync} from 'node:fs';
import {dirname,join} from 'node:path';
import {once} from 'node:events';
import {isMainThread, parentPort, Worker} from 'node:worker_threads';
import {gunzipSync} from 'node:zlib';
import {getVersionData, setData} from '../../third_party/stronghold-protocol/server/data.js';
import {rememberOfficialBounds} from '../../third_party/stronghold-protocol/shared/plugins/officialBounds.js';

const [manifestPath, repeatsText = '3', batchText = '1', threadsText = '1'] = process.argv.slice(2);
const manifest = JSON.parse(readFileSync(manifestPath));
const protocol = 'third_party/stronghold-protocol';
assert.equal(execFileSync('git', ['-C',protocol,'rev-parse','HEAD'], {encoding:'utf8'}).trim(), manifest.revision);
execFileSync('git', ['-C',protocol,'diff','--exit-code','HEAD','--','server','shared','data']);
const rows = JSON.parse(gunzipSync(readFileSync('research/v6/raw/r13-fields.json.gz')));
const fieldConfig = join(dirname(manifestPath),'initial.json.gz');
const initial = existsSync(fieldConfig) ? JSON.parse(gunzipSync(readFileSync(fieldConfig))) : rows[manifest.field].initial;
const data = getVersionData('act3autochess@V3_1_1', {log:{}});
setData(data);
rememberOfficialBounds(data);
const {Battle} = await import('../../third_party/stronghold-protocol/server/sim/Battle.js');
const {DataSource} = await import('../../third_party/stronghold-protocol/server/sim/simdata.js');
const {SNAPSHOT_EVERY} = await import('../../third_party/stronghold-protocol/server/sim/constants.js');
const hybrid = process.env.ASH_MATCH_LIBRARY ? await import('../../src/ash_sim/node_worker/native_match.mjs') : null;
const source = new DataSource(data, null);
const repeats = Number(repeatsText), batch = Number(batchText), threads = Number(threadsText);
assert.ok(manifest.tick === 0 && Number.isSafeInteger(repeats) && repeats > 0 && Number.isSafeInteger(batch) && batch > 0);
assert.ok(Number.isSafeInteger(threads) && threads > 0 && threads <= batch);
const prepare = () => new Battle({...initial, seed:manifest.fieldSeed, data:source, logger:{}});
function resolve(b) {
  while (!b.finished) {
    b.step();
    if (b.tickCount % SNAPSHOT_EVERY === 0 || b.finished) b.drainEvents();
  }
  return {ticks:b.tickCount, rng:b.rng.state(), result:b.result()};
}
if (!isMainThread) {
  let fields;
  parentPort.on('message', task => {
    if (task === 'run') parentPort.postMessage(fields.map(resolve));
    else { fields = Array.from({length:task}, prepare); parentPort.postMessage('ready'); }
  });
} else {
  const workers = threads === 1 ? [] : Array.from({length:threads}, () => new Worker(new URL(import.meta.url), {argv:process.argv.slice(2)}));
  const dispatch = (worker, task) => {
    const reply = once(worker,'message');
    worker.postMessage(task);
    return reply.then(([message]) => message);
  };
  try {
    for (let sample = -1; sample < repeats; sample++) {
      const fields = workers.length ? [] : Array.from({length:batch}, prepare);
      await Promise.all(workers.map((worker,i) => dispatch(worker, Math.floor(batch/threads) + Number(i < batch%threads))));
      const start = performance.now();
      const receipts = workers.length ? (await Promise.all(workers.map(w => dispatch(w,'run')))).flat() : fields.map(resolve);
      const seconds = (performance.now() - start) / 1000;
      assert.equal(receipts.length,batch);
      for (const r of receipts) {
        assert.equal(r.ticks, manifest.terminalTicks);
        assert.equal(r.rng, manifest.finalRng);
        assert.equal(createHash('sha256').update(JSON.stringify(r.result)).digest('hex'), manifest.terminal);
      }
      if (sample >= 0) console.log(JSON.stringify({backend:hybrid?'v6-hybrid':'frozen-node',threads,sample,batch,seconds,nativeCounts:hybrid?.counts,receipt:receipts[0]}));
    }
  } finally { await Promise.all(workers.map(worker=>worker.terminate())); }
}
