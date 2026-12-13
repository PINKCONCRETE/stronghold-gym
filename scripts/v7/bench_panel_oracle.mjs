// Persistent offline worker for interleaved whole-field latency measurements.
import assert from 'node:assert/strict';
import {execFileSync} from 'node:child_process';
import {existsSync, readFileSync} from 'node:fs';
import {join} from 'node:path';
import {once} from 'node:events';
import {createInterface} from 'node:readline';
import {Worker, isMainThread, parentPort} from 'node:worker_threads';
import {gunzipSync} from 'node:zlib';
import {Battle} from '../../third_party/stronghold-protocol/server/sim/Battle.js';
import {getVersionData, setData} from '../../third_party/stronghold-protocol/server/data.js';
import {rememberOfficialBounds} from '../../third_party/stronghold-protocol/shared/plugins/officialBounds.js';
import {DataSource} from '../../third_party/stronghold-protocol/server/sim/simdata.js';
import {SNAPSHOT_EVERY} from '../../third_party/stronghold-protocol/server/sim/constants.js';

const read = path => JSON.parse(gunzipSync(readFileSync(path)));
const cases = ['r13-from-zero', 'r13-normal', 'r13-unseen', 'r13-variant'];
const revision = execFileSync('git',['-C','third_party/stronghold-protocol','rev-parse','HEAD'],{encoding:'utf8'}).trim();
const config = getVersionData('act3autochess@V3_1_1', {log:{}});
setData(config);
rememberOfficialBounds(config);
const source = new DataSource(config, null);
const hybrid = process.env.ASH_MATCH_LIBRARY
  ? await import('../../src/ash_sim/node_worker/native_match.mjs') : null;
const originals = read('research/v6/raw/r13-fields.json.gz');
const inputs = cases.map(name => {
  const dir = join('research/v7/raw/v72',name);
  const manifest = JSON.parse(readFileSync(join(dir,'manifest.json')));
  assert.equal(revision,manifest.revision);
  const path=join(dir,'initial.json.gz');
  return {...(existsSync(path) ? read(path) : originals[manifest.field].initial), seed:manifest.fieldSeed};
});
function resolve(index) {
  const b = new Battle({...inputs[index], data:source, logger:{}});
  while (!b.finished) {
    b.step();
    if (b.tickCount % SNAPSHOT_EVERY === 0 || b.finished) b.drainEvents();
  }
  return {ticks:b.tickCount, rng:b.rng.state(), result:b.result()};
}
function resolveBatch(jobs) {
  const count = () => hybrid ? Object.values(hybrid.counts).reduce((a,b) => a+b, 0) : 0;
  const before = count();
  const receipts = jobs.map(resolve);
  return {receipts, nativeCalls: count() - before};
}
if (!isMainThread) {
  parentPort.on('message', jobs => parentPort.postMessage(resolveBatch(jobs)));
  parentPort.postMessage('ready');
} else {
  execFileSync('git',['-C','third_party/stronghold-protocol','diff','--exit-code','HEAD','--','server','shared','data']);
  const threads = Number(process.argv[2]);
  const workers = threads === 1 ? [] : await Promise.all(Array.from({length:threads},async () => {
    const w = new Worker(new URL(import.meta.url));
    await once(w,'message');
    return w;
  }));
  console.log('ready');
  try {
    for await (const line of createInterface({input:process.stdin})) {
      const jobs = JSON.parse(line);
      const start = performance.now();
      const batches = workers.length ? await Promise.all(workers.map(async (w,i) => {
        const pending = once(w,'message');
        w.postMessage(jobs.slice(Math.floor(i*jobs.length/threads), Math.floor((i+1)*jobs.length/threads)));
        return (await pending)[0];
      })) : [resolveBatch(jobs)];
      const seconds = (performance.now()-start)/1000;
      const receipts = batches.flatMap(b => b.receipts);
      const nativeCalls = batches.reduce((total,b) => total + b.nativeCalls, 0);
      console.log(JSON.stringify({seconds,receipts,nativeCalls}));
    }
  } finally {
    await Promise.all(workers.map(w=>w.terminate()));
  }
}
