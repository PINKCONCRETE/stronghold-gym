// Offline V8 sampling and initialization timing on the same four frozen battles.
import assert from 'node:assert/strict';
import {execFileSync} from 'node:child_process';
import {readFileSync, writeFileSync, existsSync, mkdirSync} from 'node:fs';
import {Session} from 'node:inspector/promises';
import {dirname, join} from 'node:path';
import {gunzipSync, gzipSync} from 'node:zlib';
import {getVersionData, setData} from '../../third_party/stronghold-protocol/server/data.js';
import {rememberOfficialBounds} from '../../third_party/stronghold-protocol/shared/plugins/officialBounds.js';
import {DataSource} from '../../third_party/stronghold-protocol/server/sim/simdata.js';
import {Battle} from '../../third_party/stronghold-protocol/server/sim/Battle.js';
import {SNAPSHOT_EVERY} from '../../third_party/stronghold-protocol/server/sim/constants.js';

const output = process.argv[2];
const protocol = 'third_party/stronghold-protocol';
const git = (...args) => execFileSync('git', ['-C', protocol, ...args], {encoding:'utf8'}).trim();
const revision = git('rev-parse', 'HEAD');
git('diff', '--exit-code', 'HEAD', '--', 'server', 'shared', 'data');
const read = file => JSON.parse(gunzipSync(readFileSync(file)));
const inputs = read('research/v6/raw/r13-fields.json.gz');
const configStart = performance.now();
const data = getVersionData('act3autochess@V3_1_1', {log:{}});
setData(data);
rememberOfficialBounds(data);
const source = new DataSource(data, null);
const summary = {node:process.version, revision, staticConfigMs:performance.now()-configStart, cases:{}};
const session = new Session();
session.connect();
await session.post('Profiler.enable');
await session.post('Profiler.setSamplingInterval', {interval:500});
await session.post('HeapProfiler.enable');
function frame(info) {
  const path = info.url.split('stronghold-protocol/').at(-1).split('/').at(-1);
  return [path, info.functionName || '(anonymous)', info.lineNumber+1].join(':');
}
function stacks(nodes, samples, weights) {
  const parents = new Map();
  const names = new Map();
  for (const node of nodes) {
    names.set(node.id, frame(node.callFrame));
    for (const child of node.children || []) parents.set(child,node.id);
  }
  const result = {};
  samples.forEach((sample,i) => {
    const path = [];
    for (let id=sample; id && path.length<5; id=parents.get(id)) path.unshift(names.get(id));
    const key=path.join(';');
    result[key]=(result[key] || 0)+weights[i];
  });
  return result;
}
for (const name of ['r13-from-zero','r13-normal','r13-unseen','r13-variant']) {
  const dir = join('research/v7/raw/v72',name);
  const man = JSON.parse(readFileSync(join(dir,'manifest.json')));
  assert.equal(revision,man.revision);
  const expected = read(join(dir,'result.json.gz'));
  const initialFile = join(dir,'initial.json.gz');
  const initial = existsSync(initialFile) ? read(initialFile) : inputs[man.field].initial;
  const measures = {};
  for (const mode of ['warmup','timed','cpu','heap']) {
    if (mode === 'cpu') await session.post('Profiler.start');
    if (mode === 'heap') await session.post('HeapProfiler.startSampling', {samplingInterval:32768, includeObjectsCollectedByMajorGC:true, includeObjectsCollectedByMinorGC:true});
    const start=performance.now();
    const battle=new Battle({...initial, seed:man.fieldSeed, data:source, logger:{}});
    const built=performance.now();
    while (!battle.finished) {
      battle.step();
      if (battle.tickCount%SNAPSHOT_EVERY === 0 || battle.finished) battle.drainEvents();
    }
    const ended=performance.now();
    const receipt={ticks:battle.tickCount, rng:battle.rng.state(), result:battle.result()};
    const done=performance.now();
    const timing={constructorMs:built-start,tickLoopMs:ended-built,receiptMs:done-ended};
    if (mode === 'cpu') {
      const {profile}=await session.post('Profiler.stop');
      timing.stackMicros=stacks(profile.nodes,profile.samples,profile.timeDeltas);
    }
    if (mode === 'heap') {
      const {profile}=await session.post('HeapProfiler.stopSampling');
      const bytes={};
      function visit(node, parent) {
        const path=[...parent,frame(node.callFrame)].slice(-5);
        if (node.selfSize) bytes[path.join(';')]=(bytes[path.join(';')] || 0)+node.selfSize;
        for (const child of node.children || []) visit(child,path);
      }
      visit(profile.head,[]);
      timing.estimatedBytes=bytes;
    }
    assert.deepEqual(JSON.parse(JSON.stringify(receipt)), expected);
    measures[mode]=timing;
  }
  summary.cases[name]=measures;
}
session.disconnect();
mkdirSync(dirname(output),{recursive:true});
writeFileSync(output,gzipSync(JSON.stringify(summary)));
