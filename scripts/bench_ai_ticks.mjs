// Serial, in-process Battle.step benchmark driven by bench_ai_ticks.py.
// Inputs, verification hashes and result serialization stay outside the clock.
import assert from 'node:assert/strict';
import { createHash } from 'node:crypto';
import { realpathSync } from 'node:fs';
import { resolve } from 'node:path';
import { createInterface } from 'node:readline';
import { fileURLToPath } from 'node:url';
import { identifyProtocol } from '../src/ash_sim/node_worker/protocol_pin.mjs';
import { installSteps } from '../src/ash_sim/node_worker/exact_steps.mjs';

const profile = process.argv[2];
assert.ok(['upstream', 'headless', 'gym'].includes(profile));
const root = realpathSync(fileURLToPath(new URL('../third_party/stronghold-protocol/', import.meta.url)));
const pin = identifyProtocol(root);
assert.equal(pin.revision, 'f25db97670dc3562e12d36600449f99dc8d8e020');
const sim = resolve(root, 'server/sim');
const steps = profile === 'gym' ? installSteps('all', sim) : null;
const { getVersionData, setData } = await import('../third_party/stronghold-protocol/server/data.js');
const { rememberOfficialBounds } = await import('../third_party/stronghold-protocol/shared/plugins/officialBounds.js');
const data = getVersionData('act3autochess@V3_1_1', { log: {} });
setData(data);
rememberOfficialBounds(data);
const { Battle } = await import('../third_party/stronghold-protocol/server/sim/Battle.js');
const { DataSource } = await import('../third_party/stronghold-protocol/server/sim/simdata.js');
const { SNAPSHOT_EVERY } = await import('../third_party/stronghold-protocol/server/sim/constants.js');
const source = new DataSource(data, null);
if (steps) assert.equal(steps.applied.size, 4);

function build(input) {
  const opts = { ...input, data: source, logger: {} };
  if (profile !== 'upstream') opts.recordEvents = false;
  const b = new Battle(opts);
  assert.equal(b.recordEvents, profile === 'upstream');
  return b;
}

function receipt(b) {
  assert.equal(b.errors.length, 0);
  return { ticks: b.tickCount, rng: b.rng.state(), result: b.result() };
}

function audit(input) {
  const b = build(input);
  const hash = createHash('sha256');
  while (!b.finished) {
    b.step();
    if (b.tickCount % SNAPSHOT_EVERY === 0 || b.finished) b.drainEvents();
    // Read raw combat fields only. Rendering events intentionally differ.
    hash.update(JSON.stringify([
      b.tickCount, b.time, b.rng.state(), b.killed, b.total, b.resolved,
      b.players.map(p => [p.playerId, p.dp]),
      b.units.map(u => [u.id, u.alive, u.deployed, u.x, u.y, u.hp, u.atkCd,
        u.skill?.sp, u.skill?.active, u.buffs.map(v => [v.key, v.stacks, v.timeLeft])]),
    ]));
    if (b.tickCount > 20000) throw Error('Unexpected field duration');
  }
  return { digest: hash.digest('hex'), receipt: receipt(b) };
}

function measure(inputs) {
  let advance = 0;
  const start = performance.now();
  const receipts = [];
  for (const input of inputs) {
    const b = build(input);
    const tickStart = performance.now();
    while (!b.finished) {
      b.step();
      if (b.tickCount % SNAPSHOT_EVERY === 0 || b.finished) b.drainEvents();
    }
    advance += performance.now() - tickStart;
    receipts.push(receipt(b));
  }
  return { seconds: (performance.now() - start) / 1000, advance_s: advance / 1000, receipts };
}

let cases;
console.log(JSON.stringify({ profile, ...pin, node: process.version }));
for await (const line of createInterface({ input: process.stdin })) {
  const req = JSON.parse(line);
  if (req.cases) {
    cases = req.cases;
    console.log(JSON.stringify(cases.map(c => audit(structuredClone(c)))));
  } else {
    const fields = req.jobs.map(i => structuredClone(cases[i]));
    console.log(JSON.stringify(measure(fields)));
  }
}
