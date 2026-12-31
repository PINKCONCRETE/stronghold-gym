// Offline checks only. Never feed a captured state back into the native match.
import assert from 'node:assert/strict';
import {execFileSync} from 'node:child_process';
import {mkdirSync, mkdtempSync, readFileSync, rmdirSync, unlinkSync, writeFileSync} from 'node:fs';
import {join, resolve} from 'node:path';
import {fileURLToPath} from 'node:url';
import {gunzipSync} from 'node:zlib';
import {getVersionData, setData} from '../../../third_party/stronghold-protocol/server/data.js';
import {rememberOfficialBounds} from '../../../third_party/stronghold-protocol/shared/plugins/officialBounds.js';

const root = new URL('../../../', import.meta.url);
const rows = JSON.parse(readFileSync(0, 'utf8'));
if (process.argv[2] === 'passengers') {
  const git = (...args) => execFileSync('git', ['-C', 'third_party/stronghold-protocol', ...args],
    {cwd: root, encoding: 'utf8'}).trim();
  assert.equal(git('rev-parse', 'HEAD'), 'f25db97670dc3562e12d36600449f99dc8d8e020');
  git('diff', '--exit-code', 'HEAD', '--', 'server', 'data', 'shared');
  const data = getVersionData('act3autochess@V3_1_1', {log: {}});
  setData(data);
  rememberOfficialBounds(data);
  const {DataSource} = await import('../../../third_party/stronghold-protocol/server/sim/simdata.js');
  const {Battle} = await import('../../../third_party/stronghold-protocol/server/sim/Battle.js');
  const {SNAPSHOT_EVERY} = await import('../../../third_party/stronghold-protocol/server/sim/constants.js');
  const ds = new DataSource(data, null);
  for (const {variant, spec, samples, receipt} of rows) {
    const b = new Battle({...spec, data: ds, logger: {}});
    let n = 0;
    while (!b.finished) {
      assert.ok(b.tickCount < 3000);
      b.step();
      if (b.tickCount % SNAPSHOT_EVERY === 0 || b.finished) b.drainEvents();
      if (samples[n]?.[0] !== b.tickCount) continue;
      const units = b.units.map(u => {
        const c = u.mem.saltCannon;
        return [u.id, [u.x, u.y], !!u.hidden, u.mem.carrier?.id ?? null, u.mem.cannonBoardAfter ?? null,
          c?.passenger?.id ?? null, c?.sp ?? null, c?.flights.values().next().value?.passenger?.id ?? null,
          u.findBuff('ab:sailorCannon')?.mods.moveMul ?? null];
      });
      const shots = b.projectiles.list.map(p => [p.source.id, p.x, p.y, p.tx, p.ty, p.age]);
      assert.deepEqual(samples[n++], [b.tickCount, b.rng.state(), units, shots], variant);
    }
    assert.equal(n, samples.length);
    assert.equal(b.errorCount, 0);
    assert.deepEqual(receipt, {ticks: b.tickCount, rng: b.rng.state(),
      result: JSON.parse(JSON.stringify(b.result()))}, variant);
  }
} else {
  const target = resolve(process.argv[2]);
  mkdirSync(target, {recursive: true});
  const dir = mkdtempSync(join(target, 'salt-'));
  const tape = join(dir, 'actions.jsonl');
  const archive = join(dir, 'reference.json.gz');
  async function capture(...args) {
    // Reuse the pinned CLI in this process. Each mode needs a fresh module.
    const script = new URL('scripts/v7/capture_match_opening.mjs', root);
    const argv = process.argv;
    const cwd = process.cwd();
    try {
      process.chdir(fileURLToPath(root));
      process.argv = [process.execPath, fileURLToPath(script), archive, tape, ...args];
      script.searchParams.set('capture', args[0] ?? 'normal');
      await import(script.href);
      return JSON.parse(gunzipSync(readFileSync(archive))).cases;
    } finally {
      process.argv = argv;
      process.chdir(cwd);
    }
  }
  try {
    writeFileSync(tape, rows.map(r => JSON.stringify(r.tape)).join('\n'));
    const battles = await capture();
    const post = await capture('--post-combat');
    const next = await capture('--next-opening');
    for (const [i, r] of rows.entries()) {
      const {seed} = r.tape;
      for (const group of [battles, post, next]) assert.equal(group[i].seed, seed);
      assert.deepEqual(r.fields, battles[i].fields);
      assert.deepEqual(r.normal, battles[i].receipts);
      for (const key of Object.keys(r.unite)) assert.deepEqual(r.unite[key], post[i][key]);
      assert.deepEqual(r.settled, post[i].settlement);
      assert.deepEqual(r.opening, next[i].opening);
      assert.deepEqual(Buffer.from(r.wire), Buffer.from(next[i].wire, 'base64'));
    }
  } finally {
    unlinkSync(tape);
    try { unlinkSync(archive); } catch (e) { if (e.code !== 'ENOENT') throw e; }
    rmdirSync(dir);
  }
}
