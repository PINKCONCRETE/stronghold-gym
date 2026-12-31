// Offline only. Rust sends its original constructor inputs and completed observations.
import assert from 'node:assert/strict';
import {readFileSync} from 'node:fs';
import {gunzipSync} from 'node:zlib';
import {execFileSync} from 'node:child_process';
import {getVersionData, setData} from '../../../third_party/stronghold-protocol/server/data.js';
import {rememberOfficialBounds} from '../../../third_party/stronghold-protocol/shared/plugins/officialBounds.js';

const root = new URL('../../../', import.meta.url);
if (process.argv[2] === 'tapes') {
  const archive = new URL('research/v7/raw/v75/audit-1024.json.gz', root);
  const {cases} = JSON.parse(gunzipSync(readFileSync(archive)));
  const drafts = new URL('research/v7/raw/v73/native-gym-draft.jsonl', root);
  const {seed, picks, prepTape} = readFileSync(drafts, 'utf8').trim().split(/\r?\n/)
    .map(line => JSON.parse(line)).find(r => r.seed === Number(process.argv[3]));
  cases.push({seed, tape: [...picks, ...prepTape].map(x => x.action)});
  process.stdout.write(JSON.stringify(cases));
} else {
  const git = (...args) => execFileSync('git', ['-C', 'third_party/stronghold-protocol', ...args],
    {cwd: root, encoding: 'utf8'}).trim();
  assert.equal(git('rev-parse', 'HEAD'), 'f25db97670dc3562e12d36600449f99dc8d8e020');
  git('diff', '--exit-code', 'HEAD', '--', 'server', 'data', 'shared');
  const version = 'act3autochess@V3_1_1';
  const data = getVersionData(version, {log: {}});
  setData(data);
  rememberOfficialBounds(data);
  if (process.argv[2] === 'deputy') {
    // This test starts at the field boundary, independently of native prep.
    const {deputyBattles} = await import('./field_parity/deputy.mjs');
    const archive = new URL('research/v7/raw/v75/audit-1024.json.gz', root);
    const {cases} = JSON.parse(gunzipSync(readFileSync(archive)));
    const attempts = cases.filter(c => c.firstUnsupported?.endsWith('onPrepEnd deputShip active-layer grant'));
    process.stdout.write(JSON.stringify(attempts.flatMap(c => deputyBattles(data, version, c))));
  } else {
    await verifySamples(data);
  }
}

async function verifySamples(data) {
  const {DataSource} = await import('../../../third_party/stronghold-protocol/server/sim/simdata.js');
  const {Battle} = await import('../../../third_party/stronghold-protocol/server/sim/Battle.js');
  const {SNAPSHOT_EVERY} = await import('../../../third_party/stronghold-protocol/server/sim/constants.js');
  const ds = new DataSource(data, null);
  for (const {seed, spec, samples, receipt} of JSON.parse(readFileSync(0, 'utf8'))) {
    const b = new Battle({...spec, data: ds, logger: {}});
    let n = 0;
    while (!b.finished) {
      assert.ok(b.tickCount < 30000);
      b.step();
      if (b.tickCount % SNAPSHOT_EVERY === 0 || b.finished) b.drainEvents();
      if (samples[n]?.[0] !== b.tickCount) continue;
      const units = b.units.map(u => [u.id, u.alive, u.hp, u.stats.taken, u.stats.dmg,
        u.stats.elem ?? 0, u.elem.anger, !!u.findBuff('caledo:mirror'), !!u.findBuff('angerBurst'),
        [u.x, u.y], u.blockedBy?.id ?? null, u.blocking.map(e => e.id), !!u.ground,
        u.mem.terrain ?? null, u.mem.terrainSince ?? null, u.mem.mireStacks ?? null, u.mem.mireTriggers ?? null,
        u.mem.pollutedAt ?? null, !!u.findBuff('ab:refraction'),
        [u.skill?.id ?? null, u.skill?.sp ?? null, u.skill?.charges ?? null, u.skill?.active ?? null,
          u.skill?.pending ?? null, u.skill?.activations ?? null,
          Number.isFinite(u.skill?.lastStart) ? u.skill.lastStart : null],
        [u.stats.attacks, u.stats.heal, u.mem.meteoLastId ?? null, u.mem.meteoProc ?? null,
          u.mem.chnutDirect ?? null, u.trait.funnelScale ?? null, u.trait.funnelTarget ?? null,
          u.trait.stored ?? null, u.mem.indigoAcc ?? null],
        ['frncat:s1', 'protect', 'jaksel:evadeAspd', 'stun', 'bind', 'slow', 'tremble'].map(k => !!u.findBuff(k)),
        u.buffs.filter(v => v.key?.startsWith('leto:rush:')).map(v => v.key),
        u.buffs.filter(v => v.key === 'bond:skillfulShip').map(v => v.mods.aspd),
        [u.elem.burn, ...['burnBurst', 'terrain:speedup', 'fear', 'ab:fearRun', 'ab:ember',
          'ab:ember:reborn', 'ab:hitCount', 'stealthOff:ab:ember', 'freeze'].map(k => !!u.findBuff(k))],
        u.buffs.filter(v => v.key?.startsWith('band:')).map(v => [v.key, v.mods, v.stacks, !!v.visible]),
        [u.elem.neural, u.elem.apoptosis, !!u.findBuff('neuralBurst'), u.findBuff('palsy')?.stacks ?? 0],
        !!u.findBuff('cold'), u.skill?.id === 'skchr_acrbot_1' ? u.atkCd : null,
        u.buffs.filter(v => v.key === 'bond:emptyShip' || v.key === 'bond:emptyShip:dmg')
          .map(v => [v.key, v.mods]),
        [u.trait.ammo ?? null, u.trait.reloadAcc ?? null, !!u.findBuff('sluggish'), !!u.findBuff('silence'),
          !!u.findBuff('talent:podego'), !!u.findBuff('swllow:ground')],
        u.findBuff('papyrs:shield')?.shield ?? null]);
      const obstacles = [];
      b.grid.obstacle.forEach((mask, k) => {
        if (mask) obstacles.push([k, mask, b._occ[k]?.id ?? null]);
      });
      assert.deepEqual(samples[n++], [b.tickCount, b.rng.state(), units, b.grid.version, obstacles],
        `seed ${seed} tick ${b.tickCount}`);
    }
    assert.equal(n, samples.length);
    assert.equal(b.errorCount, 0);
    assert.deepEqual(receipt, {ticks: b.tickCount, rng: b.rng.state(),
      result: JSON.parse(JSON.stringify(b.result()))}, `seed ${seed} ${spec.fieldId} receipt`);
  }
}
