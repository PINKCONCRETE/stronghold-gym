// SPDX-License-Identifier: GPL-3.0-or-later
// Run the recorded field with the BattleClass installed by the actual eval worker.
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { getVersionData, setData } from '../../third_party/stronghold-protocol/server/data.js';
import { rememberOfficialBounds } from '../../third_party/stronghold-protocol/shared/plugins/officialBounds.js';

const spec = JSON.parse(readFileSync(new URL('./r14_boss.json', import.meta.url)));
const log = { debug() {}, info() {}, warn() {}, error() {} };
const data = getVersionData(spec.version, { log });
setData(data);
rememberOfficialBounds(data);
// Preserve the recorded formation, faction draws and seed. Resolve the wave's rules
// from the installed release (the historical spec predates the two-block boss).
const wave = data.waves[spec.waveId];
spec.enemyOverrides = wave.overrides;
spec.routes = wave.routes;
const hp = data.bosses[spec.bossId].bloodByMode[spec.modeId];
spec.boss = { poolHp: hp, poolMax: hp };
const { Match } = await import('../../third_party/stronghold-protocol/server/match/Match.js');
const { createBattleFromSpec } = await import('../../third_party/stronghold-protocol/server/sim/spec.js');
const { DataSource } = await import('../../third_party/stronghold-protocol/server/sim/simdata.js');

function replay(BattleClass) {
  const battle = createBattleFromSpec(spec, new DataSource(data, null), {
    quiet: true, recordEvents: false, BattleClass,
  });
  for (let i = 0; i < 30000 && !battle.finished; i++) battle.step();
  assert.ok(battle.finished);
  return battle.result();
}

const start = Match.prototype.start;
Match.prototype.start = function (...args) {
  const standard = replay();
  assert.equal(standard.time.toFixed(3), '67.300');
  assert.equal(standard.killed, 13);
  assert.deepEqual(replay(this.BattleClass), standard);
  return start.apply(this, args);
};
