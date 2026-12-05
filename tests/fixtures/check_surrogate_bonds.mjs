// SPDX-License-Identifier: GPL-3.0-or-later
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { getVersionData, setData } from '../../third_party/stronghold-protocol/server/data.js';

const spec = JSON.parse(readFileSync(new URL('./r14_boss.json', import.meta.url)));
const data = getVersionData(spec.version, { log: { debug() {}, info() {}, warn() {}, error() {} } });
setData(data);
const { GameData } = await import('../../third_party/stronghold-protocol/server/match/gamedata.js');
const { encodeSurrogateBattle, predictedLayerGains } = await import('../../src/ash_sim/node_worker/surrogate_bridge.mjs');
const gd = new GameData(data, spec.modeId);
const player = spec.players[0];
const array = Object.entries(player.bonds).reverse().map(([bondId, state]) => ({ ...state, bondId }));
const frame = (input) => encodeSurrogateBattle({ gd }, null, spec, input);
assert.deepEqual(frame(player), frame({ ...player, bonds: array }));
const gains = predictedLayerGains(player, gd, 11);
assert.deepEqual(gains, predictedLayerGains({ ...player, bonds: array }, gd, 11));
assert.equal(Object.values(gains).reduce((a, b) => a + b, 0), 11);
assert.ok(Object.keys(gains).every(id => player.bonds[id].tier > 0 && !gd.bond(id).noStack));
const byId = predictedLayerGains({ bonds: { a: { tier: 1 }, b: { tier: 2 }, c: { tier: 0 } } }, gd, 5);
assert.deepEqual(byId, { a: 3, b: 2 });
process.stdout.write(frame(player));
