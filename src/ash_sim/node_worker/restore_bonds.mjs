// SPDX-License-Identifier: GPL-3.0-or-later
// One process per human journal. stdin carries only the captured inputs and existing tensors.
import { readFileSync } from 'node:fs';
import { getVersionData, setData } from '../../../third_party/stronghold-protocol/server/data.js';
import { rememberOfficialBounds } from '../../../third_party/stronghold-protocol/shared/plugins/officialBounds.js';

const { version, modeId, rows } = JSON.parse(readFileSync(0, 'utf8'));
const log = { info() {}, debug() {}, warn() {}, error() {} };
const data = getVersionData(version, { log });
setData(data);
rememberOfficialBounds(data);
const { GameData } = await import('../../../third_party/stronghold-protocol/server/match/gamedata.js');
const { restoreRecordedBonds } = await import('./surrogate_bridge.mjs');
const gd = new GameData(data, modeId);
for (const [player, packed] of rows) {
  process.stdout.write(restoreRecordedBonds(Buffer.from(packed, 'base64'), gd, player));
}
