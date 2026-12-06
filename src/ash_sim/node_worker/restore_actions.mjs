// Migrate v1 pre-action snapshots using the same slots, placement rules and masks as the recorder.
import { readFileSync } from 'node:fs';
import { getVersionData, setData } from '../../../third_party/stronghold-protocol/server/data.js';
import { rememberOfficialBounds } from '../../../third_party/stronghold-protocol/shared/plugins/officialBounds.js';
import { restorePrepMasks, projectRecordedVisibility, mapBotIntentToTacticalTuple, tacticalReturns } from './tactical_encoding.mjs';

const { header, events, result } = JSON.parse(readFileSync(0, 'utf8'));
const data = getVersionData(header.version, { log: { info() {}, warn() {}, error() {} } });
setData(data);
rememberOfficialBounds(data);
const { GameData } = await import('../../../third_party/stronghold-protocol/server/match/gamedata.js');
const { PlayerState } = await import('../../../third_party/stronghold-protocol/server/match/PlayerState.js');
const gd = new GameData(data, header.modeId);
const seats = new Map();
const labels = [];
const kills = new Map();
const records = new Map();

function restore(row) {
  const { state, playerId, intent, tactical } = row;
  const raw = Buffer.from(tactical.obs, 'base64');
  projectRecordedVisibility(raw, state, gd, playerId);
  if (state.phase !== 'PREP') {
    labels.push({ seq: row.seq, playerId, type: intent.t, ...tactical, obs: raw.toString('base64') });
    return tactical.action;
  }
  const { own } = state;
  const m = { gd, rules: header.rules, round: state.round };
  if (!seats.has(playerId)) seats.set(playerId, new PlayerState(m, { playerId, seat: own.seat }));
  const ps = seats.get(playerId);
  ps.m = m;
  ps.hand = state.hand;
  ps.temp = state.temp;
  ps.board = new Map(state.board.map(({ row, col, piece }) => [[row, col].join(','), piece]));
  ps.deployCapMin = own.deployCap;
  ps.loadout = own.loadout;
  ps.ops = own.ops;
  ps._standInSet = new Set(own.standIns);
  ps.setDiy(own.diy);
  ps.commandMarks = (own.prepMapChars || []).map(u => ({
    enemyId: u.defId, row: u.y, col: u.x, round: state.round,
  }));
  const meta = restorePrepMasks(raw, ps, state);
  let action = tactical.action;
  let reason = null;
  if (!action) {
    if (intent.t === 'g.move' && intent.to?.area === 'temp') reason = 'equipment_row_reorder';
    else if (intent.t === 'g.move' && intent.to?.area === 'hand') {
      if (!meta.boardSlots.some(p => p?.uid === intent.uid)) reason = 'hand_reorder_or_swap';
      else if (intent.to.idx !== ps.hand.findIndex(p => !p)) reason = 'retreat_to_specific_slot';
    } else if (intent.replaceUid != null) reason = 'explicit_replacement';
    else if (intent.t === 'g.ready' && !intent.ready) reason = 'cancel_ready';
    else if (intent.t === 'g.buy' && intent.slot === 5 && raw.readFloatLE(30 * 4)) reason = 'choice_bank_in_use';
    if (!reason && ['g.move', 'g.equip', 'g.buy', 'g.sell', 'g.freeze'].includes(intent.t)) {
      action = mapBotIntentToTacticalTuple(playerId, 'prep', intent, meta);
    }
    if (!action && !reason) reason = 'outside_slots_or_mask';
  }
  labels.push({ seq: row.seq, playerId, type: intent.t, action, reason,
    obs: action ? raw.toString('base64') : null });
  return action;
}

// preSeq is captured before handle(), which may itself emit battle events.
for (const row of events.sort((a, b) => (a.preSeq ?? a.seq) - (b.preSeq ?? b.seq) ||
    (a.type === 'action' ? -1 : 1))) {
  if (row.type === 'battleResult') {
    for (const [pid, target] of Object.entries(row.targets)) kills.set(pid, target[3]);
    continue;
  }
  const factors = restore(row);
  if (!factors) continue;
  const pid = row.playerId;
  if (!records.has(pid)) records.set(pid, []);
  records.get(pid).push({ seq: row.seq, round: Math.max(1, row.state.round),
    lp: row.state.own.lp, killRatio: kills.get(pid) || 0 });
  kills.delete(pid);
}
const returns = {};
if (result) {
  for (const [pid, rows] of records) {
    const { summary, terminal, gamma } = result;
    const { gCoop, gComp } = tacticalReturns(rows, terminal[pid], summary.victory,
      summary.roundsPassed ?? rows.at(-1).round, gd.bossRound, gamma);
    returns[pid] = rows.map(({ seq }, i) => [seq, gCoop[i], gComp[i]]);
  }
}
process.stdout.write(JSON.stringify({ labels, returns }));
