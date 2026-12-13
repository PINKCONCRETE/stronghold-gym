import {HARD_CAP_SECONDS} from '../../../third_party/stronghold-protocol/server/match/fields.js';
import {SNAPSHOT_EVERY, TICK} from '../../../third_party/stronghold-protocol/server/sim/constants.js';

// Only the frozen all-Bot normal runner reads this projection while the fields run.
// Preserve the real leak records and their insertion ticks for its live LP calculation.
export function runNormalField(battle) {
  const changes = [];
  const pid = battle.players[0].playerId;
  let steps = 0, previous = -1, killed = -1, total = -1, resolved = -1;
  while (!battle.finished && steps < Math.ceil(HARD_CAP_SECONDS / TICK)) {
    battle.step();
    steps++;
    if (steps % SNAPSHOT_EVERY === 0 || battle.finished) battle.drainEvents();
    const len = battle._perPlayer[pid].leaked.length;
    if (len !== previous || killed !== battle.killed || total !== battle.total || resolved !== battle.resolved) {
      changes.push([steps, len, battle.killed, battle.total, battle.resolved]);
      previous = len; killed = battle.killed; total = battle.total; resolved = battle.resolved;
    }
  }
  if (!battle.finished) throw new Error('Normal field reached the runner hard cap');
  return {steps, changes, leaked:battle._perPlayer[pid].leaked, result:battle.result(),
    time:battle.time, errors:battle.errors, dt:battle.dt};
}
