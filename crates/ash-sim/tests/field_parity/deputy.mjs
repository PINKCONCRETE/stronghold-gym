// Test-only fixture generator. No state is saved or returned to a native match.
import assert from 'node:assert/strict';
import {Match} from '../../../../third_party/stronghold-protocol/server/match/Match.js';
import {VirtualScheduler} from '../../../../third_party/stronghold-protocol/server/match/scheduler.js';
import {FIELD} from '../../../../third_party/stronghold-protocol/server/match/board.js';
import {SNAPSHOT_EVERY} from '../../../../third_party/stronghold-protocol/server/sim/constants.js';
import {tacticalSlots} from '../../../../src/ash_sim/node_worker/tactical_encoding.mjs';

function intent(player, [action, tile, direction]) {
  if (action < 5) return {t: 'g.buy', slot: action};
  if (action === 7) return {t: 'g.freeze'};
  if (action === 63) return {t: 'g.ready', ready: true};
  assert(action >= 37 && action < 55);
  const {benchSlots, boardSlots} = tacticalSlots(player);
  const {uid} = action < 47 ? benchSlots[action - 37] : boardSlots[action - 47];
  const to = {area: 'board', row: FIELD.r0 + Math.floor(tile / 9), col: FIELD.c0 + tile % 9};
  return {t: 'g.move', uid, to, dir: ['RIGHT', 'UP', 'DOWN', 'LEFT'][direction]};
}

export function deputyBattles(data, version, {seed, tape}) {
  const modeId = 'mode_multi_abyss';
  const seats = Array.from({length: 4}, (_, seat) => ({
    seat, playerId: 'p_' + seat, name: 'RL-' + seat, isBot: false, connected: true,
  }));
  const scheduler = new VirtualScheduler();
  const m = new Match({
    mode: 'coop', difficulty: data.config.modes[modeId].difficulty, modeId, version, seats, seed,
    data, scheduler, log: {}, clientCombat: false, botRehearsal: 0, battleContent: 'full',
    send: () => true, broadcast() {}, onEnd() {},
  });
  function until(ready) {
    for (let n = 0; !ready(); n++) {
      assert(n < 100 && scheduler.runNext(), `seed ${seed}, phase ${m.phase}`);
      if (m.phase === 'CUSTOM_CHECK') {
        for (const p of m.order) {
          if (p.diyBring == null) m.handle(p.playerId, {t: 'g.diyBring', slots: m._diyChoice(p)});
        }
      }
    }
  }
  m.start();
  for (const p of m.order) m.handle(p.playerId, {t: 'g.infoReady', setupRevision: m.setupRevision});
  until(() => m.phase === 'BAND_DRAFT');
  let cursor = 0;
  while (m.draftTurn()) {
    const pid = m.draftTurn();
    const offered = m.gd.bandIds().filter(id => !m.bandTaken(id, pid));
    const bandId = offered[tape[cursor++][0] - 64];
    assert(bandId && m.handle(pid, {t: 'g.band', bandId}).ok);
  }
  until(() => m.phase === 'PREP');
  const rows = [];
  const create = m.newBattle;
  m.newBattle = function (options, ...args) {
    const spec = structuredClone({...options, resourceNumbers: true, content: 'full'});
    const battle = create.call(this, options, ...args);
    rows.push({seed, spec, battle});
    return battle;
  };
  for (const step of tape.slice(cursor)) {
    const player = m.order.find(p => !p.ready);
    assert(m.handle(player.playerId, intent(player, step)).ok);
  }
  until(() => rows.length === 4);
  function finish(row) {
    const b = row.battle;
    assert.equal(b.tickCount, 0);
    while (!b.finished) {
      assert(b.tickCount < 30000);
      b.step();
      if (b.tickCount % SNAPSHOT_EVERY === 0 || b.finished) b.drainEvents();
    }
    assert.equal(b.errorCount, 0);
    row.receipt = {ticks: b.tickCount, rng: b.rng.state(), result: b.result()};
    delete row.battle;
  }
  rows.forEach(finish);
  m._finishCombat(f => f.battle.result());
  m._afterCombat();
  if (m.phase === 'UNITE') {
    assert.equal(rows.length, 5);
    finish(rows[4]);
  } else {
    assert.equal(m.phase, 'SETTLE');
    assert.equal(rows.length, 4);
  }
  return rows;
}
