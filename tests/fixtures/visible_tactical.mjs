// Paired wire/worker observations of the same native Match at two preparation phases.
import { getVersionData, setData } from '../../third_party/stronghold-protocol/server/data.js';
import { rememberOfficialBounds } from '../../third_party/stronghold-protocol/shared/plugins/officialBounds.js';
const version = 'act3autochess@V3_1_1';
const log = { info() {}, debug() {}, warn() {}, error() {} };
const data = getVersionData(version, { log });
setData(data);
rememberOfficialBounds(data);
const { Match } = await import('../../third_party/stronghold-protocol/server/match/Match.js');
const { VirtualScheduler } = await import('../../third_party/stronghold-protocol/server/match/scheduler.js');
const { encodeTacticalObservation } = await import('../../src/ash_sim/node_worker/tactical_encoding.mjs');
const seats = [0,1,2,3].map(seat => ({ seat, playerId: 'p'+seat, name: 'Bot'+seat, connected: true, isBot: true }));
const m = new Match({ roomCode: 'VIS', mode: 'coop', difficulty: 'NORMAL', seats, version,
  seed: 101, data, scheduler: new VirtualScheduler(), log, botRehearsal: 0, clientCombat: false,
  send: () => true, broadcast() {}, onEnd() {} });
const context = { currentModeCfg: {}, prepStepsBySeat: new Map(), moveCountBySeat: new Map(),
  visitedTilesBySeat: new Map(), selfRotatedBySeat: new Map(), freezeBlockedShopBySeat: new Map(),
  commandBlockedStateBySeat: new Map(), bandMaskOverrideBySeat: new Map() };
function sample(ps, visibility) {
  context.currentModeCfg = { teammate_visibility: visibility };
  const own = ps.privateView();
  const encode = () => encodeTacticalObservation(ps.playerId, 'prep', m, context);
  const { binBuf, meta } = encode();
  const unit = (p, i, board) => ({ instance_id: board ? String(p.uid) : 'bench-'+i,
    operator_id: p.id, tile_x: board ? p.col-2 : null, tile_y: board ? p.row-9 : null,
    direction: board ? p.dir.toLowerCase() : null, equipment_ids: (p.items || []).map(it => it.id) });
  const sorted = meta.boardSlots.filter(Boolean).map(p => own.board.find(u => u.uid === p.uid));
  const state = { round_index: m.round, gold: own.funds, hp: own.lp, stage_id: m.stageId,
    is_ultimate: false, is_alliance: true, is_boss_round: m.round === m.gd.bossRound,
    boss_side: m.round === m.gd.bossRound ? m.deployFieldOf(ps).slice(-1) : null,
    deploy_limit: ps.deployCap, enemy_wave_hint: own.nextEnemies.map(s => s.enemyKey),
    bench_units: own.hand.flatMap((p,i) => p ? [unit(p,i,false)] : []),
    board_units: sorted.map((p,i) => unit(p,i,true)),
    item_inventory: own.temp.slice(0,5).map(p => p?.id ?? ''),
    teammates: visibility === 'blind' ? [] : m.publicView().players.filter(p => p.playerId !== ps.playerId)
      .map(p => ({ seat_index: p.seat, hp: p.lp, is_eliminated: !p.alive })) };
  return { state, visibility, obs: binBuf.toString('base64') };
}
const rows = [];
try {
  m.start();
  for (const round of [1,14]) {
    while (!m.ended && !(m.phase === 'PREP' && m.round === round)) {
      if (!m.sched.runNext()) throw new Error('scheduler exhausted at '+m.round);
    }
    if (m.ended) throw new Error('fixture ended at '+m.round);
    const alive = m.alivePlayers();
    if (round === 1) {
      const p = alive[0];
      const shop = p.privateView().shop;
      const slot = shop.slots.findIndex(s => s?.kind === 'chess' && s.price <= p.funds);
      if (!p.buy(slot).ok) throw new Error('fixture buy failed');
      p.acquireItem('chess_item_1_05_e_a');
      rows.push(sample(p,'visible'), sample(p,'blind'), sample(p,'full'));
    } else {
      for (const side of ['bossL','bossR']) {
        const ps = alive.find(p => m.deployFieldOf(p) === side);
        if (!ps) throw new Error('missing '+side);
        rows.push(sample(ps,'visible'));
      }
    }
  }
} finally { m.dispose(); }
process.stdout.write(JSON.stringify(rows));
