// Run a frozen four-seat teacher match and retain accepted visible action/frame pairs.
import {isDeepStrictEqual} from 'node:util';
import { getVersionData, setData } from '../third_party/stronghold-protocol/server/data.js';
import { rememberOfficialBounds } from '../third_party/stronghold-protocol/shared/plugins/officialBounds.js';


const log = { debug() {}, info() {}, warn() {}, error() {} };
const data = getVersionData('act3autochess@V3_1_1', { log });
setData(data);
rememberOfficialBounds(data);
const { Match } = await import('../third_party/stronghold-protocol/server/match/Match.js');
const { VirtualScheduler } = await import('../third_party/stronghold-protocol/server/match/scheduler.js');
const { Battle } = await import('../third_party/stronghold-protocol/server/sim/Battle.js');
const { encodeCommandObservation } = await import('../src/ash_sim/node_worker/command_actions.mjs');
const { parseKey, pieceDir } = await import('../third_party/stronghold-protocol/server/match/board.js');
const { normDir } = await import('../third_party/stronghold-protocol/server/sim/dir.js');
const { applyBotPresets } = await import('../src/ash_sim/node_worker/surrogate_bridge.mjs');
const { encodeTacticalObservation, mapBotIntentToTacticalTuple, recordTacticalMove, shopSnapshotKey,
  PICK_OPTION_BASE, EXTRA_SHOP_CHOICE, NUM_SHOP, USE_COMMAND } = await import('../src/ash_sim/node_worker/tactical_encoding.mjs');

function recordActions(req, match, rows, coverage) {
  const context = { currentModeCfg: req.mode, idBuckets: new Map() };
  for (const key of ['prepStepsBySeat', 'moveCountBySeat', 'visitedTilesBySeat', 'selfRotatedBySeat',
    'freezeBlockedShopBySeat', 'commandBlockedStateBySeat', 'bandMaskOverrideBySeat']) context[key] = new Map();
  const rounds = new Map();
  const acting = new Set();
  const count = (name, reason) => {
    const counts = coverage[name] ??= {};
    counts[reason] = (counts[reason] || 0) + 1;
  };
  function capture(ps, kind, intent, invoke, accepted) {
    const pid = ps.playerId, round = Math.max(1, match.round);
    if (rounds.get(pid) !== round) {
      for (const value of Object.values(context)) if (value instanceof Map && value !== context.idBuckets) value.delete(pid);
      rounds.set(pid, round);
    }
    const name = intent.t;
    let reason;
    let from = null;
    if (name === 'g.move') {
      for (const [k, piece] of ps.board) if (piece?.uid === intent.uid) { from = parseKey(k); break; }
      const to = intent.to;
      if (to.area === 'hand' && (!from || to.idx !== ps.hand.findIndex(p => !p))) reason = 'hand_destination';
      if (to.area !== 'board' && to.area !== 'hand') reason = 'unsupported_area';
      if (from && to.area === 'board' && from[0] === to.row && from[1] === to.col &&
          normDir(pieceDir(ps.board.get(from.join(',')))) === normDir(intent.dir ?? to.dir ?? 'RIGHT')) reason = 'noop';
    }
    if (name === 'g.ready') {
      if (!intent.ready || ps.ready) reason = 'noop_or_unready';
      else if (ps.personalChoice || ps.commandDrafts?.length || ps.tempBlocksReady ||
        ps.shop.rewardOffer?.slots?.some(s => s && !s.sold)) reason = 'ready_would_resolve_extra_actions';
    }
    if (intent.replaceUid != null) reason = 'explicit_replacement';
    if (name === 'g.art' || (name === 'g.command' && !req.extended_actions) || name === 'g.unequip') reason = 'no_exact_tuple';
    let frame, action;
    if (!reason) {
      const encode = req.command_actions ? encodeCommandObservation : encodeTacticalObservation;
      const obs = encode(pid, kind, match, context);
      frame = obs.binBuf;
      action = mapBotIntentToTacticalTuple(pid, kind, intent, obs.meta);
      if (name === 'g.command' && obs.meta.primaryMask[USE_COMMAND]) {
        // Consult the very selector invoked by policy action 31. Intercept its final write.
        // Calls with a different effect/target cannot supply a label.
        const selected = obs.commandIntent;
        if (selected && selected.effectId === intent.effectId && isDeepStrictEqual(selected.target, intent.target))
          action = [USE_COMMAND, 0, 0];
      }
      if (name === 'g.buy' && intent.slot === NUM_SHOP && obs.meta.options[EXTRA_SHOP_CHOICE]) action = null;
      if (name === 'g.commandChoice' && action &&
          obs.meta.options[action[0] - PICK_OPTION_BASE]?.intent?.choiceId !== intent.choiceId) action = null;
      if (!action) reason = 'masked_or_unrepresented';
    }
    const result = invoke();
    if (!accepted(result)) reason = 'rejected_or_substituted';
    count(name, reason ?? 'labeled');
    if (!reason) {
      rows.push({ seat: ps.seat, round, action, frame });
      if (kind === 'prep') context.prepStepsBySeat.set(pid, (context.prepStepsBySeat.get(pid) ?? 0) + 1);
      if (name === 'g.move') recordTacticalMove(context, pid, intent.uid, from,
        intent.to.area === 'board' ? [intent.to.row, intent.to.col] : null);
      if (name === 'g.freeze') context.freezeBlockedShopBySeat.set(pid, shopSnapshotKey(ps.privateView(), round));
      if (name === 'g.refresh') context.freezeBlockedShopBySeat.delete(pid);
    }
    return result;
  }
  const intents = {
    buy: slot => ({ t: 'g.buy', slot }), levelUp: () => ({ t: 'g.levelUp' }),
    sell: uid => ({ t: 'g.sell', uid }), refresh: () => ({ t: 'g.refresh' }),
    freeze: () => ({ t: 'g.freeze' }), destroy: uid => ({ t: 'g.destroy', uid }),
    move: (uid, to, dir) => ({ t: 'g.move', uid, to, dir }),
    equip: (itemUid, targetUid, replaceUid) => ({ t: 'g.equip', itemUid, targetUid, replaceUid }),
    unequip: () => ({ t: 'g.unequip' }), useArt: () => ({ t: 'g.art' }),
    useCommand: (effectId, target) => ({ t: 'g.command', effectId, target }), setReady: ready => ({ t: 'g.ready', ready }),
    pickCommand: (choiceId, idx) => ({ t: 'g.commandChoice', choiceId, idx }),
    pickReward: idx => ({ t: 'g.reward', idx }),
  };
  for (const ps of match.players.values()) {
    for (const [method, intent] of Object.entries(intents)) {
      const original = ps[method].bind(ps);
      ps[method] = (...args) => {
        if (acting.has(ps) || match.phase !== 'PREP') return original(...args);
        acting.add(ps);
        try { return capture(ps, 'prep', intent(...args), () => original(...args), r => r?.ok === true); }
        finally { acting.delete(ps); }
      };
    }
  }
  if (req.extended_actions) {
    for (const [method, intent] of Object.entries({
      pickPersonalChoice: (idx, choiceId) => ({t:'g.choice', idx, choiceId}),
      requestOffer: (offerId, idx) => ({t:'g.offer', offerId, idx}),
    })) {
      const original = match[method].bind(match);
      match[method] = (ps, ...args) => {
        if (acting.has(ps) || match.phase !== 'PREP') return original(ps, ...args);
        acting.add(ps);
        try { return capture(ps,'prep',intent(...args),()=>original(ps,...args),r=>r?.ok === true); }
        finally { acting.delete(ps); }
      };
    }
    const fallback = match._offerDefault.bind(match);
    match._offerDefault = (ps,w) => {
      if (!w.picks.has(ps.playerId)) count('g.offer', 'automatic_default');
      return fallback(ps,w);
    };
  }
  const band = match._applyBand.bind(match);
  match._applyBand = (ps, bandId, ...args) => capture(ps, 'band', { t: 'g.band', bandId },
    () => band(ps, bandId, ...args), () => ps.bandId === bandId);
  const card = match._applyCard.bind(match);
  match._applyCard = (ps, idx) => {
    const draft = match.sp;
    return capture(ps, 'card', { t: 'g.choice', idx }, () => card(ps, idx), () => draft.picks[ps.playerId] === idx);
  };
}

export function runTeacher(req) {
  if (req.mode.game_version !== 'act3autochess@V3_1_1') throw new Error('Expected frozen teacher version');
  const seats = Array.from({ length: 4 }, (_, seat) => ({
    seat, playerId: 'ai_' + seat, name: 'Bot ' + seat, isBot: true, connected: true,
    loadout: req.loadout, diy: req.diy,
  }));
  const rows = [], coverage = {};
  let settlement;
  const match = new Match({ roomCode: 'BC', mode: 'coop', difficulty: 'ABYSS', modeId: 'mode_multi_abyss',
    version: req.mode.game_version, seats, seed: req.seed, data, log, scheduler: new VirtualScheduler(),
    BattleClass: Battle, clientCombat: false, battleContent: 'full', botRehearsal: req.rehearsal,
    botStrategy: 'legacy', botStrategySeats: {}, send: () => true, broadcast() {}, onEnd(s) { settlement = s; } });
  if (process.env.ASH_V5_TEACHER_FIELDS === '1' && process.env.ASH_MATCH_LIBRARY) {
    match._v5NoSocketConsumers = true;
    match.watchersOf = () => [];
  }
  try {
    applyBotPresets(match, seats);
    if (req.record) recordActions(req, match, rows, coverage);
    match.start();
    for (let i = 0; !settlement && i < 900000 && match.sched.runNext(); i++) {}
    if (!settlement || settlement.players.length !== 4 || match.simErrors || match.errorCount ||
        match.dispatcher?.errors || match.sched.errors.length) throw new Error('Incomplete or faulty Node match');
    const rng = Object.fromEntries(Object.entries(match).filter(([k,v]) => k.startsWith('rng') && v?.state)
      .map(([k,v]) => [k,v.state()]));
    const header = { settlement, rng, coverage, boss_round: match.gd.bossRound,
      hidden_round: match.gd.hiddenRound, rows: rows.map(({ seat, round, action }) => [seat, round, ...action]) };
    return {header, rows};
  } finally { match.dispose(); }
}
