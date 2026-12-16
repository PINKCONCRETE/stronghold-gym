// Real, isolated preparation states. Never change the referee or its files.
import assert from 'node:assert/strict';
import { test } from 'node:test';
import { getVersionData, setData } from '../third_party/stronghold-protocol/server/data.js';
import { rememberOfficialBounds } from '../third_party/stronghold-protocol/shared/plugins/officialBounds.js';
import { resolveReadyChoices } from '../src/ash_sim/node_worker/tactical_ready.mjs';
import { buildOptionIntents, optionCard, withCommandDraft } from '../src/ash_sim/node_worker/tactical_options.mjs';

const version = 'act3autochess@V3_1_1';
const log = { info() {}, debug() {}, warn() {}, error(...args) { throw Error(args.join(' ')); } };
const data = getVersionData(version, { log });
setData(data);
rememberOfficialBounds(data);
const engine = '../third_party/stronghold-protocol/server/match/';
const { Match } = await import(engine + 'Match.js');
const { VirtualScheduler } = await import(engine + 'scheduler.js');
const { openSkillChangeDraft, syncCommand } = await import(engine + 'bandCommands.js');
const { encodeTacticalObservation, mapBotIntentToTacticalTuple, PICK_OPTION_BASE, READY, USE_COMMAND } =
  await import('../src/ash_sim/node_worker/command_actions.mjs');

function prep(run) {
  const seats = [0, 1, 2, 3].map(seat => ({
    seat, playerId: 'p'+seat, name: 'Bot'+seat, isBot: true, connected: true,
  }));
  const m = new Match({ roomCode: 'TEST', mode: 'coop', difficulty: 'ABYSS', modeId: 'mode_multi_abyss',
    version, seats, seed: 101, data, log, scheduler: new VirtualScheduler(),
    botRehearsal: 0, clientCombat: false, send: () => true, broadcast() {}, onEnd() {} });
  try {
    m.start();
    for (let i = 0; m.phase !== 'PREP'; i++) assert(i < 500 && !m.ended && m.sched.runNext());
    assert.equal(m.round, 1);
    const ps = m.alivePlayers()[0];
    assert(m.acceptAiHandover(ps.playerId, 'fixture').ok);
    const ctx = { currentModeCfg: { teammate_visibility: 'visible' } };
    for (const key of ['prepSteps', 'moveCount', 'visitedTiles', 'selfRotated', 'freezeBlockedShop',
                       'commandBlockedState', 'bandMaskOverride']) ctx[key+'BySeat'] = new Map();
    const observe = () => encodeTacticalObservation(ps.playerId, 'prep', m, ctx);
    const slot = ps.shop.slots.findIndex(s =>
      s?.kind === 'chess' && m.gd.mergeCount(s.id) === 3 && ps.priceOf(s) <= ps.funds);
    assert(slot >= 0 && slot < 5);
    const id = ps.shop.slots[slot].id;
    const gain = c => assert(ps.acquireChess(c, { silent: true, fromPool: false }));
    function fill(remaining) {
      const owned = new Set(ps.hand.filter(Boolean).map(p => p.id));
      for (const other of m.gd.visibleChess) {
        if (ps.hand.filter(x => !x).length <= remaining) break;
        const rec = m.gd.chess(other);
        if (other !== id && !m.gd.isGolden(other) && !rec.isDiy &&
            !m.chessExcluded(rec) && !owned.has(other)) gain(other);
      }
      assert.equal(ps.hand.filter(x => !x).length, remaining);
    }
    run({ m, ps, slot, id, observe, gain, fill, ctx });
    assert.equal(m.errorCount, 0);
  } finally { m.dispose(); }
}

for (const free of [0, 1]) {
  test('buy completing a merge with free slots = ' + free, () =>
    prep(({ ps, id, slot, gain, fill, observe }) => {
      gain(id); gain(id); fill(free);
      assert(ps.completesChessMerge(id));
      assert.equal(observe().primaryMask[slot], free);
      const funds = ps.funds;
      const result = ps.buy(slot);
      assert.equal(Boolean(result.ok), Boolean(free));
      if (!free) {
        assert.equal(result.error, 'HAND_FULL');
        assert.equal(ps.funds, funds);
      }
    }));

  test('Ready only attempts rewards that fit, free slots = ' + free, () =>
    prep(({ m, ps, id, fill, observe }) => {
      fill(free);
      ps.pushRewardOffer('merge', { tier: m.gd.tierOf(id), ids: [id] });
      const obs = observe();
      assert(obs.primaryMask[READY]);
      assert.equal(obs.optionActions.some(a => a.intent.t === 'g.reward'), Boolean(free));
      const handle = m.handle.bind(m);
      const calls = [];
      m.handle = (pid, intent) => {
        if (pid === ps.playerId) calls.push(intent.t);
        return handle(pid, intent);
      };
      resolveReadyChoices(m, ps);
      assert.deepEqual(calls, free ? ['g.reward'] : []);
      assert(m.handle(ps.playerId, { t: 'g.ready', ready: true }).ok);
      assert.equal(ps.offers.length, 1 - free);
    }));
}

for (const elite of [false, true]) {
  test('projection equipment mask follows the referee, elite = ' + elite, () =>
    prep(({ m, ps, id, gain, observe }) => {
      const target = elite ? m.gd.goldenIdOf(id) : id;
      gain(target);
      const unit = ps.hand.findIndex(p => p?.id === target);
      const item = 'chess_item_5_04_e_a';
      ps.acquireItem(item);
      const gear = ps.temp.findIndex(p => p?.id === item);
      assert(unit >= 0 && gear >= 0 && gear < 5);
      const allowed = Boolean(observe().equipTargetMaskFlat[gear * 18 + unit]);
      assert.equal(allowed, !elite);
      const result = ps.equip(ps.temp[gear].uid, ps.hand[unit].uid);
      assert.equal(result.error ?? 'ok', elite ? 'BAD_TARGET' : 'ok');
    }));
}

test('a denied Ready choice stops once, successful choices may advance the queue', () => {
  for (const key of ['personalChoice', 'commandDraft']) {
    let calls = 0;
    const ps = { playerId: 'p', privateView: () => ({ [key]: { id: calls } }) };
    resolveReadyChoices({ handle: () => ({ ok: ++calls < 3 }) }, ps);
    assert.equal(calls, 3);
  }
});

test('a paid Ready offer does not spend unavailable funds', () => prep(({ m, ps, id }) => {
  ps.pushRewardOffer('merge', { ids: [id] });
  ps.offers[0].slots[0].price = ps.funds + 1;
  m.handle = () => assert.fail('unaffordable request');
  resolveReadyChoices(m, ps);
  assert.equal(ps.offers.length, 1);
}));

test('a skill draft exposes every visible card, including at the prep limit', () =>
  prep(({ m, ps, observe, ctx }) => {
    ps.bandId = 'band_kazimier';
    syncCommand(ps);
    assert(openSkillChangeDraft(ps, 'skill_change_1'));
    assert(openSkillChangeDraft(ps, 'skill_change_2'));
    const pid = ps.playerId;
    ctx.idBuckets = new Map();
    let previous;
    for (const count of [3, 2]) {
      const draft = ps.privateView().commandDraft;
      assert.equal(draft.cards.length, count);
      if (count === 2) ctx.prepStepsBySeat.set(pid, 28);
      const rng = m.rngMeta.state();
      const obs = observe();
      assert.deepEqual(observe().binBuf, obs.binBuf);
      assert.deepEqual(m.rngMeta.state(), rng);
      assert.equal(obs.primaryMask[READY], 0);
      assert.equal(obs.primaryMask[USE_COMMAND], 0);
      const map = intent => mapBotIntentToTacticalTuple(pid, 'prep', intent, obs.meta);
      assert.equal(obs.optionActions.length, count);
      if (previous) assert.equal(map(previous), null);
      for (const [idx, card] of draft.cards.entries()) {
        const intent = { t: 'g.commandChoice', choiceId: draft.id, idx };
        assert.deepEqual(obs.optionActions[idx].intent, intent);
        assert.deepEqual(map(intent), [PICK_OPTION_BASE + idx, 0, 0]);
        assert.equal(map({ ...intent, choiceId: draft.choiceId }), null);
        assert(ctx.idBuckets.has(card.effectId));
      }
      const idx = count - 1;
      previous = obs.optionActions[0].intent;
      assert(m.handle(pid, obs.optionActions[idx].intent).ok);
      assert.equal(ps.command.currentEffectId, draft.cards[idx].effectId);
    }
    assert.equal(ps.privateView().commandDraft, null);
    assert.equal(observe().primaryMask[READY], 1);
  }));

test('skill and reward options can coexist without taking each other’s slots', () =>
  prep(({ m, ps, id, observe }) => {
    ps.bandId = 'band_kazimier';
    syncCommand(ps);
    ps.pushRewardOffer('merge', { ids: [id] });
    assert(openSkillChangeDraft(ps, 'skill_change_1'));
    const obs = observe();
    assert.equal(obs.optionActions[3].intent.t, 'g.reward');
    assert.equal(obs.primaryMask[PICK_OPTION_BASE + 3], 1);
    assert(m.handle(ps.playerId, obs.optionActions[1].intent).ok);
    assert.equal(observe().optionActions[0].intent.t, 'g.reward');
  }));

test('each visible draft appears once even if the host also sends stale or duplicate intents', () => {
  const draft = { id: 'd1', cards: [{ effectId: 'a' }, { effectId: 'b' }] };
  const own = { commandDraft: draft, personalChoice: { cards: [{ effectId: 'c' }] } };
  const actions = [
    { intent: { t: 'g.commandChoice', idx: 0, choiceId: 'old' } },
    { intent: { t: 'g.commandChoice', idx: 0, choiceId: 'd1' } },
    { intent: { t: 'g.choice', idx: 0 } },
    { intent: { t: 'g.reward', idx: 0 } },
  ];
  assert.equal(withCommandDraft(actions, null), actions);
  const options = buildOptionIntents('prep', withCommandDraft(actions, draft), 64);
  assert.deepEqual(options.map(a => optionCard('prep', {}, own, a.intent)?.effectId),
    ['a', 'b', 'c', undefined]);
  assert.equal(actions[0].intent.choiceId, 'old');
  assert.deepEqual(options.slice(0, 2).map(a => a.intent.choiceId), ['d1', 'd1']);
});

test('historical replay keeps the previous masks only for the marked match', () =>
  prep(({ m, ps, observe }) => {
    ps.bandId = 'band_kazimier';
    syncCommand(ps);
    assert(openSkillChangeDraft(ps, 'skill_change_1'));
    const flag = Symbol.for('ash.arena.legacyDrafts');
    m[flag] = true;
    assert.equal(observe().optionActions.length, 0);
    delete m[flag];
    assert.equal(observe().optionActions.length, 3);
  }));

test('command viability uses roster eligibility without reading stock or live RNG', () =>
  prep(({ m, ps, observe }) => {
    ps.bandId = 'band_kazimier';
    syncCommand(ps);
    ps.funds = 20;
    const rng = () => ['rngSetup','rngShop','rngWaves','rngDraft','rngBots','rngMeta']
      .map(name => m[name].state());
    const previous = rng();
    const original = ps.useCommand;
    const roll = m.pool.roll.bind(m.pool);
    m.pool.roll = (source, opts) => {
      assert.equal(opts.ignoreCounts, true);
      return roll(source, opts);
    };
    // A legal public pool with no tier-one candidate for this command.
    const pool = m.pool.entries;
    m.pool.entries = new Map([...pool].filter(([, row]) => row.tier > 1));
    ps.shop.level = 1;
    assert.equal(observe().primaryMask[USE_COMMAND], 0);
    m.pool.entries = pool;
    ps.shop.level = 6;
    const obs = observe();
    assert.equal(obs.primaryMask[USE_COMMAND], 1);
    assert.deepEqual(rng(), previous);
    assert.equal(ps.useCommand, original);
    m.pool.roll = roll;
    assert(ps.useCommand(obs.commandIntent.effectId, obs.commandIntent.target).ok);
  }));
