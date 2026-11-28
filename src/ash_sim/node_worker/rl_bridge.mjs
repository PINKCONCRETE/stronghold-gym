#!/usr/bin/env node
// Headless Node.js NDJSON IPC bridge driving Stronghold-Protocol's deterministic engine
// (server/sim/ + server/match/) directly for Python Gymnasium/PettingZoo RL workers.
//
// License: GNU GPL-3.0-or-later (derived integration over sganggs/Stronghold-Protocol).

import readline from 'node:readline';
import path from 'node:path';
import { fileURLToPath, pathToFileURL } from 'node:url';

const HERE = path.dirname(fileURLToPath(import.meta.url));
const REPO_ROOT = path.resolve(HERE, '..', '..', '..');
const SP_ROOT = path.join(REPO_ROOT, 'third_party', 'stronghold-protocol');

const modUrl = (rel) => pathToFileURL(path.join(SP_ROOT, rel)).href;

const { Match } = await import(modUrl('server/match/Match.js'));
const { VirtualScheduler } = await import(modUrl('server/match/scheduler.js'));
const { getVersionData } = await import(modUrl('server/data.js'));
const { aiDigest } = await import(modUrl('server/match/aiDigest.js'));
const { officialModeId } = await import(modUrl('shared/versions.js'));
const { PHASE } = await import(modUrl('shared/constants.js'));

const DIR_MAP = { UP: 'up', DOWN: 'down', LEFT: 'left', RIGHT: 'right' };

const DIFF_MAP = {
  standard: 'FUNNY',
  hazard: 'NORMAL',
  extreme: 'HARD',
  ultimate: 'ABYSS',
};

const SILENT_LOG = { info() {}, debug() {}, warn() {}, error() {} };

let match = null;
let summary = null;
let controlledId = 'p_0';
let lastRound = 1;
let lastLp = 28;
let lastDigest = null;
let currentModeCfg = null;
let stepInPrep = 0;
const MAX_PREP_STEPS_PER_ROUND = 40;

function mapPhase(m, kind) {
  if (summary) return 'match_end';
  if (kind === 'band' || m.phase === PHASE.BAND_DRAFT) return 'strategy_select';
  if (kind === 'card' || m.phase === PHASE.SP_DRAFT) return 'adaptation_draft';
  if (m.phase === PHASE.PREP) return 'prep';
  if (m.phase === PHASE.UNITE) return 'coop_defense';
  if (m.phase === PHASE.COMBAT || m.phase === PHASE.FINAL_ASSAULT) return 'combat';
  if (m.phase === PHASE.SETTLE || m.phase === PHASE.RESULT) return 'round_result';
  return 'unknown';
}

function decisionKind(m, ps) {
  if (!m || !ps || summary) return null;
  if (m.phase === PHASE.BAND_DRAFT && m.draftTurn() === ps.playerId) return 'band';
  if (m.phase === PHASE.SP_DRAFT && m.spTurn() === ps.playerId) return 'card';
  if (m.phase === PHASE.PREP && ps.alive && !ps.ready) return 'prep';
  return null;
}

function advanceUntilDecision(maxVirtualSteps = 500000) {
  if (!match) return null;
  const p0 = match.players.get(controlledId);
  for (let i = 0; i < maxVirtualSteps; i++) {
    if (summary || !p0 || !p0.alive) return null;

    if (match.phase === PHASE.INFO_CHECK && !p0.infoReady) {
      if (match.bondChoice?.picked === null) {
        match.handle(controlledId, {
          t: 'g.bondGroup',
          idx: 0,
          setupRevision: match.setupRevision,
        });
      }
      match.handle(controlledId, {
        t: 'g.infoReady',
        setupRevision: match.setupRevision,
      });
    } else if (match.phase === PHASE.CUSTOM_CHECK && p0.diyBring == null) {
      if (typeof match._diyChoice === 'function') {
        match.handle(controlledId, { t: 'g.diyBring', slots: match._diyChoice(p0) });
      }
    }

    const kind = decisionKind(match, p0);
    if (kind) {
      if (kind === 'prep' && match.round !== lastRound) {
        stepInPrep = 0;
      }
      return kind;
    }

    if (!match.sched.runNext()) break;
  }
  return null;
}

function buildMaskAndDigest(kind) {
  const p0 = match.players.get(controlledId);
  const pub = match.publicView();
  const own = p0.privateView();
  const digest = kind ? aiDigest(match, p0, kind, pub, own) : null;
  lastDigest = digest;

  const actions = digest?.actions || [];
  const hasType = (t) => actions.some((a) => a.intent?.t === t);

  const mask = {
    noop: true,
    refresh_shop: kind === 'prep' && hasType('g.refresh') && stepInPrep < MAX_PREP_STEPS_PER_ROUND,
    upgrade_shop: kind === 'prep' && hasType('g.levelUp') && stepInPrep < MAX_PREP_STEPS_PER_ROUND,
    toggle_freeze: kind === 'prep' && hasType('g.freeze') && stepInPrep < MAX_PREP_STEPS_PER_ROUND,
    buy_slot: kind === 'prep' && hasType('g.buy') && stepInPrep < MAX_PREP_STEPS_PER_ROUND,
    sell_unit: kind === 'prep' && hasType('g.sell') && stepInPrep < MAX_PREP_STEPS_PER_ROUND,
    equip_item: kind === 'prep' && hasType('g.equip') && stepInPrep < MAX_PREP_STEPS_PER_ROUND,
    deploy_unit:
      kind === 'prep' &&
      actions.some((a) => a.intent?.t === 'g.move' && a.intent?.to?.area === 'board') &&
      stepInPrep < MAX_PREP_STEPS_PER_ROUND,
    retreat_unit:
      kind === 'prep' &&
      actions.some((a) => a.intent?.t === 'g.move' && a.intent?.to?.area === 'hand') &&
      stepInPrep < MAX_PREP_STEPS_PER_ROUND,
    pick_adaptation:
      (kind === 'band' && hasType('g.band')) ||
      (kind === 'card' && hasType('g.choice')) ||
      (kind === 'prep' && (hasType('g.reward') || hasType('g.choice') || hasType('g.offer'))),
    start_battle: kind === 'prep' && (own.canReady || hasType('g.ready')),
  };

  // Ensure at least one progressing action is legal if prep is gated by reward/personalChoice
  if (kind === 'prep' && !mask.start_battle && !mask.pick_adaptation) {
    mask.start_battle = true;
  }

  const shopSlots = (own.shop?.slots || []).slice(0, 5).map((s, idx) => ({
    slot_index: idx,
    entity_id: s?.id ?? null,
    is_equipment: s?.kind === 'item',
    cost: Math.max(0, Number(s?.price || 0)),
    is_frozen: Boolean(s?.frozen),
    is_sold: !s || Boolean(s?.sold),
  }));

  const toOp = (p, deployed) => ({
    instance_id: String(p.uid),
    operator_id: String(p.id),
    tier: Math.max(1, Math.min(6, Number(match.gd.tierOf(p.id) || 1))),
    is_deployed: deployed,
    tile_x: deployed && Number.isInteger(p.col) ? p.col : null,
    tile_y: deployed && Number.isInteger(p.row) ? p.row : null,
    direction: deployed && p.dir ? DIR_MAP[String(p.dir).toUpperCase()] || 'right' : null,
    equipment_ids: (p.items || []).slice(0, 2).map((it) => String(it.id)),
  });

  const benchUnits = (own.hand || [])
    .filter((p) => p && p.kind === 'chess')
    .map((p) => toOp(p, false));
  const boardUnits = (own.board || [])
    .filter((p) => p && p.kind === 'chess')
    .map((p) => toOp(p, true));

  const itemInventory = [
    ...(own.hand || []).filter((p) => p && p.kind === 'item'),
    ...(own.temp || []).filter((p) => p && p.kind === 'item'),
  ].map((p) => String(p.id));

  const activeBonds = {};
  for (const b of own.bonds || []) {
    if (b && b.bondId) activeBonds[String(b.bondId)] = Number(b.count || 0);
  }

  const teammates = (pub.players || [])
    .filter((pl) => pl.playerId !== controlledId)
    .map((pl) => ({
      seat_index: Number(pl.seat || 0),
      hp: Math.max(0, Number(pl.lp || 0)),
      primary_bond: pl.bonds?.[0]?.bondId ? String(pl.bonds[0].bondId) : null,
      is_eliminated: !pl.alive,
    }));

  const teamHpTotal = (pub.players || [])
    .filter((pl) => pl.alive)
    .reduce((acc, pl) => acc + Math.max(0, Number(pl.lp || 0)), 0);

  const adaptationChoices =
    kind === 'card'
      ? (pub.sp?.cards || []).map((c) => String(c.id || c.name || c.idx))
      : kind === 'band'
        ? actions.filter((a) => a.intent?.t === 'g.band').map((a) => String(a.intent.bandId))
        : [];

  const roundIndex = Math.max(1, Number(pub.round || 1));
  const bossRound = Number(match.gd.bossRound || 14);

  const state = {
    round_index: roundIndex,
    regulation_level: Number(currentModeCfg?.regulation_level ?? 20),
    is_ultimate: String(currentModeCfg?.difficulty || 'ultimate') === 'ultimate',
    is_alliance: String(currentModeCfg?.match_format || 'alliance') === 'alliance',
    phase: mapPhase(match, kind),
    is_boss_round: roundIndex >= bossRound,
    gold: Math.max(0, Number(own.funds || 0)),
    shop_level: Math.max(1, Math.min(6, Number(own.shop?.level || 1))),
    upgrade_cost: Math.max(0, Number(own.shop?.upgradePrice || 0)),
    hp: Math.max(0, Number(own.lp || 0)),
    shield: 0,
    team_hp_total: teamHpTotal,
    deploy_limit: Math.max(1, Number(own.deployCap || 1)),
    remaining_seconds: Number(currentModeCfg?.prep_seconds ?? 70.0),
    shop_slots: shopSlots,
    bench_units: benchUnits,
    board_units: boardUnits,
    item_inventory: itemInventory,
    active_bonds: activeBonds,
    adaptation_choices: adaptationChoices,
    teammates,
  };

  return { state, mask, actionsCount: actions.length };
}

function executeAction(action) {
  const kind = decisionKind(match, match.players.get(controlledId));
  if (!kind) return { ok: false, reason: 'no_decision_pending' };

  const actions = lastDigest?.actions || [];
  const k = action.kind;
  let intent = null;

  if (k === 'pick_adaptation') {
    const preferred =
      actions.find((a) => a.intent?.t === 'g.band') ||
      actions.find((a) => a.intent?.t === 'g.choice') ||
      actions.find((a) => a.intent?.t === 'g.reward') ||
      actions.find((a) => a.intent?.t === 'g.offer');
    intent = preferred?.intent ?? null;
  } else if (k === 'buy_slot') {
    const wanted = action.slot_index;
    const matchSlot =
      wanted != null
        ? actions.find((a) => a.intent?.t === 'g.buy' && a.intent.slot === wanted)
        : actions.find((a) => a.intent?.t === 'g.buy');
    intent = matchSlot?.intent ?? null;
  } else if (k === 'refresh_shop') {
    intent = { t: 'g.refresh' };
  } else if (k === 'upgrade_shop') {
    intent = { t: 'g.levelUp' };
  } else if (k === 'toggle_freeze') {
    intent = { t: 'g.freeze' };
  } else if (k === 'sell_unit') {
    intent = actions.find((a) => a.intent?.t === 'g.sell')?.intent ?? null;
  } else if (k === 'equip_item') {
    intent = actions.find((a) => a.intent?.t === 'g.equip')?.intent ?? null;
  } else if (k === 'deploy_unit') {
    intent =
      actions.find((a) => a.intent?.t === 'g.move' && a.intent?.to?.area === 'board')?.intent ??
      null;
  } else if (k === 'retreat_unit') {
    intent =
      actions.find((a) => a.intent?.t === 'g.move' && a.intent?.to?.area === 'hand')?.intent ??
      null;
  } else if (k === 'start_battle') {
    // Auto-clear any blocking personalChoice / rewardOffer before pressing ready
    const p0 = match.players.get(controlledId);
    let guard = 0;
    while (guard++ < 8 && !p0.ready) {
      const own = p0.privateView();
      if (own.personalChoice) {
        match.handle(controlledId, {
          t: 'g.choice',
          idx: 0,
          choiceId: own.personalChoice.id,
        });
      } else if (own.shop?.rewardOffer?.slots?.some((s) => s && !s.sold)) {
        const idx = own.shop.rewardOffer.slots.findIndex((s) => s && !s.sold);
        match.handle(controlledId, { t: 'g.reward', idx });
      } else {
        break;
      }
    }
    intent = { t: 'g.ready', ready: true };
  } else if (k === 'noop') {
    if (kind === 'band') {
      intent = actions.find((a) => a.intent?.t === 'g.band')?.intent ?? null;
    } else if (kind === 'card') {
      intent = actions.find((a) => a.intent?.t === 'g.choice')?.intent ?? null;
    }
  }

  if (kind === 'prep') stepInPrep += 1;
  if (!intent) return { ok: true, noop: true };
  return match.handle(controlledId, intent);
}

function handleReset(msg) {
  if (match) {
    match.dispose();
    match = null;
  }
  summary = null;
  lastDigest = null;
  stepInPrep = 0;

  currentModeCfg = msg.mode || {};
  const gameVersion = currentModeCfg.game_version || 'act3autochess@V3_1';
  const isAlliance = String(currentModeCfg.match_format || 'alliance') === 'alliance';
  const roomMode = isAlliance ? 'coop' : 'solo';
  const difficulty = DIFF_MAP[String(currentModeCfg.difficulty || 'ultimate')] || 'ABYSS';
  const numSeats = isAlliance ? Math.max(1, Math.min(4, Number(currentModeCfg.num_seats || 4))) : 1;
  const seed = Number.isInteger(msg.seed) ? msg.seed : 1;

  const data = getVersionData(gameVersion, { log: SILENT_LOG });
  const resolvedModeId =
    currentModeCfg.mode_id || officialModeId(data.config, roomMode, difficulty);

  const seats = [{ seat: 0, playerId: 'p_0', name: 'RL-0', isBot: false, connected: true }];
  for (let i = 1; i < numSeats; i++) {
    seats.push({
      seat: i,
      playerId: `ai_${i}`,
      name: `AI-${i + 1}`,
      isBot: true,
      connected: true,
    });
  }

  match = new Match({
    roomCode: 'RL',
    mode: roomMode,
    difficulty,
    modeId: resolvedModeId,
    version: gameVersion,
    seats,
    seed,
    data,
    log: SILENT_LOG,
    scheduler: new VirtualScheduler(),
    clientCombat: false,
    battleContent: 'full',
    botRehearsal: 0,
    botStrategy: 'legacy',
    send: () => true,
    broadcast: () => {},
    onEnd: (s) => {
      summary = s;
    },
  });

  match.start();
  const kind = advanceUntilDecision();
  const p0 = match.players.get(controlledId);
  lastRound = Math.max(1, Number(match.round || 1));
  lastLp = Math.max(0, Number(p0?.lp || 0));

  const { state, mask, actionsCount } = buildMaskAndDigest(kind);
  return {
    state,
    action_mask: mask,
    info: {
      game_version: gameVersion,
      mode_id: resolvedModeId,
      stage_id: match.stageId,
      boss_id: match.bossId,
      decision_kind: kind,
      legal_intents_count: actionsCount,
    },
  };
}

function handleStep(msg) {
  if (!match) throw new Error('Match not initialized; call reset first.');
  const execRes = executeAction(msg.action || { kind: 'noop' });
  const kind = advanceUntilDecision();
  const p0 = match.players.get(controlledId);
  const nowRound = Math.max(1, Number(match.round || 1));
  const nowLp = Math.max(0, Number(p0?.lp || 0));

  let reward = 0.0;
  if (nowRound > lastRound) {
    reward += 0.1 * (nowRound - lastRound);
  }
  if (nowLp < lastLp) {
    reward -= 0.02 * (lastLp - nowLp);
  }

  const terminated = Boolean(summary) || !p0?.alive || kind === null;
  if (terminated) {
    if (summary?.victory) reward += 1.0;
    else if (!p0?.alive) reward -= 1.0;
  }

  lastRound = nowRound;
  lastLp = nowLp;

  const { state, mask, actionsCount } = buildMaskAndDigest(terminated ? null : kind);
  return {
    state,
    reward,
    terminated,
    action_mask: mask,
    info: {
      exec_ok: Boolean(execRes?.ok),
      exec_error: execRes?.error ?? null,
      decision_kind: kind,
      legal_intents_count: actionsCount,
      victory: summary ? Boolean(summary.victory) : null,
      rounds_passed: summary ? Number(summary.roundsPassed || 0) : nowRound - 1,
      match_errors: match.errorCount,
      sim_errors: match.simErrors,
    },
  };
}

const rl = readline.createInterface({ input: process.stdin, crlfDelay: Infinity });
rl.on('line', (line) => {
  if (!line.trim()) return;
  try {
    const req = JSON.parse(line);
    if (req.cmd === 'close') {
      if (match) match.dispose();
      process.stdout.write(`${JSON.stringify({ ok: true })}\n`);
      process.exit(0);
    }
    const resp = req.cmd === 'reset' ? handleReset(req) : handleStep(req);
    process.stdout.write(`${JSON.stringify(resp)}\n`);
  } catch (err) {
    process.stdout.write(
      `${JSON.stringify({ error: String(err?.message || err), stack: String(err?.stack || '') })}\n`
    );
  }
});
