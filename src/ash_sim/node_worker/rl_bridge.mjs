#!/usr/bin/env node
// Headless Node.js NDJSON IPC bridge (v2) driving Stronghold-Protocol's deterministic engine
// (server/sim/ + server/match/) directly for Python Gymnasium & PettingZoo RL workers.
//
// Features:
//   - Supports both legacy 11-action compatibility mode and rich 44-action entity mode
//   - Zero-intrusion PhaseTickBattle subclass: 30 FPS normal/unite + configurable 20 FPS Boss/Hidden
//   - Regulation commands (g.command), 4 spatial layout variants, explicit slot buy/sell/deploy
//   - Multi-seat control (1..4 seats for PettingZoo Alliance MARL) alongside built-in AI teammates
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
const { Battle } = await import(modUrl('server/sim/Battle.js'));
const {
  arrange,
  botUseCommand,
  equipItems,
  LAYOUT_PARAMS,
  planLayout,
  REHEARSAL_VARIANTS,
} = await import(modUrl('server/match/bot.js'));
const { commandSkill, commandView } = await import(modUrl('server/match/bandCommands.js'));
const { officialModeId } = await import(modUrl('shared/versions.js'));
const { PHASE } = await import(modUrl('shared/constants.js'));

const DIR_MAP = { UP: 'up', DOWN: 'down', LEFT: 'left', RIGHT: 'right' };
const DIFF_MAP = {
  standard: 'FUNNY',
  hazard: 'NORMAL',
  extreme: 'HARD',
  ultimate: 'ABYSS',
};
const PROF_INDEX = {
  PIONEER: 1,
  WARRIOR: 2,
  TANK: 3,
  SNIPER: 4,
  CASTER: 5,
  MEDIC: 6,
  SUPPORT: 7,
  SPECIAL: 8,
};

const SILENT_LOG = { info() {}, debug() {}, warn() {}, error() {} };
const MAX_PREP_STEPS_PER_ROUND = 36;
const NUM_RICH_ACTIONS = 44;

// Four deterministic spatial layout presets: balanced, front-hold, kill-zone, boss-burst
const LAYOUT_PRESETS = [
  LAYOUT_PARAMS,
  REHEARSAL_VARIANTS?.[1] || { ...LAYOUT_PARAMS, hold: 8, secondHold: 2 },
  REHEARSAL_VARIANTS?.[2] || { ...LAYOUT_PARAMS, kill: 4, hold: 2 },
  REHEARSAL_VARIANTS?.[3] || { ...LAYOUT_PARAMS, kill: 6, healHold: 2 },
];

let match = null;
let summary = null;
let controlledIds = ['p_0'];
let activePlayerId = 'p_0';
let lastRoundBySeat = new Map();
let lastLpBySeat = new Map();
let prepStepsBySeat = new Map();
let lastDigestBySeat = new Map();
let commandBlockedStateBySeat = new Map();
let equipBlockedStateBySeat = new Map();
let includeViz = false;
let recordBattleFrames = false;
let battleFrameStride = 3;
let recordedBattlesBuffer = [];
let currentModeCfg = null;
let battleTickLog = [];

const VALID_BUILTIN_STRATEGIES = ['legacy', 'ioleta', 'adaptive', 'ioleta-adaptive'];

function resolveTeammateStrategySeats(modeCfg, seed, numSeats, controlledSet) {
  const raw = Array.isArray(modeCfg?.teammate_strategies) && modeCfg.teammate_strategies.length
    ? modeCfg.teammate_strategies.map((s) => String(s).trim().toLowerCase()).filter(Boolean)
    : ['legacy'];
  const seatMap = {};
  let aiIdx = 0;
  for (let s = 0; s < numSeats; s++) {
    if (controlledSet.has(s)) continue;
    let chosen = raw[aiIdx % raw.length];
    if (chosen === 'mixed') {
      const poolIdx = Math.abs((seed * 3 + aiIdx) | 0) % VALID_BUILTIN_STRATEGIES.length;
      chosen = VALID_BUILTIN_STRATEGIES[poolIdx];
    }
    if (!VALID_BUILTIN_STRATEGIES.includes(chosen)) {
      chosen = 'legacy';
    }
    seatMap[String(s)] = chosen;
    aiIdx += 1;
  }
  return seatMap;
}

function serializeGridForBattle(battle) {
  const { r0, r1, c0, c1 } = battle.rect;
  const tiles = [];
  for (let r = r0; r <= r1; r++) {
    for (let c = c0; c <= c1; c++) {
      const t = battle.grid.tile(r, c);
      const obs = battle.grid.obstacle[r * battle.grid.cols + c] || 0;
      tiles.push([
        r,
        c,
        t.height === 'HIGH' ? 1 : 0,
        t.build || 'NONE',
        t.pass || 'NONE',
        t.special || t.terrain || '',
        obs,
      ]);
    }
  }
  return tiles;
}

function serializeUnitRosterEntry(u) {
  const d = u.def || {};
  return {
    id: u.id,
    side: u.side,
    kind: u.kind,
    ownerId: u.ownerId ?? null,
    defId: String(u.defId || ''),
    name: String(u.name || u.defId || ''),
    tier: Number(d.tier ?? (d.rank === 'BOSS' ? 3 : d.rank === 'ELITE' ? 2 : 1)),
    golden: Boolean(d.golden),
    prof: String(d.profession || ''),
    dir: String(u.dir || 'RIGHT'),
    motion: u.motion === 'FLY' ? 'FLY' : 'WALK',
    boss: Boolean(u.isBoss),
    maxHp: Math.max(1, Math.round(Number(u.s?.maxHp || d.stats?.maxHp || 1))),
    atk: Math.round(Number(u.s?.atk || d.stats?.atk || 0)),
    def: Math.round(Number(u.s?.def || d.stats?.def || 0)),
    res: Math.round(Number(u.s?.res || d.stats?.res || 0)),
    block: Number(u.s?.blockCnt || d.stats?.blockCnt || 0),
    interval: Number(u.s?.interval ? Math.round(u.s.interval * 100) / 100 : 1.0),
    rangeGrid: Array.isArray(d.rangeGrid) ? d.rangeGrid : null,
  };
}

function compactBattleEvent(ev) {
  if (!Array.isArray(ev) || !ev.length) return null;
  const tag = ev[0];
  if (tag === 'atk') return ['atk', ev[1], ev[2], String(ev[3] || 'none')];
  if (tag === 'dmg') return ['dmg', ev[1], Math.round(Number(ev[2] || 0)), String(ev[3] || 'phys')];
  if (tag === 'heal') return ['heal', ev[1], Math.round(Number(ev[2] || 0))];
  if (tag === 'skill') return ['skill', ev[1], ev[2] ? 1 : 0];
  if (tag === 'die') return ['die', ev[1], String(ev[2] || 'killed')];
  if (tag === 'leak') return ['leak', ev[1]];
  if (tag === 'deploy') return ['deploy', ev[1]];
  if (tag === 'fx') return ['fx', String(ev[1] || ''), Number(ev[2] || 0), Number(ev[3] || 0)];
  return null;
}

function createPhaseTickBattleClass(tickCfg, captureCfg) {
  const normalFps = Math.max(10, Math.min(60, Number(tickCfg?.normal_fps ?? 30)));
  const bossFps = Math.max(10, Math.min(60, Number(tickCfg?.boss_fps ?? 20)));
  const enableJitter = Boolean(tickCfg?.enable_boss_frame_drop_jitter);
  const jitterMin = Math.max(5, Math.min(bossFps, Number(tickCfg?.jitter_min_fps ?? 15)));
  const shouldCapture = Boolean(captureCfg?.enabled);
  const stride = Math.max(1, Math.min(15, Number(captureCfg?.stride ?? 3)));
  const watchIds = new Set(captureCfg?.watchIds || []);

  return class PhaseTickBattle extends Battle {
    constructor(opts = {}) {
      super(opts);
      const isBoss = this.kind === 'boss' || this.kind === 'hidden';
      let effectiveFps = isBoss ? bossFps : normalFps;
      if (isBoss && enableJitter && this.rng) {
        const span = Math.max(1, bossFps - jitterMin + 1);
        effectiveFps = jitterMin + Math.floor(this.rng() * span);
      }
      this.dt = 1 / effectiveFps;
      this.effectiveFps = effectiveFps;
      battleTickLog.push({
        round: this.round,
        kind: this.kind,
        fps: effectiveFps,
      });

      this._rec = null;
      this._recPendingEvents = [];
      this._recSeenUnits = new Set();
      this._recFinalized = false;
      const involvesWatched =
        shouldCapture &&
        this.players.some((p) => watchIds.has(p.playerId));
      if (involvesWatched) {
        this._rec = {
          round: Number(this.round || 0),
          kind: String(this.kind || 'normal'),
          stageId: String(this.stageId || ''),
          fps: effectiveFps,
          stride,
          rect: { ...this.rect },
          players: this.players.map((p) => p.playerId),
          tiles: [],
          routes: (this.routes || []).map((rt) => ({
            motion: rt.motion || 'WALK',
            start: rt.start || null,
            end: rt.end || null,
            checkpoints: Array.isArray(rt.checkpoints) ? rt.checkpoints : [],
          })),
          roster: {},
          frames: [],
          outcome: null,
        };
      }
    }

    _syncRecRoster() {
      if (!this._rec) return;
      for (const u of this.units) {
        if (!this._recSeenUnits.has(u.id)) {
          this._recSeenUnits.add(u.id);
          this._rec.roster[String(u.id)] = serializeUnitRosterEntry(u);
        }
      }
    }

    _captureRecFrame() {
      if (!this._rec) return;
      this._syncRecRoster();
      const snap = this.snapshot();
      const frame = {
        t: snap.t,
        dp: snap.dp,
        k: snap.killed,
        tot: snap.total,
        u: snap.units,
      };
      if (snap.boss) frame.boss = snap.boss;
      if (snap.down) frame.down = snap.down;
      if (this._recPendingEvents.length) {
        frame.ev = this._recPendingEvents;
        this._recPendingEvents = [];
      }
      this._rec.frames.push(frame);
    }

    _ev(tuple) {
      super._ev(tuple);
      if (this._rec) {
        const c = compactBattleEvent(tuple);
        if (c) this._recPendingEvents.push(c);
      }
    }

    start() {
      super.start();
      if (this._rec) {
        this._rec.tiles = serializeGridForBattle(this);
        this._captureRecFrame();
      }
    }

    _finalizeRec() {
      if (!this._rec || this._recFinalized) return;
      this._recFinalized = true;
      const res = this.result();
      this._rec.outcome = {
        duration: Math.round(Number(res?.time || this.time) * 100) / 100,
        reason: String(res?.reason || this.reason || ''),
        killed: Number(res?.killed || this.killed),
        total: Number(res?.total || this.total),
        leaked: Number(this.leakedCount || 0),
      };
      recordedBattlesBuffer.push(this._rec);
    }

    step() {
      super.step();
      if (!this._rec) return;
      if (this.finished || this.tickCount % stride === 0) {
        this._captureRecFrame();
      }
      if (this.finished) {
        this._finalizeRec();
      }
    }

    forceEnd(reason) {
      super.forceEnd(reason);
      if (this._rec && this.finished && !this._recFinalized) {
        this._captureRecFrame();
        this._finalizeRec();
      }
    }
  };
}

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
  if (!m || !ps || summary || !ps.alive) return null;
  if (m.phase === PHASE.BAND_DRAFT && m.draftTurn() === ps.playerId) return 'band';
  if (m.phase === PHASE.SP_DRAFT && m.spTurn() === ps.playerId) return 'card';
  if (m.phase === PHASE.PREP && ps.alive && !ps.ready) return 'prep';
  return null;
}

function advanceUntilDecision(maxVirtualSteps = 600000) {
  if (!match) return null;
  for (let i = 0; i < maxVirtualSteps; i++) {
    if (summary) return null;

    // Auto-handle boilerplate setup confirmations for every controlled seat
    for (const pid of controlledIds) {
      const ps = match.players.get(pid);
      if (!ps || !ps.alive) continue;
      if (match.phase === PHASE.INFO_CHECK && !ps.infoReady) {
        if (match.bondChoice?.picked === null) {
          match.handle(pid, {
            t: 'g.bondGroup',
            idx: 0,
            setupRevision: match.setupRevision,
          });
        }
        match.handle(pid, { t: 'g.infoReady', setupRevision: match.setupRevision });
      } else if (match.phase === PHASE.CUSTOM_CHECK && ps.diyBring == null) {
        if (typeof match._diyChoice === 'function') {
          match.handle(pid, { t: 'g.diyBring', slots: match._diyChoice(ps) });
        }
      }
    }

    // Return the first controlled seat that has a pending decision
    for (const pid of controlledIds) {
      const ps = match.players.get(pid);
      const kind = decisionKind(match, ps);
      if (kind) {
        activePlayerId = pid;
        const prevRound = lastRoundBySeat.get(pid) ?? 1;
        if (kind === 'prep' && match.round !== prevRound) {
          prepStepsBySeat.set(pid, 0);
        }
        return { playerId: pid, kind };
      }
    }

    if (controlledIds.every((pid) => !match.players.get(pid)?.alive)) {
      return null;
    }

    if (!match.sched.runNext()) break;
  }
  return null;
}

function hashId(str) {
  let h = 2166136261;
  const s = String(str || '');
  for (let i = 0; i < s.length; i++) {
    h ^= s.charCodeAt(i);
    h = Math.imul(h, 16777619);
  }
  return ((h >>> 0) % 1000) / 1000.0;
}

function buildOptionIntents(kind, actions) {
  if (kind === 'band') {
    return actions.filter((a) => a.intent?.t === 'g.band').slice(0, 6);
  }
  if (kind === 'card') {
    return actions.filter((a) => a.intent?.t === 'g.choice').slice(0, 6);
  }
  const choices = actions.filter(
    (a) =>
      a.intent?.t === 'g.reward' || a.intent?.t === 'g.choice' || a.intent?.t === 'g.offer'
  );
  return choices.slice(0, 6);
}

function seatStateKey(ps) {
  const handCount = (ps?.hand || []).filter(Boolean).length;
  const tempCount = (ps?.temp || []).filter(Boolean).length;
  return `${match?.round || 0}:${ps?.funds || 0}:${ps?.board?.size || 0}:${handCount}:${tempCount}`;
}

function canUseRegulationCommand(ps) {
  try {
    if (!ps?.command || match.phase !== PHASE.PREP) return false;
    if (commandBlockedStateBySeat.get(ps.playerId) === seatStateKey(ps)) return false;
    const skill = commandSkill(ps);
    const view = commandView(ps);
    if (!skill || !view?.usable || !view.targets?.length) return false;
    return true;
  } catch {
    return false;
  }
}

function applyLayoutVariant(m, ps, variantIdx) {
  try {
    if (variantIdx === 0) {
      arrange(m, ps);
      return { ok: true };
    }
    const preset = LAYOUT_PRESETS[variantIdx] || LAYOUT_PARAMS;
    const pieces = [...ps.allChess()];
    if (!pieces.length) return { ok: false, error: 'NO_UNITS' };
    const plan = planLayout(m, ps, pieces, preset);
    if (!plan || !plan.size) {
      arrange(m, ps);
      return { ok: true };
    }
    // Clear existing board slots into hand if room permits, then apply planned coordinates
    for (const [uid, entry] of plan.entries()) {
      const target = entry && typeof entry === 'object' ? entry : null;
      if (!target || !Number.isInteger(target.row) || !Number.isInteger(target.col)) continue;
      m.handle(ps.playerId, {
        t: 'g.move',
        uid,
        to: { area: 'board', row: target.row, col: target.col },
        dir: target.dir || 'RIGHT',
      });
    }
    return { ok: true };
  } catch {
    try {
      arrange(m, ps);
      return { ok: true };
    } catch {
      return { ok: false, error: 'LAYOUT_FAILED' };
    }
  }
}

function buildRichObservation(pid, kind) {
  const ps = match.players.get(pid);
  const pub = match.publicView();
  const own = ps.privateView();
  const digest = kind ? aiDigest(match, ps, kind, pub, own) : null;
  lastDigestBySeat.set(pid, digest);

  const actions = digest?.actions || [];
  const stepInPrep = prepStepsBySeat.get(pid) ?? 0;
  const allowPrepEdit = kind === 'prep' && stepInPrep < MAX_PREP_STEPS_PER_ROUND;
  const hasType = (t) => actions.some((a) => a.intent?.t === t);

  const optionActions = buildOptionIntents(kind, actions);
  const ownedBaseCounts = new Map();
  const ownedBondCounts = new Map();
  for (const b of own.bonds || []) {
    if (b?.bondId) ownedBondCounts.set(b.bondId, Number(b.count || 0));
  }
  for (const p of [...(own.hand || []), ...(own.board || [])].filter(Boolean)) {
    if (p.kind === 'chess') {
      const base = match.gd.baseIdOf(p.id);
      ownedBaseCounts.set(base, (ownedBaseCounts.get(base) || 0) + (match.gd.isGolden(p.id) ? 3 : 1));
    }
  }

  // ---- Legacy 11-action mask ----
  const legacyMask = {
    noop: true,
    refresh_shop: allowPrepEdit && hasType('g.refresh'),
    upgrade_shop: allowPrepEdit && hasType('g.levelUp'),
    toggle_freeze: allowPrepEdit && hasType('g.freeze'),
    buy_slot: allowPrepEdit && hasType('g.buy'),
    sell_unit: allowPrepEdit && hasType('g.sell'),
    equip_item: allowPrepEdit && hasType('g.equip'),
    deploy_unit:
      allowPrepEdit &&
      actions.some((a) => a.intent?.t === 'g.move' && a.intent?.to?.area === 'board'),
    retreat_unit:
      allowPrepEdit &&
      actions.some((a) => a.intent?.t === 'g.move' && a.intent?.to?.area === 'hand'),
    pick_adaptation: optionActions.length > 0,
    start_battle: kind === 'prep' && (own.canReady || hasType('g.ready')),
  };
  if (kind === 'prep' && !legacyMask.start_battle && !legacyMask.pick_adaptation) {
    legacyMask.start_battle = true;
  }

  // ---- Rich 44-action mask ----
  const richMask = new Array(NUM_RICH_ACTIONS).fill(0);
  if (allowPrepEdit) {
    for (let slot = 0; slot < 5; slot++) {
      if (actions.some((a) => a.intent?.t === 'g.buy' && a.intent.slot === slot)) {
        richMask[slot] = 1;
      }
    }
    if (hasType('g.refresh')) richMask[5] = 1;
    if (hasType('g.levelUp')) richMask[6] = 1;
    if (hasType('g.freeze')) richMask[7] = 1;

    const handPieces = (own.hand || []).slice(0, 10);
    for (let i = 0; i < handPieces.length; i++) {
      const piece = handPieces[i];
      if (!piece) continue;
      if (actions.some((a) => (a.intent?.t === 'g.sell' || a.intent?.t === 'g.destroy') && a.intent.uid === piece.uid)) {
        richMask[8 + i] = 1;
      }
    }
    const boardPieces = (own.board || []).slice(0, 8);
    for (let i = 0; i < boardPieces.length; i++) {
      const piece = boardPieces[i];
      if (!piece) continue;
      if (actions.some((a) => a.intent?.t === 'g.sell' && a.intent.uid === piece.uid)) {
        richMask[18 + i] = 1;
      }
    }
    if (canUseRegulationCommand(ps)) richMask[32] = 1;
    if (hasType('g.equip') && equipBlockedStateBySeat.get(pid) !== seatStateKey(ps)) {
      richMask[33] = 1;
    }
    if ((own.hand || []).some((p) => p?.kind === 'chess') || (own.board || []).length > 0) {
      for (let v = 0; v < 4; v++) richMask[34 + v] = 1;
    }
    for (let i = 0; i < Math.min(5, handPieces.length); i++) {
      const piece = handPieces[i];
      if (
        piece?.kind === 'chess' &&
        actions.some(
          (a) =>
            a.intent?.t === 'g.move' &&
            a.intent.uid === piece.uid &&
            a.intent?.to?.area === 'board'
        )
      ) {
        richMask[38 + i] = 1;
      }
    }
  }

  for (let i = 0; i < Math.min(6, optionActions.length); i++) {
    richMask[26 + i] = 1;
  }
  if (kind === 'prep' && (own.canReady || hasType('g.ready') || optionActions.length === 0)) {
    richMask[43] = 1;
  }
  if (!richMask.some((x) => x === 1)) {
    richMask[43] = 1;
  }

  // ---- Structured StrongholdState ----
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

  const benchUnits = (own.hand || []).filter((p) => p && p.kind === 'chess').map((p) => toOp(p, false));
  const boardUnits = (own.board || []).filter((p) => p && p.kind === 'chess').map((p) => toOp(p, true));
  const itemInventory = [
    ...(own.hand || []).filter((p) => p && p.kind === 'item'),
    ...(own.temp || []).filter((p) => p && p.kind === 'item'),
  ].map((p) => String(p.id));

  const activeBonds = {};
  let maxBondTier = 0;
  let totalLayers = 0;
  for (const b of own.bonds || []) {
    if (b?.bondId) {
      activeBonds[String(b.bondId)] = Number(b.count || 0);
      maxBondTier = Math.max(maxBondTier, Number(b.tier || 0));
      totalLayers += Number(b.layers || 0);
    }
  }

  const teammates = (pub.players || [])
    .filter((pl) => pl.playerId !== pid)
    .map((pl) => ({
      seat_index: Number(pl.seat || 0),
      hp: Math.max(0, Number(pl.lp || 0)),
      primary_bond: pl.bonds?.[0]?.bondId ? String(pl.bonds[0].bondId) : null,
      is_eliminated: !pl.alive,
    }));

  const teamHpTotal = (pub.players || [])
    .filter((pl) => pl.alive)
    .reduce((acc, pl) => acc + Math.max(0, Number(pl.lp || 0)), 0);

  const roundIndex = Math.max(1, Number(pub.round || 1));
  const bossRound = Number(match.gd.bossRound || 14);
  const isBossRound = roundIndex >= bossRound;
  const phaseName = mapPhase(match, kind);

  const state = {
    round_index: roundIndex,
    regulation_level: Number(currentModeCfg?.regulation_level ?? 20),
    is_ultimate: String(currentModeCfg?.difficulty || 'ultimate') === 'ultimate',
    is_alliance: String(currentModeCfg?.match_format || 'alliance') === 'alliance',
    phase: phaseName,
    is_boss_round: isBossRound,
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
    adaptation_choices: optionActions.map((a) => String(a.text || a.id)),
    teammates,
  };

  // ---- Fixed-shape Entity Tensors (for Entity Transformer + Masked PPO) ----
  const tickCfg = currentModeCfg?.tick_rate || {};
  const effectiveFps = isBossRound ? Number(tickCfg.boss_fps ?? 20) : Number(tickCfg.normal_fps ?? 30);
  const liveScale = typeof match.gd.enemyScale === 'function' ? match.gd.enemyScale(roundIndex) : null;
  const enemySpeedMul = Number(
    liveScale?.speedMul ??
      (state.is_ultimate && roundIndex >= Number(currentModeCfg?.ultimate_speed_scale_from_round ?? 3)
        ? Number(currentModeCfg?.ultimate_enemy_speed_multiplier ?? 1.3)
        : 1.0)
  );

  const globalVec = [
    roundIndex / 15.0,
    isBossRound ? 1.0 : 0.0,
    state.is_ultimate ? 1.0 : 0.0,
    state.is_alliance ? 1.0 : 0.0,
    phaseName === 'strategy_select' ? 1.0 : 0.0,
    phaseName === 'adaptation_draft' ? 1.0 : 0.0,
    phaseName === 'prep' ? 1.0 : 0.0,
    phaseName === 'combat' ? 1.0 : 0.0,
    phaseName === 'coop_defense' ? 1.0 : 0.0,
    phaseName === 'match_end' ? 1.0 : 0.0,
    Math.min(2.0, state.gold / 50.0),
    state.shop_level / 6.0,
    Math.min(2.0, state.upgrade_cost / 15.0),
    Number(own.shop?.refreshPrice || 1) / 5.0,
    own.shop?.frozen ? 1.0 : 0.0,
    Math.min(2.0, state.hp / 45.0),
    Math.min(2.0, teamHpTotal / 180.0),
    boardUnits.length / 8.0,
    state.deploy_limit / 8.0,
    benchUnits.length / 10.0,
    Math.min(1.0, itemInventory.length / 8.0),
    Math.min(1.0, roundIndex / Math.max(1, bossRound)),
    enemySpeedMul / 1.5,
    effectiveFps / 30.0,
    stepInPrep / MAX_PREP_STEPS_PER_ROUND,
    (state.remaining_seconds || 0) / 70.0,
    richMask[32], // can_use_command
    optionActions.length > 0 ? 1.0 : 0.0,
    own.shop?.rewardOffer ? 1.0 : 0.0,
    Math.min(1.0, Object.keys(activeBonds).length / 10.0),
    Math.min(1.0, maxBondTier / 4.0),
    Math.min(2.0, totalLayers / 100.0),
  ];

  // shop_tokens: 5 x 16
  const shopTokens = [];
  const shopMask = [];
  for (let i = 0; i < 5; i++) {
    const s = own.shop?.slots?.[i];
    if (!s || s.sold) {
      shopTokens.push(new Array(16).fill(0.0));
      shopMask.push(0);
      continue;
    }
    const rec = s.kind === 'chess' ? match.gd.chess(s.id) : match.gd.item(s.id);
    const tier = Number(match.gd.tierOf(s.id) || rec?.tier || 1);
    const price = Number(s.price || 0);
    const base = s.kind === 'chess' ? match.gd.baseIdOf(s.id) : s.id;
    const ownedCopies = ownedBaseCounts.get(base) || 0;
    const bonds = rec?.bonds || [];
    const bondHits = bonds.reduce((acc, bId) => acc + (ownedBondCounts.get(bId) || 0), 0);
    shopTokens.push([
      1.0,
      s.kind === 'item' ? 1.0 : 0.0,
      s.frozen ? 1.0 : 0.0,
      tier / 6.0,
      price / 6.0,
      price <= state.gold ? 1.0 : 0.0,
      rec?.isGolden ? 1.0 : 0.0,
      (PROF_INDEX[rec?.profession] || 0) / 8.0,
      rec?.canHitFly ? 1.0 : 0.0,
      rec?.position === 'RANGED' ? 1.0 : 0.0,
      Math.min(1.0, ownedCopies / 3.0),
      ownedCopies >= 2 ? 1.0 : 0.0, // completes merge!
      Math.min(1.0, bondHits / 8.0),
      bonds.length / 4.0,
      hashId(base),
      richMask[i],
    ]);
    shopMask.push(1);
  }

  // unit_tokens: 18 x 20 (0..9 bench, 10..17 board)
  const unitTokens = [];
  const unitMask = [];
  const encodeUnit = (p, deployed, sellActionIdx) => {
    if (!p) {
      unitTokens.push(new Array(20).fill(0.0));
      unitMask.push(0);
      return;
    }
    const isChess = p.kind === 'chess';
    const rec = isChess ? match.gd.chess(p.id) : match.gd.item(p.id);
    const stats = rec?.stats || {};
    const base = isChess ? match.gd.baseIdOf(p.id) : p.id;
    const bonds = rec?.bonds || [];
    const bondHits = bonds.reduce((acc, bId) => acc + (ownedBondCounts.get(bId) || 0), 0);
    const dir = String(p.dir || 'RIGHT').toUpperCase();
    unitTokens.push([
      1.0,
      isChess ? 1.0 : 0.0,
      deployed ? 1.0 : 0.0,
      Number(match.gd.tierOf(p.id) || 1) / 6.0,
      rec?.isGolden ? 1.0 : 0.0,
      ((p.items || []).length) / 2.0,
      deployed && Number.isInteger(p.row) ? p.row / 15.0 : 0.0,
      deployed && Number.isInteger(p.col) ? p.col / 15.0 : 0.0,
      dir === 'RIGHT' ? 1.0 : 0.0,
      dir === 'UP' ? 1.0 : 0.0,
      dir === 'DOWN' ? 1.0 : 0.0,
      dir === 'LEFT' ? 1.0 : 0.0,
      Math.min(2.0, Number(stats.maxHp || 0) / 5000.0),
      Math.min(2.0, Number(stats.atk || 0) / 1500.0),
      Math.min(2.0, Number(stats.def || 0) / 1000.0),
      Math.min(1.0, Number(stats.blockCnt || 0) / 4.0),
      rec?.canHitFly ? 1.0 : 0.0,
      Math.min(1.0, (ownedBaseCounts.get(base) || 0) / 3.0),
      Math.min(1.0, bondHits / 8.0),
      richMask[sellActionIdx] || 0,
    ]);
    unitMask.push(1);
  };

  for (let i = 0; i < 10; i++) encodeUnit(own.hand?.[i] || null, false, 8 + i);
  for (let i = 0; i < 8; i++) encodeUnit(own.board?.[i] || null, true, 18 + i);

  // choice_tokens: 6 x 12
  const choiceTokens = [];
  const choiceMask = [];
  for (let i = 0; i < 6; i++) {
    const act = optionActions[i];
    if (!act) {
      choiceTokens.push(new Array(12).fill(0.0));
      choiceMask.push(0);
      continue;
    }
    const t = act.intent?.t || '';
    const card =
      kind === 'card'
        ? pub.sp?.cards?.find((c) => c.idx === act.intent?.idx)
        : own.personalChoice?.cards?.[act.intent?.idx];
    choiceTokens.push([
      1.0,
      t === 'g.band' ? 1.0 : 0.0,
      t === 'g.choice' && kind === 'card' ? 1.0 : 0.0,
      t === 'g.reward' ? 1.0 : 0.0,
      t === 'g.choice' && kind === 'prep' ? 1.0 : 0.0,
      t === 'g.offer' ? 1.0 : 0.0,
      Number(card?.price || 0) / 10.0,
      Number(card?.tier || 1) / 6.0,
      Number(card?.killChance ?? 0.5),
      card?.kind === 'bounty' ? 1.0 : 0.0,
      hashId(act.text),
      richMask[26 + i],
    ]);
    choiceMask.push(1);
  }

  // teammate_tokens: 3 x 10
  const myBondSet = new Set(Object.keys(activeBonds));
  const teammateTokens = [];
  const teammateMask = [];
  const otherPlayers = (pub.players || []).filter((pl) => pl.playerId !== pid).slice(0, 3);
  for (let i = 0; i < 3; i++) {
    const pl = otherPlayers[i];
    if (!pl) {
      teammateTokens.push(new Array(10).fill(0.0));
      teammateMask.push(0);
      continue;
    }
    const tBonds = (pl.bonds || []).map((b) => b.bondId).filter(Boolean);
    const overlap = tBonds.filter((b) => myBondSet.has(b)).length;
    teammateTokens.push([
      1.0,
      pl.alive ? 1.0 : 0.0,
      Math.min(2.0, Number(pl.lp || 0) / 45.0),
      Number(pl.level || 1) / 6.0,
      Number(pl.deployCount || 0) / 8.0,
      Math.min(1.0, tBonds.length / 6.0),
      Math.min(1.0, overlap / 4.0),
      Number(pl.pendingLp || 0) / 10.0,
      Number(pl.uniteLeft || 0) / 10.0,
      hashId(pl.bandId || ''),
    ]);
    teammateMask.push(1);
  }

  const poolByTier = {};
  if (includeViz && match?.pool?.entries) {
    for (const [, e] of match.pool.entries) {
      const tKey = String(e.tier || 1);
      if (!poolByTier[tKey]) poolByTier[tKey] = { left: 0, cap: 0 };
      poolByTier[tKey].left += Math.max(0, Number(e.left || 0));
      poolByTier[tKey].cap += Math.max(0, Number(e.cap || 0));
    }
  }

  const viz = includeViz
    ? {
        stage_id: String(match.stageId || ''),
        boss_name: String(match.gd.boss(pub.bossId)?.name || pub.bossId || ''),
        band_name: String(match.gd.band(own.bandId)?.name || own.bandId || ''),
        factions: Array.isArray(match.factions) ? match.factions.map(String) : [],
        banned_bonds: Array.isArray(match.disabledBonds?.drawn)
          ? match.disabledBonds.drawn.map((b) => String(match.gd.bond(b)?.name || b))
          : [],
        pool_by_tier: poolByTier,
        pool_total_left: match.pool ? Number(match.pool.totalLeft()) : 0,
        tiles: [...ps.deployMap()].map(([key, terrain]) => {
          const [r, c] = key.split(',').map(Number);
          return [r, c, String(terrain)];
        }),
        shop: (own.shop?.slots || []).slice(0, 5).map((s, idx) => {
          if (!s) return { slot: idx, empty: true };
          const rec = s.kind === 'chess' ? match.gd.chess(s.id) : match.gd.item(s.id);
          return {
            slot: idx,
            empty: false,
            id: String(s.id),
            name: String(rec?.name || s.id),
            tier: Number(match.gd.tierOf(s.id) || rec?.tier || 1),
            cost: Number(s.price || 0),
            is_item: s.kind === 'item',
            sold: Boolean(s.sold),
            frozen: Boolean(s.frozen),
          };
        }),
        bench: (own.hand || []).filter(Boolean).map((p, idx) => {
          const rec = p.kind === 'chess' ? match.gd.chess(p.id) : match.gd.item(p.id);
          return {
            idx,
            kind: p.kind,
            name: String(rec?.name || p.id),
            tier: Number(match.gd.tierOf(p.id) || 1),
            golden: Boolean(rec?.isGolden),
            prof: String(rec?.profession || ''),
          };
        }),
        board: (own.board || []).filter(Boolean).map((p) => {
          const rec = match.gd.chess(p.id);
          return {
            name: String(rec?.name || p.id),
            tier: Number(match.gd.tierOf(p.id) || 1),
            golden: Boolean(rec?.isGolden),
            row: Number(p.row),
            col: Number(p.col),
            dir: String(p.dir || 'RIGHT').toUpperCase(),
            prof: String(rec?.profession || ''),
            items: (p.items || []).map((it) => String(match.gd.item(it.id)?.name || it.id)),
          };
        }),
        bonds: (own.bonds || [])
          .filter((b) => b && Number(b.count || 0) > 0)
          .map((b) => ({
            name: String(match.gd.bond(b.bondId)?.name || b.bondId),
            count: Number(b.count || 0),
            tier: Number(b.tier || 0),
            layers: Number(b.layers || 0),
          }))
          .sort((a, b) => b.tier - a.tier || b.count - a.count)
          .slice(0, 8),
        choices: optionActions.map((a, idx) => ({
          idx,
          text: String(a.text || a.id),
        })),
        players: (pub.players || []).map((pl) => ({
          seat: Number(pl.seat || 0),
          name: String(pl.name || pl.playerId),
          is_self: pl.playerId === pid,
          band: String(match.gd.band(pl.bandId)?.name || pl.bandId || '-'),
          lp: Math.max(0, Number(pl.lp || 0)),
          alive: Boolean(pl.alive),
          level: Number(pl.level || 1),
          units: Number(pl.deployCount || 0),
          bonds: (pl.bonds || [])
            .filter((b) => b && Number(b.tier || 0) > 0)
            .map((b) => String(match.gd.bond(b.bondId)?.name || b.bondId))
            .slice(0, 3),
        })),
      }
    : null;

  return {
    state,
    legacyMask,
    richMask,
    tensors: {
      global_vec: globalVec,
      shop_tokens: shopTokens,
      shop_mask: shopMask,
      unit_tokens: unitTokens,
      unit_mask: unitMask,
      choice_tokens: choiceTokens,
      choice_mask: choiceMask,
      teammate_tokens: teammateTokens,
      teammate_mask: teammateMask,
    },
    viz,
    actionsCount: actions.length,
  };
}

function executeRichAction(pid, actionId) {
  const ps = match.players.get(pid);
  const kind = decisionKind(match, ps);
  if (!kind) return { ok: false, error: 'NO_DECISION' };
  const actions = lastDigestBySeat.get(pid)?.actions || [];
  const own = ps.privateView();

  if (kind === 'prep') {
    prepStepsBySeat.set(pid, (prepStepsBySeat.get(pid) ?? 0) + 1);
  }

  if (actionId >= 0 && actionId < 5) {
    return match.handle(pid, { t: 'g.buy', slot: actionId });
  }
  if (actionId === 5) return match.handle(pid, { t: 'g.refresh' });
  if (actionId === 6) return match.handle(pid, { t: 'g.levelUp' });
  if (actionId === 7) return match.handle(pid, { t: 'g.freeze' });
  if (actionId >= 8 && actionId < 18) {
    const piece = own.hand?.[actionId - 8];
    if (!piece) return { ok: false, error: 'EMPTY_BENCH_SLOT' };
    const t = piece.kind === 'item' ? 'g.destroy' : 'g.sell';
    return match.handle(pid, { t, uid: piece.uid });
  }
  if (actionId >= 18 && actionId < 26) {
    const piece = own.board?.[actionId - 18];
    if (!piece) return { ok: false, error: 'EMPTY_BOARD_SLOT' };
    return match.handle(pid, { t: 'g.sell', uid: piece.uid });
  }
  if (actionId >= 26 && actionId < 32) {
    const options = buildOptionIntents(kind, actions);
    const chosen = options[actionId - 26];
    if (!chosen) return { ok: false, error: 'INVALID_OPTION' };
    return match.handle(pid, chosen.intent);
  }
  if (actionId === 32) {
    try {
      const ok = Boolean(botUseCommand(match, ps, false) || botUseCommand(match, ps, true));
      if (!ok) {
        commandBlockedStateBySeat.set(pid, seatStateKey(ps));
        return { ok: false, error: 'COMMAND_NO_TARGET' };
      }
      return { ok: true };
    } catch {
      commandBlockedStateBySeat.set(pid, seatStateKey(ps));
      return { ok: false, error: 'COMMAND_FAILED' };
    }
  }
  if (actionId === 33) {
    const beforeKey = seatStateKey(ps);
    try {
      equipItems(match, ps);
      if (seatStateKey(ps) === beforeKey) {
        equipBlockedStateBySeat.set(pid, beforeKey);
        return { ok: false, error: 'EQUIP_NO_CHANGE' };
      }
      return { ok: true };
    } catch {
      equipBlockedStateBySeat.set(pid, beforeKey);
      return { ok: false, error: 'EQUIP_FAILED' };
    }
  }
  if (actionId >= 34 && actionId < 38) {
    return applyLayoutVariant(match, ps, actionId - 34);
  }
  if (actionId >= 38 && actionId < 43) {
    const piece = own.hand?.[actionId - 38];
    if (!piece) return { ok: false, error: 'EMPTY_BENCH_SLOT' };
    const moveAct = actions.find(
      (a) => a.intent?.t === 'g.move' && a.intent.uid === piece.uid && a.intent?.to?.area === 'board'
    );
    if (!moveAct) return { ok: false, error: 'NO_LEGAL_TILE' };
    return match.handle(pid, moveAct.intent);
  }
  if (actionId === 43) {
    // Auto-clear any blocking personal choices / rewards so ready succeeds cleanly
    let guard = 0;
    while (guard++ < 8 && !ps.ready) {
      const cur = ps.privateView();
      if (cur.personalChoice) {
        match.handle(pid, { t: 'g.choice', idx: 0, choiceId: cur.personalChoice.id });
      } else if (cur.shop?.rewardOffer?.slots?.some((s) => s && !s.sold)) {
        const idx = cur.shop.rewardOffer.slots.findIndex((s) => s && !s.sold);
        match.handle(pid, { t: 'g.reward', idx });
      } else {
        break;
      }
    }
    return match.handle(pid, { t: 'g.ready', ready: true });
  }
  return { ok: false, error: 'UNKNOWN_ACTION_ID' };
}

function executeLegacyAction(pid, action) {
  const ps = match.players.get(pid);
  const kind = decisionKind(match, ps);
  if (!kind) return { ok: false, error: 'NO_DECISION' };
  const actions = lastDigestBySeat.get(pid)?.actions || [];
  const k = action.kind;
  let intent = null;

  if (k === 'pick_adaptation') {
    const preferred = buildOptionIntents(kind, actions)[0];
    intent = preferred?.intent ?? null;
  } else if (k === 'buy_slot') {
    const wanted = action.slot_index;
    const slotAct =
      wanted != null
        ? actions.find((a) => a.intent?.t === 'g.buy' && a.intent.slot === wanted)
        : actions.find((a) => a.intent?.t === 'g.buy');
    intent = slotAct?.intent ?? null;
  } else if (k === 'refresh_shop') intent = { t: 'g.refresh' };
  else if (k === 'upgrade_shop') intent = { t: 'g.levelUp' };
  else if (k === 'toggle_freeze') intent = { t: 'g.freeze' };
  else if (k === 'sell_unit') intent = actions.find((a) => a.intent?.t === 'g.sell')?.intent ?? null;
  else if (k === 'equip_item') intent = actions.find((a) => a.intent?.t === 'g.equip')?.intent ?? null;
  else if (k === 'deploy_unit') {
    intent =
      actions.find((a) => a.intent?.t === 'g.move' && a.intent?.to?.area === 'board')?.intent ?? null;
  } else if (k === 'retreat_unit') {
    intent =
      actions.find((a) => a.intent?.t === 'g.move' && a.intent?.to?.area === 'hand')?.intent ?? null;
  } else if (k === 'start_battle') {
    return executeRichAction(pid, 43);
  } else if (k === 'noop') {
    if (kind === 'band' || kind === 'card') {
      intent = buildOptionIntents(kind, actions)[0]?.intent ?? null;
    }
  }

  if (kind === 'prep') {
    prepStepsBySeat.set(pid, (prepStepsBySeat.get(pid) ?? 0) + 1);
  }
  if (!intent) return { ok: true, noop: true };
  return match.handle(pid, intent);
}

function handleReset(msg) {
  if (match) {
    match.dispose();
    match = null;
  }
  summary = null;
  lastDigestBySeat = new Map();
  lastRoundBySeat = new Map();
  lastLpBySeat = new Map();
  prepStepsBySeat = new Map();
  commandBlockedStateBySeat = new Map();
  equipBlockedStateBySeat = new Map();
  includeViz = Boolean(msg.include_viz);
  recordBattleFrames = Boolean(msg.record_battle_frames);
  battleFrameStride = Math.max(1, Math.min(15, Number(msg.frame_stride ?? 3)));
  recordedBattlesBuffer = [];
  battleTickLog = [];

  currentModeCfg = msg.mode || {};
  const gameVersion = currentModeCfg.game_version || 'act3autochess@V3_1';
  const isAlliance = String(currentModeCfg.match_format || 'alliance') === 'alliance';
  const roomMode = isAlliance ? 'coop' : 'solo';
  const difficulty = DIFF_MAP[String(currentModeCfg.difficulty || 'ultimate')] || 'ABYSS';
  const numSeats = isAlliance ? Math.max(1, Math.min(4, Number(currentModeCfg.num_seats || 4))) : 1;
  const seed = Number.isInteger(msg.seed) ? msg.seed : 1;

  const requestedSeats = Array.isArray(msg.controlled_seats) && msg.controlled_seats.length
    ? msg.controlled_seats.map(Number).filter((s) => s >= 0 && s < numSeats)
    : [0];
  const controlledSet = new Set(requestedSeats.length ? requestedSeats : [0]);

  const data = getVersionData(gameVersion, { log: SILENT_LOG });
  const resolvedModeId =
    currentModeCfg.mode_id || officialModeId(data.config, roomMode, difficulty);

  const botStrategySeats = resolveTeammateStrategySeats(currentModeCfg, seed, numSeats, controlledSet);

  const seats = [];
  controlledIds = [];
  for (let i = 0; i < numSeats; i++) {
    const isControlled = controlledSet.has(i);
    const pid = isControlled ? `p_${i}` : `ai_${i}`;
    if (isControlled) controlledIds.push(pid);
    seats.push({
      seat: i,
      playerId: pid,
      name: isControlled ? `RL-${i}` : `AI-${i + 1}(${botStrategySeats[String(i)] || 'legacy'})`,
      isBot: !isControlled,
      connected: true,
    });
  }

  const PhaseTickBattle = createPhaseTickBattleClass(currentModeCfg.tick_rate, {
    enabled: recordBattleFrames,
    stride: battleFrameStride,
    watchIds: controlledIds,
  });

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
    BattleClass: PhaseTickBattle,
    clientCombat: false,
    battleContent: 'full',
    botRehearsal: 0,
    botStrategy: 'legacy',
    botStrategySeats,
    send: () => true,
    broadcast: () => {},
    onEnd: (s) => {
      summary = s;
    },
  });

  match.start();
  const next = advanceUntilDecision();
  const pid = next?.playerId || controlledIds[0];
  const kind = next?.kind || null;
  for (const cid of controlledIds) {
    const ps = match.players.get(cid);
    lastRoundBySeat.set(cid, Math.max(1, Number(match.round || 1)));
    lastLpBySeat.set(cid, Math.max(0, Number(ps?.lp || 0)));
    prepStepsBySeat.set(cid, 0);
  }

  const obs = buildRichObservation(pid, kind);
  return {
    active_seat: Number(match.players.get(pid)?.seat || 0),
    state: obs.state,
    action_mask: obs.legacyMask,
    rich_action_mask: obs.richMask,
    tensors: obs.tensors,
    info: {
      game_version: gameVersion,
      mode_id: resolvedModeId,
      stage_id: match.stageId,
      boss_id: match.bossId,
      decision_kind: kind,
      legal_intents_count: obs.actionsCount,
      boss_fps: Number(currentModeCfg?.tick_rate?.boss_fps ?? 20),
      normal_fps: Number(currentModeCfg?.tick_rate?.normal_fps ?? 30),
      teammate_strategies: botStrategySeats,
      ...(obs.viz ? { viz: obs.viz } : {}),
    },
  };
}

function computeTerminalBossRewards(summaryObj, matchObj, modeCfg) {
  const rc = modeCfg?.reward || {};
  const victoryBase = Number(rc.victory_base_bonus ?? 2.0);
  const elimPenalty = Number(rc.elimination_penalty ?? 1.0);
  const defeatProgW = Number(rc.defeat_boss_progress_weight ?? 0.5);
  const shareW = Number(rc.adversarial_boss_share_weight ?? 4.0);
  const rankTable =
    Array.isArray(rc.adversarial_rank_bonuses) && rc.adversarial_rank_bonuses.length === 4
      ? rc.adversarial_rank_bonuses.map(Number)
      : [1.2, 0.3, -0.3, -1.2];

  const players = Array.isArray(summaryObj?.players) ? summaryObj.players : [];
  const entries = players.map((p) => {
    const ps = matchObj?.players?.get(p.playerId);
    return {
      playerId: String(p.playerId),
      seat: Number(p.seat ?? ps?.seat ?? 0),
      bossDamage: Math.max(0, Number(p.stats?.bossDamage || 0)),
      alive: Boolean(ps ? ps.alive : p.alive),
    };
  });
  const n = entries.length;
  const totalDmg = entries.reduce((acc, e) => acc + e.bossDamage, 0);
  const maxHp = Math.max(1, Number(matchObj?.bossPool?.maxHp || 1));
  const victory = Boolean(summaryObj?.victory);

  const sorted = entries.slice().sort((a, b) => b.bossDamage - a.bossDamage || a.seat - b.seat);
  const rawRanks =
    n <= 1
      ? [0]
      : n === 4
        ? rankTable
        : Array.from({ length: n }, (_, i) => rankTable[0] + ((rankTable[3] - rankTable[0]) * i) / (n - 1));

  const rankByPid = new Map();
  const rankBonusByPid = new Map();
  let idx = 0;
  while (idx < n) {
    const dmgVal = sorted[idx].bossDamage;
    let end = idx + 1;
    while (end < n && Math.abs(sorted[end].bossDamage - dmgVal) < 1e-6) end += 1;
    let sumB = 0;
    for (let k = idx; k < end; k++) sumB += rawRanks[k];
    const avgB = sumB / (end - idx);
    for (let k = idx; k < end; k++) {
      rankByPid.set(sorted[k].playerId, idx + 1);
      rankBonusByPid.set(sorted[k].playerId, avgB);
    }
    idx = end;
  }

  const out = {};
  const meanShare = n > 0 ? 1 / n : 1;
  for (const e of entries) {
    const share = totalDmg > 0 ? e.bossDamage / totalDmg : 0;
    const rank = rankByPid.get(e.playerId) || n;
    let comp = 0;
    let termReward = 0;
    let isMvp = false;
    if (victory) {
      if (n > 1 && totalDmg > 0) {
        comp = shareW * (share - meanShare) + (rankBonusByPid.get(e.playerId) || 0);
      }
      termReward = victoryBase + comp;
      isMvp = rank === 1 && e.bossDamage > 0;
    } else {
      termReward = (e.alive ? 0 : -elimPenalty) + defeatProgW * Math.min(1, e.bossDamage / maxHp);
    }
    out[e.playerId] = {
      seat: e.seat,
      bossDamage: e.bossDamage,
      bossShare: share,
      bossRank: rank,
      isMvp,
      competitiveBonus: comp,
      terminalReward: termReward,
    };
  }
  return out;
}

function handleStep(msg) {
  if (!match) throw new Error('Match not initialized; call reset first.');
  const actingPid = activePlayerId;
  const execRes =
    msg.rich_action_id != null
      ? executeRichAction(actingPid, Number(msg.rich_action_id))
      : executeLegacyAction(actingPid, msg.action || { kind: 'noop' });

  const next = advanceUntilDecision();
  const nextPid = next?.playerId || actingPid;
  const ps = match.players.get(actingPid);
  const nowRound = Math.max(1, Number(match.round || 1));
  const nowLp = Math.max(0, Number(ps?.lp || 0));
  const prevRound = lastRoundBySeat.get(actingPid) ?? 1;
  const prevLp = lastLpBySeat.get(actingPid) ?? nowLp;

  const rc = currentModeCfg?.reward || {};
  let reward = 0.0;
  if (nowRound > prevRound) {
    reward += Number(rc.round_clear_bonus ?? 0.15) * (nowRound - prevRound);
    if (nowLp === prevLp) reward += Number(rc.perfect_round_bonus ?? 0.05);
  }
  if (nowLp < prevLp) {
    reward -= Number(rc.lp_loss_penalty ?? 0.03) * (prevLp - nowLp);
  }
  if (!execRes?.ok && !execRes?.noop) {
    reward -= 0.01;
  }

  const terminated = Boolean(summary) || next === null;
  let terminalByPid = null;
  if (terminated) {
    if (summary) {
      terminalByPid = computeTerminalBossRewards(summary, match, currentModeCfg);
      const mine = terminalByPid[actingPid];
      if (mine) {
        reward += mine.terminalReward;
      }
    } else if (!ps?.alive) {
      reward -= Number(rc.elimination_penalty ?? 1.0);
    }
  }

  lastRoundBySeat.set(actingPid, nowRound);
  lastLpBySeat.set(actingPid, nowLp);

  const obs = buildRichObservation(nextPid, terminated ? null : next?.kind || null);
  const pSummary = summary?.players?.find((p) => p.playerId === actingPid);
  const myTerm = terminalByPid?.[actingPid] || null;
  const seatTerminalRewards = {};
  const seatBossShares = {};
  const seatBossRanks = {};
  if (terminalByPid) {
    for (const entry of Object.values(terminalByPid)) {
      const key = `seat_${entry.seat}`;
      seatTerminalRewards[key] = entry.terminalReward;
      seatBossShares[key] = entry.bossShare;
      seatBossRanks[key] = entry.bossRank;
    }
  }
  const flushedBattles = recordedBattlesBuffer.length ? recordedBattlesBuffer.splice(0) : null;
  return {
    active_seat: Number(match.players.get(nextPid)?.seat || 0),
    state: obs.state,
    reward,
    terminated,
    action_mask: obs.legacyMask,
    rich_action_mask: obs.richMask,
    tensors: obs.tensors,
    info: {
      exec_ok: Boolean(execRes?.ok),
      exec_error: execRes?.error ?? null,
      decision_kind: next?.kind ?? null,
      legal_intents_count: obs.actionsCount,
      victory: summary ? Boolean(summary.victory) : null,
      rounds_passed: summary ? Number(summary.roundsPassed || 0) : nowRound - 1,
      boss_damage: Number(pSummary?.stats?.bossDamage || 0),
      boss_damage_share: Number(myTerm?.bossShare || 0),
      boss_damage_rank: Number(myTerm?.bossRank || 0),
      is_boss_mvp: Boolean(myTerm?.isMvp),
      competitive_bonus: Number(myTerm?.competitiveBonus || 0),
      damage_dealt: Number(pSummary?.stats?.dmgDealt || 0),
      battle_ticks_recorded: battleTickLog.slice(-4),
      match_errors: match.errorCount,
      sim_errors: match.simErrors,
      ...(terminalByPid
        ? {
            seat_terminal_rewards: seatTerminalRewards,
            seat_boss_shares: seatBossShares,
            seat_boss_ranks: seatBossRanks,
          }
        : {}),
      ...(obs.viz ? { viz: obs.viz } : {}),
      ...(flushedBattles ? { battles: flushedBattles } : {}),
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
