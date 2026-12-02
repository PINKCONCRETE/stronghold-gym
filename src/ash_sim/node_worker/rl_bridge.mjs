#!/usr/bin/env node
// Headless Node.js NDJSON IPC bridge (v3) driving Stronghold-Protocol's deterministic engine
// (server/sim/ + server/match/) directly for Python Gymnasium & PettingZoo RL workers.
//
// Features:
//   - Full-information v2 entity observations (122 tokens: global, 26 bonds, 5 shop, 23 units,
//     up to 64 choices covering all 61 Regulation bands without truncation, 3 teammates)
//   - Controlled teammate_visibility ablation ('full' vs 'blind' zero-leakage mode)
//   - Canonical 107-action pointer-friendly discrete action space + repeat-spam masking
//   - Zero-intrusion PhaseTickBattle: 30 FPS normal/unite, 20 FPS Boss/Hidden, fast recordEvents=false
//   - Victory-gated zero-sum competitive Boss DPS Share MVP reward + annealed early shaping
//   - Optional frame-by-frame battle capture for offline HTML5 Canvas studio playback
//
// License: GNU GPL-3.0-or-later (derived integration over sganggs/Stronghold-Protocol).

import readline from 'node:readline';
import path from 'node:path';
import { fileURLToPath, pathToFileURL } from 'node:url';

const HERE = path.dirname(fileURLToPath(import.meta.url));
const REPO_ROOT = path.resolve(HERE, '..', '..', '..');
const SP_ROOT = path.join(REPO_ROOT, 'third_party', 'stronghold-protocol');

const modUrl = (rel) => pathToFileURL(path.join(SP_ROOT, rel)).href;
const SILENT_LOG = { info() {}, debug() {}, warn() {}, error() {} };

// CRITICAL: Initialize the process-wide data singleton & official bounds BEFORE importing
// Match.js, Battle.js, bot.js, or sim/content modules. Upstream Stronghold-Protocol kits,
// builtinMeta, and officialBounds read server/data.js getData() at module import time;
// without setData() first, act3autochess@V3_1 matches silently fall back to act2autochess kits.
const { getData, getVersionData, setData } = await import(modUrl('server/data.js'));
const { rememberOfficialBounds } = await import(modUrl('shared/plugins/officialBounds.js'));
const { LOBBY_DEFAULT_VERSION, officialModeId, versionOfData } = await import(modUrl('shared/versions.js'));
const BOOT_VERSION = process.env.ASH_GAME_VERSION || LOBBY_DEFAULT_VERSION;
const bootData = getVersionData(BOOT_VERSION, { log: SILENT_LOG });
setData(bootData);
rememberOfficialBounds(bootData);

const { Match } = await import(modUrl('server/match/Match.js'));
const { VirtualScheduler } = await import(modUrl('server/match/scheduler.js'));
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
const { getBotStrategy } = await import(modUrl('server/match/botStrategies.js'));
const { defineBotStrategy } = await import(modUrl('server/match/botStrategyContract.js'));
const { diySlot } = await import(modUrl('shared/diy.js'));
const { PHASE } = await import(modUrl('shared/constants.js'));
const {
  SURROGATE_BIN_BYTES,
  applyBotPresets,
  collectSurrogateEpisode,
  encodeSurrogateBattle,
} = await import('./surrogate_bridge.mjs');

const DIR_MAP = { UP: 'up', DOWN: 'down', LEFT: 'left', RIGHT: 'right' };
const DIFF_MAP = {
  fast: 'FAST',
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
const FACTION_KEYS = ['SPECIAL', 'FLY', 'TIMES', 'ELEMENT', 'DOT', 'INVISIBLE', 'REFLECTION'];

const MAX_PREP_STEPS_PER_ROUND = 24;
const MAX_BATTLE_HANDLER_ERRORS = 200;
const NUM_BOND_SLOTS = 26;
const NUM_SHOP_SLOTS = 5;
const NUM_CHOICE_SLOTS = 64;
const EXTRA_SHOP_CHOICE = NUM_CHOICE_SLOTS - 1;
const NUM_TEAMMATE_SLOTS = 3;
const NUM_RICH_ACTIONS = 107;
const ENTITY_VOCAB_SIZE = 2048;

const ACTION_REFRESH = 5;
const ACTION_UPGRADE = 6;
const ACTION_FREEZE = 7;
const ACTION_SELL_BENCH_BASE = 8;
const ACTION_SELL_BOARD_BASE = 18;
const ACTION_DESTROY_EQUIP_BASE = 26;
const ACTION_USE_COMMAND = 31;
const ACTION_AUTO_EQUIP = 32;
const ACTION_LAYOUT_BASE = 33;
const ACTION_DEPLOY_BENCH_BASE = 37;
const ACTION_END_PREP_READY = 42;
const ACTION_PICK_OPTION_BASE = 43;

const VALID_BUILTIN_STRATEGIES = ['legacy', 'ioleta', 'adaptive', 'ioleta-adaptive'];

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
let layoutBlockedStateBySeat = new Map();
let freezeBlockedShopBySeat = new Map();
let pendingDiyBringBySeat = new Map();
let includeViz = false;
let fastObs = false;
let binaryObs = false;
let recordBattleFrames = false;

// Fixed-layout little-endian binary observation frame (13,160 bytes) for high-throughput RL IPC:
//   [0..12432)     Float32Array(3108): global(64), bond(26x18), shop(5x28), unit(23x36), choice(64x24), mate(3x24)
//   [12432..12932) Int32Array(125):    global(4), bond(26), shop(5), unit(23), choice(64), mate(3)
//   [12932..13160) Int8Array(228):     bond(26), shop(5), unit(23), choice(64), mate(3), action_mask(107)
const OBS_F32_COUNT = 64 + 26 * 18 + 5 * 28 + 23 * 36 + 64 * 24 + 3 * 24;
const OBS_I32_COUNT = 4 + 26 + 5 + 23 + 64 + 3;
const OBS_I8_COUNT = 26 + 5 + 23 + 64 + 3 + NUM_RICH_ACTIONS;
const OBS_I32_BYTE_OFFSET = OBS_F32_COUNT * 4;
const OBS_I8_BYTE_OFFSET = OBS_I32_BYTE_OFFSET + OBS_I32_COUNT * 4;
const OBS_BIN_BYTES = OBS_I8_BYTE_OFFSET + OBS_I8_COUNT;
const OBS_BIN_BUF = Buffer.allocUnsafe(OBS_BIN_BYTES);
const OBS_F32 = new Float32Array(OBS_BIN_BUF.buffer, OBS_BIN_BUF.byteOffset, OBS_F32_COUNT);
const OBS_I32 = new Int32Array(
  OBS_BIN_BUF.buffer,
  OBS_BIN_BUF.byteOffset + OBS_I32_BYTE_OFFSET,
  OBS_I32_COUNT
);
const OBS_I8 = new Int8Array(
  OBS_BIN_BUF.buffer,
  OBS_BIN_BUF.byteOffset + OBS_I8_BYTE_OFFSET,
  OBS_I8_COUNT
);

function packObsBinary(tensors, richMask) {
  let fi = 0;
  const gv = tensors.global_vec;
  for (let i = 0; i < 64; i++) OBS_F32[fi++] = gv[i];
  const copy2d = (rows, nRows, nCols) => {
    for (let r = 0; r < nRows; r++) {
      const row = rows[r];
      for (let c = 0; c < nCols; c++) OBS_F32[fi++] = row[c];
    }
  };
  copy2d(tensors.bond_tokens, NUM_BOND_SLOTS, 18);
  copy2d(tensors.shop_tokens, NUM_SHOP_SLOTS, 28);
  copy2d(tensors.unit_tokens, 23, 36);
  copy2d(tensors.choice_tokens, NUM_CHOICE_SLOTS, 24);
  copy2d(tensors.teammate_tokens, NUM_TEAMMATE_SLOTS, 24);

  let ii = 0;
  const copyI32 = (arr, n) => {
    for (let i = 0; i < n; i++) OBS_I32[ii++] = arr[i];
  };
  copyI32(tensors.global_ids, 4);
  copyI32(tensors.bond_ids, NUM_BOND_SLOTS);
  copyI32(tensors.shop_ids, NUM_SHOP_SLOTS);
  copyI32(tensors.unit_ids, 23);
  copyI32(tensors.choice_ids, NUM_CHOICE_SLOTS);
  copyI32(tensors.teammate_ids, NUM_TEAMMATE_SLOTS);

  let mi = 0;
  const copyI8 = (arr, n) => {
    for (let i = 0; i < n; i++) OBS_I8[mi++] = arr[i];
  };
  copyI8(tensors.bond_mask, NUM_BOND_SLOTS);
  copyI8(tensors.shop_mask, NUM_SHOP_SLOTS);
  copyI8(tensors.unit_mask, 23);
  copyI8(tensors.choice_mask, NUM_CHOICE_SLOTS);
  copyI8(tensors.teammate_mask, NUM_TEAMMATE_SLOTS);
  copyI8(richMask, NUM_RICH_ACTIONS);
  return OBS_BIN_BUF;
}
let battleFrameStride = 3;
let recordedBattlesBuffer = [];
let currentModeCfg = null;
let battleTickLog = [];

function entityIdBucket(str) {
  if (!str) return 0;
  let h = 2166136261;
  const s = String(str);
  for (let i = 0; i < s.length; i++) {
    h ^= s.charCodeAt(i);
    h = Math.imul(h, 16777619);
  }
  return 2 + ((h >>> 0) % (ENTITY_VOCAB_SIZE - 2));
}

function resolveTeammateStrategySeats(modeCfg, seed, numSeats, controlledSet) {
  const raw =
    Array.isArray(modeCfg?.teammate_strategies) && modeCfg.teammate_strategies.length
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
      super({ ...opts, recordEvents: shouldCapture });
      const isBoss = this.kind === 'boss' || this.kind === 'hidden';
      let effectiveFps = isBoss ? bossFps : normalFps;
      if (isBoss && enableJitter && this.rng) {
        const span = Math.max(1, bossFps - jitterMin + 1);
        effectiveFps = jitterMin + Math.floor(this.rng() * span);
      }
      this.dt = 1 / effectiveFps;
      this.effectiveFps = effectiveFps;
      battleTickLog.push({ round: this.round, kind: this.kind, fps: effectiveFps });

      this._rec = null;
      this._recPendingEvents = [];
      this._recSeenUnits = new Set();
      this._recFinalized = false;
      const involvesWatched = shouldCapture && this.players.some((p) => watchIds.has(p.playerId));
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
      const frame = { t: snap.t, dp: snap.dp, k: snap.killed, tot: snap.total, u: snap.units };
      if (snap.boss) frame.boss = snap.boss;
      if (snap.down) frame.down = snap.down;
      if (this._recPendingEvents.length) {
        frame.ev = this._recPendingEvents;
        this._recPendingEvents = [];
      }
      this._rec.frames.push(frame);
    }

    _ev(tuple) {
      if (!this.recordEvents) return;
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
      if (this.finished) this._finalizeRec();
    }

    _handlerError(label, owner, e, internal = false) {
      super._handlerError(label, owner, e, internal);
      // Upstream BattleHooks only caps `internal === true` errors; a recursive content-hook
      // storm (e.g. hookDepth) can otherwise fire millions of times in one battle.
      if (this.errorCount > MAX_BATTLE_HANDLER_ERRORS && !this.finished && !this._forcing) {
        this._forcing = true;
        try {
          this.forceEnd('timeout');
        } catch {
          if (typeof this._hardFinish === 'function') this._hardFinish('timeout');
        }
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

function legalRemainingDiySlots(ps) {
  if (!match || !ps || match.phase !== PHASE.CUSTOM_CHECK || ps.diyBring != null) return [];
  const limits = match.gd?.diyBringLimits;
  if (!limits || !ps.diy || !Object.keys(ps.diy).length) return [];
  const picked = pendingDiyBringBySeat.get(ps.playerId) || [];
  const pickedSet = new Set(picked);
  const bannedSet = new Set(
    typeof match._diyBannedSlots === 'function' ? match._diyBannedSlots(ps) : []
  );
  const tierCount = {};
  for (const sid of picked) {
    const t = diySlot(sid, match.gd.raw)?.tier ?? 0;
    tierCount[t] = (tierCount[t] || 0) + 1;
  }
  const out = [];
  for (const slotId of Object.keys(ps.diy)) {
    if (pickedSet.has(slotId) || bannedSet.has(slotId)) continue;
    const info = diySlot(slotId, match.gd.raw);
    const tier = info?.tier ?? 0;
    const cap = Number(limits[tier] ?? limits[String(tier)] ?? 0);
    if (cap > 0 && (tierCount[tier] || 0) >= cap) continue;
    if (cap <= 0) continue;
    const rec = ps._diyRecords?.get(slotId) || null;
    out.push({ slotId, tier, pick: ps.diy[slotId], rec });
  }
  return out;
}

function mapPhase(m, kind) {
  if (summary) return 'match_end';
  if (kind === 'band' || kind === 'diy' || m.phase === PHASE.BAND_DRAFT || m.phase === PHASE.CUSTOM_CHECK) {
    return 'strategy_select';
  }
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
  if (m.phase === PHASE.CUSTOM_CHECK && ps.diyBring == null && legalRemainingDiySlots(ps).length > 0) {
    return 'diy';
  }
  if (m.phase === PHASE.SP_DRAFT && m.spTurn() === ps.playerId) return 'card';
  if (m.phase === PHASE.PREP && ps.alive && !ps.ready) return 'prep';
  return null;
}

function advanceUntilDecision(maxVirtualSteps = 600000) {
  if (!match) return null;
  for (let i = 0; i < maxVirtualSteps; i++) {
    if (summary) return null;

    for (const pid of controlledIds) {
      const ps = match.players.get(pid);
      if (!ps || !ps.alive) continue;
      if (match.phase === PHASE.INFO_CHECK && !ps.infoReady) {
        if (match.bondChoice?.picked === null) {
          match.handle(pid, { t: 'g.bondGroup', idx: 0, setupRevision: match.setupRevision });
        }
        match.handle(pid, { t: 'g.infoReady', setupRevision: match.setupRevision });
      } else if (match.phase === PHASE.CUSTOM_CHECK && ps.diyBring == null) {
        if (legalRemainingDiySlots(ps).length === 0) {
          const pending = pendingDiyBringBySeat.get(pid);
          if (pending && pending.length > 0) {
            match.handle(pid, { t: 'g.diyBring', slots: pending });
          } else if (typeof match._diyChoice === 'function') {
            match.handle(pid, { t: 'g.diyBring', slots: match._diyChoice(ps) });
          }
        }
      }
    }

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
      const anyAliveInMatch = [...match.players.values()].some((p) => p?.alive);
      const bossRound = Math.max(1, Number(match?.gd?.bossRound || 14));
      if (!anyAliveInMatch || Number(match.round || 0) >= bossRound) {
        let flushSteps = 0;
        while (!summary && flushSteps < 50000 && match.sched.runNext()) {
          flushSteps += 1;
        }
      }
      return null;
    }

    if (!match.sched.runNext()) break;
  }
  return null;
}

function buildOptionIntents(kind, actions) {
  if (kind === 'band') {
    return actions.filter((a) => a.intent?.t === 'g.band').slice(0, NUM_CHOICE_SLOTS);
  }
  if (kind === 'card') {
    return actions.filter((a) => a.intent?.t === 'g.choice').slice(0, NUM_CHOICE_SLOTS);
  }
  return actions
    .filter(
      (a) =>
        a.intent?.t === 'g.reward' ||
        a.intent?.t === 'g.choice' ||
        a.intent?.t === 'g.offer' ||
        a.intent?.t === 'g.commandChoice'
    )
    .slice(0, NUM_CHOICE_SLOTS);
}

function seatStateKey(ps) {
  const handCount = (ps?.hand || []).filter(Boolean).length;
  const tempCount = (ps?.temp || []).filter(Boolean).length;
  return `${match?.round || 0}:${ps?.funds || 0}:${ps?.board?.size || 0}:${handCount}:${tempCount}`;
}

function layoutRosterKey(ps) {
  const pieces = [...(ps?.hand || []), ...(ps?.board?.values() || [])]
    .filter((p) => p && p.kind === 'chess')
    .map((p) => `${p.uid}:${p.id}:${(p.items || []).length}`)
    .sort();
  return `${match?.round || 0}:${pieces.join(',')}`;
}

function shopFreezeKey(own) {
  const slots = (own?.shop?.slots || [])
    .map((s) => (s ? `${s.id}:${s.sold ? 1 : 0}` : '_'));
  return `${match?.round || 0}:${slots.join(',')}`;
}

function countGoldenUnits(ps) {
  let n = 0;
  for (const p of [...(ps?.hand || []), ...(ps?.board?.values() || [])]) {
    if (p?.kind === 'chess' && match?.gd?.isGolden(p.id)) n += 1;
  }
  return n;
}

function canUseRegulationCommand(ps) {
  try {
    if (!ps?.command || match.phase !== PHASE.PREP) return false;
    if (commandBlockedStateBySeat.get(ps.playerId) === seatStateKey(ps)) return false;
    const skill = commandSkill(ps);
    const view = commandView(ps);
    return Boolean(skill && view?.usable && view.targets?.length);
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
  const digest = kind && kind !== 'diy' ? aiDigest(match, ps, kind, pub, own) : null;
  lastDigestBySeat.set(pid, digest);

  const isBlind = String(currentModeCfg?.teammate_visibility || 'full') === 'blind';
  const actions = digest?.actions || [];
  const stepInPrep = prepStepsBySeat.get(pid) ?? 0;
  const allowPrepEdit = kind === 'prep' && stepInPrep < MAX_PREP_STEPS_PER_ROUND;
  const hasType = (t) => actions.some((a) => a.intent?.t === t);
  const diyOptions = kind === 'diy' ? legalRemainingDiySlots(ps) : [];
  const optionActions =
    kind === 'diy'
      ? diyOptions.slice(0, NUM_CHOICE_SLOTS).map((opt) => ({
          id: opt.slotId,
          text: opt.pick?.charId || opt.slotId,
          intent: { t: 'g.diySlot', slotId: opt.slotId, charId: opt.pick?.charId, tier: opt.tier },
          diyOpt: opt,
        }))
      : buildOptionIntents(kind, actions);
  const curStateKey = seatStateKey(ps);
  const curLayoutKey = layoutRosterKey(ps);
  const curShopFreezeKey = shopFreezeKey(own);

  // Owned copies & bonds
  const ownedBaseCounts = new Map();
  const ownedBenchBondCounts = new Map();
  const ownedEliteBondCounts = new Map();
  const ownedBondMap = new Map();
  for (const b of own.bonds || []) {
    if (b?.bondId) ownedBondMap.set(String(b.bondId), b);
  }
  for (const p of [...(own.hand || []), ...(own.board || [])].filter(Boolean)) {
    if (p.kind === 'chess') {
      const base = match.gd.baseIdOf(p.id);
      const isG = match.gd.isGolden(p.id);
      ownedBaseCounts.set(base, (ownedBaseCounts.get(base) || 0) + (isG ? 3 : 1));
      const rec = match.gd.chess(p.id);
      for (const bId of rec?.bonds || []) {
        if (isG) ownedEliteBondCounts.set(bId, (ownedEliteBondCounts.get(bId) || 0) + 1);
      }
    }
  }
  for (const p of (own.hand || []).filter(Boolean)) {
    if (p.kind === 'chess') {
      const rec = match.gd.chess(p.id);
      for (const bId of rec?.bonds || []) {
        ownedBenchBondCounts.set(bId, (ownedBenchBondCounts.get(bId) || 0) + 1);
      }
    }
  }

  // Teammate statistics (strictly zeroed in blind mode!)
  const otherPlayers = (pub.players || []).filter((pl) => pl.playerId !== pid);
  const teammateBondPlayers = new Map();
  const teammateBondTierSum = new Map();
  const teammateHoldingBase = new Map();
  const teammateBandIds = new Set();
  if (!isBlind) {
    for (const pl of otherPlayers) {
      if (pl.bandId) teammateBandIds.add(String(pl.bandId));
      for (const b of pl.bonds || []) {
        if (!b?.bondId || Number(b.count || 0) <= 0) continue;
        const bId = String(b.bondId);
        teammateBondPlayers.set(bId, (teammateBondPlayers.get(bId) || 0) + 1);
        teammateBondTierSum.set(bId, (teammateBondTierSum.get(bId) || 0) + Number(b.tier || 0));
      }
      const matePs = match.players.get(pl.playerId);
      const mateBoard = matePs?.board ? [...matePs.board.values()] : pl.board || [];
      for (const piece of mateBoard) {
        if (!piece?.id) continue;
        const base = match.gd.baseIdOf(piece.id);
        const copies = match.gd.isGolden(piece.id) ? 3 : 1;
        teammateHoldingBase.set(base, (teammateHoldingBase.get(base) || 0) + copies);
      }
    }
  }

  // Pool remaining statistics
  const poolByTier = {
    1: { left: 0, cap: 0 },
    2: { left: 0, cap: 0 },
    3: { left: 0, cap: 0 },
    4: { left: 0, cap: 0 },
    5: { left: 0, cap: 0 },
    6: { left: 0, cap: 0 },
  };
  const poolByBond = new Map();
  let poolTotalLeft = 0;
  let poolTotalCap = 0;
  if (match?.pool?.entries) {
    for (const [baseId, e] of match.pool.entries) {
      const t = Math.max(1, Math.min(6, Number(e.tier || 1)));
      const left = Math.max(0, Number(e.left || 0));
      const cap = Math.max(0, Number(e.cap || 0));
      poolByTier[t].left += left;
      poolByTier[t].cap += cap;
      poolTotalLeft += left;
      poolTotalCap += cap;
      const rec = match.gd.chess(baseId);
      for (const bId of rec?.bonds || []) {
        const cur = poolByBond.get(bId) || { left: 0, cap: 0 };
        cur.left += left;
        cur.cap += cap;
        poolByBond.set(bId, cur);
      }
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

  // ---- Rich 107-action mask ----
  const richMask = new Array(NUM_RICH_ACTIONS).fill(0);
  if (allowPrepEdit) {
    if (!optionActions.length && actions.some((a) => a.intent?.t === 'g.buy' && a.intent.slot === NUM_SHOP_SLOTS)) {
      richMask[ACTION_PICK_OPTION_BASE + EXTRA_SHOP_CHOICE] = 1;
    }
    for (let slot = 0; slot < NUM_SHOP_SLOTS; slot++) {
      if (actions.some((a) => a.intent?.t === 'g.buy' && a.intent.slot === slot)) {
        richMask[slot] = 1;
      }
    }
    if (hasType('g.refresh')) richMask[ACTION_REFRESH] = 1;
    if (hasType('g.levelUp')) richMask[ACTION_UPGRADE] = 1;
    const hasUnsoldSlot = (own.shop?.slots || []).some((s) => s && !s.sold);
    if (
      hasType('g.freeze') &&
      hasUnsoldSlot &&
      freezeBlockedShopBySeat.get(pid) !== curShopFreezeKey
    ) {
      richMask[ACTION_FREEZE] = 1;
    }

    const handPieces = (own.hand || []).slice(0, 10);
    for (let i = 0; i < handPieces.length; i++) {
      const piece = handPieces[i];
      if (!piece) continue;
      if (
        actions.some(
          (a) => (a.intent?.t === 'g.sell' || a.intent?.t === 'g.destroy') && a.intent.uid === piece.uid
        )
      ) {
        richMask[ACTION_SELL_BENCH_BASE + i] = 1;
      }
    }
    const boardPieces = (own.board || []).slice(0, 8);
    for (let i = 0; i < boardPieces.length; i++) {
      const piece = boardPieces[i];
      if (!piece) continue;
      if (actions.some((a) => a.intent?.t === 'g.sell' && a.intent.uid === piece.uid)) {
        richMask[ACTION_SELL_BOARD_BASE + i] = 1;
      }
    }
    const equipRow = (own.temp || []).slice(0, 5);
    for (let i = 0; i < equipRow.length; i++) {
      const piece = equipRow[i];
      if (!piece) continue;
      if (actions.some((a) => a.intent?.t === 'g.destroy' && a.intent.uid === piece.uid)) {
        richMask[ACTION_DESTROY_EQUIP_BASE + i] = 1;
      }
    }
    if (canUseRegulationCommand(ps)) richMask[ACTION_USE_COMMAND] = 1;
    if (hasType('g.equip') && equipBlockedStateBySeat.get(pid) !== curStateKey) {
      richMask[ACTION_AUTO_EQUIP] = 1;
    }
    const hasUnits = (own.hand || []).some((p) => p?.kind === 'chess') || (own.board || []).length > 0;
    const layoutUsedThisRound = layoutBlockedStateBySeat.get(pid) === (match?.round || 0);
    if (hasUnits && !layoutUsedThisRound) {
      for (let v = 0; v < 4; v++) {
        richMask[ACTION_LAYOUT_BASE + v] = 1;
      }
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
        richMask[ACTION_DEPLOY_BENCH_BASE + i] = 1;
      }
    }
  }

  for (let i = 0; i < Math.min(NUM_CHOICE_SLOTS, optionActions.length); i++) {
    richMask[ACTION_PICK_OPTION_BASE + i] = 1;
  }
  if (kind === 'diy') {
    richMask[ACTION_END_PREP_READY] = 1;
  }
  if (kind === 'prep' && (own.canReady || hasType('g.ready') || optionActions.length === 0)) {
    richMask[ACTION_END_PREP_READY] = 1;
  }
  if (!richMask.some((x) => x === 1)) {
    richMask[ACTION_END_PREP_READY] = 1;
  }

  // ---- Structured StrongholdState ----
  const shopSlots = (own.shop?.slots || []).map((s, idx) => ({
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
    equipment_ids: (p.items || []).map((it) => String(it.id)),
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

  const teammatesState = isBlind
    ? []
    : otherPlayers.map((pl) => ({
        seat_index: Number(pl.seat || 0),
        hp: Math.max(0, Number(pl.lp || 0)),
        primary_bond: pl.bonds?.[0]?.bondId ? String(pl.bonds[0].bondId) : null,
        is_eliminated: !pl.alive,
      }));

  const ownHp = Math.max(0, Number(own.lp || 0));
  const teamHpTotal = isBlind
    ? ownHp
    : (pub.players || [])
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
    hp: ownHp,
    shield: 0,
    team_hp_total: teamHpTotal,
    deploy_limit: Math.max(1, Number(own.deployCap || 1)),
    remaining_seconds: Number(currentModeCfg?.prep_seconds ?? 70.0),
    shop_slots: shopSlots,
    bench_units: benchUnits,
    board_units: boardUnits,
    item_inventory: itemInventory,
    active_bonds: activeBonds,
    adaptation_choices: optionActions.slice(0, 8).map((a) => String(a.text || a.id)),
    teammates: teammatesState,
  };

  // ---- Next-wave preview summary ----
  const upcoming = Array.isArray(digest?.upcoming) ? digest.upcoming : [];
  let waveCount = 0;
  let waveFly = 0;
  let waveElite = 0;
  let waveUpper = 0;
  let waveHpSum = 0;
  let waveAtkSum = 0;
  let waveDefSum = 0;
  let waveResSum = 0;
  for (const item of upcoming) {
    const cnt = Math.max(1, Number(item?.count || 1));
    const en = item?.enemy || (item?.enemyKey ? match.gd.enemy(item.enemyKey)?.stats : null) || {};
    waveCount += cnt;
    if (item?.fly || en.motion === 'FLY') waveFly += cnt;
    if (item?.elite || item?.boss) waveElite += cnt;
    if (item?.gate === 'upper') waveUpper += cnt;
    waveHpSum += cnt * Number(en.maxHp || en.hp || 0);
    waveAtkSum += cnt * Number(en.atk || 0);
    waveDefSum += cnt * Number(en.def || 0);
    waveResSum += cnt * Number(en.res || 0);
  }
  const waveDenom = Math.max(1, waveCount);

  // ---- Own lastBattle stats ----
  const lastBattle = digest?.lastBattle || null;
  const lastUnitStatsByUid = new Map();
  let lastDmgTotal = 0;
  let lastBossDmg = 0;
  let lastHealTotal = 0;
  let lastLeaksTotal = 0;
  for (const u of lastBattle?.units || []) {
    if (u?.uid != null) lastUnitStatsByUid.set(String(u.uid), u);
    lastDmgTotal += Number(u?.dmgDealt || u?.damageDealt || 0);
    lastBossDmg += Number(u?.bossDamage || 0);
    lastHealTotal += Number(u?.healingDone || 0);
  }
  for (const lk of lastBattle?.leaks || []) {
    lastLeaksTotal += Number(lk?.count || 1);
  }

  // ---- v2 Full-Information Tensors ----
  const tickCfg = currentModeCfg?.tick_rate || {};
  const effectiveFps = isBossRound ? Number(tickCfg.boss_fps ?? 20) : Number(tickCfg.normal_fps ?? 30);
  const liveScale = typeof match.gd.enemyScale === 'function' ? match.gd.enemyScale(roundIndex) : null;
  const liveHpMul = Number(liveScale?.hpMul ?? 1.0);
  const liveAtkMul = Number(liveScale?.atkMul ?? 1.0);
  const liveSpeedMul = Number(liveScale?.speedMul ?? 1.0);
  const factionSet = new Set((match.factions || []).map(String));
  const equipRowCount = (own.temp || []).slice(0, 5).filter(Boolean).length;
  const overflowCount = Math.max(0, (own.temp || []).length - 5) + Number(own.stashCount || 0);
  const cmdView = ps?.command ? commandView(ps) : null;
  const cmdEffectId = cmdView?.effectId || '';

  const globalIds = [
    entityIdBucket(match.stageId),
    entityIdBucket(pub.bossId || match.bossId),
    entityIdBucket(own.bandId),
    entityIdBucket(cmdEffectId),
  ];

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
    own.bandId === 'band_cannot' ? 1.0 : 0.0,
    Math.min(2.0, ownHp / 45.0),
    Math.min(2.0, teamHpTotal / 180.0),
    Math.min(1.0, Number(own.pendingLp || 0) / 10.0),
    boardUnits.length / 8.0,
    state.deploy_limit / 8.0,
    benchUnits.length / 10.0,
    equipRowCount / 5.0,
    Math.min(1.0, overflowCount / 5.0),
    Math.min(1.0, roundIndex / Math.max(1, bossRound)),
    Math.min(3.0, liveHpMul / 5.0),
    Math.min(3.0, liveAtkMul / 3.0),
    liveSpeedMul / 1.5,
    effectiveFps / 30.0,
    stepInPrep / MAX_PREP_STEPS_PER_ROUND,
    (state.remaining_seconds || 0) / 70.0,
    richMask[ACTION_USE_COMMAND],
    optionActions.length > 0 ? 1.0 : 0.0,
    own.shop?.rewardOffer ? 1.0 : 0.0,
    Math.min(1.0, Object.keys(activeBonds).length / 10.0),
    Math.min(1.0, maxBondTier / 4.0),
    Math.min(2.0, totalLayers / 100.0),
    Math.min(1.0, Number(cmdView?.cooldown || 0) / 5.0),
    ...FACTION_KEYS.map((fk) => (factionSet.has(fk) ? 1.0 : 0.0)),
    Math.min(2.0, waveCount / 40.0),
    waveFly / waveDenom,
    waveElite / waveDenom,
    waveUpper / waveDenom,
    Math.min(3.0, waveHpSum / waveDenom / 20000.0),
    Math.min(3.0, waveAtkSum / waveDenom / 2000.0),
    Math.min(2.0, waveDefSum / waveDenom / 1000.0),
    Math.min(1.0, waveResSum / waveDenom / 100.0),
    poolByTier[1].cap > 0 ? poolByTier[1].left / poolByTier[1].cap : 0.0,
    poolByTier[2].cap > 0 ? poolByTier[2].left / poolByTier[2].cap : 0.0,
    poolByTier[3].cap > 0 ? poolByTier[3].left / poolByTier[3].cap : 0.0,
    poolByTier[4].cap > 0 ? poolByTier[4].left / poolByTier[4].cap : 0.0,
    poolByTier[5].cap > 0 ? poolByTier[5].left / poolByTier[5].cap : 0.0,
    poolByTier[6].cap > 0 ? poolByTier[6].left / poolByTier[6].cap : 0.0,
    poolTotalCap > 0 ? poolTotalLeft / poolTotalCap : 0.0,
    Math.min(3.0, lastDmgTotal / 1_000_000.0),
    Math.min(3.0, lastBossDmg / 1_000_000.0),
    Math.min(2.0, lastHealTotal / 200_000.0),
    Math.min(1.0, lastLeaksTotal / 10.0),
  ];

  // ---- bond_tokens: 26 x 18 ----
  const disabledSet = new Set([
    ...(match.disabledBonds?.drawn || []),
    ...(match.disabledBonds?.staticOff || []),
  ]);
  const shopBondCounts = new Map();
  for (const s of (own.shop?.slots || []).slice(0, NUM_SHOP_SLOTS)) {
    if (!s || s.sold || s.kind !== 'chess') continue;
    const rec = match.gd.chess(s.id);
    for (const bId of rec?.bonds || []) {
      shopBondCounts.set(bId, (shopBondCounts.get(bId) || 0) + 1);
    }
  }

  const allBondIds = [...(match.gd.bondIds || [])].slice(0, NUM_BOND_SLOTS);
  const bondTokens = [];
  const bondIds = [];
  const bondMask = [];
  for (let i = 0; i < NUM_BOND_SLOTS; i++) {
    const bId = allBondIds[i];
    if (!bId) {
      bondTokens.push(new Array(18).fill(0.0));
      bondIds.push(0);
      bondMask.push(0);
      continue;
    }
    const def = match.gd.bond(bId) || {};
    const cur = ownedBondMap.get(bId) || {};
    const cnt = Number(cur.count || 0);
    const tier = Number(cur.tier || 0);
    const layers = Number(cur.layers || 0);
    const thresholds = Array.isArray(def.thresholds) ? def.thresholds : [];
    const nextThresh = thresholds.find((th) => th > cnt) ?? 0;
    const gap = nextThresh > 0 ? nextThresh - cnt : 0;
    const maxReached = thresholds.length > 0 && cnt >= thresholds[thresholds.length - 1] ? 1.0 : 0.0;
    const poolInfo = poolByBond.get(bId) || { left: 0, cap: 0 };
    bondTokens.push([
      1.0,
      def.isCore ? 1.0 : 0.0,
      disabledSet.has(bId) ? 1.0 : 0.0,
      Math.min(1.0, cnt / 9.0),
      Math.min(1.0, tier / 4.0),
      Math.min(1.0, gap / 6.0),
      maxReached,
      Math.log1p(Math.max(0, layers)) / Math.log(1000.0),
      def.countsHand ? 1.0 : 0.0,
      def.countsGoldenOnly ? 1.0 : 0.0,
      Math.min(1.0, (shopBondCounts.get(bId) || 0) / 5.0),
      isBlind ? 0.0 : Math.min(1.0, (teammateBondPlayers.get(bId) || 0) / 3.0),
      isBlind ? 0.0 : Math.min(1.0, (teammateBondTierSum.get(bId) || 0) / 9.0),
      poolInfo.cap > 0 ? poolInfo.left / poolInfo.cap : 0.0,
      Math.min(1.0, (ownedBenchBondCounts.get(bId) || 0) / 6.0),
      Math.min(1.0, (ownedEliteBondCounts.get(bId) || 0) / 6.0),
      cnt > 0 && gap === 1 ? 1.0 : 0.0,
      thresholds.length / 4.0,
    ]);
    bondIds.push(entityIdBucket(bId));
    bondMask.push(1);
  }

  // ---- shop_tokens: 5 x 28 ----
  const shopTokens = [];
  const shopIds = [];
  const shopMask = [];
  for (let i = 0; i < NUM_SHOP_SLOTS; i++) {
    const s = own.shop?.slots?.[i];
    if (!s || s.sold) {
      shopTokens.push(new Array(28).fill(0.0));
      shopIds.push(0);
      shopMask.push(0);
      continue;
    }
    const isItem = s.kind === 'item';
    const rec = isItem ? match.gd.item(s.id) : match.gd.chess(s.id);
    const stats = rec?.stats || {};
    const tier = Number(match.gd.tierOf(s.id) || rec?.tier || 1);
    const price = Number(s.price || 0);
    const base = isItem ? s.id : match.gd.baseIdOf(s.id);
    const ownedCopies = ownedBaseCounts.get(base) || 0;
    const bonds = rec?.bonds || [];
    let bondHits = 0;
    let advancesTier = 0;
    for (const bId of bonds) {
      const cur = ownedBondMap.get(bId);
      const cnt = Number(cur?.count || 0);
      bondHits += cnt;
      const ths = match.gd.bond(bId)?.thresholds || [];
      if (ownedCopies === 0 && ths.includes(cnt + 1)) advancesTier = 1;
    }
    const poolLeft = !isItem && match.pool ? match.pool.left(base) : 0;
    const poolCap = !isItem && match.pool ? Math.max(1, match.pool.cap(base)) : 1;
    const mateCopies = isBlind || isItem ? 0 : teammateHoldingBase.get(base) || 0;

    shopTokens.push([
      1.0,
      isItem ? 1.0 : 0.0,
      s.frozen ? 1.0 : 0.0,
      tier / 6.0,
      price / 6.0,
      price <= state.gold ? 1.0 : 0.0,
      rec?.isGolden ? 1.0 : 0.0,
      (PROF_INDEX[rec?.profession] || 0) / 8.0,
      rec?.position === 'RANGED' ? 1.0 : 0.0,
      rec?.canHitFly ? 1.0 : 0.0,
      rec?.dmgType === 'arts' ? 1.0 : 0.0,
      rec?.dmgType === 'heal' ? 1.0 : 0.0,
      Math.min(2.0, Number(stats.maxHp || 0) / 5000.0),
      Math.min(2.0, Number(stats.atk || 0) / 1500.0),
      Math.min(2.0, Number(stats.def || 0) / 1000.0),
      Math.min(1.0, Number(stats.res || 0) / 100.0),
      Math.min(1.0, Number(stats.blockCnt || 0) / 4.0),
      Math.min(2.0, Number(stats.bat || 1.0) / 2.0),
      Math.min(1.0, ownedCopies / 3.0),
      ownedCopies === 2 ? 1.0 : 0.0,
      Math.min(1.0, bondHits / 10.0),
      advancesTier,
      bonds.length / 4.0,
      poolLeft / poolCap,
      Math.min(1.0, poolLeft / 12.0),
      rec?.giveBondId ? 1.0 : 0.0,
      Math.min(1.0, mateCopies / 6.0),
      richMask[i],
    ]);
    shopIds.push(entityIdBucket(base));
    shopMask.push(1);
  }

  // ---- unit_tokens: 23 x 36 (0..9 bench, 10..17 board, 18..22 equip row) ----
  const unitTokens = [];
  const unitIds = [];
  const unitMask = [];
  const encodeUnit = (p, areaCode, sellActionIdx, deployActionIdx) => {
    if (!p) {
      unitTokens.push(new Array(36).fill(0.0));
      unitIds.push(0);
      unitMask.push(0);
      return;
    }
    const isChess = p.kind === 'chess';
    const rec = isChess ? match.gd.chess(p.id) : match.gd.item(p.id);
    const stats = rec?.stats || {};
    const base = isChess ? match.gd.baseIdOf(p.id) : p.id;
    const bonds = rec?.bonds || [];
    const bondHits = bonds.reduce((acc, bId) => acc + Number(ownedBondMap.get(bId)?.count || 0), 0);
    const dir = String(p.dir || 'RIGHT').toUpperCase();
    const uStat = lastUnitStatsByUid.get(String(p.uid)) || {};
    const deployed = areaCode === 1;

    unitTokens.push([
      1.0,
      areaCode === 0 ? 1.0 : 0.0,
      areaCode === 1 ? 1.0 : 0.0,
      areaCode === 2 ? 1.0 : 0.0,
      isChess ? 1.0 : 0.0,
      Number(match.gd.tierOf(p.id) || 1) / 6.0,
      rec?.isGolden ? 1.0 : 0.0,
      Math.min(2.0, (p.items || []).length / 2.0),
      deployed && Number.isInteger(p.row) ? p.row / 15.0 : 0.0,
      deployed && Number.isInteger(p.col) ? p.col / 15.0 : 0.0,
      dir === 'RIGHT' ? 1.0 : 0.0,
      dir === 'UP' ? 1.0 : 0.0,
      dir === 'DOWN' ? 1.0 : 0.0,
      dir === 'LEFT' ? 1.0 : 0.0,
      (PROF_INDEX[rec?.profession] || 0) / 8.0,
      rec?.position === 'RANGED' ? 1.0 : 0.0,
      rec?.canHitFly ? 1.0 : 0.0,
      rec?.dmgType === 'arts' ? 1.0 : 0.0,
      rec?.dmgType === 'heal' ? 1.0 : 0.0,
      Math.min(2.0, Number(stats.maxHp || 0) / 5000.0),
      Math.min(2.0, Number(stats.atk || 0) / 1500.0),
      Math.min(2.0, Number(stats.def || 0) / 1000.0),
      Math.min(1.0, Number(stats.res || 0) / 100.0),
      Math.min(1.0, Number(stats.blockCnt || 0) / 4.0),
      Math.min(2.0, Number(stats.bat || 1.0) / 2.0),
      Math.min(1.0, Number(stats.cost || 0) / 35.0),
      Math.min(1.0, Number(stats.respawnTime || 0) / 80.0),
      Math.min(1.0, (ownedBaseCounts.get(base) || 0) / 3.0),
      Math.min(1.0, bondHits / 10.0),
      Math.min(3.0, Number(uStat.dmgDealt || uStat.damageDealt || 0) / 500_000.0),
      Math.min(3.0, Number(uStat.bossDamage || 0) / 500_000.0),
      Math.min(2.0, Number(uStat.dmgTaken || 0) / 100_000.0),
      Math.min(2.0, Number(uStat.healingDone || 0) / 100_000.0),
      Math.min(1.0, Number(uStat.deaths || 0) / 3.0),
      sellActionIdx >= 0 ? richMask[sellActionIdx] || 0 : 0,
      deployActionIdx >= 0 ? richMask[deployActionIdx] || 0 : 0,
    ]);
    unitIds.push(entityIdBucket(base));
    unitMask.push(1);
  };

  for (let i = 0; i < 10; i++) {
    encodeUnit(
      own.hand?.[i] || null,
      0,
      ACTION_SELL_BENCH_BASE + i,
      i < 5 ? ACTION_DEPLOY_BENCH_BASE + i : -1
    );
  }
  for (let i = 0; i < 8; i++) encodeUnit(own.board?.[i] || null, 1, ACTION_SELL_BOARD_BASE + i, -1);
  for (let i = 0; i < 5; i++) encodeUnit(own.temp?.[i] || null, 2, ACTION_DESTROY_EQUIP_BASE + i, -1);

  // ---- choice_tokens: 64 x 24 ----
  const teammateHasGoliath = !isBlind && teammateBandIds.has('band_sarkazb');
  const teammateHasTouch = !isBlind && teammateBandIds.has('band_amedic');
  const choiceTokens = [];
  const choiceIds = [];
  const choiceMask = [];
  for (let i = 0; i < NUM_CHOICE_SLOTS; i++) {
    const act = optionActions[i];
    const extra = i === EXTRA_SHOP_CHOICE && kind === 'prep' && !optionActions.length && own.shop?.slots?.[NUM_SHOP_SLOTS];
    if (extra && !extra.sold) {
      const token = new Array(24).fill(0);
      token[0] = token[14] = 1;
      token[10] = extra.price / 10;
      token[11] = (match.gd.item(extra.id)?.tier || 1) / 6;
      token[23] = richMask[ACTION_PICK_OPTION_BASE + i];
      choiceTokens.push(token);
      choiceIds.push(entityIdBucket(extra.id));
      choiceMask.push(1);
      continue;
    }
    if (!act) {
      choiceTokens.push(new Array(24).fill(0.0));
      choiceIds.push(0);
      choiceMask.push(0);
      continue;
    }
    const intent = act.intent || {};
    const t = intent.t || '';
    const isBand = t === 'g.band';
    const isDiy = t === 'g.diySlot';
    const diyOpt = act.diyOpt || null;
    const bandRec = isBand && intent.bandId ? match.gd.band(intent.bandId) : null;
    const card =
      kind === 'card'
        ? pub.sp?.cards?.find((c) => c.idx === intent.idx)
        : own.personalChoice?.cards?.[intent.idx];
    const rewardSlot = t === 'g.reward' ? own.shop?.rewardOffer?.slots?.[intent.idx] : null;
    const entityKey =
      (isDiy ? intent.charId || intent.slotId : null) ||
      intent.bandId ||
      rewardSlot?.id ||
      card?.effectId ||
      card?.id ||
      act.text ||
      act.id;
    const bandBonds = bandRec?.bondIds || [];
    const bandDisabled = bandBonds.some((b) => disabledSet.has(b)) ? 1.0 : 0.0;
    const synergyFlag =
      !isBlind && isBand && intent.bandId === 'band_amedic' && teammateHasGoliath && !teammateHasTouch
        ? 1.0
        : 0.0;
    const takenFlag = !isBlind && isBand && teammateBandIds.has(String(intent.bandId)) ? 1.0 : 0.0;

    let rewardMerge = 0.0;
    let rewardBondHits = 0.0;
    if (isDiy && diyOpt?.rec) {
      const ownBandBonds = new Set(match.gd.band(own.bandId)?.bondIds || []);
      const diyBonds = diyOpt.rec.bonds || [];
      const activeHits = diyBonds.filter((b) => !disabledSet.has(b)).length;
      const bandMatch = diyBonds.some((b) => ownBandBonds.has(b)) ? 1.0 : 0.0;
      rewardMerge = bandMatch;
      rewardBondHits = Math.min(1.0, activeHits / 3.0);
    } else if (rewardSlot?.id) {
      const rBase = match.gd.baseIdOf(rewardSlot.id);
      if ((ownedBaseCounts.get(rBase) || 0) === 2) rewardMerge = 1.0;
      const rRec = match.gd.chess(rewardSlot.id);
      rewardBondHits = Math.min(
        1.0,
        (rRec?.bonds || []).reduce((acc, bId) => acc + Number(ownedBondMap.get(bId)?.count || 0), 0) /
          10.0
      );
    }

    choiceTokens.push([
      1.0,
      isBand ? 1.0 : 0.0,
      t === 'g.choice' && kind === 'card' ? 1.0 : 0.0,
      t === 'g.reward' ? 1.0 : 0.0,
      t === 'g.choice' && kind === 'prep' ? 1.0 : 0.0,
      t === 'g.offer' ? 1.0 : 0.0,
      t === 'g.commandChoice' ? 1.0 : 0.0,
      bandRec ? Math.min(1.5, Number(bandRec.totalHp || 28) / 45.0) : 0.0,
      bandRec?.skills?.length ? 1.0 : 0.0,
      bandDisabled,
      Number(card?.price || 0) / 10.0,
      Number(diyOpt?.tier || card?.tier || rewardSlot?.tier || 1) / 6.0,
      Number(card?.killChance ?? 0.5),
      card?.kind === 'bounty' ? 1.0 : 0.0,
      card?.kind === 'item' ? 1.0 : 0.0,
      card?.kind === 'tactic' ? 1.0 : 0.0,
      synergyFlag,
      takenFlag,
      rewardMerge,
      rewardBondHits,
      bandRec?.modeTypeList?.includes('MULTI') ? 1.0 : 0.0,
      i / NUM_CHOICE_SLOTS,
      isDiy ? 1.0 : 0.0,
      richMask[ACTION_PICK_OPTION_BASE + i],
    ]);
    choiceIds.push(entityIdBucket(entityKey));
    choiceMask.push(1);
  }

  // ---- teammate_tokens: 3 x 24 (strictly zeroed & masked out in blind mode!) ----
  const myBondSet = new Set(Object.keys(activeBonds));
  const teammateTokens = [];
  const teammateIds = [];
  const teammateMask = [];
  for (let i = 0; i < NUM_TEAMMATE_SLOTS; i++) {
    const pl = isBlind ? null : otherPlayers[i] || null;
    if (!pl) {
      teammateTokens.push(new Array(24).fill(0.0));
      teammateIds.push(0);
      teammateMask.push(0);
      continue;
    }
    const tBonds = (pl.bonds || []).filter((b) => b && Number(b.count || 0) > 0);
    const tBondIds = tBonds.map((b) => String(b.bondId));
    const overlap = tBondIds.filter((b) => myBondSet.has(b)).length;
    const tLayers = tBonds.reduce((acc, b) => acc + Number(b.layers || 0), 0);
    const tMaxTier = tBonds.reduce((acc, b) => Math.max(acc, Number(b.tier || 0)), 0);
    const matePs = match.players.get(pl.playerId);
    const mateBoard = matePs?.board ? [...matePs.board.values()] : pl.board || [];
    const mateShopLevel = Number(pl.shopLevel ?? matePs?.shop?.level ?? pl.level ?? 1);
    const mateBoardCount = Number(pl.boardCount ?? matePs?.deployCount ?? pl.deployCount ?? 0);
    const mateBossDmg = Number(matePs?.stats?.bossDamage || 0);
    const myBossDmg = Number(ps?.stats?.bossDamage || 0);
    const mateTotalDmg = Number(matePs?.stats?.dmgDealt || 0);

    teammateTokens.push([
      1.0,
      pl.alive ? 1.0 : 0.0,
      Math.min(2.0, Number(pl.lp || 0) / 45.0),
      Math.min(1.0, Number(pl.pendingLp || 0) / 10.0),
      mateShopLevel / 6.0,
      mateBoardCount / 8.0,
      Math.min(1.0, tBonds.length / 8.0),
      Math.min(1.0, tMaxTier / 4.0),
      Math.min(2.0, tLayers / 100.0),
      Math.min(1.0, overlap / 4.0),
      Math.min(1.0, Number(pl.uniteLeft || 0) / 10.0),
      pl.perfectStreak ? Math.min(1.0, Number(pl.perfectStreak) / 5.0) : 0.0,
      Math.min(3.0, mateBossDmg / 1_000_000.0),
      Math.min(3.0, mateTotalDmg / 1_000_000.0),
      mateBossDmg > myBossDmg ? 1.0 : 0.0,
      Math.max(-1.0, Math.min(1.0, (mateBossDmg - myBossDmg) / 1_000_000.0)),
      pl.bandId === 'band_goliath' ? 1.0 : 0.0,
      pl.bandId === 'band_touch' ? 1.0 : 0.0,
      mateBoard.filter((u) => match.gd.isGolden(u.id)).length / 8.0,
      Number(pl.seat || 0) / 4.0,
      pl.ready ? 1.0 : 0.0,
      0.0,
      0.0,
      0.0,
    ]);
    teammateIds.push(entityIdBucket(pl.bandId || pl.playerId));
    teammateMask.push(1);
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
        pool_total_left: poolTotalLeft,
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
        choices: optionActions.slice(0, 12).map((a, idx) => ({ idx, text: String(a.text || a.id) })),
        players: (pub.players || []).map((pl) => {
          const matePs = match.players.get(pl.playerId);
          return {
            seat: Number(pl.seat || 0),
            name: String(pl.name || pl.playerId),
            is_self: pl.playerId === pid,
            band: String(match.gd.band(pl.bandId)?.name || pl.bandId || '-'),
            lp: Math.max(0, Number(pl.lp || 0)),
            alive: Boolean(pl.alive),
            level: Number(pl.shopLevel ?? matePs?.shop?.level ?? pl.level ?? 1),
            units: Number(pl.boardCount ?? matePs?.deployCount ?? pl.deployCount ?? 0),
            bonds: (pl.bonds || [])
              .filter((b) => b && Number(b.tier || 0) > 0)
              .map((b) => String(match.gd.bond(b.bondId)?.name || b.bondId))
              .slice(0, 3),
          };
        }),
      }
    : null;

  return {
    state,
    legacyMask,
    richMask,
    tensors: {
      global_vec: globalVec,
      global_ids: globalIds,
      bond_tokens: bondTokens,
      bond_ids: bondIds,
      bond_mask: bondMask,
      shop_tokens: shopTokens,
      shop_ids: shopIds,
      shop_mask: shopMask,
      unit_tokens: unitTokens,
      unit_ids: unitIds,
      unit_mask: unitMask,
      choice_tokens: choiceTokens,
      choice_ids: choiceIds,
      choice_mask: choiceMask,
      teammate_tokens: teammateTokens,
      teammate_ids: teammateIds,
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

  if (kind === 'diy') {
    const current = pendingDiyBringBySeat.get(pid) || [];
    if (actionId === ACTION_END_PREP_READY) {
      return match.handle(pid, { t: 'g.diyBring', slots: current });
    }
    if (actionId >= ACTION_PICK_OPTION_BASE && actionId < NUM_RICH_ACTIONS) {
      const legal = legalRemainingDiySlots(ps);
      const chosen = legal[actionId - ACTION_PICK_OPTION_BASE];
      if (!chosen) return { ok: false, error: 'INVALID_DIY_SLOT' };
      const updated = [...current, chosen.slotId];
      pendingDiyBringBySeat.set(pid, updated);
      if (legalRemainingDiySlots(ps).length === 0) {
        return match.handle(pid, { t: 'g.diyBring', slots: updated });
      }
      return { ok: true };
    }
    return { ok: false, error: 'INVALID_DIY_ACTION' };
  }

  if (kind === 'prep') {
    prepStepsBySeat.set(pid, (prepStepsBySeat.get(pid) ?? 0) + 1);
  }

  if (actionId >= 0 && actionId < NUM_SHOP_SLOTS) {
    return match.handle(pid, { t: 'g.buy', slot: actionId });
  }
  if (actionId === ACTION_REFRESH) return match.handle(pid, { t: 'g.refresh' });
  if (actionId === ACTION_UPGRADE) return match.handle(pid, { t: 'g.levelUp' });
  if (actionId === ACTION_FREEZE) {
    freezeBlockedShopBySeat.set(pid, shopFreezeKey(own));
    return match.handle(pid, { t: 'g.freeze' });
  }
  if (actionId >= ACTION_SELL_BENCH_BASE && actionId < ACTION_SELL_BOARD_BASE) {
    const piece = own.hand?.[actionId - ACTION_SELL_BENCH_BASE];
    if (!piece) return { ok: false, error: 'EMPTY_BENCH_SLOT' };
    return match.handle(pid, { t: piece.kind === 'item' ? 'g.destroy' : 'g.sell', uid: piece.uid });
  }
  if (actionId >= ACTION_SELL_BOARD_BASE && actionId < ACTION_DESTROY_EQUIP_BASE) {
    const piece = own.board?.[actionId - ACTION_SELL_BOARD_BASE];
    if (!piece) return { ok: false, error: 'EMPTY_BOARD_SLOT' };
    return match.handle(pid, { t: 'g.sell', uid: piece.uid });
  }
  if (actionId >= ACTION_DESTROY_EQUIP_BASE && actionId < ACTION_USE_COMMAND) {
    const piece = own.temp?.[actionId - ACTION_DESTROY_EQUIP_BASE];
    if (!piece) return { ok: false, error: 'EMPTY_EQUIP_SLOT' };
    return match.handle(pid, { t: 'g.destroy', uid: piece.uid });
  }
  if (actionId === ACTION_USE_COMMAND) {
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
  if (actionId === ACTION_AUTO_EQUIP) {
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
  if (actionId >= ACTION_LAYOUT_BASE && actionId < ACTION_DEPLOY_BENCH_BASE) {
    const v = actionId - ACTION_LAYOUT_BASE;
    layoutBlockedStateBySeat.set(pid, match?.round || 0);
    return applyLayoutVariant(match, ps, v);
  }
  if (actionId >= ACTION_DEPLOY_BENCH_BASE && actionId < ACTION_END_PREP_READY) {
    const piece = own.hand?.[actionId - ACTION_DEPLOY_BENCH_BASE];
    if (!piece) return { ok: false, error: 'EMPTY_BENCH_SLOT' };
    const moveAct = actions.find(
      (a) => a.intent?.t === 'g.move' && a.intent.uid === piece.uid && a.intent?.to?.area === 'board'
    );
    if (!moveAct) return { ok: false, error: 'NO_LEGAL_TILE' };
    return match.handle(pid, moveAct.intent);
  }
  if (actionId === ACTION_END_PREP_READY) {
    let guard = 0;
    while (guard++ < 8 && !ps.ready) {
      const cur = ps.privateView();
      if (cur.personalChoice) {
        match.handle(pid, { t: 'g.choice', idx: 0, choiceId: cur.personalChoice.id });
      } else if (cur.commandDraft) {
        match.handle(pid, { t: 'g.commandChoice', choiceId: cur.commandDraft.id, idx: 0 });
      } else if (cur.shop?.rewardOffer?.slots?.some((s) => s && !s.sold)) {
        const idx = cur.shop.rewardOffer.slots.findIndex((s) => s && !s.sold);
        match.handle(pid, { t: 'g.reward', idx });
      } else {
        break;
      }
    }
    if (currentModeCfg?.auto_assist_on_ready !== false) {
      try {
        const hasAnyChess =
          (ps.hand || []).some((p) => p && p.kind === 'chess') || (ps.board?.size || 0) > 0;
        const alreadyLaidOut = layoutBlockedStateBySeat.get(pid) === (match?.round || 0);
        // Always run arrange() unless the policy explicitly picked a layout variant this round:
        // once deployCount reaches 8, newly bought Tier-4/5/6 bench carries must swap onto the board.
        if (hasAnyChess && !alreadyLaidOut) {
          arrange(match, ps);
        }
      } catch {
        // Ignore arrange failure when no legal tiles exist
      }
      try {
        const hasIdleItem =
          (ps.temp || []).some((p) => p && p.kind === 'item') ||
          (ps.hand || []).some((p) => p && p.kind === 'item');
        if (hasIdleItem && [...ps.allChess()].length > 0) {
          equipItems(match, ps);
        }
      } catch {
        // Ignore equip failure when all equipment slots are full
      }
    }
    return match.handle(pid, { t: 'g.ready', ready: true });
  }
  if (actionId >= ACTION_PICK_OPTION_BASE && actionId < NUM_RICH_ACTIONS) {
    const options = buildOptionIntents(kind, actions);
    if (kind === 'prep' && !options.length && actionId === ACTION_PICK_OPTION_BASE + EXTRA_SHOP_CHOICE) {
      return match.handle(pid, { t: 'g.buy', slot: NUM_SHOP_SLOTS });
    }
    const chosen = options[actionId - ACTION_PICK_OPTION_BASE];
    if (!chosen) return { ok: false, error: 'INVALID_OPTION' };
    return match.handle(pid, chosen.intent);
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
    intent = buildOptionIntents(kind, actions)[0]?.intent ?? null;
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
    return executeRichAction(pid, ACTION_END_PREP_READY);
  } else if (k === 'noop') {
    if (kind === 'band' || kind === 'card') {
      intent = buildOptionIntents(kind, actions)[0]?.intent ?? null;
    } else if (kind === 'diy') {
      return match.handle(pid, { t: 'g.diyBring', slots: match._diyChoice(ps) });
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
  layoutBlockedStateBySeat = new Map();
  freezeBlockedShopBySeat = new Map();
  pendingDiyBringBySeat = new Map();
  includeViz = Boolean(msg.include_viz);
  fastObs = Boolean(msg.fast_obs);
  binaryObs = Boolean(msg.binary_obs);
  recordBattleFrames = Boolean(msg.record_battle_frames);
  battleFrameStride = Math.max(1, Math.min(15, Number(msg.frame_stride ?? 3)));
  recordedBattlesBuffer = [];
  battleTickLog = [];

  currentModeCfg = msg.mode || {};
  const gameVersion = currentModeCfg.game_version || BOOT_VERSION;
  const fmt = String(currentModeCfg.match_format || 'alliance');
  const isAlliance = fmt === 'alliance';
  const roomMode = isAlliance ? 'coop' : 'solo';
  const diffKey = String(currentModeCfg.difficulty || (fmt === 'solo_rapid' ? 'fast' : 'ultimate'));
  const difficulty = DIFF_MAP[diffKey] || 'ABYSS';
  const numSeats = isAlliance ? Math.max(1, Math.min(4, Number(currentModeCfg.num_seats || 4))) : 1;
  const seed = Number.isInteger(msg.seed) ? msg.seed : 1;

  const requestedSeats =
    Array.isArray(msg.controlled_seats) && msg.controlled_seats.length
      ? msg.controlled_seats.map(Number).filter((s) => s >= 0 && s < numSeats)
      : [0];
  const controlledSet = new Set(requestedSeats.length ? requestedSeats : [0]);

  const data = getVersionData(gameVersion, { log: SILENT_LOG });
  if (versionOfData(getData()) !== gameVersion) {
    setData(data);
    rememberOfficialBounds(data);
  }
  let resolvedModeId = currentModeCfg.mode_id || null;
  if (!resolvedModeId) {
    if (fmt === 'solo_rapid' && data.config?.modes?.mode_single_funny) {
      resolvedModeId = 'mode_single_funny';
    } else {
      resolvedModeId = officialModeId(data.config, roomMode, difficulty);
    }
  }
  const resolvedDiff = data.config?.modes?.[resolvedModeId]?.difficulty || difficulty;
  const botStrategySeats = resolveTeammateStrategySeats(currentModeCfg, seed, numSeats, controlledSet);

  const loadoutCfg =
    msg.loadout && typeof msg.loadout === 'object' && Object.keys(msg.loadout).length
      ? msg.loadout
      : null;
  const diyCfg =
    msg.diy && typeof msg.diy === 'object' && Object.keys(msg.diy).length ? msg.diy : null;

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
      ...(isControlled && loadoutCfg ? { loadout: loadoutCfg } : {}),
      ...(isControlled && diyCfg ? { diy: diyCfg } : {}),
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
    difficulty: resolvedDiff,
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
  const omitLegacy = fastObs && !includeViz;
  const binPayload = binaryObs ? packObsBinary(obs.tensors, obs.richMask) : null;
  return {
    _binPayload: binPayload,
    active_seat: Number(match.players.get(pid)?.seat || 0),
    state: omitLegacy ? null : obs.state,
    action_mask: omitLegacy ? null : obs.legacyMask,
    ...(binaryObs
      ? { bin_obs_bytes: OBS_BIN_BYTES }
      : { rich_action_mask: obs.richMask, tensors: obs.tensors }),
    info: {
      game_version: gameVersion,
      data_singleton_version: versionOfData(getData()),
      mode_id: resolvedModeId,
      stage_id: match.stageId,
      boss_id: match.bossId,
      decision_kind: kind,
      legal_intents_count: obs.actionsCount,
      boss_fps: Number(currentModeCfg?.tick_rate?.boss_fps ?? 20),
      normal_fps: Number(currentModeCfg?.tick_rate?.normal_fps ?? 30),
      teammate_strategies: botStrategySeats,
      teammate_visibility: String(currentModeCfg?.teammate_visibility || 'full'),
      loadout_count: loadoutCfg ? Object.keys(loadoutCfg).length : 0,
      diy_roster_count: diyCfg ? Object.keys(diyCfg).length : 0,
      ...(obs.viz ? { viz: obs.viz } : {}),
    },
  };
}

function computeTerminalBossRewards(summaryObj, matchObj, modeCfg) {
  const rc = modeCfg?.reward || {};
  const victoryBase = Number(rc.victory_base_bonus ?? 6.0);
  const elimPenalty = Number(rc.elimination_penalty ?? 0.0);
  const defeatProgW = Number(rc.defeat_boss_progress_weight ?? 1.5);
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
        : Array.from(
            { length: n },
            (_, i) => rankTable[0] + ((rankTable[3] - rankTable[0]) * i) / (n - 1)
          );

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
  const psBefore = match.players.get(actingPid);
  const goldBefore = Math.max(0, Number(psBefore?.funds || 0));
  const goldenBefore = countGoldenUnits(psBefore);
  const isReadyAction =
    msg.rich_action_id === ACTION_END_PREP_READY || msg.action?.kind === 'start_battle';

  const execRes =
    msg.rich_action_id != null
      ? executeRichAction(actingPid, Number(msg.rich_action_id))
      : executeLegacyAction(actingPid, msg.action || { kind: 'noop' });

  const psAfterAction = match.players.get(actingPid);
  const goldenDelta = Math.max(0, countGoldenUnits(psAfterAction) - goldenBefore);

  const next = advanceUntilDecision();
  const nextPid = next?.playerId || actingPid;
  const ps = match.players.get(actingPid);
  const nowRound = Math.max(1, Number(match.round || 1));
  const nowLp = Math.max(0, Number(ps?.lp || 0));
  const prevRound = lastRoundBySeat.get(actingPid) ?? 1;
  const prevLp = lastLpBySeat.get(actingPid) ?? nowLp;

  const rc = currentModeCfg?.reward || {};
  const shapingScale = Math.max(0, Math.min(1, Number(rc.shaping_scale ?? 1.0)));

  let coopReward = 0.0;
  let compReward = 0.0;

  const bossRound = Math.max(1, Number(match?.gd?.bossRound || 14));
  if (ps?.alive && nowRound > prevRound) {
    const baseClear = Number(rc.round_clear_bonus ?? 0.16);
    const useConvex = rc.round_clear_convex !== false;
    for (let r = prevRound + 1; r <= nowRound; r++) {
      const w = useConvex ? (Math.min(r, bossRound) / bossRound) ** 2 : 1.0;
      coopReward += baseClear * w;
    }
    const perfectBonus = Number(rc.perfect_round_bonus ?? 0.0);
    if (perfectBonus > 0 && nowLp === prevLp) coopReward += perfectBonus;
  }
  if (nowLp < prevLp) {
    const lpPenalty = Number(rc.lp_loss_penalty ?? 0.0);
    if (lpPenalty > 0) coopReward -= lpPenalty * (prevLp - nowLp);
  }
  if (!execRes?.ok && !execRes?.noop) {
    coopReward -= 0.01;
  }

  // Annealed early exploration shaping (decays to 0.0 over training)
  if (shapingScale > 0) {
    const mergeBonus = Number(rc.shaping_merge_bonus ?? 0.0);
    if (goldenDelta > 0 && mergeBonus > 0) {
      coopReward += shapingScale * mergeBonus * goldenDelta;
    }
    if (isReadyAction && psBefore?.bandId !== 'band_cannot' && goldBefore >= 3) {
      coopReward -=
        shapingScale * Number(rc.shaping_unspent_gold_penalty ?? 0.005) * Math.min(15, goldBefore);
    }
  }

  const terminated = Boolean(summary) || next === null;
  let terminalByPid = null;
  if (terminated) {
    if (summary) {
      terminalByPid = computeTerminalBossRewards(summary, match, currentModeCfg);
      const mine = terminalByPid[actingPid];
      if (mine) {
        compReward += mine.competitiveBonus;
        coopReward += mine.terminalReward - mine.competitiveBonus;
      }
    } else if (!ps?.alive) {
      coopReward -= Number(rc.elimination_penalty ?? 0.0);
    }
  }

  const reward = coopReward + compReward;
  lastRoundBySeat.set(actingPid, nowRound);
  lastLpBySeat.set(actingPid, nowLp);

  const obs = buildRichObservation(nextPid, terminated ? null : next?.kind || null);
  const pSummary = summary?.players?.find((p) => p.playerId === actingPid);
  const myTerm = terminalByPid?.[actingPid] || null;
  const seatTerminalRewards = {};
  const seatCoopTerminalRewards = {};
  const seatCompTerminalRewards = {};
  const seatBossShares = {};
  const seatBossRanks = {};
  const seatIsMvp = {};
  if (terminalByPid) {
    for (const entry of Object.values(terminalByPid)) {
      const key = `seat_${entry.seat}`;
      seatTerminalRewards[key] = entry.terminalReward;
      seatCoopTerminalRewards[key] = entry.terminalReward - entry.competitiveBonus;
      seatCompTerminalRewards[key] = entry.competitiveBonus;
      seatBossShares[key] = entry.bossShare;
      seatBossRanks[key] = entry.bossRank;
      seatIsMvp[key] = Boolean(entry.isMvp);
    }
  }
  const flushedBattles = recordedBattlesBuffer.length ? recordedBattlesBuffer.splice(0) : null;
  const omitLegacy = fastObs && !includeViz;
  const binPayload = binaryObs ? packObsBinary(obs.tensors, obs.richMask) : null;
  return {
    _binPayload: binPayload,
    acting_seat: Number(psBefore?.seat ?? 0),
    active_seat: Number(match.players.get(nextPid)?.seat || 0),
    state: omitLegacy ? null : obs.state,
    reward,
    terminated,
    action_mask: omitLegacy ? null : obs.legacyMask,
    ...(binaryObs
      ? { bin_obs_bytes: OBS_BIN_BYTES }
      : { rich_action_mask: obs.richMask, tensors: obs.tensors }),
    info: {
      exec_ok: Boolean(execRes?.ok),
      exec_error: execRes?.error ?? null,
      acting_seat: Number(psBefore?.seat ?? 0),
      decision_kind: next?.kind ?? null,
      legal_intents_count: obs.actionsCount,
      coop_reward: coopReward,
      comp_reward: compReward,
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
      diy_bring: Array.isArray(ps?.diyBring) ? [...ps.diyBring] : [],
      ...(match.simErrors > 0 && match.simErrorLog?.size
        ? {
            sim_error_samples: [...match.simErrorLog.values()].slice(0, 3).map((entry) => ({
              label: String(entry.label || ''),
              who: String(entry.who || ''),
              message: String(entry.message || ''),
              count: Number(entry.count || 0),
            })),
          }
        : {}),
      ...(terminalByPid
        ? {
            seat_terminal_rewards: seatTerminalRewards,
            seat_coop_terminal_rewards: seatCoopTerminalRewards,
            seat_comp_terminal_rewards: seatCompTerminalRewards,
            seat_boss_shares: seatBossShares,
            seat_boss_ranks: seatBossRanks,
            seat_is_mvp: seatIsMvp,
          }
        : {}),
      ...(obs.viz ? { viz: obs.viz } : {}),
      ...(flushedBattles ? { battles: flushedBattles } : {}),
    },
  };
}

function handleCollectBcEpisode(msg) {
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
  layoutBlockedStateBySeat = new Map();
  freezeBlockedShopBySeat = new Map();
  pendingDiyBringBySeat = new Map();
  includeViz = false;
  fastObs = true;
  binaryObs = true;
  recordBattleFrames = false;
  recordedBattlesBuffer = [];
  battleTickLog = [];

  currentModeCfg = msg.mode || {};
  const gameVersion = currentModeCfg.game_version || BOOT_VERSION;
  const fmt = String(currentModeCfg.match_format || 'alliance');
  const isAlliance = fmt === 'alliance';
  const roomMode = isAlliance ? 'coop' : 'solo';
  const diffKey = String(currentModeCfg.difficulty || (fmt === 'solo_rapid' ? 'fast' : 'ultimate'));
  const difficulty = DIFF_MAP[diffKey] || 'ABYSS';
  const numSeats = isAlliance ? Math.max(1, Math.min(4, Number(currentModeCfg.num_seats || 4))) : 1;
  const seed = Number.isInteger(msg.seed) ? msg.seed : 1;
  const gamma = Number(msg.gamma ?? 0.995);
  const minRoundsKeep = Number(msg.min_rounds_keep ?? 0);
  const keepVictoryOnly = Boolean(msg.keep_victory_only);
  const botRehearsal = Math.max(0, Math.min(8, Number(msg.bot_rehearsal ?? 0)));

  const data = getVersionData(gameVersion, { log: SILENT_LOG });
  if (versionOfData(getData()) !== gameVersion) {
    setData(data);
    rememberOfficialBounds(data);
  }
  let resolvedModeId = currentModeCfg.mode_id || null;
  if (!resolvedModeId) {
    if (fmt === 'solo_rapid' && data.config?.modes?.mode_single_funny) {
      resolvedModeId = 'mode_single_funny';
    } else {
      resolvedModeId = officialModeId(data.config, roomMode, difficulty);
    }
  }
  const resolvedDiff = data.config?.modes?.[resolvedModeId]?.difficulty || difficulty;
  const rawStrats =
    Array.isArray(currentModeCfg?.teammate_strategies) && currentModeCfg.teammate_strategies.length
      ? currentModeCfg.teammate_strategies.map((s) => String(s).trim().toLowerCase()).filter(Boolean)
      : ['legacy'];

  const seatStratNames = {};
  for (let s = 0; s < numSeats; s++) {
    let chosen = rawStrats[s % rawStrats.length];
    if (chosen === 'mixed') {
      const poolIdx = Math.abs((seed * 3 + s) | 0) % VALID_BUILTIN_STRATEGIES.length;
      chosen = VALID_BUILTIN_STRATEGIES[poolIdx];
    }
    if (!VALID_BUILTIN_STRATEGIES.includes(chosen)) chosen = 'legacy';
    seatStratNames[String(s)] = chosen;
  }

  const loadoutCfg =
    msg.loadout && typeof msg.loadout === 'object' && Object.keys(msg.loadout).length
      ? msg.loadout
      : null;

  const recordsByPid = new Map();
  const inRecordByPid = new Map();
  const equipRecKeyByPid = new Map();
  const seats = [];
  controlledIds = [];
  for (let i = 0; i < numSeats; i++) {
    const pid = `bc_${i}`;
    controlledIds.push(pid);
    recordsByPid.set(pid, []);
    inRecordByPid.set(pid, false);
    seats.push({
      seat: i,
      playerId: pid,
      name: `BC-${i}(${seatStratNames[String(i)]})`,
      isBot: true,
      connected: true,
      ...(loadoutCfg ? { loadout: loadoutCfg } : {}),
    });
  }

  const recordStep = (pid, kind, actionId) => {
    if (!match || summary || inRecordByPid.get(pid)) return;
    if (!Number.isInteger(actionId) || actionId < 0 || actionId >= NUM_RICH_ACTIONS) return;
    inRecordByPid.set(pid, true);
    try {
      const obs = buildRichObservation(pid, kind);
      if (obs.richMask[actionId] !== 1) return;
      const binCopy = Buffer.from(packObsBinary(obs.tensors, obs.richMask));
      recordsByPid.get(pid).push({
        obsBin: binCopy,
        actionId,
        round: Math.max(1, Number(match.round || 1)),
      });
    } catch {
      // Skip any rare mid-mutation snapshot exception cleanly
    } finally {
      inRecordByPid.set(pid, false);
    }
  };

  const botStrategySeats = {};
  for (let s = 0; s < numSeats; s++) {
    const baseName = seatStratNames[String(s)];
    const baseStrat = getBotStrategy(baseName);
    botStrategySeats[String(s)] = defineBotStrategy({
      id: `rec-${baseName}-${s}`,
      base: baseStrat,
      pickBand(m, ps) {
        const pid = ps.playerId;
        let obs = null;
        let optActions = [];
        try {
          obs = buildRichObservation(pid, 'band');
          const d = lastDigestBySeat.get(pid);
          optActions = buildOptionIntents('band', d?.actions || []);
        } catch {
          obs = null;
        }
        const chosenId = baseStrat.pickBand(m, ps);
        if (obs && chosenId) {
          const idx = optActions.findIndex(
            (a) => a.intent?.t === 'g.band' && a.intent.bandId === chosenId
          );
          if (idx >= 0) {
            const aid = ACTION_PICK_OPTION_BASE + idx;
            if (obs.richMask[aid] === 1) {
              recordsByPid.get(pid)?.push({
                obsBin: Buffer.from(packObsBinary(obs.tensors, obs.richMask)),
                actionId: aid,
                round: Math.max(1, Number(m.round || 1)),
              });
            }
          }
        }
        return chosenId;
      },
      pickCard(m, ps, cards, available) {
        const pid = ps.playerId;
        let obs = null;
        let optActions = [];
        try {
          obs = buildRichObservation(pid, 'card');
          const d = lastDigestBySeat.get(pid);
          optActions = buildOptionIntents('card', d?.actions || []);
        } catch {
          obs = null;
        }
        const chosenIdx = baseStrat.pickCard(m, ps, cards, available);
        const cardIdx = cards?.[chosenIdx]?.idx ?? chosenIdx;
        if (obs && cardIdx != null) {
          const idx = optActions.findIndex(
            (a) => a.intent?.t === 'g.choice' && a.intent.idx === cardIdx
          );
          if (idx >= 0) {
            const aid = ACTION_PICK_OPTION_BASE + idx;
            if (obs.richMask[aid] === 1) {
              recordsByPid.get(pid)?.push({
                obsBin: Buffer.from(packObsBinary(obs.tensors, obs.richMask)),
                actionId: aid,
                round: Math.max(1, Number(m.round || 1)),
              });
            }
          }
        }
        return chosenIdx;
      },
      *prepBegin(m, ps, opts) {
        prepStepsBySeat.set(ps.playerId, 0);
        equipRecKeyByPid.delete(ps.playerId);
        return yield* baseStrat.prepBegin(m, ps, opts);
      },
      *prepEnd(m, ps, job) {
        // Record the bot's final ready action right before prepEnd marks ps.ready = true
        const origReadyDesc = Object.getOwnPropertyDescriptor(ps, 'ready');
        let recordedReady = false;
        const result = yield* baseStrat.prepEnd(m, ps, job);
        if (!recordedReady && ps.alive && ps.ready) {
          // Capture pre-ready snapshot by temporarily flipping ready=false only for obs
          const wasReady = ps.ready;
          ps.ready = false;
          recordStep(ps.playerId, 'prep', ACTION_END_PREP_READY);
          ps.ready = wasReady;
          recordedReady = true;
        }
        void origReadyDesc;
        return result;
      },
    });
  }

  const PhaseTickBattle = createPhaseTickBattleClass(currentModeCfg.tick_rate, {
    enabled: false,
    stride: 3,
    watchIds: [],
  });

  match = new Match({
    roomCode: 'BC',
    mode: roomMode,
    difficulty: resolvedDiff,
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
    botRehearsal,
    botStrategy: 'legacy',
    botStrategySeats,
    send: () => true,
    broadcast: () => {},
    onEnd: (s) => {
      summary = s;
    },
  });

  applyBotPresets(match, seats);
  // Intercept PlayerState action methods on every seat before match.start()
  for (const pid of controlledIds) {
    const ps = match.players.get(pid);
    if (!ps) continue;
    const origBuy = ps.buy.bind(ps);
    ps.buy = (slot) => {
      if (match.phase === PHASE.PREP && slot >= 0 && slot <= NUM_SHOP_SLOTS) {
        recordStep(pid, 'prep', slot === NUM_SHOP_SLOTS ? ACTION_PICK_OPTION_BASE + EXTRA_SHOP_CHOICE : Number(slot));
      }
      return origBuy(slot);
    };
    const origRefresh = ps.refresh.bind(ps);
    ps.refresh = (...args) => {
      if (match.phase === PHASE.PREP) {
        recordStep(pid, 'prep', ACTION_REFRESH);
      }
      return origRefresh(...args);
    };
    const origLevelUp = ps.levelUp.bind(ps);
    ps.levelUp = (...args) => {
      if (match.phase === PHASE.PREP) {
        recordStep(pid, 'prep', ACTION_UPGRADE);
      }
      return origLevelUp(...args);
    };
    const origFreeze = ps.freeze.bind(ps);
    ps.freeze = (...args) => {
      if (match.phase === PHASE.PREP) {
        recordStep(pid, 'prep', ACTION_FREEZE);
        freezeBlockedShopBySeat.set(pid, shopFreezeKey(ps.privateView()));
      }
      return origFreeze(...args);
    };
    const origSell = ps.sell.bind(ps);
    ps.sell = (uid) => {
      if (match.phase === PHASE.PREP) {
        const own = ps.privateView();
        const hi = (own.hand || []).findIndex((p) => p && p.uid === uid);
        if (hi >= 0 && hi < 10) {
          recordStep(pid, 'prep', ACTION_SELL_BENCH_BASE + hi);
        } else {
          const bi = (own.board || []).findIndex((p) => p && p.uid === uid);
          if (bi >= 0 && bi < 8) {
            recordStep(pid, 'prep', ACTION_SELL_BOARD_BASE + bi);
          }
        }
      }
      return origSell(uid);
    };
    const origDestroy = ps.destroy.bind(ps);
    ps.destroy = (uid) => {
      if (match.phase === PHASE.PREP) {
        const own = ps.privateView();
        const hi = (own.hand || []).findIndex((p) => p && p.uid === uid);
        if (hi >= 0 && hi < 10) {
          recordStep(pid, 'prep', ACTION_SELL_BENCH_BASE + hi);
        } else {
          const ti = (own.temp || []).findIndex((p) => p && p.uid === uid);
          if (ti >= 0 && ti < 5) {
            recordStep(pid, 'prep', ACTION_DESTROY_EQUIP_BASE + ti);
          }
        }
      }
      return origDestroy(uid);
    };
    const origPickReward = ps.pickReward.bind(ps);
    ps.pickReward = (idx) => {
      if (match.phase === PHASE.PREP) {
        try {
          const d = aiDigest(match, pid);
          const optActions = buildOptionIntents('prep', d?.actions || []);
          const oi = optActions.findIndex(
            (a) => a.intent?.t === 'g.reward' && a.intent.idx === idx
          );
          if (oi >= 0) recordStep(pid, 'prep', ACTION_PICK_OPTION_BASE + oi);
        } catch {
          // ignore
        }
      }
      return origPickReward(idx);
    };
    const origEquip = ps.equip.bind(ps);
    ps.equip = (itemUid, carrierUid) => {
      if (match.phase === PHASE.PREP) {
        const sk = `${match.round}:${seatStateKey(ps)}`;
        if (equipRecKeyByPid.get(pid) !== sk) {
          equipRecKeyByPid.set(pid, sk);
          recordStep(pid, 'prep', ACTION_AUTO_EQUIP);
        }
      }
      return origEquip(itemUid, carrierUid);
    };
  }

  match.start();
  for (let i = 0; i < 800000 && !summary; i++) {
    if (!match.sched.runNext()) break;
  }

  const victory = Boolean(summary?.victory);
  const matchRoundsPassed = Number(summary?.roundsPassed || 0);
  const bossRound = Math.max(1, Number(match?.gd?.bossRound || 14));
  const rc = currentModeCfg?.reward || {};
  const baseClear = Number(rc.round_clear_bonus ?? 0.16);
  const useConvex = rc.round_clear_convex !== false;
  const terminalByPid = summary ? computeTerminalBossRewards(summary, match, currentModeCfg) : {};

  const keptBins = [];
  const keptActions = [];
  const keptRetCoop = [];
  const keptRetComp = [];
  const keptSeatMeta = [];

  for (const pid of controlledIds) {
    const recs = recordsByPid.get(pid) || [];
    if (!recs.length) continue;
    const pSum = summary?.players?.find((p) => p.playerId === pid);
    const maxRecRound = recs[recs.length - 1].round;
    const seatRounds = victory ? matchRoundsPassed : Math.max(maxRecRound - 1, Number(pSum?.roundsPassed || 0));
    const term = terminalByPid[pid] || {
      seat: Number(pid.split('_')[1] || 0),
      bossDamage: 0,
      bossShare: 0,
      isMvp: false,
      competitiveBonus: 0,
      terminalReward: 0,
    };

    const passFilter =
      (keepVictoryOnly ? victory : true) && (victory || seatRounds >= minRoundsKeep);
    if (!passFilter) continue;

    const n = recs.length;
    const rCoop = new Float32Array(n);
    const rComp = new Float32Array(n);
    for (let t = 0; t < n - 1; t++) {
      const rCur = recs[t].round;
      const rNext = recs[t + 1].round;
      if (rNext > rCur) {
        let bonus = 0.0;
        for (let r = rCur + 1; r <= rNext; r++) {
          const w = useConvex ? (Math.min(r, bossRound) / bossRound) ** 2 : 1.0;
          bonus += baseClear * w;
        }
        rCoop[t] += bonus;
      }
    }
    if (victory && matchRoundsPassed >= recs[n - 1].round) {
      let bonus = 0.0;
      for (let r = recs[n - 1].round + 1; r <= matchRoundsPassed; r++) {
        const w = useConvex ? (Math.min(r, bossRound) / bossRound) ** 2 : 1.0;
        bonus += baseClear * w;
      }
      rCoop[n - 1] += bonus;
    }
    rCoop[n - 1] += Number(term.terminalReward || 0) - Number(term.competitiveBonus || 0);
    rComp[n - 1] += Number(term.competitiveBonus || 0);

    const gCoop = new Float32Array(n);
    const gComp = new Float32Array(n);
    let accC = 0.0;
    let accK = 0.0;
    for (let t = n - 1; t >= 0; t--) {
      accC = rCoop[t] + gamma * accC;
      accK = rComp[t] + gamma * accK;
      gCoop[t] = accC;
      gComp[t] = accK;
    }

    for (let t = 0; t < n; t++) {
      keptBins.push(recs[t].obsBin);
      keptActions.push(recs[t].actionId);
      keptRetCoop.push(gCoop[t]);
      keptRetComp.push(gComp[t]);
    }
    keptSeatMeta.push({
      seat: term.seat,
      strategy: seatStratNames[String(term.seat)] || 'legacy',
      steps: n,
      rounds: seatRounds,
      victory,
      boss_damage: term.bossDamage,
      boss_share: term.bossShare,
      is_mvp: term.isMvp,
    });
  }

  const totalSteps = keptBins.length;
  const binPayload = totalSteps > 0 ? Buffer.concat(keptBins) : null;
  const simErrors = Number(match.simErrors || 0);
  match.dispose();
  match = null;

  return {
    _binPayload: binPayload,
    seed,
    victory,
    rounds_passed: matchRoundsPassed,
    sim_errors: simErrors,
    total_steps: totalSteps,
    bin_obs_bytes: totalSteps * OBS_BIN_BYTES,
    actions: keptActions,
    ret_coop: keptRetCoop,
    ret_comp: keptRetComp,
    seats: keptSeatMeta,
  };
}

function handleCollectSurrogateEpisode(msg) {
  if (match) {
    match.dispose();
    match = null;
  }
  summary = null;
  const modeCfg = msg.mode || {};
  const gameVersion = modeCfg.game_version || BOOT_VERSION;
  const fmt = String(modeCfg.match_format || 'alliance');
  const isAlliance = fmt === 'alliance';
  const roomMode = isAlliance ? 'coop' : 'solo';
  const diffKey = String(modeCfg.difficulty || (fmt === 'solo_rapid' ? 'fast' : 'ultimate'));
  const difficulty = DIFF_MAP[diffKey] || 'ABYSS';
  const numSeats = isAlliance ? Math.max(1, Math.min(4, Number(modeCfg.num_seats || 4))) : 1;
  const seed = Number.isInteger(msg.seed) ? msg.seed : 1;

  const data = getVersionData(gameVersion, { log: SILENT_LOG });
  if (versionOfData(getData()) !== gameVersion) {
    setData(data);
    rememberOfficialBounds(data);
  }
  let resolvedModeId = modeCfg.mode_id || null;
  if (!resolvedModeId) {
    if (fmt === 'solo_rapid' && data.config?.modes?.mode_single_funny) {
      resolvedModeId = 'mode_single_funny';
    } else {
      resolvedModeId = officialModeId(data.config, roomMode, difficulty);
    }
  }
  const resolvedDiff = data.config?.modes?.[resolvedModeId]?.difficulty || difficulty;
  const botStrategySeats = resolveTeammateStrategySeats(modeCfg, seed, numSeats, new Set());
  const loadoutCfg =
    msg.loadout && typeof msg.loadout === 'object' && Object.keys(msg.loadout).length
      ? msg.loadout
      : null;
  const diyCfg =
    msg.diy && typeof msg.diy === 'object' && Object.keys(msg.diy).length ? msg.diy : null;

  return collectSurrogateEpisode({
    Match,
    VirtualScheduler,
    SILENT_LOG,
    data,
    gameVersion,
    resolvedModeId,
    resolvedDiff,
    roomMode,
    numSeats,
    seed,
    botRehearsal: Number(msg.bot_rehearsal ?? 1),
    botStrategySeats,
    loadoutCfg,
    diyCfg,
    tickCfg: modeCfg.tick_rate || {},
    perturbPerRound: Math.max(0, Number(msg.perturb_per_round ?? 1)),
    maxSamplesPerEpisode: Math.max(1, Number(msg.max_samples_per_episode ?? 256)),
  });
}

function handleEncodeCurrentBattle(msg) {
  if (!match) throw new Error('Match not initialized; call reset first.');
  const seatIdx = Number(msg.seat ?? 0);
  const pid = controlledIds[seatIdx] || activePlayerId || controlledIds[0];
  const ps = match.players.get(pid);
  if (!ps) throw new Error(`Seat ${seatIdx} not found.`);
  const isBoss = Number(match.round || 1) >= Number(match.gd?.bossRound || 14);
  let opts;
  if (!isBoss && match.wave && typeof match._normalOpts === 'function') {
    opts = match._normalOpts(ps, { preview: true });
  } else {
    const input = ps.battleInput({ side: 'L', colOffset: 0 });
    const wave = match.wave || {};
    opts = {
      kind: isBoss ? 'boss' : 'normal',
      round: match.round,
      stageId: match.stageId,
      bossId: match.bossId,
      timeLimit: wave.timeLimit ?? 120,
      players: [input],
      spawns: Array.isArray(wave.spawns) ? wave.spawns : [],
      routes: Array.isArray(wave.routes) ? wave.routes : [],
      waveId: wave.templateId || `r${match.round}`,
    };
  }
  const pIn = opts.players?.[0] || ps.battleInput({ side: 'L', colOffset: 0 });
  const binPayload = encodeSurrogateBattle(match, ps, opts, pIn);
  return {
    _binPayload: binPayload,
    bin_obs_bytes: SURROGATE_BIN_BYTES,
    round: Number(match.round || 1),
    stage_id: String(match.stageId || ''),
    boss_id: String(match.bossId || ''),
    band_id: String(ps.bandId || ''),
    is_boss: isBoss,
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
    const resp =
      req.cmd === 'reset'
        ? handleReset(req)
        : req.cmd === 'collect_bc_episode'
          ? handleCollectBcEpisode(req)
          : req.cmd === 'collect_surrogate_episode'
            ? handleCollectSurrogateEpisode(req)
            : req.cmd === 'encode_current_battle'
              ? handleEncodeCurrentBattle(req)
              : handleStep(req);
    const binPayload = resp._binPayload || null;
    if ('_binPayload' in resp) delete resp._binPayload;
    if (binPayload) {
      const headerBuf = Buffer.from(`${JSON.stringify(resp)}\n`, 'utf8');
      process.stdout.write(Buffer.concat([headerBuf, binPayload]));
    } else {
      process.stdout.write(`${JSON.stringify(resp)}\n`);
    }
  } catch (err) {
    process.stdout.write(
      `${JSON.stringify({ error: String(err?.message || err), stack: String(err?.stack || '') })}\n`
    );
  }
});
