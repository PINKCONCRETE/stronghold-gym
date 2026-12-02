#!/usr/bin/env node
// ASH-RL v4 End-to-End Tactical Node.js IPC Bridge (Zero bot.js Crutch + Dyna SurrogateBattle).
//
// Features:
//   - 174-token full tactical observation (20,303 bytes zero-copy binary):
//       1 global + 36 battlefield tiles (4x9 with all V3_1 special tiles, 6 active devices,
//       blower vectors, ground/fly routes, Boss zones, live ally coverage) + 26 bonds +
//       5 shop + 23 units (range geometry + 4 item IDs) + 64 choices + 3 teammates + 16 waves.
//   - Factorized atomic 3-tuple actions (primary[128], arg_slot[36/18], arg_dir[4]):
//       place/move/swap unit @(row,col,dir), retreat board->bench, equip item->unit,
//       buy/sell/refresh/upgrade/freeze/command/pick_option/ready.
//   - ZERO auto_assist_on_ready crutch: `ready` calls pure `g.ready` without arrange()/equipItems().
//   - 80/20 Dyna SurrogateBattle: pauses before FieldRunner._runInstant() so Python GPU
//     fast_8m predicts normal rounds in <0.5 ms (0-tick settlement), while 20% normal rounds
//     and 100% Boss rounds run real Battle.js and emit audit samples for online fine-tuning.
//   - Atomic BC collector (`collect_tactical_bc_episode`) intercepting bot.js's real atomic
//     `g.move(row,col,dir)` and `g.equip(item,unit)` actions.

import readline from 'node:readline';
import path from 'node:path';
import { fileURLToPath, pathToFileURL } from 'node:url';

const HERE = path.dirname(fileURLToPath(import.meta.url));
const REPO_ROOT = path.resolve(HERE, '..', '..', '..');
const SP_ROOT = path.join(REPO_ROOT, 'third_party', 'stronghold-protocol');
const modUrl = (rel) => pathToFileURL(path.join(SP_ROOT, rel)).href;
const SILENT_LOG = { info() {}, debug() {}, warn() {}, error() {} };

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
const { FIELD, fieldTile, tileKey, parseKey, pieceDir } = await import(
  modUrl('server/match/board.js')
);
const { fieldModel, botUseCommand } = await import(modUrl('server/match/bot.js'));
const { getBotStrategy } = await import(modUrl('server/match/botStrategies.js'));
const { defineBotStrategy } = await import(modUrl('server/match/botStrategyContract.js'));
const { commandView } = await import(modUrl('server/match/bandCommands.js'));
const { PHASE } = await import(modUrl('shared/constants.js'));
const { dirVec, rotateOffset, normDir } = await import(modUrl('server/sim/dir.js'));
const { meleeOnHighGround } = await import(modUrl('shared/highGround.js'));
const { attackRangeGrid, loadoutRecord } = await import(modUrl('shared/loadoutRecord.js'));
const { SURROGATE_BIN_BYTES, applyBotPresets, encodeSurrogateBattle } = await import('./surrogate_bridge.mjs');

// ---- Canonical v4 Tactical Constants (must match ash_core/tactical_schema.py bit-for-bit) ----
const GLOBAL_DIM = 64;
const NUM_GLOBAL_IDS = 4;
const NUM_TILES = 36;
const TILE_FEAT_DIM = 28;
const NUM_BONDS = 26;
const BOND_FEAT_DIM = 18;
const NUM_SHOP = 5;
const SHOP_FEAT_DIM = 28;
const NUM_BENCH = 10;
const NUM_BOARD = 8;
const NUM_EQUIP = 5;
const NUM_PLACE_UNITS = NUM_BENCH + NUM_BOARD; // 18
const NUM_UNITS = NUM_PLACE_UNITS + NUM_EQUIP; // 23
const UNIT_FEAT_DIM = 44;
const MAX_UNIT_ITEMS = 4;
const NUM_CHOICES = 64;
// A level IV+ shop can have five chess plus an item. Keep all old BUY indices and
// use the last choice in prep for that sixth physical slot.
const EXTRA_SHOP_CHOICE = NUM_CHOICES - 1;
const CHOICE_FEAT_DIM = 24;
const NUM_TEAMMATES = 3;
const TEAMMATE_FEAT_DIM = 24;
const NUM_WAVES = 16;
const WAVE_FEAT_DIM = 16;

const BUY_BASE = 0;
const REFRESH = 5;
const UPGRADE = 6;
const FREEZE = 7;
const SELL_BENCH_BASE = 8;
const SELL_BOARD_BASE = 18;
const DESTROY_EQUIP_BASE = 26;
const USE_COMMAND = 31;
const EQUIP_BASE = 32;
const PLACE_BASE = 37;
const RETREAT_BASE = 55;
const READY = 63;
const PICK_OPTION_BASE = 64;
const NUM_PRIMARY = 128;

const DIRS = ['RIGHT', 'UP', 'DOWN', 'LEFT'];
const DIR_TO_IDX = { RIGHT: 0, UP: 1, DOWN: 2, LEFT: 3 };
const MAX_PREP_STEPS_PER_ROUND = 28;
const MAX_MOVES_PER_UNIT_PER_ROUND = 2;

const F32_COUNT =
  GLOBAL_DIM +
  NUM_TILES * TILE_FEAT_DIM +
  NUM_BONDS * BOND_FEAT_DIM +
  NUM_SHOP * SHOP_FEAT_DIM +
  NUM_UNITS * UNIT_FEAT_DIM +
  NUM_CHOICES * CHOICE_FEAT_DIM +
  NUM_TEAMMATES * TEAMMATE_FEAT_DIM +
  NUM_WAVES * WAVE_FEAT_DIM; // 4556
const I32_COUNT =
  NUM_GLOBAL_IDS +
  NUM_TILES +
  NUM_BONDS +
  NUM_SHOP +
  NUM_UNITS +
  NUM_UNITS * MAX_UNIT_ITEMS +
  NUM_CHOICES +
  NUM_TEAMMATES +
  NUM_WAVES; // 269
const I8_COUNT =
  NUM_BONDS +
  NUM_SHOP +
  NUM_UNITS +
  NUM_CHOICES +
  NUM_TEAMMATES +
  NUM_WAVES +
  NUM_PRIMARY +
  NUM_PLACE_UNITS * NUM_TILES +
  NUM_EQUIP * NUM_PLACE_UNITS; // 1003
const TACTICAL_BIN_BYTES = F32_COUNT * 4 + I32_COUNT * 4 + I8_COUNT; // 20303

const DIFF_MAP = {
  fast: 'FAST',
  standard: 'FUNNY',
  hazard: 'NORMAL',
  extreme: 'HARD',
  ultimate: 'ABYSS',
};
const VALID_BOT_STRATEGIES = new Set(['legacy', 'ioleta', 'adaptive', 'ioleta-adaptive']);
const MIXED_STRATEGIES = ['legacy', 'ioleta', 'adaptive', 'ioleta-adaptive'];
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
const FACTION_KEYS = ['kazimierz', 'victoria', 'ursus', 'yan', 'laterano', 'sargon', 'kjerag', 'aegir'];

function makeRng(seed) {
  let s = (seed >>> 0) || 1;
  return () => {
    s = (Math.imul(1664525, s) + 1013904223) >>> 0;
    return s / 4294967296;
  };
}

function entityIdBucket(rawId) {
  if (!rawId) return 0;
  const s = String(rawId);
  let h = 2166136261;
  for (let i = 0; i < s.length; i++) {
    h ^= s.charCodeAt(i);
    h = Math.imul(h, 16777619);
  }
  return 2 + ((h >>> 0) % 2046);
}

function tileIndex(r, c) {
  if (r < FIELD.r0 || r > FIELD.r1 || c < FIELD.c0 || c > FIELD.c1) return -1;
  return (r - FIELD.r0) * (FIELD.c1 - FIELD.c0 + 1) + (c - FIELD.c0);
}

function indexToRC(ti) {
  const cols = FIELD.c1 - FIELD.c0 + 1;
  return [FIELD.r0 + Math.floor(ti / cols), FIELD.c0 + (ti % cols)];
}

function resolveTeammateStrategySeats(modeCfg, seed, numSeats, controlledSet) {
  const raw = Array.isArray(modeCfg?.teammate_strategies) && modeCfg.teammate_strategies.length
    ? modeCfg.teammate_strategies.map(String)
    : ['mixed'];
  const out = {};
  for (let seat = 0; seat < numSeats; seat++) {
    if (controlledSet.has(seat)) continue;
    let choice = raw.length === 1 ? raw[0] : raw[(seat - 1) % raw.length];
    if (choice === 'mixed') {
      const idx = Math.abs((seed * 131 + seat * 17) | 0) % MIXED_STRATEGIES.length;
      choice = MIXED_STRATEGIES[idx];
    }
    out[String(seat)] = VALID_BOT_STRATEGIES.has(choice) ? choice : 'legacy';
  }
  return out;
}

function resolvePieceRec(gd, ps, p) {
  if (!p) return null;
  if (p.kind === 'token') return gd.token(p.id) || null;
  if (p.kind === 'item') return gd.item(p.id) || null;
  const raw = gd.chess(p.id);
  if (!raw) return null;
  if (ps && typeof ps.loadoutFor === 'function') {
    try {
      return loadoutRecord(raw, ps.loadoutFor(raw)) || raw;
    } catch {
      return raw;
    }
  }
  return raw;
}

function rangeSummary(rec) {
  const grid = attackRangeGrid(rec) || rec?.rangeGrid || [[0, 0]];
  let fwd = 0;
  let back = 0;
  let side = 0;
  let selfOnly = grid.length === 1;
  for (const pt of grid) {
    if (!Array.isArray(pt) || pt.length < 2) continue;
    const dr = Number(pt[0]) || 0;
    const dc = Number(pt[1]) || 0;
    if (dr !== 0 || dc !== 0) selfOnly = false;
    if (dc > fwd) fwd = dc;
    if (-dc > back) back = -dc;
    if (Math.abs(dr) > side) side = Math.abs(dr);
  }
  return { grid, size: grid.length, fwd, back, side, selfOnly: selfOnly ? 1.0 : 0.0 };
}

function canHighGroundRec(rec) {
  if (!rec) return false;
  if (rec.position === 'RANGED' || rec.position === 'ALL') return true;
  try {
    return Boolean(meleeOnHighGround(rec));
  } catch {
    return false;
  }
}

function isBlockerRec(rec) {
  return Boolean(rec && rec.position !== 'RANGED' && Number(rec.stats?.blockCnt || 0) > 0);
}

function isHealerRec(rec) {
  return Boolean(rec && (rec.dmgType === 'heal' || rec.profession === 'MEDIC'));
}

function hitsFlyRec(rec) {
  return Boolean(rec && (rec.canHitFly || rec.position === 'RANGED'));
}

// ---- Episode runtime state ----
let match = null;
let summary = null;
let currentModeCfg = {};
let controlledIds = ['p_0'];
let activePlayerId = 'p_0';
let lastRoundBySeat = new Map();
let prepRoundBySeat = new Map();
let lastLpBySeat = new Map();
let prepStepsBySeat = new Map();
let moveCountBySeat = new Map(); // pid -> Map(uid -> count this round)
let visitedTilesBySeat = new Map(); // pid -> Map(uid -> Set("r,c") left this round)
let selfRotatedBySeat = new Map(); // pid -> Set(uid) already placed/rotated in place
let lastBattleStatsBySeat = new Map(); // pid -> { killRatio, lpLoss, round }
let freezeBlockedShopBySeat = new Map();
let commandBlockedStateBySeat = new Map();
let bandMaskOverrideBySeat = new Map();
let lastObsMetaBySeat = new Map(); // pid -> { options, benchSlots, boardSlots, equipSlots }
let surrogateProb = 0.0;
let surrogateRng = makeRng(1);
let collectAudit = false;
let useRealUnite = false;
let waitFullMatch = false;
let pendingSurrogate = []; // [{ battle, playerId, obsBin, round, isBoss }]
let pendingAudit = []; // [{ obsBin, targets, meta }]
let pausedStepCtx = null;

function resetSeatRoundTrackers(pid) {
  prepStepsBySeat.set(pid, 0);
  moveCountBySeat.set(pid, new Map());
  visitedTilesBySeat.set(pid, new Map());
  selfRotatedBySeat.set(pid, new Set());
}

function recordUnitMove(pid, uid, fromRC, toRC) {
  let mc = moveCountBySeat.get(pid);
  if (!mc) {
    mc = new Map();
    moveCountBySeat.set(pid, mc);
  }
  mc.set(uid, (mc.get(uid) ?? 0) + 1);
  let sr = selfRotatedBySeat.get(pid);
  if (!sr) {
    sr = new Set();
    selfRotatedBySeat.set(pid, sr);
  }
  sr.add(uid);
  if (fromRC && (!toRC || fromRC[0] !== toRC[0] || fromRC[1] !== toRC[1])) {
    let vt = visitedTilesBySeat.get(pid);
    if (!vt) {
      vt = new Map();
      visitedTilesBySeat.set(pid, vt);
    }
    let s = vt.get(uid);
    if (!s) {
      s = new Set();
      vt.set(uid, s);
    }
    s.add(tileKey(fromRC[0], fromRC[1]));
  }
}

function computeDangerHpPenalty(prevLp, nowLp, dangerScale) {
  if (!(dangerScale > 0) || nowLp >= 20 || prevLp <= nowLp) return 0.0;
  const hi = Math.min(Math.floor(prevLp), 20);
  const lo = Math.max(0, Math.floor(nowLp));
  let pen = 0.0;
  for (let hp = hi; hp > lo; hp--) {
    pen += hp <= 8 ? 0.04 : 0.015;
  }
  return dangerScale * pen;
}

function recordBattleStatsFromResult(res, roundNum) {
  if (!res || res.synthetic || !res.perPlayer) return;
  for (const [pid, pp] of Object.entries(res.perPlayer)) {
    if (!pp) continue;
    const tot = Math.max(1, Number(pp.total || 0));
    const kil = Math.max(0, Number(pp.killed || 0));
    const killRatio = Math.min(1.0, kil / tot);
    const counted = (pp.leaked || []).filter((l) => l && l.counted !== false).length;
    lastBattleStatsBySeat.set(pid, { killRatio, lpLoss: counted, round: Number(roundNum || 1) });
  }
}

function decisionKind(m, ps) {
  if (!m || !ps || summary || !ps.alive) return null;
  if (m.phase === PHASE.BAND_DRAFT && m.draftTurn() === ps.playerId) return 'band';
  if (m.phase === PHASE.SP_DRAFT && m.spTurn() === ps.playerId) return 'card';
  if (m.phase === PHASE.PREP && ps.alive && !ps.ready) return 'prep';
  return null;
}

function buildOptionIntents(kind, actions) {
  if (kind === 'band') {
    return actions.filter((a) => a.intent?.t === 'g.band').slice(0, NUM_CHOICES);
  }
  if (kind === 'card') {
    return actions.filter((a) => a.intent?.t === 'g.choice').slice(0, NUM_CHOICES);
  }
  return actions
    .filter(
      (a) =>
        a.intent?.t === 'g.reward' ||
        a.intent?.t === 'g.choice' ||
        a.intent?.t === 'g.offer' ||
        a.intent?.t === 'g.commandChoice'
    )
    .slice(0, NUM_CHOICES);
}

function seatStateKey(ps) {
  const handCount = (ps?.hand || []).filter(Boolean).length;
  const tempCount = (ps?.temp || []).filter(Boolean).length;
  return `${match?.round || 0}:${ps?.funds || 0}:${ps?.board?.size || 0}:${handCount}:${tempCount}`;
}

function shopSnapshotKey(own) {
  const slots = (own?.shop?.slots || [])
    .map((s) => (s ? `${s.id}:${s.sold ? 1 : 0}:${s.frozen ? 1 : 0}` : '_'))
    .join(',');
  return `${match?.round || 0}:${slots}`;
}

function extractBattleTargets(pp, gd, durationSec) {
  const cap = Number(gd?.lpCapPerRound || 30);
  const counted = (pp?.leaked || []).filter((l) => l && l.counted !== false).length;
  const lpLoss = Math.min(cap, counted);
  const total = Math.max(1, Number(pp?.total || 0));
  const killed = Math.max(0, Number(pp?.killed || 0));
  const perfect = counted === 0 && pp?.perfect !== false ? 1.0 : 0.0;
  const bossDmg = Math.max(0, Number(pp?.bossDamage || 0));
  let layerGainSum = 0;
  for (const v of Object.values(pp?.layerGains || {})) {
    if (Number(v) > 0) layerGainSum += Number(v);
  }
  const coins = Math.max(0, Number(pp?.coins || 0));
  return [
    lpLoss,
    counted,
    perfect,
    Math.min(1.0, killed / total),
    Math.log1p(bossDmg),
    Math.min(3.0, Math.max(0, Number(durationSec || 0)) / 120.0),
    Math.min(5.0, layerGainSum / 20.0),
    Math.min(5.0, coins / 10.0),
  ];
}

function createDynaBattleClass(tickCfg) {
  const normalFps = Math.max(10, Math.min(60, Number(tickCfg?.normal_fps ?? 30)));
  const bossFps = Math.max(10, Math.min(60, Number(tickCfg?.boss_fps ?? 20)));
  const enableJitter = Boolean(tickCfg?.enable_boss_frame_drop_jitter);
  const jitterMin = Math.max(5, Math.min(bossFps, Number(tickCfg?.jitter_min_fps ?? 15)));

  return class DynaBattle {
    constructor(opts = {}) {
      const kind = opts.kind || 'normal';
      const isBoss = kind === 'boss' || kind === 'hidden';
      const isPreview = Boolean(opts.quiet || String(opts.fieldId || '').startsWith('r'));
      const canUseSurrogate =
        kind === 'normal' &&
        !isPreview &&
        surrogateProb > 0.0 &&
        match &&
        Array.isArray(opts.players) &&
        opts.players.length === 1 &&
        surrogateRng() < surrogateProb;

      if (canUseSurrogate) {
        this._isSurrogate = true;
        this._opts = opts;
        this.fieldId = opts.fieldId ?? null;
        this.kind = kind;
        this.rect = opts.rect ?? null;
        this.stageId = opts.stageId ?? null;
        this.round = Number(opts.round || match.round || 1);
        this.players = opts.players;
        this.finished = false;
        this.time = 0;
        this.tickCount = 0;
        this.errorCount = 0;
        this.errors = [];
        this._result = null;

        const pIn = opts.players[0];
        const ps = match.players.get(pIn.playerId);
        const obsBin = encodeSurrogateBattle(match, ps, opts, pIn);
        pendingSurrogate.push({
          battle: this,
          playerId: pIn.playerId,
          pIn,
          ps,
          opts,
          obsBin,
          round: this.round,
          isBoss: false,
        });
        return;
      }

      // Real Battle.js execution (20% normal audits + 100% Boss + 100% unite + 100% eval)
      this._isSurrogate = false;
      const real = new Battle({ ...opts, recordEvents: false });
      let effectiveFps = isBoss ? bossFps : normalFps;
      if (isBoss && enableJitter && real.rng) {
        const span = Math.max(1, bossFps - jitterMin + 1);
        effectiveFps = jitterMin + Math.floor(real.rng() * span);
      }
      real.dt = 1 / effectiveFps;
      this._real = real;
      this._auditPre = [];
      this._auditCaptured = false;
      if (collectAudit && !isPreview && (kind === 'normal' || isBoss) && match) {
        for (const pIn of opts.players || []) {
          const ps = match.players.get(pIn.playerId);
          if (!ps) continue;
          try {
            const obsBin = encodeSurrogateBattle(match, ps, opts, pIn);
            this._auditPre.push({
              playerId: pIn.playerId,
              obsBin,
              round: Number(opts.round || match.round || 1),
              isBoss: isBoss ? 1 : 0,
            });
          } catch {
            // Skip edge case
          }
        }
      }
    }

    get finished() {
      return this._isSurrogate ? this._surFinished : this._real.finished;
    }
    set finished(v) {
      if (this._isSurrogate) this._surFinished = Boolean(v);
      else if (this._real) this._real.finished = Boolean(v);
    }
    get time() {
      return this._isSurrogate ? this._surTime : this._real.time;
    }
    set time(v) {
      if (this._isSurrogate) this._surTime = v;
      else if (this._real) this._real.time = v;
    }
    get tickCount() {
      return this._isSurrogate ? this._surTicks : this._real.tickCount;
    }
    set tickCount(v) {
      if (this._isSurrogate) this._surTicks = v;
      else if (this._real) this._real.tickCount = v;
    }
    get errorCount() {
      return this._isSurrogate ? 0 : this._real.errorCount;
    }
    set errorCount(v) {
      if (!this._isSurrogate && this._real) this._real.errorCount = v;
    }
    get errors() {
      return this._isSurrogate ? this._surErrors : this._real.errors;
    }
    set errors(v) {
      if (this._isSurrogate) this._surErrors = v;
      else if (this._real) this._real.errors = v;
    }
    get fieldId() {
      return this._isSurrogate ? this._surFieldId : this._real.fieldId;
    }
    set fieldId(v) {
      if (this._isSurrogate) this._surFieldId = v;
      else if (this._real) this._real.fieldId = v;
    }
    get kind() {
      return this._isSurrogate ? this._surKind : this._real.kind;
    }
    set kind(v) {
      if (this._isSurrogate) this._surKind = v;
      else if (this._real) this._real.kind = v;
    }

    applySurrogatePrediction(pred) {
      const opts = this._opts;
      const pIn = opts.players[0];
      const pid = pIn.playerId;
      const gd = match?.gd;
      const cap = Number(gd?.lpCapPerRound || 30);
      const lpLoss = Math.max(0, Math.min(cap, Math.round(Number(pred.lp_loss || 0))));
      const spawns = Array.isArray(opts.spawns) ? opts.spawns : [];
      let total = 0;
      let sampleEnemyKey = null;
      for (const s of spawns) {
        if (!s || s.tag === 'part') continue;
        total += Math.max(1, Number(s.count || 1));
        if (!sampleEnemyKey && s.enemyKey) sampleEnemyKey = s.enemyKey;
      }
      total = Math.max(1, total);
      const leaked = [];
      const leakKey = useRealUnite && sampleEnemyKey ? sampleEnemyKey : '__surrogate_leak__';
      for (let i = 0; i < lpLoss; i++) {
        leaked.push({ enemyKey: leakKey, counted: true, lpr: 1 });
      }
      const perfect = lpLoss === 0;
      const killRatio = Math.max(0.0, Math.min(1.0, Number(pred.kill_ratio ?? (perfect ? 1.0 : 0.7))));
      const killed = Math.max(0, Math.min(total - lpLoss, Math.round(total * killRatio)));
      const resolved = Math.min(total, killed + lpLoss);
      const durationSec = Math.max(5.0, Math.min(120.0, Number(pred.duration_s || 30.0)));
      const coins = Math.max(0, Math.round(Number(pred.coins || 0)));

      // Distribute predicted layer_gain proportionally across player's active bonds
      const layerGains = {};
      const totalLayerGain = Math.max(0, Math.round(Number(pred.layer_gain || 0)));
      if (totalLayerGain > 0 && Array.isArray(pIn.bonds)) {
        const activeBonds = pIn.bonds.filter((b) => b && b.bondId && Number(b.tier || 0) > 0);
        if (activeBonds.length > 0) {
          const per = Math.floor(totalLayerGain / activeBonds.length);
          let rem = totalLayerGain - per * activeBonds.length;
          for (const b of activeBonds) {
            const add = per + (rem > 0 ? 1 : 0);
            if (rem > 0) rem -= 1;
            if (add > 0) layerGains[b.bondId] = add;
          }
        }
      }

      const unitsEnd = (pIn.units || []).map((u) => ({
        uid: u.uid,
        alive: true,
        hpPct: perfect ? 1.0 : 0.5,
        sp: 0,
      }));
      const perPlayer = {
        [pid]: {
          killed,
          total,
          resolved,
          leaked,
          perfect,
          layerGains,
          coins,
          damageDealt: killed * 25000,
          bossDamage: 0,
          healingDone: 0,
          deaths: 0,
          unitsEnd,
          unitStats: [],
        },
      };
      this._surTime = durationSec;
      this._result = {
        time: durationSec,
        reason: 'clear',
        perPlayer,
        killed,
        total,
        resolved,
        errors: 0,
        synthetic: false,
      };
      this._surFinished = true;
    }

    step() {
      if (this._isSurrogate) return;
      this._real.step();
    }
    forceEnd(reason) {
      if (this._isSurrogate) {
        if (!this._result) this.applySurrogatePrediction({ lp_loss: 0 });
        return;
      }
      this._real.forceEnd(reason);
    }
    result() {
      if (this._isSurrogate) {
        if (!this._result) this.applySurrogatePrediction({ lp_loss: 0 });
        recordBattleStatsFromResult(this._result, this.round || match?.round || 1);
        return this._result;
      }
      const res = this._real.result();
      recordBattleStatsFromResult(res, this._real.round || match?.round || 1);
      if (!this._auditCaptured && this._auditPre.length > 0 && match && !res?.synthetic) {
        this._auditCaptured = true;
        for (const item of this._auditPre) {
          const pp = res?.perPlayer?.[item.playerId];
          if (!pp) continue;
          pendingAudit.push({
            obsBin: item.obsBin,
            targets: extractBattleTargets(pp, match.gd, res.time),
            meta: [0, item.round, item.isBoss, 0],
          });
        }
      }
      return res;
    }
    snapshot() {
      if (this._isSurrogate) {
        return { fieldId: this._surFieldId, t: this._surTime || 0, units: [], dp: 0, killed: 0, total: 0, resolved: 0 };
      }
      return this._real.snapshot();
    }
    drainEvents() {
      return this._isSurrogate ? [] : this._real.drainEvents();
    }
    fieldMeta() {
      if (this._isSurrogate) {
        return { fieldId: this._surFieldId, kind: this._surKind, rect: this.rect, stageId: this.stageId, units: [] };
      }
      return this._real.fieldMeta();
    }
    on(ev, fn) {
      return this._isSurrogate ? null : this._real.on(ev, fn);
    }
    off(ev, fn) {
      if (!this._isSurrogate) this._real.off(ev, fn);
    }
  };
}

function advanceUntilDecision(maxVirtualSteps = 600000) {
  if (!match) return { kind: 'done', next: null };
  for (let i = 0; i < maxVirtualSteps; i++) {
    if (summary) return { kind: 'done', next: null };
    if (pendingSurrogate.length > 0) {
      return { kind: 'need_surrogate', next: null };
    }

    for (const pid of controlledIds) {
      const ps = match.players.get(pid);
      if (!ps || !ps.alive) continue;
      if (match.phase === PHASE.INFO_CHECK && !ps.infoReady) {
        if (match.bondChoice?.picked === null) {
          match.handle(pid, { t: 'g.bondGroup', idx: 0, setupRevision: match.setupRevision });
        }
        match.handle(pid, { t: 'g.infoReady', setupRevision: match.setupRevision });
      } else if (match.phase === PHASE.CUSTOM_CHECK && ps.diyBring == null) {
        if (typeof match._diyChoice === 'function') {
          match.handle(pid, { t: 'g.diyBring', slots: match._diyChoice(ps) });
        }
      }
    }

    for (const pid of controlledIds) {
      const ps = match.players.get(pid);
      const kind = decisionKind(match, ps);
      if (kind) {
        activePlayerId = pid;
        if (kind === 'prep' && (prepRoundBySeat.get(pid) ?? 0) !== match.round) {
          prepRoundBySeat.set(pid, match.round);
          resetSeatRoundTrackers(pid);
        }
        return { kind: 'decision', next: { playerId: pid, kind } };
      }
    }

    if (controlledIds.every((pid) => !match.players.get(pid)?.alive)) {
      const anyAliveInMatch = [...match.players.values()].some((p) => p?.alive);
      const bossRound = Math.max(1, Number(match?.gd?.bossRound || 14));
      if (waitFullMatch || !anyAliveInMatch || Number(match.round || 0) >= bossRound) {
        const flushLimit = waitFullMatch ? 400000 : 50000;
        let flushSteps = 0;
        while (!summary && flushSteps < flushLimit && match.sched.runNext()) {
          if (pendingSurrogate.length > 0) {
            return { kind: 'need_surrogate', next: null };
          }
          flushSteps += 1;
        }
      }
      return { kind: 'done', next: null };
    }

    if (!match.sched.runNext()) break;
  }
  return { kind: 'done', next: null };
}

function packTacticalBinary(spec) {
  const buf = Buffer.allocUnsafe(TACTICAL_BIN_BYTES);
  let off = 0;
  const wf = (arr) => {
    for (let i = 0; i < arr.length; i++) {
      const v = arr[i];
      buf.writeFloatLE(Number.isFinite(v) ? v : 0.0, off);
      off += 4;
    }
  };
  const wi32 = (arr) => {
    for (let i = 0; i < arr.length; i++) {
      buf.writeInt32LE(arr[i] | 0, off);
      off += 4;
    }
  };
  const wi8 = (arr) => {
    for (let i = 0; i < arr.length; i++) {
      buf.writeInt8(arr[i] ? 1 : 0, off);
      off += 1;
    }
  };

  wf(spec.globalVec);
  for (const r of spec.tileTokens) wf(r);
  for (const r of spec.bondTokens) wf(r);
  for (const r of spec.shopTokens) wf(r);
  for (const r of spec.unitTokens) wf(r);
  for (const r of spec.choiceTokens) wf(r);
  for (const r of spec.teammateTokens) wf(r);
  for (const r of spec.waveTokens) wf(r);

  wi32(spec.globalIds);
  wi32(spec.tileIds);
  wi32(spec.bondIds);
  wi32(spec.shopIds);
  wi32(spec.unitIds);
  for (const r of spec.unitItemIds) wi32(r);
  wi32(spec.choiceIds);
  wi32(spec.teammateIds);
  wi32(spec.waveIds);

  wi8(spec.bondMask);
  wi8(spec.shopMask);
  wi8(spec.unitMask);
  wi8(spec.choiceMask);
  wi8(spec.teammateMask);
  wi8(spec.waveMask);
  wi8(spec.primaryMask);
  wi8(spec.placeTileMaskFlat);
  wi8(spec.equipTargetMaskFlat);

  if (off !== TACTICAL_BIN_BYTES) {
    throw new Error(`Tactical binary pack mismatch: ${off} !== ${TACTICAL_BIN_BYTES}`);
  }
  return buf;
}

function buildTacticalObservation(pid, kind, mObj = match) {
  const ps = mObj.players.get(pid);
  const gd = ps?.gd || mObj.gd;
  const pub = mObj.publicView();
  const own = ps.privateView();
  const digest = kind ? aiDigest(mObj, ps, kind, pub, own, null) : { actions: [] };
  const actions = digest.actions || [];
  const optionActions = kind ? buildOptionIntents(kind, actions) : [];
  const isBlind = String(currentModeCfg?.teammate_visibility || 'full') === 'blind';

  const roundIndex = Math.max(1, Number(mObj.round || 1));
  const bossRound = Math.max(1, Number(gd.bossRound || 14));
  const isBossRound = roundIndex >= bossRound;
  const deployField = mObj.deployFieldOf(ps);
  const bossSide = deployField === 'bossR' ? 'R' : 'L';
  const deployMap = ps.deployMap();

  // Stable bench(0..9), board(10..17), equip(18..22) slot arrays
  const benchSlots = new Array(NUM_BENCH).fill(null);
  for (let i = 0; i < NUM_BENCH; i++) benchSlots[i] = ps.hand?.[i] || null;
  const boardPieces = [...(ps.board?.entries() || [])]
    .sort((a, b) => (a[1].kind === 'token' ? 1 : 0) - (b[1].kind === 'token' ? 1 : 0) || (a[1].uid || 0) - (b[1].uid || 0))
    .slice(0, NUM_BOARD);
  const boardSlots = new Array(NUM_BOARD).fill(null);
  const boardCoords = new Array(NUM_BOARD).fill(null);
  for (let i = 0; i < boardPieces.length; i++) {
    boardSlots[i] = boardPieces[i][1];
    boardCoords[i] = parseKey(boardPieces[i][0]);
  }
  const equipSlots = new Array(NUM_EQUIP).fill(null);
  for (let i = 0; i < NUM_EQUIP; i++) equipSlots[i] = ps.temp?.[i] || null;
  const placePieces = [...benchSlots, ...boardSlots]; // 18 slots

  // ---- Build exact primary_mask(128), place_tile_mask(18x36), equip_target_mask(5x18) ----
  const primaryMask = new Uint8Array(NUM_PRIMARY);
  const placeTileMaskFlat = new Uint8Array(NUM_PLACE_UNITS * NUM_TILES);
  const equipTargetMaskFlat = new Uint8Array(NUM_EQUIP * NUM_PLACE_UNITS);
  const prepSteps = prepStepsBySeat.get(pid) ?? 0;
  const canPrepAct = kind === 'prep' && !ps._gate() && prepSteps < MAX_PREP_STEPS_PER_ROUND;

  if (kind === 'band') {
    for (let i = 0; i < optionActions.length; i++) primaryMask[PICK_OPTION_BASE + i] = 1;
    // Optional training-time randomized band exploration (subset of K legal bands)
    const expProb = Number(currentModeCfg?.band_explore_prob || 0.0);
    const expK = Math.max(2, Number(currentModeCfg?.band_explore_k || 6));
    if (expProb > 0.0 && optionActions.length > expK) {
      let override = bandMaskOverrideBySeat.get(pid);
      if (!override) {
        const brng = makeRng((Number(mObj.seed || 1) * 2654435761 + Number(ps.seat || 0) * 9973) >>> 0);
        if (brng() < expProb) {
          const allIdx = Array.from({ length: optionActions.length }, (_, k) => k);
          for (let i = allIdx.length - 1; i > 0; i--) {
            const j = Math.floor(brng() * (i + 1));
            const tmp = allIdx[i];
            allIdx[i] = allIdx[j];
            allIdx[j] = tmp;
          }
          override = new Set(allIdx.slice(0, expK));
        } else {
          override = new Set();
        }
        bandMaskOverrideBySeat.set(pid, override);
      }
      if (override.size > 0) {
        for (let i = 0; i < optionActions.length; i++) {
          primaryMask[PICK_OPTION_BASE + i] = override.has(i) ? 1 : 0;
        }
      }
    }
  } else if (kind === 'card') {
    for (let i = 0; i < optionActions.length; i++) primaryMask[PICK_OPTION_BASE + i] = 1;
  } else if (kind === 'prep') {
    if (optionActions.length > 0) {
      for (let i = 0; i < optionActions.length; i++) primaryMask[PICK_OPTION_BASE + i] = 1;
    }
    if (canPrepAct && optionActions.length === 0) {
      if (actions.some((a) => a.intent?.t === 'g.buy' && a.intent.slot === NUM_SHOP)) {
        primaryMask[PICK_OPTION_BASE + EXTRA_SHOP_CHOICE] = 1;
      }
      // Shop buy / refresh / upgrade / freeze
      for (let slot = 0; slot < NUM_SHOP; slot++) {
        const s = own.shop?.slots?.[slot];
        if (s && !s.sold && s.price <= own.funds && ps.handSlot(s.kind) >= 0) {
          primaryMask[BUY_BASE + slot] = 1;
        }
      }
      if (own.funds >= (own.shop?.refreshPrice ?? 999)) primaryMask[REFRESH] = 1;
      if (
        own.shop &&
        own.shop.level < own.shop.maxLevel &&
        own.funds >= own.shop.upgradePrice &&
        !ps._testShopNext
      ) {
        primaryMask[UPGRADE] = 1;
      }
      const shopKey = shopSnapshotKey(own);
      if (freezeBlockedShopBySeat.get(pid) !== shopKey && own.shop?.slots?.some((s) => s && !s.sold)) {
        primaryMask[FREEZE] = 1;
      }

      // Sell bench / board & retreat board
      const freeHand = (ps.hand || []).findIndex((p) => !p);
      const totalChessOwned =
        (ps.hand || []).filter((p) => p && p.kind === 'chess').length +
        [...(ps.board?.values() || [])].filter((p) => p && p.kind === 'chess').length;

      for (let i = 0; i < NUM_BENCH; i++) {
        const p = benchSlots[i];
        if (p && p.kind === 'chess' && !(roundIndex === 1 && totalChessOwned <= 1)) {
          primaryMask[SELL_BENCH_BASE + i] = 1;
        }
      }
      for (let i = 0; i < NUM_BOARD; i++) {
        const p = boardSlots[i];
        if (!p) continue;
        if (p.kind === 'chess' && !(roundIndex === 1 && totalChessOwned <= 1)) {
          primaryMask[SELL_BOARD_BASE + i] = 1;
        }
        if (freeHand >= 0) {
          primaryMask[RETREAT_BASE + i] = 1;
        }
      }

      // Destroy & atomic equip_item(0..4) -> target_unit(0..17)
      for (let i = 0; i < NUM_EQUIP; i++) {
        const it = equipSlots[i];
        if (!it || it.kind !== 'item') continue;
        primaryMask[DESTROY_EQUIP_BASE + i] = 1;
        const irec = gd.item(it.id);
        let anyTarget = false;
        if (irec?.itemType === 'EQUIP' && !String(irec.kind || '').startsWith('consume_on_equip')) {
          for (let u = 0; u < NUM_PLACE_UNITS; u++) {
            const target = placePieces[u];
            if (!target || target.kind !== 'chess') continue;
            if (ps._slotPolicy().accepts(target.items || [], irec)) {
              equipTargetMaskFlat[i * NUM_PLACE_UNITS + u] = 1;
              anyTarget = true;
            }
          }
        }
        if (anyTarget) primaryMask[EQUIP_BASE + i] = 1;
      }

      // Regulation command / active band skill
      const cmdV = ps.command ? commandView(ps) : null;
      if (cmdV && cmdV.ready && commandBlockedStateBySeat.get(pid) !== seatStateKey(ps)) {
        primaryMask[USE_COMMAND] = 1;
      }

      // Atomic place/move/swap unit(0..17) -> target_tile(0..35) with anti-loop constraints
      const boardFull = ps.deployCount >= ps.deployCap;
      const seatMoves = moveCountBySeat.get(pid);
      const seatVisited = visitedTilesBySeat.get(pid);
      const seatSelfRot = selfRotatedBySeat.get(pid);
      for (let u = 0; u < NUM_PLACE_UNITS; u++) {
        const piece = placePieces[u];
        if (!piece || (piece.kind !== 'chess' && piece.kind !== 'token')) continue;
        if ((seatMoves?.get(piece.uid) ?? 0) >= MAX_MOVES_PER_UNIT_PER_ROUND) continue;
        const fromBoard = u >= NUM_BENCH;
        const srcRC = fromBoard ? boardCoords[u - NUM_BENCH] : null;
        if (piece.kind === 'token' && ![...(ps.board?.values() || [])].some((o) => o.uid === piece.ownerUid)) {
          continue;
        }
        const visitedSet = seatVisited?.get(piece.uid) || null;
        const alreadyRotated = Boolean(seatSelfRot?.has(piece.uid));
        let anyTile = false;
        for (let ti = 0; ti < NUM_TILES; ti++) {
          const [r, c] = indexToRC(ti);
          if (!ps._legal(piece, r, c)) continue;
          const tKey = tileKey(r, c);
          if (visitedSet && visitedSet.has(tKey)) continue;
          const occ = ps.board.get(tKey) || null;
          if (piece.kind === 'token') {
            if (occ && occ !== piece) continue;
            if (occ === piece && alreadyRotated) continue;
          } else if (fromBoard) {
            if (occ === piece) {
              // Allow in-place facing rotation at most once per round (never after moving/placing)
              if (alreadyRotated) continue;
            } else if (occ) {
              const ownSummon = occ.kind === 'token' && occ.ownerUid === piece.uid;
              if (!ownSummon && (!srcRC || !ps._legal(occ, srcRC[0], srcRC[1]))) continue;
            }
          } else {
            // bench -> board: empty tile requires !boardFull; occupied chess tile allows swap even when full!
            if (!occ) {
              if (boardFull) continue;
            } else if (occ.kind !== 'chess') {
              if (boardFull) continue;
            }
          }
          placeTileMaskFlat[u * NUM_TILES + ti] = 1;
          anyTile = true;
        }
        if (anyTile) primaryMask[PLACE_BASE + u] = 1;
      }
    }
    if (own.canReady || prepSteps >= MAX_PREP_STEPS_PER_ROUND) {
      primaryMask[READY] = 1;
    }
  }
  if (!primaryMask.some((v) => v === 1)) {
    primaryMask[READY] = 1;
  }

  // ---- Stage geometry, special tiles, devices, routes, Boss zones ----
  const st = mObj.stage || gd.stage?.(mObj.stageId) || null;
  const stageRows = st && Array.isArray(st.rows) ? st.rows : null;
  const legend = st && st.tiles && typeof st.tiles === 'object' ? st.tiles : {};
  const stageDevices = Array.isArray(st?.devices) ? st.devices : [];
  const deviceOverrides = ps.deviceOverrides || {};

  let hasBlower = 0.0;
  let hasCannon = 0.0;
  let hasColdWind = 0.0;
  let hasMire = 0.0;
  let hasGrass = 0.0;
  let hasSpeedup = 0.0;
  let hasInfection = 0.0;
  const tileCrate = new Uint8Array(NUM_TILES);
  const tilePlat = new Uint8Array(NUM_TILES);
  const tileBlowerDx = new Float32Array(NUM_TILES);
  const tileBlowerDy = new Float32Array(NUM_TILES);

  for (const dev of stageDevices) {
    if (!dev) continue;
    const keyStr = String(dev.key || dev.tokenKey || '');
    const roleStr = String(dev.role || '');
    const active =
      dev.alias && Object.prototype.hasOwnProperty.call(deviceOverrides, dev.alias)
        ? Boolean(deviceOverrides[dev.alias])
        : !dev.hidden;
    if (!active) continue;
    if (roleStr === 'coldWind' || keyStr.includes('acblzd')) hasColdWind = 1.0;
    if (roleStr === 'mireController' || keyStr.includes('mire')) hasMire = 1.0;
    if (keyStr.includes('cnnon') || keyStr.includes('cannon')) hasCannon = 1.0;
    if (keyStr.includes('blower') || roleStr === 'blower') {
      hasBlower = 1.0;
      const [dr, dc] = dirVec(normDir(dev.dir || 'RIGHT'));
      const pos = Array.isArray(dev.pos) ? dev.pos : null;
      if (pos) {
        for (let ti = 0; ti < NUM_TILES; ti++) {
          const [r, c] = indexToRC(ti);
          const [sr, sc] = fieldTile(deployField, r, c);
          const sameLine =
            (dr === 0 && sr === pos[0] && (dc > 0 ? sc >= pos[1] : sc <= pos[1])) ||
            (dc === 0 && sc === pos[1] && (dr > 0 ? sr >= pos[0] : sr <= pos[0]));
          if (sameLine) {
            tileBlowerDx[ti] = dc * (deployField === 'bossR' ? -1 : 1);
            tileBlowerDy[ti] = dr;
          }
        }
      }
    }
    if (Array.isArray(dev.pos)) {
      for (let ti = 0; ti < NUM_TILES; ti++) {
        const [r, c] = indexToRC(ti);
        const [sr, sc] = fieldTile(deployField, r, c);
        if (sr === dev.pos[0] && sc === dev.pos[1]) {
          if (roleStr === 'crate' || roleStr === 'mound') tileCrate[ti] = 1;
          if (roleStr === 'platform' || roleStr === 'waterPlatform') tilePlat[ti] = 1;
        }
      }
    }
  }

  const groundFlow = new Float32Array(NUM_TILES);
  const flyFlow = new Float32Array(NUM_TILES);
  const routeProgSum = new Float32Array(NUM_TILES);
  const routeProgCnt = new Float32Array(NUM_TILES);
  const isGroundRoute = new Uint8Array(NUM_TILES);
  const isFlyRoute = new Uint8Array(NUM_TILES);
  const isBossBody = new Uint8Array(NUM_TILES);
  const isBossStrike = new Uint8Array(NUM_TILES);
  try {
    const fm = fieldModel(mObj, ps, true);
    for (const rt of fm?.routes || []) {
      const tiles = rt.tiles || [];
      const len = Math.max(1, tiles.length - 1);
      const weight = Math.min(5.0, (Number(rt.n || 1) * Number(rt.hp || 1000)) / 50000.0);
      for (let i = 0; i < tiles.length; i++) {
        const [r, c] = parseKey(tiles[i]);
        const ti = tileIndex(r, c);
        if (ti < 0) continue;
        if (rt.fly) {
          isFlyRoute[ti] = 1;
          flyFlow[ti] += weight;
        } else {
          isGroundRoute[ti] = 1;
          groundFlow[ti] += weight;
        }
        routeProgSum[ti] += i / len;
        routeProgCnt[ti] += 1;
      }
    }
    if (fm?.lead?.tiles) {
      for (const k of fm.lead.tiles) {
        const [r, c] = parseKey(k);
        const ti = tileIndex(r, c);
        if (ti >= 0) isBossBody[ti] = 1;
      }
    }
    if (fm?.lead?.strike) {
      for (const k of fm.lead.strike) {
        const [r, c] = parseKey(k);
        const ti = tileIndex(r, c);
        if (ti >= 0) isBossStrike[ti] = 1;
      }
    }
  } catch {
    // Field model unavailable during band draft
  }

  const tileMeta = new Array(NUM_TILES);
  for (let ti = 0; ti < NUM_TILES; ti++) {
    const [r, c] = indexToRC(ti);
    const [sr, sc] = fieldTile(deployField, r, c);
    const line = stageRows && typeof stageRows[sr] === 'string' ? stageRows[sr] : null;
    const glyph = line ? line[sc] : null;
    const tdef = glyph != null && Object.prototype.hasOwnProperty.call(legend, glyph) ? legend[glyph] : null;
    const tKey = String(tdef?.tileKey || 'tile_forbidden');
    const spec = String(tdef?.special || '');
    const isInf = spec === 'infection' || tKey === 'tile_infection' ? 1.0 : 0.0;
    const isMire = spec === 'mire' || tKey === 'tile_mire' ? 1.0 : 0.0;
    const isGrass = spec === 'duelGrass' || tKey === 'tile_duel_grassland' ? 1.0 : 0.0;
    const isSpd = spec === 'speedup' || tKey === 'tile_speedup' ? 1.0 : 0.0;
    const isFence = tKey === 'tile_fence_bound' ? 1.0 : 0.0;
    if (isInf) hasInfection = 1.0;
    if (isMire) hasMire = 1.0;
    if (isGrass) hasGrass = 1.0;
    if (isSpd) hasSpeedup = 1.0;
    tileMeta[ti] = {
      r,
      c,
      tKey,
      depCls: deployMap.get(tileKey(r, c)) || null,
      isInf,
      isMire,
      isGrass,
      isSpd,
      isFence,
    };
  }

  // ---- Bonds, owned copies, teammate info ----
  const ownedBondMap = new Map();
  let totalLayers = 0;
  let maxBondTier = 0;
  for (const b of own.bonds || []) {
    if (!b?.bondId) continue;
    ownedBondMap.set(b.bondId, b);
    totalLayers += Number(b.layers || 0);
    if (Number(b.tier || 0) > maxBondTier) maxBondTier = Number(b.tier || 0);
  }
  const disabledSet = new Set([
    ...(mObj.disabledBonds?.drawn || []),
    ...(mObj.disabledBonds?.staticOff || []),
  ]);
  const ownedBaseCounts = new Map();
  for (const p of [...benchSlots, ...boardSlots]) {
    if (p && p.kind === 'chess') {
      const b = gd.baseIdOf(p.id);
      ownedBaseCounts.set(b, (ownedBaseCounts.get(b) || 0) + 1);
    }
  }

  // Teammates (full vs blind)
  const teammateTokens = [];
  const teammateIds = [];
  const teammateMask = [];
  const teammateBandIds = new Set();
  const teammateBaseCounts = new Map();
  const teammates = (pub.players || []).filter((p) => p.playerId !== pid).slice(0, NUM_TEAMMATES);
  for (let i = 0; i < NUM_TEAMMATES; i++) {
    const tm = teammates[i];
    if (!tm || isBlind) {
      teammateTokens.push(new Array(TEAMMATE_FEAT_DIM).fill(0.0));
      teammateIds.push(0);
      teammateMask.push(0);
      continue;
    }
    if (tm.bandId) teammateBandIds.add(String(tm.bandId));
    const tps = mObj.players.get(tm.playerId);
    const tBoard = tps ? [...tps.board.values()] : [];
    let tGolden = 0;
    let tHighTier = 0;
    for (const u of tBoard) {
      if (u.kind !== 'chess') continue;
      const b = gd.baseIdOf(u.id);
      teammateBaseCounts.set(b, (teammateBaseCounts.get(b) || 0) + 1);
      if (gd.isGolden(u.id)) tGolden++;
      if ((gd.tierOf(u.id) || 1) >= 4) tHighTier++;
    }
    const tBonds = tm.bonds || [];
    const topB = tBonds.slice().sort((a, b) => (b.tier || 0) - (a.tier || 0) || (b.count || 0) - (a.count || 0))[0];
    const tLayers = tBonds.reduce((acc, b) => acc + Number(b.layers || 0), 0);
    teammateTokens.push([
      1.0,
      tm.alive ? 1.0 : 0.0,
      Math.min(2.0, Number(tm.lp || 0) / 45.0),
      Number(tm.shopLevel || tps?.shop?.level || 1) / 6.0,
      tBoard.length / 8.0,
      tGolden / 8.0,
      tHighTier / 8.0,
      Math.min(1.0, Number(topB?.count || 0) / 10.0),
      Math.min(1.0, Number(topB?.tier || 0) / 4.0),
      Math.min(2.0, tLayers / 100.0),
      Math.min(3.0, Number(tm.stats?.bossDamage || 0) / 1_000_000.0),
      Math.min(3.0, Number(tm.stats?.dmgDealt || 0) / 1_000_000.0),
      tm.bandId === 'band_sarkazb' ? 1.0 : 0.0,
      tm.bandId === 'band_amedic' ? 1.0 : 0.0,
      tm.bandId === 'band_ioleta' ? 1.0 : 0.0,
      tm.bandId === 'band_mech' ? 1.0 : 0.0,
      tm.bandId === 'band_bonus' ? 1.0 : 0.0,
      0.0,
      0.0,
      0.0,
      0.0,
      0.0,
      0.0,
      0.0,
    ]);
    teammateIds.push(entityIdBucket(tm.bandId || topB?.bondId));
    teammateMask.push(1);
  }

  // ---- Unit tokens (23x44) + live ally tile coverage from boardSlots ----
  const occPresent = new Uint8Array(NUM_TILES);
  const occBlocker = new Uint8Array(NUM_TILES);
  const occHealer = new Uint8Array(NUM_TILES);
  const occGolden = new Uint8Array(NUM_TILES);
  const allyDpsCover = new Float32Array(NUM_TILES);
  const allyAirCover = new Float32Array(NUM_TILES);
  const allyHealCover = new Float32Array(NUM_TILES);

  const unitTokens = [];
  const unitIds = [];
  const unitItemIds = [];
  const unitMask = [];

  const encodeUnitSlot = (p, areaCode, rc) => {
    if (!p) {
      unitTokens.push(new Array(UNIT_FEAT_DIM).fill(0.0));
      unitIds.push(0);
      unitItemIds.push([0, 0, 0, 0]);
      unitMask.push(0);
      return;
    }
    const isChess = p.kind === 'chess';
    const isToken = p.kind === 'token';
    const rec = resolvePieceRec(gd, ps, p);
    const stats = rec?.stats || {};
    const base = isChess ? gd.baseIdOf(p.id) : p.id;
    const rs = isChess || isToken ? rangeSummary(rec) : { grid: [], size: 0, fwd: 0, back: 0, side: 0, selfOnly: 0 };
    const dir = areaCode === 1 ? normDir(pieceDir(p)) : 'RIGHT';
    const r = rc ? rc[0] : FIELD.r0;
    const c = rc ? rc[1] : FIELD.c0;
    const ti = areaCode === 1 ? tileIndex(r, c) : -1;
    const tm = ti >= 0 ? tileMeta[ti] : null;
    const blocker = isBlockerRec(rec);
    const healer = isHealerRec(rec);
    const airHit = hitsFlyRec(rec);
    const golden = Boolean(rec?.isGolden);

    const itemsArr = Array.isArray(p.items) ? p.items : [];
    let itemAtk = 0;
    let itemHp = 0;
    let itemAspd = 0;
    let itemDef = 0;
    let itemRes = 0;
    let itemGrantBond = 0;
    const hashedItems = [0, 0, 0, 0];
    for (let k = 0; k < itemsArr.length; k++) {
      const itId = typeof itemsArr[k] === 'string' ? itemsArr[k] : itemsArr[k]?.id || '';
      if (k < MAX_UNIT_ITEMS) hashedItems[k] = entityIdBucket(itId);
      const irec = gd.item(itId);
      const ibb = irec?.stats || irec?.bb || {};
      itemAtk += Number(ibb.atk || ibb.ATK || 0);
      itemHp += Number(ibb.maxHp || ibb.max_hp || ibb.MAX_HP || 0);
      itemAspd += Number(ibb.attackSpeed || ibb.attack_speed || ibb.ASPD || 0);
      itemDef += Number(ibb.def || ibb.DEF || 0);
      itemRes += Number(ibb.res || ibb.magicResistance || ibb.RES || 0);
      if (irec?.giveBondId || irec?.canGiveBond) itemGrantBond = 1.0;
    }
    const atkVal = Number(stats.atk || 0) + itemAtk;
    const batVal = Math.max(0.2, Number(stats.bat || 1.0));
    const approxDps = atkVal / batVal / 1000.0;

    if (areaCode === 1 && ti >= 0) {
      occPresent[ti] = 1;
      if (blocker) occBlocker[ti] = 1;
      if (healer) occHealer[ti] = 1;
      if (golden) occGolden[ti] = 1;
      for (const pt of rs.grid) {
        if (!Array.isArray(pt) || pt.length < 2) continue;
        const [dr, dc] = rotateOffset(Number(pt[0]) || 0, Number(pt[1]) || 0, dir);
        const covIdx = tileIndex(r + dr, c + dc);
        if (covIdx < 0) continue;
        if (healer) allyHealCover[covIdx] += 1.0;
        else {
          allyDpsCover[covIdx] += approxDps;
          if (airHit) allyAirCover[covIdx] += approxDps;
        }
      }
    }

    const bonds = rec?.bonds || [];
    const bondHits = bonds.reduce((acc, bId) => acc + Number(ownedBondMap.get(bId)?.count || 0), 0);
    const maxSlots = gd.equipSlots(p.id);

    unitTokens.push([
      1.0,
      areaCode === 0 ? 1.0 : 0.0,
      areaCode === 1 ? 1.0 : 0.0,
      areaCode === 2 ? 1.0 : 0.0,
      isChess ? 1.0 : isToken ? 0.5 : 0.0,
      Number(isChess ? gd.tierOf(p.id) || 1 : 1) / 6.0,
      golden ? 1.0 : 0.0,
      Math.min(1.0, itemsArr.length / maxSlots),
      maxSlots / 4.0,
      areaCode === 1 ? (r - FIELD.r0) / 3.0 : 0.0,
      areaCode === 1 ? (c - FIELD.c0) / 8.0 : 0.0,
      areaCode === 1 && dir === 'RIGHT' ? 1.0 : 0.0,
      areaCode === 1 && dir === 'UP' ? 1.0 : 0.0,
      areaCode === 1 && dir === 'DOWN' ? 1.0 : 0.0,
      areaCode === 1 && dir === 'LEFT' ? 1.0 : 0.0,
      (PROF_INDEX[rec?.profession] || 0) / 8.0,
      rec?.position === 'RANGED' ? 1.0 : 0.0,
      airHit ? 1.0 : 0.0,
      rec?.dmgType === 'arts' ? 1.0 : 0.0,
      healer ? 1.0 : 0.0,
      Math.min(3.0, Number(stats.maxHp || 0) / 5000.0),
      Math.min(3.0, Number(stats.atk || 0) / 1500.0),
      Math.min(2.0, Number(stats.def || 0) / 1000.0),
      Math.min(1.0, Number(stats.res || 0) / 100.0),
      Math.min(1.0, Number(stats.blockCnt || 0) / 4.0),
      Math.min(2.0, batVal / 2.0),
      Math.min(2.0, rs.size / 20.0),
      Math.min(1.5, rs.fwd / 5.0),
      Math.min(1.5, rs.back / 3.0),
      Math.min(1.5, rs.side / 3.0),
      rs.selfOnly,
      canHighGroundRec(rec) ? 1.0 : 0.0,
      Math.min(1.0, bondHits / 10.0),
      Math.min(1.0, (ownedBaseCounts.get(base) || 0) / 3.0),
      Math.min(2.0, itemAtk / 1000.0),
      Math.min(2.0, itemHp / 5000.0),
      Math.min(2.0, itemAspd / 100.0),
      Math.min(2.0, itemDef / 500.0),
      itemGrantBond,
      tm ? tm.isInf : 0.0,
      tm ? tm.isMire : 0.0,
      tm ? tm.isGrass : 0.0,
      tm ? tm.isSpd : 0.0,
      ti >= 0 && isGroundRoute[ti] ? 1.0 : 0.0,
    ]);
    unitIds.push(entityIdBucket(base));
    unitItemIds.push(hashedItems);
    unitMask.push(1);
  };

  for (let i = 0; i < NUM_BENCH; i++) encodeUnitSlot(benchSlots[i], 0, null);
  for (let i = 0; i < NUM_BOARD; i++) encodeUnitSlot(boardSlots[i], 1, boardCoords[i]);
  for (let i = 0; i < NUM_EQUIP; i++) encodeUnitSlot(equipSlots[i], 2, null);

  // ---- Tile tokens (36x28) ----
  const tileTokens = [];
  const tileIds = [];
  for (let ti = 0; ti < NUM_TILES; ti++) {
    const tm = tileMeta[ti];
    const prog = routeProgCnt[ti] > 0 ? routeProgSum[ti] / routeProgCnt[ti] : 0.0;
    tileTokens.push([
      (tm.r - FIELD.r0) / 3.0,
      (tm.c - FIELD.c0) / 8.0,
      tm.depCls === 'melee' ? 1.0 : 0.0,
      tm.depCls === 'ranged' ? 1.0 : 0.0,
      tm.depCls == null ? 1.0 : 0.0,
      tm.isInf,
      tm.isMire,
      tm.isGrass,
      tm.isSpd,
      tm.isFence,
      tileCrate[ti] ? 1.0 : 0.0,
      tilePlat[ti] ? 1.0 : 0.0,
      tileBlowerDx[ti],
      tileBlowerDy[ti],
      isGroundRoute[ti] ? 1.0 : 0.0,
      isFlyRoute[ti] ? 1.0 : 0.0,
      Math.min(5.0, groundFlow[ti]),
      Math.min(5.0, flyFlow[ti]),
      prog,
      isBossBody[ti] ? 1.0 : 0.0,
      isBossStrike[ti] ? 1.0 : 0.0,
      occPresent[ti] ? 1.0 : 0.0,
      occBlocker[ti] ? 1.0 : 0.0,
      occHealer[ti] ? 1.0 : 0.0,
      occGolden[ti] ? 1.0 : 0.0,
      Math.min(5.0, allyDpsCover[ti]),
      Math.min(5.0, allyAirCover[ti]),
      Math.min(1.0, allyHealCover[ti] / 3.0),
    ]);
    tileIds.push(entityIdBucket(tm.tKey));
  }

  // ---- Bond tokens (26x18) ----
  const allBondIds = [...(gd.bondIds || [])].slice(0, NUM_BONDS);
  const bondTokens = [];
  const bondIds = [];
  const bondMask = [];
  for (let i = 0; i < NUM_BONDS; i++) {
    const bId = allBondIds[i];
    if (!bId) {
      bondTokens.push(new Array(BOND_FEAT_DIM).fill(0.0));
      bondIds.push(0);
      bondMask.push(0);
      continue;
    }
    const def = gd.bond(bId) || {};
    const cur = ownedBondMap.get(bId) || {};
    const cnt = Number(cur.count || 0);
    const tier = Number(cur.tier || 0);
    const layers = Number(cur.layers || 0);
    const thresholds = Array.isArray(def.thresholds) ? def.thresholds : [];
    const nextThresh = thresholds.find((th) => th > cnt) ?? 0;
    const gap = nextThresh > 0 ? nextThresh - cnt : 0;
    const maxReached = thresholds.length > 0 && cnt >= thresholds[thresholds.length - 1] ? 1.0 : 0.0;
    bondTokens.push([
      1.0,
      Math.min(1.0, cnt / 10.0),
      Math.min(1.0, tier / 4.0),
      Math.min(2.0, layers / 60.0),
      nextThresh / 10.0,
      gap / 10.0,
      maxReached,
      disabledSet.has(bId) ? 1.0 : 0.0,
      def.isCore ? 1.0 : 0.0,
      def.isFaction ? 1.0 : 0.0,
      tier > 0 ? 1.0 : 0.0,
      cnt > 0 ? 1.0 : 0.0,
      Math.min(1.0, thresholds.length / 4.0),
      0.0,
      0.0,
      0.0,
      0.0,
      0.0,
    ]);
    bondIds.push(entityIdBucket(bId));
    bondMask.push(1);
  }

  // ---- Shop tokens (5x28) ----
  const shopTokens = [];
  const shopIds = [];
  const shopMask = [];
  for (let i = 0; i < NUM_SHOP; i++) {
    const s = own.shop?.slots?.[i];
    if (!s || s.sold) {
      shopTokens.push(new Array(SHOP_FEAT_DIM).fill(0.0));
      shopIds.push(0);
      shopMask.push(0);
      continue;
    }
    const isChess = s.kind === 'chess';
    const rec = isChess ? gd.chess(s.id) : gd.item(s.id);
    const stats = rec?.stats || {};
    const base = isChess ? gd.baseIdOf(s.id) : s.id;
    const bonds = rec?.bonds || [];
    const ownedCopies = ownedBaseCounts.get(base) || 0;
    const mateCopies = isBlind ? 0 : teammateBaseCounts.get(base) || 0;
    const bondHits = bonds.reduce((acc, bId) => acc + Number(ownedBondMap.get(bId)?.count || 0), 0);
    const poolLeft = Number(mObj.pool?.remaining?.(base) ?? 0);
    shopTokens.push([
      1.0,
      isChess ? 1.0 : 0.0,
      isChess ? 0.0 : 1.0,
      Number(s.price || 0) / 10.0,
      Number(isChess ? gd.tierOf(s.id) || 1 : 1) / 6.0,
      s.frozen ? 1.0 : 0.0,
      s.price <= own.funds ? 1.0 : 0.0,
      (PROF_INDEX[rec?.profession] || 0) / 8.0,
      rec?.position === 'RANGED' ? 1.0 : 0.0,
      hitsFlyRec(rec) ? 1.0 : 0.0,
      rec?.dmgType === 'arts' ? 1.0 : 0.0,
      isHealerRec(rec) ? 1.0 : 0.0,
      Math.min(2.0, Number(stats.maxHp || 0) / 5000.0),
      Math.min(2.0, Number(stats.atk || 0) / 1500.0),
      Math.min(2.0, Number(stats.def || 0) / 1000.0),
      Math.min(1.0, Number(stats.res || 0) / 100.0),
      Math.min(1.0, Number(stats.blockCnt || 0) / 4.0),
      Math.min(2.0, Number(stats.bat || 1.0) / 2.0),
      Math.min(1.0, ownedCopies / 3.0),
      ownedCopies === 2 ? 1.0 : 0.0,
      Math.min(1.0, bondHits / 10.0),
      0.0,
      bonds.length / 4.0,
      Math.min(1.0, poolLeft / 12.0),
      rec?.giveBondId ? 1.0 : 0.0,
      Math.min(1.0, mateCopies / 6.0),
      primaryMask[BUY_BASE + i],
      0.0,
    ]);
    shopIds.push(entityIdBucket(base));
    shopMask.push(1);
  }

  // ---- Choice tokens (64x24) ----
  const teammateHasGoliath = !isBlind && teammateBandIds.has('band_sarkazb');
  const teammateHasTouch = !isBlind && teammateBandIds.has('band_amedic');
  const choiceTokens = [];
  const choiceIds = [];
  const choiceMask = [];
  for (let i = 0; i < NUM_CHOICES; i++) {
    const act = optionActions[i];
    const extra = i === EXTRA_SHOP_CHOICE && kind === 'prep' && !optionActions.length && own.shop?.slots?.[NUM_SHOP];
    if (extra && !extra.sold) {
      const token = new Array(CHOICE_FEAT_DIM).fill(0);
      token[0] = 1;
      token[10] = extra.price / 10;
      token[11] = (gd.item(extra.id)?.tier || 1) / 6;
      token[18] = primaryMask[PICK_OPTION_BASE + i];
      choiceTokens.push(token);
      choiceIds.push(entityIdBucket(extra.id));
      choiceMask.push(1);
      continue;
    }
    if (!act) {
      choiceTokens.push(new Array(CHOICE_FEAT_DIM).fill(0.0));
      choiceIds.push(0);
      choiceMask.push(0);
      continue;
    }
    const intent = act.intent || {};
    const t = intent.t || '';
    const isBand = t === 'g.band';
    const bandRec = isBand && intent.bandId ? gd.band(intent.bandId) : null;
    const card =
      kind === 'card'
        ? pub.sp?.cards?.find((c) => c.idx === intent.idx)
        : own.personalChoice?.cards?.[intent.idx];
    const rewardSlot = t === 'g.reward' ? own.shop?.rewardOffer?.slots?.[intent.idx] : null;
    const entityKey = intent.bandId || rewardSlot?.id || card?.effectId || card?.id || act.text || act.id;
    const bandBonds = bandRec?.bondIds || [];
    const bandDisabled = bandBonds.some((b) => disabledSet.has(b)) ? 1.0 : 0.0;
    const synergyFlag =
      !isBlind && isBand && intent.bandId === 'band_amedic' && teammateHasGoliath && !teammateHasTouch
        ? 1.0
        : 0.0;
    const takenFlag = !isBlind && isBand && teammateBandIds.has(String(intent.bandId)) ? 1.0 : 0.0;
    let rewardMerge = 0.0;
    let rewardBondHits = 0.0;
    if (rewardSlot?.id) {
      const rBase = gd.baseIdOf(rewardSlot.id);
      if ((ownedBaseCounts.get(rBase) || 0) === 2) rewardMerge = 1.0;
      const rRec = gd.chess(rewardSlot.id);
      rewardBondHits = Math.min(
        1.0,
        (rRec?.bonds || []).reduce((acc, bId) => acc + Number(ownedBondMap.get(bId)?.count || 0), 0) / 10.0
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
      Number(card?.tier || rewardSlot?.tier || 1) / 6.0,
      Number(card?.killChance ?? 0.5),
      card?.kind === 'bounty' ? 1.0 : 0.0,
      rewardMerge,
      rewardBondHits,
      synergyFlag,
      takenFlag,
      primaryMask[PICK_OPTION_BASE + i],
      0.0,
      0.0,
      0.0,
      0.0,
      0.0,
    ]);
    choiceIds.push(entityIdBucket(entityKey));
    choiceMask.push(1);
  }

  // ---- Wave tokens (16x16) ----
  const scale = typeof gd.enemyScale === 'function' ? gd.enemyScale(roundIndex) : null;
  const liveHpMul = Number(scale?.hpMul ?? 1.0);
  const liveAtkMul = Number(scale?.atkMul ?? 1.0);
  const liveSpdMul = Number(scale?.speedMul ?? 1.0);
  const waveObj = mObj.wave || (typeof mObj.bossGroupOf === 'function' ? mObj.bossGroupOf(ps)?.wave : null);
  const routesArr = Array.isArray(waveObj?.routes) ? waveObj.routes : [];
  const spawnsArr = Array.isArray(waveObj?.spawns) ? waveObj.spawns : [];
  const wGroups = new Map();
  let totalSpawns = 0;
  let flyCount = 0;
  let eliteCount = 0;
  for (const s of spawnsArr) {
    if (!s || !s.enemyKey || s.tag === 'part') continue;
    const e = gd.enemy(s.enemyKey);
    const est = e?.stats || {};
    const cnt = Math.max(1, Number(s.count || 1));
    const isFly = Boolean(e?.isFlyEnemy || est.motion === 'FLY');
    const isElite = Boolean(e?.levelType === 'ELITE' || s.tag === 'elite');
    const isBossUnit = Boolean(e?.levelType === 'BOSS' || s.tag === 'boss');
    totalSpawns += cnt;
    if (isFly) flyCount += cnt;
    if (isElite) eliteCount += cnt;
    const rIdx = Number(s.routeIndex ?? 0);
    const gk = `${s.enemyKey}|${rIdx}`;
    const tSpawn = Number(s.time ?? s.t ?? 0);
    const rt = routesArr[rIdx];
    const startPt = Array.isArray(rt?.start) ? rt.start : [0, 0];
    let g = wGroups.get(gk);
    if (!g) {
      g = {
        enemyKey: s.enemyKey,
        count: 0,
        hp: Number(est.maxHp || 1000) * liveHpMul * Number(s.mods?.hpMul ?? 1.0),
        atk: Number(est.atk || 200) * liveAtkMul * Number(s.mods?.atkMul ?? 1.0),
        def: Number(est.def || 0),
        res: Number(est.res || 0),
        spd: Number(est.moveSpeed || 1.0) * liveSpdMul * Number(s.mods?.speedMul ?? 1.0),
        isFly: isFly ? 1.0 : 0.0,
        isElite: isElite ? 1.0 : 0.0,
        isBoss: isBossUnit ? 1.0 : 0.0,
        isBounty: s.bounty ? 1.0 : 0.0,
        lpReduce: Number(est.lifePointReduce || 1),
        tMin: tSpawn,
        tMax: tSpawn,
        gateR: Number(startPt[0] || 0),
        gateC: Number(startPt[1] || 0),
      };
      wGroups.set(gk, g);
    }
    g.count += cnt;
    if (tSpawn < g.tMin) g.tMin = tSpawn;
    if (tSpawn > g.tMax) g.tMax = tSpawn;
  }
  const sortedWave = [...wGroups.values()]
    .sort((a, b) => b.isBoss - a.isBoss || b.hp * b.count - a.hp * a.count)
    .slice(0, NUM_WAVES);
  const waveTokens = [];
  const waveIds = [];
  const waveMask = [];
  for (let i = 0; i < NUM_WAVES; i++) {
    const g = sortedWave[i];
    if (!g) {
      waveTokens.push(new Array(WAVE_FEAT_DIM).fill(0.0));
      waveIds.push(0);
      waveMask.push(0);
      continue;
    }
    waveTokens.push([
      1.0,
      Math.min(2.0, g.count / 20.0),
      Math.min(5.0, Math.log1p(Math.max(0, g.hp)) / 14.0),
      Math.min(3.0, g.atk / 3000.0),
      Math.min(2.0, g.def / 2000.0),
      Math.min(1.0, g.res / 100.0),
      Math.min(2.0, g.spd / 2.0),
      g.isFly,
      g.isElite,
      g.isBoss,
      g.isBounty,
      Math.min(1.0, g.lpReduce / 10.0),
      Math.min(2.0, g.tMin / 60.0),
      Math.min(2.0, g.tMax / 60.0),
      Math.min(1.5, g.gateR / 15.0),
      Math.min(1.5, g.gateC / 20.0),
    ]);
    waveIds.push(entityIdBucket(g.enemyKey));
    waveMask.push(1);
  }

  // ---- Global vec (64) & Global IDs (4) ----
  const alivePlayers = typeof mObj.alivePlayers === 'function' ? mObj.alivePlayers() : [];
  const teamHpTotal = isBlind
    ? Math.max(0, Number(ps.lp || 0))
    : alivePlayers.reduce((acc, p) => acc + Math.max(0, Number(p?.lp || 0)), 0);
  const cmdV = ps.command ? commandView(ps) : null;
  const factionSet = new Set((mObj.factions || []).map(String));
  const spawnDenom = Math.max(1, totalSpawns);
  const boardCount = boardPieces.length;
  const benchCount = benchSlots.filter(Boolean).length;
  const equipCount = equipSlots.filter(Boolean).length;

  const globalIds = [
    entityIdBucket(mObj.stageId),
    entityIdBucket(pub.bossId || mObj.bossId),
    entityIdBucket(own.bandId),
    entityIdBucket(cmdV?.effectId || ''),
  ];
  const globalVec = [
    roundIndex / 15.0,
    isBossRound ? 1.0 : 0.0,
    mObj.difficulty === 'ABYSS' ? 1.0 : 0.0,
    mObj.mode === 'coop' ? 1.0 : 0.0,
    kind === 'band' ? 1.0 : 0.0,
    kind === 'card' ? 1.0 : 0.0,
    kind === 'prep' ? 1.0 : 0.0,
    bossSide === 'R' ? 1.0 : 0.0,
    Math.min(1.0, alivePlayers.length / 4.0),
    0.0,
    Math.min(2.0, Number(own.funds || 0) / 50.0),
    Number(own.shop?.level || 1) / 6.0,
    Math.min(2.0, Number(own.shop?.upgradePrice || 0) / 15.0),
    Number(own.shop?.refreshPrice || 1) / 5.0,
    own.shop?.frozen ? 1.0 : 0.0,
    own.bandId === 'band_cannot' ? 1.0 : 0.0,
    Math.min(2.0, Math.max(0, Number(ps.lp || 0)) / 45.0),
    Math.min(2.0, teamHpTotal / 180.0),
    Math.min(1.0, Number(own.pendingLp || 0) / 10.0),
    boardCount / 8.0,
    Number(ps.deployCap || 8) / 8.0,
    benchCount / 10.0,
    equipCount / 5.0,
    Math.min(1.0, Number(own.stashCount || 0) / 5.0),
    Math.min(1.0, roundIndex / bossRound),
    Math.min(3.0, liveHpMul / 5.0),
    Math.min(3.0, liveAtkMul / 3.0),
    liveSpdMul / 1.5,
    prepSteps / MAX_PREP_STEPS_PER_ROUND,
    primaryMask[USE_COMMAND],
    optionActions.length > 0 ? 1.0 : 0.0,
    own.shop?.rewardOffer ? 1.0 : 0.0,
    Math.min(1.0, (own.bonds || []).filter((b) => (b.tier || 0) > 0).length / 10.0),
    maxBondTier / 4.0,
    Math.min(2.0, totalLayers / 100.0),
    Math.min(1.0, Number(cmdV?.cooldown || 0) / 5.0),
    ...FACTION_KEYS.map((fk) => (factionSet.has(fk) ? 1.0 : 0.0)),
    Math.min(2.0, totalSpawns / 40.0),
    flyCount / spawnDenom,
    eliteCount / spawnDenom,
    hasBlower,
    hasCannon,
    hasColdWind,
    hasMire,
    hasGrass,
    hasSpeedup,
    hasInfection,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
    0.0,
  ];
  while (globalVec.length < GLOBAL_DIM) globalVec.push(0.0);
  if (globalVec.length > GLOBAL_DIM) globalVec.length = GLOBAL_DIM;

  lastObsMetaBySeat.set(pid, {
    options: optionActions,
    benchSlots,
    boardSlots,
    equipSlots,
    primaryMask,
    placeTileMaskFlat,
    equipTargetMaskFlat,
  });

  const binBuf = packTacticalBinary({
    globalVec,
    tileTokens,
    bondTokens,
    shopTokens,
    unitTokens,
    choiceTokens,
    teammateTokens,
    waveTokens,
    globalIds,
    tileIds,
    bondIds,
    shopIds,
    unitIds,
    unitItemIds,
    choiceIds,
    teammateIds,
    waveIds,
    bondMask,
    shopMask,
    unitMask,
    choiceMask,
    teammateMask,
    waveMask,
    primaryMask,
    placeTileMaskFlat,
    equipTargetMaskFlat,
  });
  return { binBuf, primaryMask, placeTileMaskFlat, equipTargetMaskFlat, optionActions };
}

function executeTacticalAction(pid, primary, argSlot, argDir) {
  const ps = match.players.get(pid);
  const kind = decisionKind(match, ps);
  if (!kind) return { ok: false, error: 'NO_DECISION' };
  const meta = lastObsMetaBySeat.get(pid);
  if (kind === 'prep') {
    prepStepsBySeat.set(pid, (prepStepsBySeat.get(pid) ?? 0) + 1);
  }

  if (primary >= BUY_BASE && primary < REFRESH) {
    return match.handle(pid, { t: 'g.buy', slot: primary - BUY_BASE });
  }
  if (primary === REFRESH) {
    freezeBlockedShopBySeat.delete(pid);
    return match.handle(pid, { t: 'g.refresh' });
  }
  if (primary === UPGRADE) {
    return match.handle(pid, { t: 'g.levelUp' });
  }
  if (primary === FREEZE) {
    const res = match.handle(pid, { t: 'g.freeze' });
    freezeBlockedShopBySeat.set(pid, shopSnapshotKey(ps.privateView()));
    return res;
  }
  if (primary >= SELL_BENCH_BASE && primary < SELL_BOARD_BASE) {
    const piece = meta?.benchSlots?.[primary - SELL_BENCH_BASE];
    if (!piece) return { ok: false, error: 'EMPTY_BENCH' };
    return match.handle(pid, { t: 'g.sell', uid: piece.uid });
  }
  if (primary >= SELL_BOARD_BASE && primary < DESTROY_EQUIP_BASE) {
    const piece = meta?.boardSlots?.[primary - SELL_BOARD_BASE];
    if (!piece) return { ok: false, error: 'EMPTY_BOARD' };
    return match.handle(pid, { t: 'g.sell', uid: piece.uid });
  }
  if (primary >= DESTROY_EQUIP_BASE && primary < USE_COMMAND) {
    const piece = meta?.equipSlots?.[primary - DESTROY_EQUIP_BASE];
    if (!piece) return { ok: false, error: 'EMPTY_EQUIP' };
    return match.handle(pid, { t: 'g.destroy', uid: piece.uid });
  }
  if (primary === USE_COMMAND) {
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
  if (primary >= EQUIP_BASE && primary < PLACE_BASE) {
    const item = meta?.equipSlots?.[primary - EQUIP_BASE];
    const target =
      argSlot < NUM_BENCH
        ? meta?.benchSlots?.[argSlot]
        : meta?.boardSlots?.[argSlot - NUM_BENCH];
    if (!item || !target) return { ok: false, error: 'BAD_EQUIP_PAIR' };
    return match.handle(pid, { t: 'g.equip', itemUid: item.uid, targetUid: target.uid });
  }
  if (primary >= PLACE_BASE && primary < RETREAT_BASE) {
    const u = primary - PLACE_BASE;
    const fromBoard = u >= NUM_BENCH;
    const piece = fromBoard ? meta?.boardSlots?.[u - NUM_BENCH] : meta?.benchSlots?.[u];
    if (!piece) return { ok: false, error: 'EMPTY_UNIT' };
    let srcRC = null;
    if (fromBoard) {
      for (const [k, v] of ps.board?.entries() || []) {
        if (v && v.uid === piece.uid) {
          srcRC = parseKey(k);
          break;
        }
      }
    }
    const [row, col] = indexToRC(Math.max(0, Math.min(NUM_TILES - 1, argSlot)));
    const dir = DIRS[Math.max(0, Math.min(3, argDir))] || 'RIGHT';
    if (srcRC && srcRC[0] === row && srcRC[1] === col && normDir(pieceDir(piece)) === dir) {
      recordUnitMove(pid, piece.uid, srcRC, [row, col]);
      return { ok: true, noop: true, wasted: true };
    }
    const res = match.handle(pid, { t: 'g.move', uid: piece.uid, to: { area: 'board', row, col }, dir });
    if (res?.ok !== false) {
      recordUnitMove(pid, piece.uid, srcRC, [row, col]);
    }
    return res;
  }
  if (primary >= RETREAT_BASE && primary < READY) {
    const piece = meta?.boardSlots?.[primary - RETREAT_BASE];
    const freeIdx = (ps.hand || []).findIndex((p) => !p);
    if (!piece || freeIdx < 0) return { ok: false, error: 'RETREAT_FAILED' };
    let srcRC = null;
    for (const [k, v] of ps.board?.entries() || []) {
      if (v && v.uid === piece.uid) {
        srcRC = parseKey(k);
        break;
      }
    }
    const res = match.handle(pid, { t: 'g.move', uid: piece.uid, to: { area: 'hand', idx: freeIdx } });
    if (res?.ok !== false) {
      recordUnitMove(pid, piece.uid, srcRC, null);
    }
    return res;
  }
  if (primary === READY) {
    // ZERO bot.js arrange() / equipItems() crutch! Only clear mandatory open popups & overflow stash.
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
    if (ps.tempBlocksReady) {
      ps.resolveTemp();
    }
    if (ps.tempBlocksReady) {
      for (const p of ps.tempPieces()) {
        if (!p) continue;
        const slot = typeof ps.handSlot === 'function' ? ps.handSlot(p.kind) : -1;
        if (slot >= 0) {
          const area = ps.equipHand && p.kind === 'item' ? 'temp' : 'hand';
          match.handle(pid, { t: 'g.move', uid: p.uid, to: { area, idx: slot } });
        } else if (p.kind === 'chess') {
          match.handle(pid, { t: 'g.sell', uid: p.uid });
        } else {
          match.handle(pid, { t: 'g.destroy', uid: p.uid });
        }
      }
    }
    return match.handle(pid, { t: 'g.ready', ready: true });
  }
  if (primary >= PICK_OPTION_BASE && primary < NUM_PRIMARY) {
    if (kind === 'prep' && primary === PICK_OPTION_BASE + EXTRA_SHOP_CHOICE &&
        !meta.options.length && meta.primaryMask[primary]) {
      return match.handle(pid, { t: 'g.buy', slot: NUM_SHOP });
    }
    const opt = meta?.options?.[primary - PICK_OPTION_BASE];
    if (!opt?.intent) return { ok: false, error: 'NO_OPTION' };
    return match.handle(pid, opt.intent);
  }
  return { ok: false, error: 'UNKNOWN_PRIMARY' };
}

function computeTerminalBossRewards(summaryObj, matchObj, modeCfg) {
  const rc = modeCfg?.reward || {};
  const victoryBase = Number(rc.victory_base_bonus ?? 8.0);
  const elimPenalty = Number(rc.elimination_penalty ?? 0.0);
  const defeatProgW = Number(rc.defeat_boss_progress_weight ?? 3.5);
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
  const teamProgress = Math.min(1.0, totalDmg / maxHp);
  const ownQuota = maxHp / Math.max(1, n);
  for (const e of entries) {
    const share = totalDmg > 0 ? e.bossDamage / totalDmg : 0;
    const rank = rankByPid.get(e.playerId) || n;
    let comp = 0;
    let termReward = 0;
    let isMvp = false;
    if (victory) {
      if (n > 1 && totalDmg > 0) comp = shareW * (share - meanShare) + (rankBonusByPid.get(e.playerId) || 0);
      termReward = victoryBase + comp;
      isMvp = rank === 1 && e.bossDamage > 0;
    } else {
      // v4.1 dual defeat Boss progress: 4/7 team pool progress + 3/7 personal quota progress (<= defeatProgW)
      const ownProgress = Math.min(1.0, e.bossDamage / ownQuota);
      const dualProgress = (4.0 / 7.0) * teamProgress + (3.0 / 7.0) * ownProgress;
      termReward = (e.alive ? 0 : -elimPenalty) + defeatProgW * dualProgress;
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

function flushPendingAudit() {
  if (pendingAudit.length === 0) return { auditBins: null, auditTargets: [], auditMeta: [] };
  const items = pendingAudit.splice(0);
  const auditBins = Buffer.concat(items.map((x) => x.obsBin));
  const auditTargets = [];
  const auditMeta = [];
  for (const x of items) {
    for (const v of x.targets) auditTargets.push(v);
    for (const v of x.meta) auditMeta.push(v);
  }
  return { auditBins, auditTargets, auditMeta, auditCount: items.length };
}

function buildNeedSurrogateResponse() {
  const bins = Buffer.concat(pendingSurrogate.map((p) => p.obsBin));
  return {
    _binPayload: bins,
    status: 'need_surrogate',
    count: pendingSurrogate.length,
    bin_obs_bytes: bins.length,
  };
}

function finalizeStepResponse(ctx, adv) {
  const { actingPid, actingSeat, execRes, primary } = ctx;
  const next = adv.next;
  const nextPid = next?.playerId || actingPid;
  const ps = match.players.get(actingPid);
  const nowRound = Math.max(1, Number(match.round || 1));
  const nowLp = Math.max(0, Number(ps?.lp || 0));
  const prevRound = lastRoundBySeat.get(actingPid) ?? 1;
  const prevLp = lastLpBySeat.get(actingPid) ?? nowLp;
  const rc = currentModeCfg?.reward || {};
  const bossRound = Math.max(1, Number(match?.gd?.bossRound || 14));
  const killRatioBonus = Number(rc.kill_ratio_bonus ?? 0.03);
  const dangerScale = Number(rc.low_hp_danger_scale ?? 1.0);
  const prepWastePen = Number(rc.prep_waste_penalty ?? 0.002);

  let coopReward = 0.0;
  let compReward = 0.0;
  if (ps?.alive && nowRound > prevRound) {
    const baseClear = Number(rc.round_clear_bonus ?? 0.12);
    const useConvex = rc.round_clear_convex !== false;
    for (let r = prevRound + 1; r <= nowRound; r++) {
      const w = useConvex ? (Math.min(r, bossRound) / bossRound) ** 2 : 1.0;
      coopReward += baseClear * w;
    }
    const bStat = lastBattleStatsBySeat.get(actingPid);
    if (bStat) {
      lastBattleStatsBySeat.delete(actingPid);
      coopReward += killRatioBonus * bStat.killRatio;
    }
  }
  if (nowLp < prevLp) {
    coopReward -= computeDangerHpPenalty(prevLp, nowLp, dangerScale);
  }
  const seatPrepSteps = prepStepsBySeat.get(actingPid) ?? 0;
  const isRedundantPrepAct =
    primary === REFRESH || (primary >= PLACE_BASE && primary < READY);
  if (isRedundantPrepAct && seatPrepSteps > 20) {
    coopReward -= prepWastePen;
  }
  if (execRes?.wasted) coopReward -= 0.005;
  if (!execRes?.ok && !execRes?.noop) coopReward -= 0.01;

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

  lastRoundBySeat.set(actingPid, nowRound);
  lastLpBySeat.set(actingPid, nowLp);
  const obs = buildTacticalObservation(nextPid, terminated ? null : next?.kind || null);

  const pSummary = summary?.players?.find((p) => p.playerId === actingPid);
  const teamBossDmg = (summary?.players || []).reduce(
    (acc, p) => acc + Math.max(0, Number(p?.stats?.bossDamage || 0)),
    0
  );
  const bossMaxHp = Math.max(0, Number(match?.bossPool?.maxHp || 0));
  const bossPoolProgress = bossMaxHp > 0 ? Math.min(1.0, teamBossDmg / bossMaxHp) : 0.0;
  const myTerm = terminalByPid?.[actingPid] || null;
  const seatCoop = {};
  const seatComp = {};
  const seatShares = {};
  const seatMvp = {};
  const seatBands = {};
  for (const p of match.players.values()) seatBands[`seat_${p.seat}`] = String(p.bandId || '');
  if (terminalByPid) {
    for (const entry of Object.values(terminalByPid)) {
      const k = `seat_${entry.seat}`;
      seatCoop[k] = entry.terminalReward - entry.competitiveBonus;
      seatComp[k] = entry.competitiveBonus;
      seatShares[k] = entry.bossShare;
      seatMvp[k] = Boolean(entry.isMvp);
    }
  }

  const audit = flushPendingAudit();
  const payload = audit.auditBins ? Buffer.concat([obs.binBuf, audit.auditBins]) : obs.binBuf;
  return {
    _binPayload: payload,
    status: 'ok',
    acting_seat: actingSeat,
    active_seat: Number(match.players.get(nextPid)?.seat || 0),
    reward: coopReward + compReward,
    terminated,
    bin_obs_bytes: payload.length,
    obs_bytes: TACTICAL_BIN_BYTES,
    audit_count: audit.auditCount || 0,
    audit_targets: audit.auditTargets,
    audit_meta: audit.auditMeta,
    info: {
      exec_ok: Boolean(execRes?.ok),
      exec_error: execRes?.error ?? null,
      acting_seat: actingSeat,
      decision_kind: next?.kind ?? null,
      round: nowRound,
      prep_steps: seatPrepSteps,
      coop_reward: coopReward,
      comp_reward: compReward,
      victory: summary ? Boolean(summary.victory) : null,
      has_full_summary: Boolean(summary),
      rounds_passed: summary ? Number(summary.roundsPassed || 0) : nowRound - 1,
      boss_damage: Number(pSummary?.stats?.bossDamage || 0),
      team_boss_damage: teamBossDmg,
      boss_pool_progress: bossPoolProgress,
      boss_damage_share: Number(myTerm?.bossShare || 0),
      is_boss_mvp: Boolean(myTerm?.isMvp),
      match_errors: match.errorCount,
      sim_errors: match.simErrors,
      band_id: String(ps?.bandId || ''),
      seat_bands: seatBands,
      ...(terminalByPid
        ? {
            seat_coop_terminal_rewards: seatCoop,
            seat_comp_terminal_rewards: seatComp,
            seat_boss_shares: seatShares,
            seat_is_mvp: seatMvp,
          }
        : {}),
    },
  };
}

function handleReset(msg) {
  if (match) {
    match.dispose();
    match = null;
  }
  summary = null;
  lastRoundBySeat = new Map();
  prepRoundBySeat = new Map();
  lastLpBySeat = new Map();
  prepStepsBySeat = new Map();
  moveCountBySeat = new Map();
  visitedTilesBySeat = new Map();
  selfRotatedBySeat = new Map();
  lastBattleStatsBySeat = new Map();
  freezeBlockedShopBySeat = new Map();
  commandBlockedStateBySeat = new Map();
  bandMaskOverrideBySeat = new Map();
  lastObsMetaBySeat = new Map();
  pendingSurrogate = [];
  pendingAudit = [];
  pausedStepCtx = null;

  currentModeCfg = msg.mode || {};
  const gameVersion = currentModeCfg.game_version || BOOT_VERSION;
  const fmt = String(currentModeCfg.match_format || 'alliance');
  const isAlliance = fmt === 'alliance';
  const roomMode = isAlliance ? 'coop' : 'solo';
  const diffKey = String(currentModeCfg.difficulty || (fmt === 'solo_rapid' ? 'fast' : 'ultimate'));
  const difficulty = DIFF_MAP[diffKey] || 'ABYSS';
  const numSeats = isAlliance ? Math.max(1, Math.min(4, Number(currentModeCfg.num_seats || 4))) : 1;
  const seed = Number.isInteger(msg.seed) ? msg.seed : 1;

  const targetSurrogateProb = Math.max(0.0, Math.min(1.0, Number(msg.surrogate_prob ?? 0.0)));
  const targetCollectAudit = Boolean(msg.collect_audit);
  const targetBotRehearsal = Math.max(0, Number(msg.bot_rehearsal ?? 0));
  const requestedStartRound = Math.max(1, Math.min(14, Math.trunc(Number(msg.start_round ?? (msg.endgame_sandbox ? 11 : 1)))));
  surrogateProb = targetSurrogateProb;
  surrogateRng = makeRng(seed * 747796405 + 2891336453);
  collectAudit = targetCollectAudit;
  useRealUnite = Boolean(msg.use_real_unite);
  waitFullMatch = Boolean(msg.wait_full_match);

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
    resolvedModeId =
      fmt === 'solo_rapid' && data.config?.modes?.mode_single_funny
        ? 'mode_single_funny'
        : officialModeId(data.config, roomMode, difficulty);
  }
  const resolvedDiff = data.config?.modes?.[resolvedModeId]?.difficulty || difficulty;
  const loadoutCfg =
    msg.loadout && typeof msg.loadout === 'object' && Object.keys(msg.loadout).length ? msg.loadout : null;
  const diyCfg = msg.diy && typeof msg.diy === 'object' && Object.keys(msg.diy).length ? msg.diy : null;

  const spawnMatch = (epSeed, startAsAllBots) => {
    if (match) {
      match.dispose();
      match = null;
    }
    summary = null;
    pendingSurrogate = [];
    pendingAudit = [];
    const botStrategySeats = resolveTeammateStrategySeats(
      currentModeCfg,
      epSeed,
      numSeats,
      startAsAllBots ? new Set() : controlledSet
    );
    const seats = [];
    controlledIds = [];
    for (let i = 0; i < numSeats; i++) {
      const isControlled = controlledSet.has(i);
      const pid = isControlled ? `p_${i}` : `ai_${i}`;
      if (isControlled) controlledIds.push(pid);
      seats.push({
        seat: i,
        playerId: pid,
        name: isControlled ? `RL4-${i}` : `AI-${i + 1}`,
        isBot: startAsAllBots ? true : !isControlled,
        connected: true,
        ...(isControlled && loadoutCfg ? { loadout: loadoutCfg } : {}),
        ...(isControlled && diyCfg ? { diy: diyCfg } : {}),
      });
    }
    match = new Match({
      roomCode: 'RL4',
      mode: roomMode,
      difficulty: resolvedDiff,
      modeId: resolvedModeId,
      version: gameVersion,
      seats,
      seed: epSeed,
      data,
      log: SILENT_LOG,
      scheduler: new VirtualScheduler(),
      BattleClass: createDynaBattleClass(currentModeCfg.tick_rate),
      clientCombat: false,
      battleContent: 'full',
      botRehearsal: startAsAllBots ? 0 : targetBotRehearsal,
      botStrategy: 'legacy',
      botStrategySeats,
      send: () => true,
      broadcast: () => {},
      onEnd: (s) => {
        summary = s;
      },
    });
    applyBotPresets(match, seats);
    match.start();
  };

  let actualStartRound = 1;
  if (requestedStartRound > 1) {
    // v4.3 Endgame Sandbox: fast-forward R1..(start_round-1) with real Battle.js bot play,
    // then invoke official Match.acceptAiHandover() at untouched Round start_round PHASE.PREP.
    surrogateProb = 0.0;
    collectAudit = false;
    let handedOver = false;
    for (let attempt = 0; attempt < 3; attempt++) {
      const attSeed = seed + attempt * 7919;
      spawnMatch(attSeed, true);
      let ffSteps = 0;
      while (
        !summary &&
        ffSteps < 400000 &&
        !(match.phase === PHASE.PREP && Number(match.round || 0) >= requestedStartRound)
      ) {
        if (!match.sched.runNext()) break;
        ffSteps += 1;
      }
      if (!summary && match.phase === PHASE.PREP && Number(match.round || 0) >= requestedStartRound) {
        const aliveControlled = controlledIds.filter((cid) => match.players.get(cid)?.alive);
        if (aliveControlled.length > 0) {
          for (const cid of aliveControlled) {
            const ps = match.players.get(cid);
            const result = match.acceptAiHandover(cid, `RL4-${ps.seat}`);
            if (!result.ok) throw new Error(`AI handover failed for ${cid}: ${result.error}`);
          }
          match.botRehearsal = targetBotRehearsal;
          actualStartRound = Number(match.round || requestedStartRound);
          handedOver = true;
          break;
        }
      }
    }
    surrogateProb = targetSurrogateProb;
    collectAudit = targetCollectAudit;
    lastBattleStatsBySeat = new Map();
    pendingAudit = [];
    if (!handedOver) {
      spawnMatch(seed, false);
      actualStartRound = 1;
    }
  } else {
    spawnMatch(seed, false);
  }

  for (const cid of controlledIds) {
    const ps = match.players.get(cid);
    lastRoundBySeat.set(cid, Math.max(1, Number(match.round || 1)));
    lastLpBySeat.set(cid, Math.max(0, Number(ps?.lp || 0)));
    prepRoundBySeat.set(cid, actualStartRound > 1 ? Number(match.round || 1) : 0);
    resetSeatRoundTrackers(cid);
  }
  const adv = advanceUntilDecision();
  const pid = adv.next?.playerId || controlledIds[0];
  const obs = buildTacticalObservation(pid, adv.next?.kind || null);
  return {
    _binPayload: obs.binBuf,
    status: 'ok',
    active_seat: Number(match.players.get(pid)?.seat || 0),
    bin_obs_bytes: TACTICAL_BIN_BYTES,
    obs_bytes: TACTICAL_BIN_BYTES,
    audit_count: 0,
    audit_targets: [],
    audit_meta: [],
    info: {
      game_version: gameVersion,
      mode_id: resolvedModeId,
      stage_id: match.stageId,
      boss_id: match.bossId,
      start_round: actualStartRound,
      round: Number(match.round || 1),
      decision_kind: adv.next?.kind || null,
      teammate_visibility: String(currentModeCfg?.teammate_visibility || 'full'),
    },
  };
}

function handleStep(msg) {
  if (!match) throw new Error('Match not initialized; call reset first.');
  const actingPid = activePlayerId;
  const psBefore = match.players.get(actingPid);
  const actingSeat = Number(psBefore?.seat ?? 0);
  const primNum = Number(msg.primary);
  const execRes = executeTacticalAction(
    actingPid,
    primNum,
    Number(msg.arg_slot ?? 0),
    Number(msg.arg_dir ?? 0)
  );
  const ctx = { actingPid, actingSeat, execRes, primary: primNum };
  const adv = advanceUntilDecision();
  if (adv.kind === 'need_surrogate') {
    pausedStepCtx = ctx;
    return buildNeedSurrogateResponse();
  }
  return finalizeStepResponse(ctx, adv);
}

function handleSurrogateResults(msg) {
  const results = Array.isArray(msg.results) ? msg.results : [];
  const items = pendingSurrogate.splice(0);
  for (let i = 0; i < items.length; i++) {
    items[i].battle.applySurrogatePrediction(results[i] || { lp_loss: 0 });
  }
  const adv = advanceUntilDecision();
  if (adv.kind === 'need_surrogate') {
    return buildNeedSurrogateResponse();
  }
  const ctx = pausedStepCtx || { actingPid: activePlayerId, actingSeat: 0, execRes: { ok: true } };
  pausedStepCtx = null;
  return finalizeStepResponse(ctx, adv);
}

function mapBotIntentToTacticalTuple(pid, kind, intent, meta) {
  const t = intent?.t;
  if (!t || !meta) return null;
  if (t === 'g.buy' && Number.isInteger(intent.slot)) {
    if (intent.slot < 0 || intent.slot > NUM_SHOP) return null;
    const p = intent.slot === NUM_SHOP ? PICK_OPTION_BASE + EXTRA_SHOP_CHOICE : BUY_BASE + intent.slot;
    return meta.primaryMask[p] ? [p, 0, 0] : null;
  }
  if (t === 'g.refresh') return meta.primaryMask[REFRESH] ? [REFRESH, 0, 0] : null;
  if (t === 'g.levelUp') return meta.primaryMask[UPGRADE] ? [UPGRADE, 0, 0] : null;
  if (t === 'g.freeze') return meta.primaryMask[FREEZE] ? [FREEZE, 0, 0] : null;
  if (t === 'g.ready') return meta.primaryMask[READY] ? [READY, 0, 0] : null;
  if (t === 'g.sell' && intent.uid != null) {
    const bi = meta.benchSlots.findIndex((x) => x && x.uid === intent.uid);
    if (bi >= 0 && meta.primaryMask[SELL_BENCH_BASE + bi]) return [SELL_BENCH_BASE + bi, 0, 0];
    const bo = meta.boardSlots.findIndex((x) => x && x.uid === intent.uid);
    if (bo >= 0 && meta.primaryMask[SELL_BOARD_BASE + bo]) return [SELL_BOARD_BASE + bo, 0, 0];
    return null;
  }
  if (t === 'g.destroy' && intent.uid != null) {
    const ei = meta.equipSlots.findIndex((x) => x && x.uid === intent.uid);
    if (ei >= 0 && meta.primaryMask[DESTROY_EQUIP_BASE + ei]) return [DESTROY_EQUIP_BASE + ei, 0, 0];
    return null;
  }
  if (t === 'g.equip' && intent.itemUid != null && intent.targetUid != null) {
    const ei = meta.equipSlots.findIndex((x) => x && x.uid === intent.itemUid);
    if (ei < 0) return null;
    let u = meta.benchSlots.findIndex((x) => x && x.uid === intent.targetUid);
    if (u < 0) {
      const bo = meta.boardSlots.findIndex((x) => x && x.uid === intent.targetUid);
      if (bo >= 0) u = NUM_BENCH + bo;
    }
    if (u >= 0 && meta.primaryMask[EQUIP_BASE + ei] && meta.equipTargetMaskFlat[ei * NUM_PLACE_UNITS + u]) {
      return [EQUIP_BASE + ei, u, 0];
    }
    return null;
  }
  if (t === 'g.move' && intent.uid != null && intent.to) {
    if (intent.to.area === 'hand') {
      const bo = meta.boardSlots.findIndex((x) => x && x.uid === intent.uid);
      if (bo >= 0 && meta.primaryMask[RETREAT_BASE + bo]) return [RETREAT_BASE + bo, 0, 0];
      return null;
    }
    if (intent.to.area === 'board') {
      let u = meta.benchSlots.findIndex((x) => x && x.uid === intent.uid);
      if (u < 0) {
        const bo = meta.boardSlots.findIndex((x) => x && x.uid === intent.uid);
        if (bo >= 0) u = NUM_BENCH + bo;
      }
      const ti = tileIndex(Number(intent.to.row), Number(intent.to.col));
      const d = DIR_TO_IDX[normDir(intent.dir || intent.to.dir || 'RIGHT')] ?? 0;
      if (u >= 0 && ti >= 0 && meta.primaryMask[PLACE_BASE + u] && meta.placeTileMaskFlat[u * NUM_TILES + ti]) {
        return [PLACE_BASE + u, ti, d];
      }
      return null;
    }
  }
  if (t === 'g.band' || t === 'g.choice' || t === 'g.reward' || t === 'g.offer' || t === 'g.commandChoice') {
    const idx = meta.options.findIndex((o) => {
      const oi = o?.intent;
      if (!oi || oi.t !== t) return false;
      if (t === 'g.band') return oi.bandId === intent.bandId;
      if (t === 'g.reward') return oi.idx === intent.idx;
      if (t === 'g.choice') return oi.idx === intent.idx && (!intent.choiceId || oi.choiceId === intent.choiceId);
      if (t === 'g.offer') return oi.idx === intent.idx && oi.offerId === intent.offerId;
      return oi.idx === intent.idx;
    });
    if (idx >= 0 && meta.primaryMask[PICK_OPTION_BASE + idx]) return [PICK_OPTION_BASE + idx, 0, 0];
  }
  return null;
}

function handleCollectTacticalBcEpisode(msg) {
  if (match) {
    match.dispose();
    match = null;
  }
  summary = null;
  currentModeCfg = msg.mode || {};
  lastRoundBySeat = new Map();
  prepRoundBySeat = new Map();
  lastLpBySeat = new Map();
  prepStepsBySeat = new Map();
  moveCountBySeat = new Map();
  visitedTilesBySeat = new Map();
  selfRotatedBySeat = new Map();
  lastBattleStatsBySeat = new Map();
  freezeBlockedShopBySeat = new Map();
  commandBlockedStateBySeat = new Map();
  bandMaskOverrideBySeat = new Map();
  lastObsMetaBySeat = new Map();
  pendingSurrogate = [];
  pendingAudit = [];
  surrogateProb = 0.0;
  collectAudit = false;
  waitFullMatch = false;

  const gameVersion = currentModeCfg.game_version || BOOT_VERSION;
  const fmt = String(currentModeCfg.match_format || 'alliance');
  const isAlliance = fmt === 'alliance';
  const roomMode = isAlliance ? 'coop' : 'solo';
  const diffKey = String(currentModeCfg.difficulty || (fmt === 'solo_rapid' ? 'fast' : 'ultimate'));
  const difficulty = DIFF_MAP[diffKey] || 'ABYSS';
  const numSeats = isAlliance ? Math.max(1, Math.min(4, Number(currentModeCfg.num_seats || 4))) : 1;
  const seed = Number.isInteger(msg.seed) ? msg.seed : 1;
  const minRoundsKeep = Number(msg.min_rounds_keep ?? (isAlliance ? 11 : 8));
  const keepVictoryOnly = Boolean(msg.keep_victory_only);
  const gamma = Number(msg.gamma ?? 1.0);
  const botRehearsal = Math.max(0, Number(msg.bot_rehearsal ?? 2));

  const data = getVersionData(gameVersion, { log: SILENT_LOG });
  if (versionOfData(getData()) !== gameVersion) {
    setData(data);
    rememberOfficialBounds(data);
  }
  let resolvedModeId = currentModeCfg.mode_id || null;
  if (!resolvedModeId) {
    resolvedModeId =
      fmt === 'solo_rapid' && data.config?.modes?.mode_single_funny
        ? 'mode_single_funny'
        : officialModeId(data.config, roomMode, difficulty);
  }
  const resolvedDiff = data.config?.modes?.[resolvedModeId]?.difficulty || difficulty;
  const seatStratNames = resolveTeammateStrategySeats(currentModeCfg, seed, numSeats, new Set());
  const loadoutCfg =
    msg.loadout && typeof msg.loadout === 'object' && Object.keys(msg.loadout).length ? msg.loadout : null;
  const diyCfg = msg.diy && typeof msg.diy === 'object' && Object.keys(msg.diy).length ? msg.diy : null;

  const seats = [];
  const recordsByPid = new Map();
  const inRecordByPid = new Map();
  for (let i = 0; i < numSeats; i++) {
    const pid = `ai_${i}`;
    recordsByPid.set(pid, []);
    inRecordByPid.set(pid, false);
    seats.push({
      seat: i,
      playerId: pid,
      name: `BC4-${i + 1}`,
      isBot: true,
      connected: true,
      ...(loadoutCfg ? { loadout: loadoutCfg } : {}),
      ...(diyCfg ? { diy: diyCfg } : {}),
    });
  }

  const prepareTuple = (pid, kind, intent) => {
    if (!match || inRecordByPid.get(pid)) return null;
    inRecordByPid.set(pid, true);
    try {
      const obs = buildTacticalObservation(pid, kind, match);
      const meta = lastObsMetaBySeat.get(pid);
      const tuple = mapBotIntentToTacticalTuple(pid, kind, intent, meta);
      if (!tuple) return null;
      const psNow = match.players.get(pid);
      const bStat = lastBattleStatsBySeat.get(pid);
      let killRatio = 0.0;
      if (bStat) {
        lastBattleStatsBySeat.delete(pid);
        killRatio = bStat.killRatio;
      }
      return {
        obsBin: obs.binBuf,
        action: tuple,
        round: Math.max(1, Number(match.round || 1)),
        lp: Math.max(0, Number(psNow?.lp || 0)),
        killRatio,
      };
    } catch {
      return null;
    } finally {
      inRecordByPid.set(pid, false);
    }
  };

  const botStrategySeats = {};
  for (let s = 0; s < numSeats; s++) {
    const baseName = seatStratNames[String(s)] || 'legacy';
    const baseStrat = getBotStrategy(baseName);
    botStrategySeats[String(s)] = defineBotStrategy({
      id: `v4rec-${baseName}-${s}`,
      base: baseStrat,
      pickBand(m, ps) {
        const pid = ps.playerId;
        let obs = null;
        let meta = null;
        try {
          obs = buildTacticalObservation(pid, 'band', m);
          meta = lastObsMetaBySeat.get(pid);
        } catch {
          obs = null;
        }
        const chosenId = baseStrat.pickBand(m, ps);
        if (obs && meta && chosenId) {
          const tuple = mapBotIntentToTacticalTuple(pid, 'band', { t: 'g.band', bandId: chosenId }, meta);
          if (tuple) {
            recordsByPid.get(pid)?.push({
              obsBin: obs.binBuf,
              action: tuple,
              round: Math.max(1, Number(m.round || 1)),
            });
          }
        }
        return chosenId;
      },
      pickCard(m, ps, cards, available) {
        const pid = ps.playerId;
        let obs = null;
        let meta = null;
        try {
          obs = buildTacticalObservation(pid, 'card', m);
          meta = lastObsMetaBySeat.get(pid);
        } catch {
          obs = null;
        }
        const chosenIdx = baseStrat.pickCard(m, ps, cards, available);
        const cardIdx = cards?.[chosenIdx]?.idx ?? chosenIdx;
        if (obs && meta && cardIdx != null) {
          const tuple = mapBotIntentToTacticalTuple(pid, 'card', { t: 'g.choice', idx: cardIdx }, meta);
          if (tuple) {
            recordsByPid.get(pid)?.push({
              obsBin: obs.binBuf,
              action: tuple,
              round: Math.max(1, Number(m.round || 1)),
            });
          }
        }
        return chosenIdx;
      },
      *prepBegin(m, ps, opts) {
        prepRoundBySeat.set(ps.playerId, m.round);
        resetSeatRoundTrackers(ps.playerId);
        return yield* baseStrat.prepBegin(m, ps, opts);
      },
      *prepEnd(m, ps, job) {
        const res = yield* baseStrat.prepEnd(m, ps, job);
        if (ps.alive && ps.ready) {
          const wasReady = ps.ready;
          ps.ready = false;
          const rec = prepareTuple(ps.playerId, 'prep', { t: 'g.ready', ready: true });
          ps.ready = wasReady;
          if (rec) recordsByPid.get(ps.playerId)?.push(rec);
        }
        return res;
      },
    });
  }

  let epSummary = null;
  match = new Match({
    roomCode: 'BC4',
    mode: roomMode,
    difficulty: resolvedDiff,
    modeId: resolvedModeId,
    version: gameVersion,
    seats,
    seed,
    data,
    log: SILENT_LOG,
    scheduler: new VirtualScheduler(),
    BattleClass: createDynaBattleClass(currentModeCfg.tick_rate),
    clientCombat: false,
    battleContent: 'full',
    botRehearsal,
    botStrategy: 'legacy',
    botStrategySeats,
    send: () => true,
    broadcast: () => {},
    onEnd: (s) => {
      epSummary = s;
    },
  });

  applyBotPresets(match, seats);
  // Intercept every atomic PlayerState action called by bot.js (including ps.move & ps.equip!)
  for (const seatObj of seats) {
    const pid = seatObj.playerId;
    const ps = match.players.get(pid);
    if (!ps) continue;

    const origBuy = ps.buy.bind(ps);
    ps.buy = (slot) => {
      const rec = match.phase === PHASE.PREP ? prepareTuple(pid, 'prep', { t: 'g.buy', slot: Number(slot) }) : null;
      const res = origBuy(slot);
      if (rec) recordsByPid.get(pid)?.push(rec);
      return res;
    };
    const origRefresh = ps.refresh.bind(ps);
    ps.refresh = (...args) => {
      const rec = match.phase === PHASE.PREP ? prepareTuple(pid, 'prep', { t: 'g.refresh' }) : null;
      const res = origRefresh(...args);
      if (rec) recordsByPid.get(pid)?.push(rec);
      return res;
    };
    const origLevelUp = ps.levelUp.bind(ps);
    ps.levelUp = (...args) => {
      const rec = match.phase === PHASE.PREP ? prepareTuple(pid, 'prep', { t: 'g.levelUp' }) : null;
      const res = origLevelUp(...args);
      if (rec) recordsByPid.get(pid)?.push(rec);
      return res;
    };
    const origFreeze = ps.freeze.bind(ps);
    ps.freeze = (...args) => {
      const rec = match.phase === PHASE.PREP ? prepareTuple(pid, 'prep', { t: 'g.freeze' }) : null;
      const res = origFreeze(...args);
      if (rec) {
        recordsByPid.get(pid)?.push(rec);
        freezeBlockedShopBySeat.set(pid, shopSnapshotKey(ps.privateView()));
      }
      return res;
    };
    const origSell = ps.sell.bind(ps);
    ps.sell = (uid) => {
      const rec = match.phase === PHASE.PREP ? prepareTuple(pid, 'prep', { t: 'g.sell', uid }) : null;
      const res = origSell(uid);
      if (rec) recordsByPid.get(pid)?.push(rec);
      return res;
    };
    const origDestroy = ps.destroy.bind(ps);
    ps.destroy = (uid) => {
      const rec = match.phase === PHASE.PREP ? prepareTuple(pid, 'prep', { t: 'g.destroy', uid }) : null;
      const res = origDestroy(uid);
      if (rec) recordsByPid.get(pid)?.push(rec);
      return res;
    };
    const origPickReward = ps.pickReward.bind(ps);
    ps.pickReward = (idx) => {
      const rec = match.phase === PHASE.PREP ? prepareTuple(pid, 'prep', { t: 'g.reward', idx }) : null;
      const res = origPickReward(idx);
      if (rec) recordsByPid.get(pid)?.push(rec);
      return res;
    };
    const origEquip = ps.equip.bind(ps);
    ps.equip = (itemUid, carrierUid) => {
      const rec =
        match.phase === PHASE.PREP
          ? prepareTuple(pid, 'prep', { t: 'g.equip', itemUid, targetUid: carrierUid })
          : null;
      const res = origEquip(itemUid, carrierUid);
      if (rec) recordsByPid.get(pid)?.push(rec);
      return res;
    };
    const origMove = ps.move.bind(ps);
    ps.move = (uid, to, dir) => {
      let rec = null;
      let srcRC = null;
      if (match.phase === PHASE.PREP && to && (to.area === 'board' || to.area === 'hand')) {
        for (const [k, v] of ps.board?.entries() || []) {
          if (v && v.uid === uid) {
            srcRC = parseKey(k);
            break;
          }
        }
        // Skip pure no-op moves onto the exact same tile and direction
        let isNoop = false;
        if (to.area === 'board') {
          const curPiece = ps.board?.get(tileKey(Number(to.row), Number(to.col)));
          if (curPiece && curPiece.uid === uid && normDir(pieceDir(curPiece)) === normDir(dir || 'RIGHT')) {
            isNoop = true;
          }
        }
        if (!isNoop) {
          rec = prepareTuple(pid, 'prep', { t: 'g.move', uid, to, dir });
        }
      }
      const res = origMove(uid, to, dir);
      if (match.phase === PHASE.PREP && to && (to.area === 'board' || to.area === 'hand')) {
        const toRC = to.area === 'board' ? [Number(to.row), Number(to.col)] : null;
        if (!srcRC || !toRC || srcRC[0] !== toRC[0] || srcRC[1] !== toRC[1] || rec) {
          recordUnitMove(pid, uid, srcRC, toRC);
        }
      }
      if (rec) {
        prepStepsBySeat.set(pid, (prepStepsBySeat.get(pid) ?? 0) + 1);
        recordsByPid.get(pid)?.push(rec);
      }
      return res;
    };
  }

  // Also capture popup choices/offers dispatched via match.handle during prep
  const origHandle = match.handle.bind(match);
  match.handle = (pid, intent) => {
    let rec = null;
    if (
      match?.phase === PHASE.PREP &&
      intent &&
      (intent.t === 'g.choice' || intent.t === 'g.offer' || intent.t === 'g.commandChoice') &&
      recordsByPid.has(pid)
    ) {
      rec = prepareTuple(pid, 'prep', intent);
    }
    const res = origHandle(pid, intent);
    if (rec && res?.ok !== false) recordsByPid.get(pid)?.push(rec);
    return res;
  };

  match.start();
  let guard = 0;
  while (!epSummary && guard++ < 900000 && match.sched.runNext()) {
    // Advance full bot match
  }

  const victory = Boolean(epSummary?.victory);
  const matchRoundsPassed = Number(epSummary?.roundsPassed || match.round || 0);
  const bossRound = Math.max(1, Number(match.gd?.bossRound || 14));
  const rc = currentModeCfg?.reward || {};
  const baseClear = Number(rc.round_clear_bonus ?? 0.12);
  const useConvex = rc.round_clear_convex !== false;
  const killRatioBonus = Number(rc.kill_ratio_bonus ?? 0.03);
  const dangerScale = Number(rc.low_hp_danger_scale ?? 1.0);
  const terminalByPid = epSummary ? computeTerminalBossRewards(epSummary, match, currentModeCfg) : {};

  const keptBins = [];
  const keptActions = [];
  const keptRetCoop = [];
  const keptRetComp = [];
  let seatsKept = 0;
  let keptRoundsSum = 0;

  for (const [pid, recs] of recordsByPid.entries()) {
    if (!recs.length) continue;
    const term = terminalByPid[pid] || { seat: 0, terminalReward: 0, competitiveBonus: 0 };
    const seatRounds = victory ? matchRoundsPassed : recs[recs.length - 1].round;
    const passFilter = (keepVictoryOnly ? victory : true) && (victory || seatRounds >= minRoundsKeep);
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
        rCoop[t] += bonus + killRatioBonus * Number(recs[t + 1].killRatio || 0);
      }
      const lpCur = Number(recs[t].lp ?? 30);
      const lpNext = Number(recs[t + 1].lp ?? lpCur);
      if (lpNext < lpCur) {
        rCoop[t] -= computeDangerHpPenalty(lpCur, lpNext, dangerScale);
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
      keptActions.push(recs[t].action[0], recs[t].action[1], recs[t].action[2]);
      keptRetCoop.push(gCoop[t]);
      keptRetComp.push(gComp[t]);
    }
    seatsKept += 1;
    keptRoundsSum += seatRounds;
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
    seats_kept: seatsKept,
    kept_rounds_sum: keptRoundsSum,
    bin_obs_bytes: totalSteps * TACTICAL_BIN_BYTES,
    actions: keptActions,
    ret_coop: keptRetCoop,
    ret_comp: keptRetComp,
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
        : req.cmd === 'surrogate_results'
          ? handleSurrogateResults(req)
          : req.cmd === 'collect_tactical_bc_episode'
            ? handleCollectTacticalBcEpisode(req)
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
