// SPDX-License-Identifier: GPL-3.0-or-later
// One-wave public practice boards. Each command builds its own match. No live match
// object, saved game, pool, private shop or recorded future enters the teacher.
import assert from 'node:assert/strict';
import path from 'node:path';
import readline from 'node:readline';
import { DATA_DIR, ROOT, getVersionData, setData, versionDataDir } from '../third_party/stronghold-protocol/server/data.js';
import { DATA_SHIM_JS } from '../third_party/stronghold-protocol/server/http/static.js';
import { computeVanillaContent, versionContentOf } from '../third_party/stronghold-protocol/server/plugins/identity.js';
import { versionById } from '../third_party/stronghold-protocol/shared/versions.js';
import { rememberOfficialBounds } from '../third_party/stronghold-protocol/shared/plugins/officialBounds.js';
import { PHASE } from '../third_party/stronghold-protocol/shared/constants.js';
import {
  DIRS, EQUIP_BASE, PLACE_BASE, NUM_BENCH, NUM_TILES,
  encodeTacticalObservation, indexToRC, tacticalSlots,
} from '../src/ash_sim/node_worker/tactical_encoding.mjs';

const version = 'act3autochess@V3_1_1';
const vanilla = computeVanillaContent({simDir:path.join(ROOT,'server/sim'),
  sharedDir:path.join(ROOT,'shared'), dataDir:DATA_DIR, shim:DATA_SHIM_JS});
const content = versionContentOf({vanilla, version, dataDir:versionDataDir(version, DATA_DIR),
  dataUrl:'/data/' + versionById(version).dir}).cs;
const data = getVersionData(version, {log: {}});
setData(data);
rememberOfficialBounds(data);
const { Match } = await import('../third_party/stronghold-protocol/server/match/Match.js');
const { Battle } = await import('../third_party/stronghold-protocol/server/sim/Battle.js');
const { itemTarget, planLayout } = await import('../third_party/stronghold-protocol/server/match/bot.js');
const { tileKey } = await import('../third_party/stronghold-protocol/server/match/board.js');
const { buildNormalWave, setupMatchWaves } = await import('../third_party/stronghold-protocol/server/match/waves.js');
const { createRng, deriveSeed } = await import('../third_party/stronghold-protocol/server/sim/rng.js');

// Conditions supplied to every method: a fixed map, ordinary round, no econ
// actions, two default-loadout operators and (for equip only) one ordinary item.
const tasks = {
  facing: {round: 3, focus: '07', support: '06'},
  position: {round: 4, focus: '08', support: '06'},
  equip: {round: 5, focus: '07', support: '06'},
};
const pid = 'p0';

function publicBoard(task, board) {
  if (board === undefined) {
    const {round, focus, support} = tasks[task];
    return {stage:'act3autochess_m12', round, units:[
      {id:'chess_char_1_' + focus + '_a', row:10, col:7, dir:'RIGHT'},
      {id:'chess_char_1_' + support + '_a', row:9, col:8, dir:'RIGHT'}]};
  }
  // External boards currently support one rotation of the first listed unit.
  // Require the exact public shape; notably no seed, private player or shop.
  assert.equal(task, 'facing');
  assert.deepEqual(Object.keys(board).sort(), ['round','stage','units']);
  assert.ok(Number.isInteger(board.round) && board.round >= 1 && board.round <= 9);
  assert.ok(data.config.modes.mode_single_5.stages.includes(board.stage)
    && data.stages[board.stage]?.active !== false && data.stages[board.stage]?.weight > 0);
  assert.ok(Array.isArray(board.units) && board.units.length > 0 && board.units.length <= 8);
  for (const u of board.units) {
    assert.deepEqual(Object.keys(u).sort(), ['col','dir','id','row']);
    assert.ok(Object.hasOwn(data.chess, u.id) && DIRS.includes(u.dir));
    assert.ok(Number.isInteger(u.row) && Number.isInteger(u.col));
  }
  return board;
}

function field(task, sample, board) {
  assert.ok(Object.hasOwn(tasks, task));
  assert.ok(Number.isInteger(sample) && sample > 0 && sample <= 0xffffffff);
  const {round, stage, units} = publicBoard(task, board);
  // Fixed public setup across all alternatives. Only wave and combat RNG vary.
  const match = new Match({mode: 'solo', modeId: 'mode_single_5', version, data,
    seed: 67, seats: [{seat: 0, playerId: pid, connected: true, isBot: false}],
    BattleClass: Battle, battleContent: 'full', send() {}, broadcast() {}, onEnd() {}});
  match.stageId = stage;
  match.stage = match.gd.stage(stage);
  match.round = round;
  match.phase = PHASE.PREP;
  const draws = createRng(deriveSeed(sample, 'public-wave'));
  let setup;
  for (let attempt = 0; attempt < 4096; attempt++) {
    setup = setupMatchWaves(match.gd, draws);
    if (setup.stageId === stage) break;
  }
  assert.equal(setup.stageId, stage, 'failed to sample the public stage');
  match.wave = buildNormalWave(match.gd, draws, setup, round);
  const ps = match.players.get(pid);
  for (const {id, row, col, dir} of units) {
    const piece = ps.newPiece('chess', id, {dir});
    assert.ok(ps._legal(piece, row, col), 'invalid fixture deployment');
    assert.ok(!ps.board.has(tileKey(row,col)), 'overlapping public units');
    ps.board.set(tileKey(row, col), piece);
  }
  if (task === 'equip') ps.temp[0] = ps.newPiece('item', 'chess_item_1_01_e_a');
  ps.recompute();
  const context = {currentModeCfg: {teammate_visibility: 'visible'}};
  for (const name of ['prepSteps','moveCount','visitedTiles','selfRotated','freezeBlockedShop',
    'commandBlockedState','bandMaskOverride']) context[name + 'BySeat'] = new Map();
  const obs = encodeTacticalObservation(pid, 'prep', match, context);
  return {match, ps, obs};
}

function candidates(task, obs, ps) {
  const result = [];
  const source = NUM_BENCH;
  if (task === 'equip') {
    assert.ok(obs.primaryMask[EQUIP_BASE]);
    for (let i = NUM_BENCH; i < NUM_BENCH + obs.meta.boardSlots.length; i++) {
      if (obs.equipTargetMaskFlat[i]) result.push([EQUIP_BASE, i, 0]);
    }
  } else {
    assert.ok(obs.primaryMask[PLACE_BASE + source]);
    const {boardCoords} = tacticalSlots(ps);
    const [focusRow, focusCol] = boardCoords[0];
    const otherTiles = new Set(boardCoords.slice(1).filter(Boolean).map(rc => tileKey(...rc)));
    for (let i = 0; i < NUM_TILES; i++) {
      if (!obs.placeTileMaskFlat[source * NUM_TILES + i]) continue;
      const [r,c] = indexToRC(i);
      if (task === 'facing' && (r !== focusRow || c !== focusCol)) continue;
      if (otherTiles.has(tileKey(r,c))) continue;
      for (let d = 0; d < DIRS.length; d++) result.push([PLACE_BASE + source, i, d]);
    }
  }
  assert.ok(result.length >= 2);
  return result;
}

function botChoice(task, match, ps, obs, actions) {
  const {boardSlots, equipSlots} = obs.meta;
  if (task === 'equip') {
    const target = itemTarget(match, ps, equipSlots[0]);
    return actions.find(([,s]) => boardSlots[s - NUM_BENCH].uid === target?.uid);
  }
  const allowed = new Set(actions.map(([,s]) => tileKey(...indexToRC(s))));
  const occupied = new Set(Array.from({length: NUM_TILES}, (_, i) => tileKey(...indexToRC(i)))
    .filter(key => !allowed.has(key)));
  const focus = boardSlots[0];
  const plan = planLayout(match, ps, [focus], undefined, {occupied});
  return actions.find(([,s,d]) => tileKey(...indexToRC(s)) === plan.get(focus.uid)
    && DIRS[d] === plan.dirOf(focus.uid));
}

function execute(request) {
  if (request.metadata === true) {
    assert.deepEqual(Object.keys(request), ['metadata']);
    return {version, content};
  }
  assert.ok(Object.keys(request).every(k => ['task','sample','action','legalOnly','board'].includes(k)),
    'unexpected field in public search request');
  const {task, sample, action, legalOnly, board} = request;
  const {match, ps, obs} = field(task, sample, board);
  try {
    const actions = candidates(task, obs, ps);
    if (legalOnly) return {actions};
    if (!action) {
      const bot = botChoice(task, match, ps, obs, actions);
      assert.ok(bot, 'bot returned no eligible action');
      let incumbent;
      if (task !== 'equip') {
        const [row,col] = tacticalSlots(ps).boardCoords[0];
        incumbent = actions.find(([,tile,d]) => {
          const [r,c] = indexToRC(tile);
          return r === row && c === col && DIRS[d] === obs.meta.boardSlots[0].dir;
        });
        assert.ok(incumbent, 'current deployment missing from candidates');
      }
      return {actions, bot, incumbent, observation: obs.binBuf.toString('base64')};
    }
    const [p,s,d] = action;
    assert.ok(actions.some(a => a[0] === p && a[1] === s && a[2] === d));
    const {boardSlots, equipSlots} = obs.meta;
    const [row,col] = indexToRC(s);
    const result = task === 'equip' ? ps.equip(equipSlots[0].uid, boardSlots[s-NUM_BENCH].uid)
      : ps.move(boardSlots[0].uid, {area:'board', row, col}, DIRS[d]);
    assert.ok(result.ok, JSON.stringify(result));
    const opts = match._normalOpts(ps);
    const battle = new Battle({...opts, data:match.ds, content:'full', quiet:true,
      seed:deriveSeed(sample, 'public-combat')});
    while (!battle.finished) battle.step();
    assert.equal(battle.errorCount, 0);
    assert.equal(match.errorCount + match.simErrors + match.dispatcher.errors, 0);
    const settled = battle.result();
    const leaks = settled.perPlayer[pid].leaked.filter(l => l.counted !== false).length;
    return {lp_loss: Math.min(match.gd.lpCapPerRound, leaks), leaks, kills: battle.killed,
      ticks: battle.tickCount};
  } finally { match.dispose(); }
}

for await (const line of readline.createInterface({input:process.stdin})) {
  try { console.log(JSON.stringify(execute(JSON.parse(line)))); }
  catch (error) { console.log(JSON.stringify({error:String(error.stack)})); }
}
