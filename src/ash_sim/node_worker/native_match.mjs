// Opt-in frozen v3.1.1 hybrid. JS owns callbacks, combat entities, views and action dispatch.
import { dlopen } from 'node:ffi';
import { installTimers } from './native_timers.mjs';
import { getVersionData, setData } from '../../../third_party/stronghold-protocol/server/data.js';
import { rememberOfficialBounds } from '../../../third_party/stronghold-protocol/shared/plugins/officialBounds.js';

const version = 'act3autochess@V3_1_1';
if (process.env.ASH_GAME_VERSION && process.env.ASH_GAME_VERSION !== version)
  throw new Error('Native match requires the frozen v3.1.1 profile');
const data = getVersionData(version, { log: {} });
setData(data);
rememberOfficialBounds(data);
const { Match } = await import('../../../third_party/stronghold-protocol/server/match/Match.js');
const { PlayerState } = await import('../../../third_party/stronghold-protocol/server/match/PlayerState.js');
const { VirtualScheduler } = await import('../../../third_party/stronghold-protocol/server/match/scheduler.js');
const { Grid } = await import('../../../third_party/stronghold-protocol/server/sim/grid.js');
const { SharedBossPool } = await import('../../../third_party/stronghold-protocol/server/match/finalAssault.js');
const { SharedPool, SharedItemPool } = await import('../../../third_party/stronghold-protocol/server/match/pool.js');
const sig = (result, ...args) => ({ return: result, arguments: args });
const spatial = process.env.ASH_V5_SPATIAL;
const colliderKernel = spatial === 'simd' ? 'ash_collider_tiles_simd' : 'ash_collider_tiles';
const library = dlopen(process.env.ASH_MATCH_LIBRARY, {
  ...(process.env.ASH_V5_BUFF === '1' ? {ash_status_prefix:sig('i32','buffer','u32','f64')} : {}),
  ...(process.env.ASH_V5_SKILL === '1' ? {
    ash_skill_recharge:sig('i32','buffer','u32','f64','f64','u8'),
    ash_skill_begin:sig('i32','buffer','u32','u8','u8','f64','f64'),
  } : {}),
  ...(spatial === '1' || spatial === 'simd' ? {
    [colliderKernel]:sig('i32', 'buffer', 'buffer', 'u32'),
  } : {}),
  ...(process.env.ASH_V5_BATTLE === '1' ? {
    ash_block_neighbors: sig('i32', 'buffer', 'u32', 'u8'),
  } : {}),
  ash_match_abi: sig('u32'),
  ash_shop_open: sig('u32', 'string'), ash_shop_close: sig('void', 'u32'),
  ash_shop_change: sig('i64', 'u32', 'u32', 'u32', 'u32'),
  ash_shop_total: sig('f64', 'u32', 'i32'), ash_shop_select: sig('i32', 'u32', 'i32', 'f64'),
  ash_boss_hit: sig('f64', 'buffer', 'u32', 'f64'), ash_split_lp: sig('i32', 'f64', 'buffer'),
  ash_item_tier: sig('i32','u32','u8','f64'),
  ash_ground_field: sig('i32', 'buffer', 'buffer', 'buffer', 'u32'),
  ash_equipment: sig('u32','buffer','u32','i32','buffer'),
  ash_funds: sig('f64','buffer','f64','u8'),
  ash_timers_open: sig('u32'), ash_timers_close: sig('void','u32'),
  ash_timers_push: sig('bool','u32','f64','u32','u32'),
  ash_timers_first: sig('u32','u32','u8'),
});
const native = library.functions;
if (native.ash_match_abi() !== 2) throw new Error('Incompatible ash-match ABI');
if (process.env.ASH_V5_SKILL === '1') {
  const {SkillRuntime} = await import('../../../third_party/stronghold-protocol/server/sim/skills.js');
  const {installSkillState} = await import('./skill_state.mjs');
  installSkillState(SkillRuntime,native);
}
if (process.env.ASH_V5_HEADLESS === '1' && /[\\/]tactical_bridge\.mjs$/.test(process.argv[1] || '')) {
  const makeBattle = Match.prototype.newBattle;
  const start = Match.prototype.start;
  Match.prototype.start = function (...args) {
    // RL4's binary bridge reads the state directly and installs no-op socket sinks.
    if (this.roomCode === 'RL4' && this.sched.instant && !this.clientCombat) {
      this._v5NoSocketConsumers = true;
      this.watchersOf = () => [];
      this.newBattle = function (opts, flags) {
        return makeBattle.call(this, {...opts, recordEvents:false}, flags);
      };
    }
    return start.apply(this, args);
  };
}
if (process.env.ASH_V5_PARALLEL_FIELDS === '1') {
  const {installParallelFields} = await import('./parallel_fields.mjs');
  installParallelFields();
}
if (process.env.ASH_V5_BATTLE === '1') {
  const {Battle} = await import('../../../third_party/stronghold-protocol/server/sim/Battle.js');
  const {installBattleKernels} = await import('./battle_kernels.mjs');
  installBattleKernels(Battle, native);
}
if (process.env.ASH_V5_BUFF === '1') {
  const {Battle} = await import('../../../third_party/stronghold-protocol/server/sim/Battle.js');
  const {installNativeBuffs} = await import('./battle_kernels.mjs');
  installNativeBuffs(Battle,native);
}
if (spatial === '1' || spatial === 'simd') {
  const {Battle} = await import('../../../third_party/stronghold-protocol/server/sim/Battle.js');
  const {installColliderIndex} = await import('./collider_index.mjs');
  installColliderIndex(Battle, {ash_collider_tiles:native[colliderKernel]});
}
const live = new WeakMap();
const cleanup = new FinalizationRegistry(native.ash_shop_close);
export const counts = { take: 0, give: 0, roll: 0, customRoll: 0, item: 0, hit: 0, lp: 0, ground: 0,
  timer: 0, funds: 0, spend: 0, equipment: 0 };
installTimers(VirtualScheduler,native,counts);
const balances = new Float64Array(4);
function changeFunds(ps,n,spend) {
  balances.set([ps.funds, ps.stats.fundsGained, ps.stats.gold, spend ? ps.round.spent : 0]);
  const changed = native.ash_funds(balances, n, Number(spend));
  if (Number.isNaN(changed)) return false;
  ps.funds = balances[0];
  if (spend) {
    ps.stats.gold = balances[2];
    ps.round.spent = balances[3];
  } else ps.stats.fundsGained = balances[1];
  ps.dirty();
  return spend || changed;
}
PlayerState.prototype.addFunds = function(n) {
  if (!Number.isFinite(n) || n === 0) return 0;
  counts.funds++;
  return changeFunds(this,n,false);
};
PlayerState.prototype.spend = function(n) {
  counts.spend++;
  return changeFunds(this,Number.isFinite(n) ? n : 0,true);
};
const terrainByGrid = new WeakMap();
const buildField = Grid.prototype._buildField;
Grid.prototype._buildField = function (r, c, diagonal, ignore) {
  if (!this.inBounds(r, c) || this.rows !== 19 || this.cols !== 21)
    return buildField.call(this, r, c, diagonal, ignore);
  const size = this.rows * this.cols;
  let terrain = terrainByGrid.get(this);
  if (!terrain) {
    terrain = Uint8Array.from(this.tiles, (t, k) =>
      Number(t.pass === 'ALL' && this.inRect(Math.floor(k / this.cols), k % this.cols)) |
      this.unblockable[k] << 1 | this.deepWater[k] << 2);
    terrainByGrid.set(this, terrain);
  }
  const dest = this.key(r, c), packed = new Int32Array(size * 7);
  if (native.ash_ground_field(terrain, this.obstacle, packed, 4 * dest + Number(!!diagonal) + 2 * Number(!!ignore)))
    throw new Error('Invalid ground field');
  counts.ground++;
  const field = {dest, version: this.version, allowDiagonal: diagonal, ignore, len: null};
  for (const [i, name] of ['dist','next','parent','pen','official','cost','deep'].entries())
    field[name] = packed.subarray(i * size, (i + 1) * size);
  return field;
};
function stock(pool) {
  let state = live.get(pool);
  if (state) return state;
  const rows = Array.from(pool.entries, ([id, e]) => [id, e.tier, e.cap]);
  const handle = native.ash_shop_open(JSON.stringify(rows));
  if (!handle) throw new Error('Invalid frozen stock catalog');
  const ids = rows.map(row => row[0]);
  state = { handle, ids, index: new Map(ids.map((id, i) => [id, i])) };
  live.set(pool, state);
  cleanup.register(pool, handle, pool);
  return state;
}

const dispose = Match.prototype.dispose;
Match.prototype.dispose = function (...args) {
  try { return dispose.apply(this, args); }
  finally {
    const state = live.get(this.pool);
    if (state) {
      native.ash_shop_close(state.handle);
      cleanup.unregister(this.pool);
      live.delete(this.pool);
    }
  }
};

function change(pool, id, n, op) {
  const row = pool.entries.get(id);
  if (!row || !(n > 0)) return 0;
  const state = stock(pool);
  const count = Math.floor(n);
  if (!Number.isSafeInteger(count) || count > 0xffffffff) throw new Error('Invalid stock count');
  const k = Number(native.ash_shop_change(state.handle, state.index.get(id), count, op));
  if (k < 0) throw new Error('Missing native match stock');
  row.left += op === 2 ? k : -k;
  return k;
}
SharedPool.prototype.take = function (id, n = 1, { overdraw = false } = {}) {
  counts.take++;
  return change(this, id, n, overdraw ? 1 : 0);
};
SharedPool.prototype.give = function (id, n = 1) {
  counts.give++;
  return change(this, id, n, 2);
};
const originalRoll = SharedPool.prototype.roll;
SharedPool.prototype.roll = function (rng, opts = {}) {
  const { maxTier = 6, tier = null, filter, extra, ignoreCounts } = opts;
  if (filter || ignoreCounts ||
      !Number.isInteger(maxTier) || maxTier < 0 || maxTier > 6 ||
      (tier != null && (!Number.isInteger(tier) || tier < 1 || tier > 6))) {
    counts.customRoll++;
    return originalRoll.call(this, rng, opts);
  }
  const { handle, ids } = stock(this);
  const code = tier == null ? maxTier : -tier;
  counts.roll++;
  const shared = native.ash_shop_total(handle, code);
  const privateRows = extra ? Array.from(extra).filter(([,e]) => e.left > 0 &&
    (tier != null ? e.tier === tier : e.tier <= maxTier || e.tierExempt === true)) : [];
  let total = shared;
  for (const [,e] of privateRows) total += e.left;
  if (!total) return null;
  let draw = rng() * total;
  if (draw < shared) {
    const index = native.ash_shop_select(handle, code, draw);
    if (index < 0) throw new Error('Native shop failed to select an eligible copy');
    return ids[index];
  }
  draw -= shared;
  for (const [id,e] of privateRows) if ((draw -= e.left) < 0) return id;
  throw new Error('No private copy found for positive draw');
};

const rollItem = SharedPool.prototype.rollItem;
const equipment = new WeakMap();
function equipmentRoll(gd, stock, bias, tier, rng) {
  let catalog = equipment.get(gd);
  if (!catalog) {
    const ids = [], bonds = [], index = new Map(), columns = [];
    for (let t=1; t<=6; t++) for (const id of gd.shopItemsByTier[t] ?? []) {
      index.set(id,ids.length);
      ids.push(id);
      bonds.push(gd.item(id)?.giveBondId);
      columns.push(t,gd.itemPoolCopies(id) ?? -1,0,0);
    }
    catalog = {ids,bonds,index,rows:Int32Array.from(columns),out:new Uint32Array(ids.length)};
    equipment.set(gd,catalog);
  }
  const {ids,bonds,index,rows,out} = catalog;
  for (let i=0; i<ids.length; i++) {
    rows[4*i+2] = 0;
    rows[4*i+3] = Number(bias instanceof Set && typeof bonds[i] === 'string' && bias.has(bonds[i]));
  }
  const seeItem = it => {
    const i = index.get(gd.baseIdOf(it.id));
    if (i !== undefined) rows[4*i+2] += stock.need(it.id);
  };
  const see = piece => {
    if (!piece) return;
    if (piece.kind === 'item') seeItem(piece);
    for (const item of piece.items ?? []) seeItem(item);
  };
  for (const ps of stock.players()) {
    for (const p of ps.hand) see(p);
    for (const p of ps.temp) see(p);
    for (const p of ps.board.values()) see(p);
  }
  counts.equipment++;
  const n = native.ash_equipment(rows,ids.length,tier,out);
  return n ? ids[out[Math.floor(rng()*n)]] : null;
}
SharedPool.prototype.rollItem = function (rng, maxTier, itemStock = null, bias = null) {
  if (!Number.isInteger(maxTier) || maxTier < 0 || maxTier > 6)
    return rollItem.call(this, rng, maxTier, itemStock, bias);
  const tier = native.ash_item_tier(stock(this).handle, maxTier, rng());
  if (tier < 0) throw new Error('Missing native equipment tier stock');
  counts.item++;
  if (itemStock instanceof SharedItemPool) return equipmentRoll(this.gd,itemStock,bias,tier,rng);
  const choose = t => {
    let ids = (this.gd.shopItemsByTier[t] || []).filter(id => !itemStock || itemStock.canGain(id));
    if (!ids.length) return null;
    if (bias instanceof Set && bias.size) {
      const preferred = ids.filter(id => bias.has(this.gd.item(id)?.giveBondId));
      if (preferred.length) ids = preferred;
    }
    return itemStock ? itemStock.pick(rng, ids) : ids[Math.floor(rng()*ids.length)];
  };
  for (let t=tier; t>=1; t--) { const id=choose(t); if (id) return id; }
  for (let t=tier+1; t<=6; t++) { const id=choose(t); if (id) return id; }
  return null;
};

const bosses = new WeakMap();
const originalHit = SharedBossPool.prototype.damage;
SharedBossPool.prototype.damage = function (player, amount) {
  let state = bosses.get(this);
  if (!state) {
    state = { slots: new Map(), values: new Float64Array(5) };
    bosses.set(this, state);
  }
  let slot = 4;
  if (player != null) {
    slot = state.slots.get(player) ?? state.slots.size;
    if (slot >= 4) return originalHit.call(this, player, amount);
    state.slots.set(player, slot);
    state.values[slot+1] = this.byPlayer.get(player) || 0;
  }
  state.values[0] = this.hp;
  const dealt = native.ash_boss_hit(state.values, slot, Number(amount));
  counts.hit++;
  if (!dealt) return 0;
  this.hp = state.values[0];
  if (player != null) this.byPlayer.set(player, state.values[slot+1]);
  if (this.onHit) { try { this.onHit(player, dealt); } catch { /* frozen callback semantics */ } }
  return dealt;
};
Match.prototype._syncTeamLp = function () {
  if (this.teamLp == null) return;
  const alive = this.alivePlayers().filter(p => p.lpAtFinal != null);
  const seats = new Int32Array(4).fill(-1);
  for (const p of alive) seats[p.seat] = Math.max(0, p.lpAtFinal);
  if (native.ash_split_lp(this.teamLp, seats) !== 0) throw new Error('Invalid final LP');
  counts.lp++;
  for (const p of alive) if (p.lp !== seats[p.seat]) { p.lp = seats[p.seat]; p.dirty(); }
};
