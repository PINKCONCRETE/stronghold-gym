// Optional specializations of the frozen Battle methods. The unmodified Node worker is the oracle.
// SPDX-License-Identifier: GPL-3.0-or-later
import {BLOCK_RADIUS_SQ, ROWS, COLS} from '../../../third_party/stronghold-protocol/server/sim/constants.js';

export function installBattleKernels(Battle, native) {
  Battle.prototype._tickBuffs = tickBuffs;
  const stride = 9;
  const neighbors = [0, 1].map(flying => {
    const table = new Int16Array(ROWS * COLS * stride);
    if (native.ash_block_neighbors(table, table.length, flying) !== 0)
      throw new Error('Incompatible frozen board geometry');
    return table;
  });
  const tileRows = Int16Array.from({length: ROWS * COLS}, (_, i) => Math.floor(i / COLS));
  const tileCols = Int16Array.from({length: ROWS * COLS}, (_, i) => i % COLS);
  const checkBlock = Battle.prototype._checkBlock;
  Battle.prototype._checkBlock = function (e) {
    // Pursuers have continuous coordinates. Off-board centres can still touch an edge tile.
    const r = Math.round(e.y), c = Math.round(e.x);
    if (this._lethaniaPursuers || !(r >= 0 && r < ROWS && c >= 0 && c < COLS))
      return checkBlock.call(this, e);
    if (e.blockedBy || e.hidden || !e.alive) return !!e.blockedBy;
    const flags = e.s.flags;
    if (flags.unblockable || flags.levitate || flags.fear || flags.sleep) return false;
    const fly = e.isFlying;
    const weight = e.blockWeight ?? 1;
    const tiles = neighbors[Number(fly)];
    const first = (r * COLS + c) * stride;
    let blocker = null, best = Infinity;
    for (let i = first; i < first + stride; i++) {
      const tile = tiles[i];
      if (tile < 0) break;
      const unit = this._occ[tile];
      if (!unit || unit.mem?.lethaniaPursuit || !this._blockerFor(unit, e, weight, fly)) continue;
      const dx = e.x - tileCols[tile], dy = e.y - tileRows[tile];
      const d2 = dx * dx + dy * dy;
      const scale = fly ? 1 + (unit.s.blockRadiusScale || 0) : 1;
      const radius2 = unit.kind === 'device' ? BLOCK_RADIUS_SQ.device :
        fly ? BLOCK_RADIUS_SQ.fly * scale * scale : BLOCK_RADIUS_SQ.ground;
      if (d2 < radius2 && d2 < best) { blocker = unit; best = d2; }
    }
    if (!blocker) return false;
    e.blockedBy = blocker;
    blocker.blocking.push(e);
    e.moving = false;
    if (this._hooks.blocked) this.emit('blocked', {blocker, enemy:e});
    return true;
  };
}

// Until a callback or an expiry, the buff array cannot change. Walk that prefix in
// place. Save the remaining acquisition order before anything can mutate membership.
function advanceTimers(buffs,dt) {
  let i=0;
  for (;i<buffs.length;i++) {
    const b=buffs[i];
    if (b.onTick) break;
    if (b.timeLeft===Infinity) continue;
    const left=b.timeLeft-dt;
    if (left<=1e-9) break;
    b.timeLeft=left;
  }
  return i;
}

export const buffCounts=process.env.ASH_BUFF_COUNTS==='1'?{batches:0,timers:0}:null;
export function installNativeBuffs(Battle,native) {
  let times=new Float64Array(32);
  const seen=new Set();
  function advance(buffs,dt) {
    let start=0;
    while (start<buffs.length && !buffs[start].onTick && buffs[start].timeLeft===Infinity) start++;
    if (start===buffs.length || buffs[start].onTick) return start;
    if (buffs.length-start>times.length) times=new Float64Array(buffs.length-start);
    seen.clear();
    let count=0;
    for (let i=start;i<buffs.length;i++) {
      const b=buffs[i];
      if (b.onTick || typeof b.timeLeft!=='number' || seen.has(b)) break;
      seen.add(b);
      times[count++]=b.timeLeft;
    }
    seen.clear();
    if (!count) return start;
    const done=native.ash_status_prefix(times,count,dt);
    if (done<0) return advanceTimers(buffs,dt);
    if (buffCounts) { buffCounts.batches++; buffCounts.timers+=done; }
    for (let i=0;i<done;i++) if (times[i]!==Infinity) buffs[start+i].timeLeft=times[i];
    return start+done;
  }
  Battle.prototype._tickBuffs=function(dt) { return tickBuffs.call(this,dt,advance); };
}

export function tickBuffs(dt,advance=advanceTimers) {
  const units = this.units;
  const depth = this._buffDepth ?? 0;
  const scratch = this._buffScratch ??= [];
  const pending = scratch[depth] ??= [];
  this._buffDepth = depth + 1;
  try {
    for (let i = 0, count = units.length; i < count; i++) {
      const u = units[i];
      if (!u.alive || u.removed) continue;
      const buffs = u.buffs;
      const first = advance(buffs,dt);
      if (first < buffs.length) {
        pending.length = buffs.length - first;
        for (let j = 0; j < pending.length; j++) pending[j] = buffs[first + j];
        for (const b of pending) {
          if (!u.alive) break;
          if (!b.onTick && b.timeLeft === Infinity) continue;
          if (!u.buffs.includes(b)) continue;
          if (b.onTick) {
            if (b.interval > 0) {
              b._acc += dt;
              for (let j = 0; j < 8 && b._acc >= b.interval - 1e-9; j++) {
                b._acc -= b.interval;
                this._safe(() => b.onTick({battle:this, unit:u, buff:b, dt:b.interval}), 'buff.onTick', u);
              }
            } else this._safe(() => b.onTick({battle:this, unit:u, buff:b, dt}), 'buff.onTick', u);
          }
          if (b.timeLeft !== Infinity) {
            b.timeLeft -= dt;
            if (b.timeLeft <= 1e-9) {
              const index = u.buffs.indexOf(b);
              if (index >= 0) {
                this._removeBuffAt(u, index, false);
                if (b.onExpire) this._safe(() => b.onExpire({battle:this, unit:u, buff:b}), 'buff.onExpire', u);
              }
            }
          }
        }
      }
      if (u.alive && u.deployed && !u.bossPool) {
        const regen = u.s.hpRegen;
        if (regen > 0 && u.hp < u.s.maxHp) {
          u._regenAcc = (u._regenAcc ?? 0) + regen * dt;
          if (u._regenAcc >= 1 || u.hp + u._regenAcc >= u.s.maxHp) {
            this.heal(u, u, u._regenAcc, {self:true, silent:true, regen:true});
            u._regenAcc = 0;
          }
        }
      }
    }
  } finally {
    this._buffDepth = depth;
    pending.length = 0;
  }
}
