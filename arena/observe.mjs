// Optional diagnostics for a local tactical worker. Never imported by the policy.
// The wrappers read counters at phase boundaries and invoke each original once.
import fs from 'node:fs';
import path from 'node:path';
import { pathToFileURL } from 'node:url';

const output = process.env.OPEN32_EVENTS;
const worker = process.argv[1] || '';
if (output && path.basename(worker) === 'tactical_bridge.mjs') {
  const root = path.resolve(path.dirname(worker), '../../..');
  const file = path.join(root, 'third_party/stronghold-protocol/server/match/Match.js');
  const { Match } = await import(pathToFileURL(file));
  // Preserve the original published reward feature for both evaluation and replay.
  Object.defineProperty(Match.prototype, Symbol.for('ash.arena.s01'), { value: true });
  if (process.env.OPEN32_LEGACY_DRAFTS === '1') {
    Object.defineProperty(Match.prototype, Symbol.for('ash.arena.legacyDrafts'), { value: true });
  }
  const record = (match, values) => fs.appendFileSync(output, JSON.stringify({
    seed: match.seed, round: match.round, ...values
  })+'\n');
  const open = Match.prototype.startFinalAssault;
  const regular = Match.prototype.startCombat;
  const finish = Match.prototype._finalDone;

  function snapshot(match, kind) {
    const active = match.order.map(player => player.alive ? player.activatedLayers() : null);
    const data = {kind, active, gate:kind==='boss' ? match.hiddenLayerSum : null};
    if(kind==='boss') {
      data.byBond = match.order.map(player => player.alive ?
        Object.fromEntries(Object.entries(player.bonds || {})
          .filter(([, bond]) => bond.active)
          .map(([id, bond]) => [id, bond.layers || 0])) : null);
    }
    record(match, data);
  }
  Match.prototype.startCombat = function (...args) {
    snapshot(this,'wave');
    return regular.apply(this,args);
  };
  Match.prototype.startFinalAssault = function (hidden, ...args) {
    snapshot(this,hidden?'hidden':'boss');
    return open.call(this,hidden,...args);
  };
  Match.prototype._finalDone = function (runner,hidden) {
    record(this,{kind:hidden?'hiddenEnd':'bossEnd',seconds:runner.time,
      killed:this.bossPool.hp<=0, pool:this.bossPool.maxHp,
      damage:this.order.map(player=>Math.round(player.stats.bossDamage||0))});
    return finish.call(this,runner,hidden);
  };
}
