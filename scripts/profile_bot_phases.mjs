// Measure Battle.step within one real deterministic match, including rehearsals.
import { getVersionData, setData } from '../third_party/stronghold-protocol/server/data.js';
import { rememberOfficialBounds } from '../third_party/stronghold-protocol/shared/plugins/officialBounds.js';

const data = getVersionData('act3autochess@V3_1_1', {log:{}});
setData(data);
rememberOfficialBounds(data);
const { Match } = await import('../third_party/stronghold-protocol/server/match/Match.js');
const { Battle } = await import('../third_party/stronghold-protocol/server/sim/Battle.js');
const build = Match.prototype.newBattle;
const step = Battle.prototype.step;
const tracking = new WeakMap();
const fields = [];
Match.prototype.newBattle = function (opts, flags) {
  const battle = build.call(this, opts, flags);
  if (!(battle instanceof Battle)) throw new Error('Unexpected substitute battle');
  const info = {
    round: this.round, stage: this.round === this.gd.hiddenRound ? 'hidden_Boss'
      : this.round >= this.gd.bossRound ? 'Boss' : this.round <= 5 ? 'R1-R5'
      : this.round <= 10 ? 'R6-R10' : 'R11-R14',
    kind: opts.kind, preview: !!flags?.preview, field: opts.fieldId,
    ticks: 0, step_ns: 0, units: 0, finished: false,
  };
  tracking.set(battle, info);
  fields.push(info);
  return battle;
};
Battle.prototype.step = function (...args) {
  const info = tracking.get(this);
  if (!info) return step.apply(this,args);
  const tick = this.tickCount;
  const start = process.hrtime.bigint();
  const result = step.apply(this,args);
  info.step_ns += Number(process.hrtime.bigint() - start);
  info.ticks += this.tickCount - tick;
  info.units = this.units.length;
  info.finished = this.finished;
  return result;
};
await import('./exact_bot_match.mjs');
process.stderr.write(JSON.stringify(fields));
