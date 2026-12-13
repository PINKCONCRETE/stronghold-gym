// Install only in a benchmark isolate. Instrument the same calls on either side of a worker boundary.
import {Battle} from '../../../third_party/stronghold-protocol/server/sim/Battle.js';
import {SkillRuntime} from '../../../third_party/stronghold-protocol/server/sim/skills.js';

export function measureFields() {
  const tracked = new WeakMap();
  const activate = SkillRuntime.prototype.activate;
  SkillRuntime.prototype.activate = function (...args) {
    const ok = activate.apply(this, args);
    const row = tracked.get(this.battle);
    if (ok && row && this.unit.items?.length) row.equippedCasts++;
    return ok;
  };
  const step = Battle.prototype.step;
  Battle.prototype.step = function (...args) {
    const row = tracked.get(this);
    if (!row) return step.apply(this, args);
    const before = this.tickCount, start = process.hrtime.bigint();
    const result = step.apply(this, args);
    row.ns += Number(process.hrtime.bigint() - start);
    row.ticks += this.tickCount - before;
    return result;
  };
  return tracked;
}
