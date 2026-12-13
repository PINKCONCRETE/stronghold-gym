// The RL4 headless loader has already bound the frozen data and disabled viewers.
// Reuse the V5 normal-field replay in a pure Node process. Do not install the
// hybrid match library or change how shared/unite fields advance.
import './headless_exact.mjs';

if (process.env.ASH_MATCH_LIBRARY) throw new Error('Expected a pure Node worker');
const { Match } = await import('../../../third_party/stronghold-protocol/server/match/Match.js');
const { installParallelFields } = await import('./parallel_fields.mjs');
const start = Match.prototype.start;
Match.prototype.start = function (...args) {
  this._v5NoSocketConsumers = true;
  return start.apply(this, args);
};

// These settings are private to the child. The field worker uses an empty
// execArgv, so it cannot recursively install the parallel runner.
process.env.ASH_V5_LEARNER_FIELDS = '1';
process.env.ASH_V5_FIELD_GROUP = 'balanced';
installParallelFields({threads:Number(process.env.ASH_EXACT_FIELD_THREADS || 2)});
