// The binary RL bridge has no socket clients. Keep combat, bot previews,
// event listeners, public throttling timers and reward calculation intact.
import { getVersionData, setData } from '../../../third_party/stronghold-protocol/server/data.js';
import { rememberOfficialBounds } from '../../../third_party/stronghold-protocol/shared/plugins/officialBounds.js';

const version = 'act3autochess@V3_1_1';
if (process.env.ASH_GAME_VERSION !== version || !/[\\/]tactical_bridge\.mjs$/.test(process.argv[1] || ''))
  throw new Error('Headless evaluation requires the frozen tactical bridge');

// Match binds rule data on first import, before the main module starts.
const data = getVersionData(version, { log: {} });
setData(data);
rememberOfficialBounds(data);
const { Match } = await import('../../../third_party/stronghold-protocol/server/match/Match.js');
const start = Match.prototype.start;
Match.prototype.start = function (...args) {
  if (this.roomCode !== 'RL4' || !this.sched.instant || this.clientCombat)
    throw new Error('Headless evaluation requires a local virtual match');
  this.watchersOf = () => [];
  this._sendField = () => {};
  this._sendPrivate = () => {};
  const makeBattle = this.newBattle;
  this.newBattle = function (opts, flags) {
    return makeBattle.call(this, { ...opts, recordEvents: false }, flags);
  };
  return start.apply(this, args);
};
