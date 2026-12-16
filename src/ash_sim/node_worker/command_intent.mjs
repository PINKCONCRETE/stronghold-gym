// Import after setData. The command macro delegates target selection to the
// upstream Bot. A displayed target alone does not guarantee an effect exists.
import { botUseCommand } from '../../../third_party/stronghold-protocol/server/match/bot.js';
import { commandSkill } from '../../../third_party/stronghold-protocol/server/match/bandCommands.js';
import { commandPlan } from '../../../third_party/stronghold-protocol/server/match/bandCommandEffects.js';

export function commandIntent(match, ps) {
  const skill = commandSkill(ps);
  if (!skill || ps._gate()) return null;
  let intent = null;
  const previous = Object.getOwnPropertyDescriptor(ps, 'useCommand');
  ps.useCommand = (effectId, target) => {
    intent = { effectId, target };
    return { ok: true };
  };
  try {
    botUseCommand(match, ps, false) || botUseCommand(match, ps, true);
  } finally {
    if (previous) Object.defineProperty(ps, 'useCommand', previous);
    else delete ps.useCommand;
  }
  if (!intent) return null;

  // Probe the non-mutating planner, never apply. The fake draws only test
  // existence in the public roster for this tier/bond. Do not read remaining
  // shared stock or consume (or peek at) a live random stream. Exhaustion of
  // hidden stock can still cause a real request to be refused by the referee.
  const possible = commandPlan(ps, skill, intent.target, {
    rng: { int: () => 0, shuffle: slots => slots },
    rollItem: () => true,
    rollChess({ tier, maxTier, bond, filter }) {
      return match.pool.roll(() => 0, {
        tier, maxTier, ignoreCounts: true, extra: ps.diyStock?.entries,
        filter: id => (!bond || ps.gd.chess(id)?.bonds?.includes(bond)) && (!filter || filter(id)),
      });
    },
  });
  return possible ? intent : null;
}
