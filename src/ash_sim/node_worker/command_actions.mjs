// Optional, separately fingerprinted policy interface for the frozen v3.1.1 command macro.
// Load after setData so the Bot selector binds the correct rules.
import {botUseCommand} from '../../../third_party/stronghold-protocol/server/match/bot.js';
import {encodeTacticalObservation as baseObservation, seatStateKey, USE_COMMAND} from './tactical_encoding.mjs';
export * from './tactical_encoding.mjs';
export {encodeCommandObservation as encodeTacticalObservation};

export function encodeCommandObservation(pid,kind,match,context) {
  const obs = baseObservation(pid,kind,match,context);
  if (kind !== 'prep' || obs.optionActions.length || (context.prepStepsBySeat.get(pid) ?? 0) >= 28)
    return obs;
  const ps = match.players.get(pid);
  if (!ps.command || ps._gate() ||
      context.commandBlockedStateBySeat.get(pid) === seatStateKey(ps,match.round)) return obs;
  const use = ps.useCommand;
  const hadOwn = Object.hasOwn(ps,'useCommand');
  // Reuse the policy executor's actual selector and stop at the write. Only advertise
  // the action when this exact selector can submit an effect and target right now.
  ps.useCommand = (effectId,target) => { obs.commandIntent={effectId,target}; return {ok:true}; };
  try { botUseCommand(match,ps,false) || botUseCommand(match,ps,true); }
  finally { if (hadOwn) ps.useCommand=use; else delete ps.useCommand; }
  if (obs.commandIntent) {
    obs.primaryMask[USE_COMMAND]=1;
    const start=obs.binBuf.length-obs.primaryMask.length-obs.placeTileMaskFlat.length-obs.equipTargetMaskFlat.length;
    obs.binBuf[start+USE_COMMAND]=1;
    obs.binBuf.writeFloatLE(1,29*4);
  }
  return obs;
}
