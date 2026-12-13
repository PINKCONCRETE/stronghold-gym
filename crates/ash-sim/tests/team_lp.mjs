import {MatchBoss} from '../../../third_party/stronghold-protocol/server/match/match/bossRounds.js';
import {createRng} from '../../../third_party/stronghold-protocol/server/sim/rng.js';

const rng = createRng(2042);
for (let mask = 0; mask < 16; mask++) {
  for (let i = 0; i < 32; i++) {
    const entry = Array.from({length: 4}, (_, seat) =>
      mask & (1 << seat) ? (i % 4 === 0 ? 0 : i % 4 === 1 ? 7 : Math.floor(rng()*200)) : null);
    const players = entry.map((lpAtFinal, seat) => ({seat, lpAtFinal, lp: null, dirty() {}}));
    const remaining = [-1, 0, 0.49, 0.5, 1, 2.5, 7, rng()*180][i % 8];
    MatchBoss.prototype._syncTeamLp.call({
      teamLp: remaining, alivePlayers: () => [...players].reverse()
    });
    console.log(JSON.stringify({entry, remaining, shares: players.map(p => p.lp)}));
  }
}
