import { SharedBossPool, CreditPool } from '../../../third_party/stronghold-protocol/server/match/finalAssault.js';
import { createRng } from '../../../third_party/stronghold-protocol/server/sim/rng.js';

// Emit every mutation so the Rust test identifies the first divergent field operation.
for (let seed = 1; seed <= 64; seed++) {
  const rng = createRng(seed);
  const hp = seed % 2 ? 100.5 : 10000;
  const ack = 23.25;
  const pool = new SharedBossPool(hp);
  const field = new CreditPool(pool, {acked: ack});
  const ops = [];
  function hit(seat, amount, replay) {
    const dealt = (replay ? field : pool).damage(seat, amount);
    ops.push({seat, amount, replay, dealt, hp: pool.hp,
      credits: [0, 1, 2, 3].map(s => pool.byPlayer.get(s) || 0)});
  }
  hit(0, ack, false);
  hit(0, 20, true);
  hit(1, 4.5, true);
  for (let i = 0; i < 32; i++) {
    hit(i % 7 ? i % 4 : null, (rng() - 0.2) * 15, i % 3 === 0);
  }
  hit(3, pool.hp - 1, false);
  hit(2, 0.25, false);
  hit(1, 1e9, true);
  console.log(JSON.stringify({seed, hp, ack, ops}));
}
