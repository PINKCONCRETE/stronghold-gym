// Optional Node preload for the pinned game's synchronous equipment shop draws.
import { SharedItemPool, SharedPool } from '../third_party/stronghold-protocol/server/match/pool.js';

const rollItem = SharedPool.prototype.rollItem;
SharedPool.prototype.rollItem = function (rng, maxTier, stock, bias) {
  if (Object.getPrototypeOf(stock ?? {}) !== SharedItemPool.prototype) {
    return rollItem.call(this, rng, maxTier, stock, bias);
  }
  // Only this synchronous draw shares the index. A later purchase, merge,
  // elimination, equipment move or another branch always gets a fresh view.
  const view = Object.create(stock);
  let held;
  view.held = id => {
    if (!held) {
      held = new Map();
      const add = id => {
        const base = stock.gd.baseIdOf(id);
        held.set(base, (held.get(base) || 0) + stock.need(id));
      };
      const count = piece => {
        if (!piece) return;
        if (piece.kind === 'item') add(piece.id);
        for (const item of piece.items || []) add(item.id);
      };
      for (const ps of stock.players()) {
        for (const piece of ps.hand) count(piece);
        for (const piece of ps.temp) count(piece);
        for (const piece of ps.board.values()) count(piece);
      }
    }
    return held.get(stock.gd.baseIdOf(id)) || 0;
  };
  return rollItem.call(this, rng, maxTier, view, bias);
};
