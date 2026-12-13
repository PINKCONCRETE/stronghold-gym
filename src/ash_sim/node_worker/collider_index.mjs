// One native call per populated field, across all ordinary living visible enemies.
export function installColliderIndex(Battle, native) {
  const previous = Battle.prototype._buildEnemyIndex;
  const scratch = new WeakMap();
  Battle.prototype._buildEnemyIndex = function () {
    if (this.enemies.length < 8) return previous.call(this);
    let buf = scratch.get(this);
    if (!buf || buf.units.length < this.enemies.length) {
      const capacity = 2 ** Math.ceil(Math.log2(this.enemies.length));
      buf = {units:new Array(capacity), xy:new Float64Array(2*capacity), rows:new Int16Array(5*capacity)};
      scratch.set(this, buf);
    }
    let n = 0;
    for (const e of this.enemies) {
      if (!e.alive || e.hidden) continue;
      if (e.hitArea) { buf.units.fill(null, 0, n); return previous.call(this); }
      buf.xy[2*n] = e.x;
      buf.xy[2*n+1] = e.y;
      buf.units[n++] = e;
    }
    if (native.ash_collider_tiles(buf.xy, buf.rows, n)) throw new Error('Invalid collider batch');
    for (const k of this._ebUsed) this._eb[k].length = 0;
    for (const k of this._etUsed) this._et[k].length = 0;
    this._ebUsed.length = this._etUsed.length = 0;
    for (let i = 0; i < n; i++) {
      const e = buf.units[i], base = 5*i;
      const tile = buf.rows[base];
      if (tile >= 0) {
        if (!this._et[tile].length) this._etUsed.push(tile);
        this._et[tile].push(e);
      }
      e._ebMulti = buf.rows[base+2] >= 0;
      for (let j = base+1; j < base+5 && buf.rows[j] >= 0; j++) {
        const k = buf.rows[j];
        if (!this._eb[k].length) this._ebUsed.push(k);
        this._eb[k].push(e);
      }
      buf.units[i] = null;
    }
  };
}
