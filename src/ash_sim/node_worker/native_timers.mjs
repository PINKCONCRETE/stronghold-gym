// Frozen virtual-time callbacks stay on the JS thread. Rust orders multiplayer deadlines
// and interval re-arms, including equal-time events enqueued inside a callback.
export function installTimers(Scheduler, native, counts) {
  const states = new WeakMap();
  const cleanup = new FinalizationRegistry(native.ash_timers_close);
  const proto = Scheduler.prototype;

  function stateOf(scheduler) {
    let state = states.get(scheduler);
    if (state) return state;
    const handle = native.ash_timers_open();
    if (!handle) throw new Error('Timer handles exhausted');
    state = {handle, events: new Map()};
    states.set(scheduler, state);
    cleanup.register(scheduler, handle, scheduler);
    // The differential oracle inspects the full queue, including lazily cancelled timers.
    // Materialize this view only when a caller explicitly asks for it.
    Object.defineProperty(scheduler, '_q', {
      configurable: true,
      get: () => [...state.events.values()].sort((a,b) => a.at-b.at || a.seq-b.seq),
    });
    return state;
  }

  function insert(s, event) {
    const state = stateOf(s);
    if (event.seq > 0xffffffff || !native.ash_timers_push(state.handle, event.at, event.seq, event.id))
      throw new Error('Invalid virtual timer');
    state.events.set(event.id, event);
  }

  proto._push = function(fn, ms, every) {
    if (this.disposed || typeof fn !== 'function') return null;
    const n = Number(ms);
    const delay = Number.isFinite(n) && n > 0 ? Math.min(2147483647,n) : 0;
    const id = ++this._seq;
    const e = {id, seq:id, at:this.t+delay, every, fn, cancelled:false};
    insert(this,e);
    return e;
  };
  function first(s, remove) {
    const state = states.get(s);
    if (!state) return null;
    for (;;) {
      const id = native.ash_timers_first(state.handle, Number(remove));
      if (!id) return null;
      const event = state.events.get(id);
      if (remove || event.cancelled) {
        if (!remove) native.ash_timers_first(state.handle, 1);
        state.events.delete(id);
      }
      if (!event.cancelled) return event;
    }
  }
  proto.pending = function() {
    let live = 0;
    for (const e of states.get(this)?.events.values() ?? []) if (!e.cancelled) live++;
    return live;
  };
  proto.nextAt = function() { return first(this,false)?.at ?? null; };
  proto.runNext = function() {
    const e = first(this,true);
    if (!e) return false;
    this.t = Math.max(this.t, e.at);
    if (e.every > 0) {
      e.at = this.t + e.every;
      e.seq = ++this._seq;
      insert(this,e);
    }
    counts.timer++;
    this.executed++;
    try { e.fn(); }
    catch (err) {
      this.errors.push(err);
      if (this._onError) this._onError(err);
      else console.error('[virtual scheduler] callback threw',err);
    }
    return true;
  };
  const dispose = proto.dispose;
  proto.dispose = function() {
    const state = states.get(this);
    if (state) {
      for (const e of state.events.values()) e.cancelled = true;
      native.ash_timers_close(state.handle);
      cleanup.unregister(this);
      states.delete(this);
      delete this._q;
      this._q = [];
    }
    dispose.call(this);
  };
}
