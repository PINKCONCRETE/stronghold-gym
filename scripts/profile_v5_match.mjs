// Diagnostic preload for one real match. Run separately from throughput measurements.
import {writeFileSync} from 'node:fs';
import {performance} from 'node:perf_hooks';
import {subscribe} from 'node:diagnostics_channel';
import readline from 'node:readline';
import {getVersionData, setData} from '../third_party/stronghold-protocol/server/data.js';
import {rememberOfficialBounds} from '../third_party/stronghold-protocol/shared/plugins/officialBounds.js';

const data = getVersionData('act3autochess@V3_1_1', {log:{}});
setData(data);
rememberOfficialBounds(data);
const {Match} = await import('../third_party/stronghold-protocol/server/match/Match.js');
const {Battle} = await import('../third_party/stronghold-protocol/server/sim/Battle.js');
const {SkillRuntime} = await import('../third_party/stronghold-protocol/server/sim/skills.js');
const fsPath = process.env.ASH_PROFILE_OUT;
if (!fsPath) throw new Error('Set ASH_PROFILE_OUT to a new JSON path');
const fields = [], initial = [], fieldOf = new WeakMap();
const parallel = [];
const geometry = [];
const service = [], botPrep = [];
let request;
const emit = readline.Interface.prototype.emit;
readline.Interface.prototype.emit = function (type, ...args) {
  if (type === 'line') request = {cmd:JSON.parse(args[0]).cmd, start:performance.now()};
  return emit.call(this, type, ...args);
};
const write = process.stdout.write;
process.stdout.write = function (message, ...args) {
  if (request) {
    service.push({cmd:request.cmd, ms:performance.now()-request.start, bytes:Buffer.byteLength(message)});
    request = null;
  }
  return write.call(this, message, ...args);
};
const botFor = Match.prototype.botFor;
const views = new WeakMap();
Match.prototype.botFor = function (ps) {
  const bot = botFor.call(this, ps);
  if (!views.has(bot)) {
    const view = Object.create(bot);
    for (const name of ['prepBegin','prepEnd']) {
      Object.defineProperty(view, name, {value:function (m, player, ...args) {
        const t = performance.now();
        const iter = bot[name](m, player, ...args);
        const row = {round:m.round, seat:player.seat, name, ms:performance.now()-t, calls:0};
        botPrep.push(row);
        if (!iter?.next) return iter;
        const next = iter.next;
        iter.next = function (...values) {
          const t = performance.now();
          try { return next.apply(this, values); }
          finally { row.ms += performance.now()-t; row.calls++; }
        };
        return iter;
      }});
    }
    views.set(bot, view);
  }
  return views.get(bot);
};
subscribe('ash_sim.parallel_fields', row => parallel.push(row));
let phases;
const start = Match.prototype.start;
Match.prototype.start = function (...args) {
  const {data, scheduler, log, ...options} = this.opts;
  const rng = Object.fromEntries(['rngSetup','rngShop','rngWaves','rngDraft','rngBots','rngMeta']
    .map(k => [k, this[k].state()]));
  initial.push({options, rng, round:this.round, stage:this.stageId, boss:this.bossId});
  return start.apply(this, args);
};
const make = Match.prototype.newBattle;
Match.prototype.newBattle = function (opts, flags) {
  const field = make.call(this, opts, flags);
  const row = {round:this.round, kind:opts.kind, preview:!!flags?.preview, ticks:0,
    step_ms:0, phases_ms:{}, equipped_casts:0, max_entities:0, max_summons:0,
    obstacle_versions:0};
  fields.push(row);
  fieldOf.set(field, row);
  return field;
};
const activate = SkillRuntime.prototype.activate;
for (const name of ['_checkBlock','_unblock']) {
  const fn = Battle.prototype[name];
  Battle.prototype[name] = function (enemy, ...args) {
    const before = enemy.blockedBy;
    const result = fn.call(this, enemy, ...args);
    const row = fieldOf.get(this);
    if (row && before !== enemy.blockedBy) {
      const key = name === '_unblock' ? 'released_contacts' : 'new_contacts';
      row[key] = (row[key] ?? 0)+1;
    }
    return result;
  };
}
SkillRuntime.prototype.activate = function (...args) {
  const ok = activate.apply(this, args);
  const row = fieldOf.get(this.battle);
  if (ok && row && this.unit.items?.length) row.equipped_casts++;
  return ok;
};
const step = Battle.prototype.step;
Battle.prototype.step = function (...args) {
  const row = fieldOf.get(this);
  if (!row) return step.apply(this, args);
  const previous = phases;
  phases = row.phases_ms;
  const tick = this.tickCount, t = performance.now();
  try { return step.apply(this, args); }
  finally {
    row.step_ms += performance.now() - t;
    phases = previous;
    row.ticks += this.tickCount - tick;
    row.max_entities = Math.max(row.max_entities, this.units.length);
    row.max_summons = Math.max(row.max_summons, this.allyUnits.filter(u => u.kind === 'token' && u.alive).length);
    row.obstacle_versions = Math.max(row.obstacle_versions, this.grid.version);
    if (process.env.ASH_PROFILE_GEOMETRY && row.round >= 13 && this.tickCount % 120 === 0) {
      const positions = this.enemies.filter(e => e.alive && !e.hidden && !e.hitArea).map(e => [e.x,e.y]);
      if (positions.length) geometry.push({round:row.round, field:this.fieldId, tick:this.tickCount, positions});
    }
  }
};
const phase = Battle.prototype._phase;
Battle.prototype._phase = function (name, fn) {
  if (!phases) return phase.call(this, name, fn);
  const t = performance.now();
  try { return phase.call(this, name, fn); }
  finally { phases[name] = (phases[name] ?? 0) + performance.now() - t; }
};
process.on('exit', () => {
  writeFileSync(fsPath, JSON.stringify({initial, fields, parallel, service, botPrep,
    cpu:process.cpuUsage(), peak_rss_kib:process.resourceUsage().maxRSS}), {flag:'wx'});
  if (process.env.ASH_PROFILE_GEOMETRY)
    writeFileSync(process.env.ASH_PROFILE_GEOMETRY, JSON.stringify(geometry), {flag:'wx'});
});
