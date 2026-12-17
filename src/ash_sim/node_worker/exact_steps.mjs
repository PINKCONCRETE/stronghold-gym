// Optional exact shortcuts for the pinned headless simulator. Installed in
// process memory before ESM loading. The source checkout is never rewritten.
// Unsupported engine builds are errors rather than approximate matches.
import {createHash} from 'node:crypto';
import {readFileSync} from 'node:fs';
import {registerHooks} from 'node:module';
import {resolve} from 'node:path';
import {pathToFileURL} from 'node:url';

const pins = new Map([
  ['battle/lifecycle', '281ffc3f497822ce72b788d1ddd12f1a0c7a663174b1ca07e68694e72d161b32'],
  ['battle/status', '64790339a4d26f0fd792bfe02de15e9dde6506a7e5350b542d30f7fb9d84c8c3'],
  ['battle/hooks', '45ae6be80b63ca20003839c63c251d66fe041d0963d2bfee79410d35253ce325'],
  ['ai', 'ef443c11e04cbaaec7b0c5b881acd910598753eac56353727009f5610c035bb5'],
  ['skills', '211bb1ab4ec904b8ad528b44f68d764f1e552aa8214e9d50448a4335ee1a2bb3'],
  ['units', 'b83434ae1938b6c7862d0a7bf3dc1e6ddf5b356703cd35d71e833b16520bf748'],
]);

// The second audited revision adds cast checks after cooldown. Keep the three
// associated inputs together. Never accept a mixture of the two revisions.
const updated = new Map([...pins,
  ['ai', 'fab80dd003658261f11e92b1baf3f97f0b75ed95e925d104b7cb654b50bab112'],
  ['skills', '625a4d11f52f06ec26975c5835844663edadb4d90fe3937fc4c79583c5a8e6cf'],
  ['units', '95683382fdf07487f908a4e3119034b629087780263b838f8739da7c9443dde6'],
]);

function normalized(name, input, expected) {
  const s = Buffer.from(input).toString('utf8').replaceAll('\r\n','\n');
  if (createHash('sha256').update(s).digest('hex') !== expected.get(name))
    throw Error('Unexpected simulator code ' + name);
  return s;
}

function replaceOne(code, before, after) {
  if (code.split(before).length !== 2) throw Error('Unrecognized step structure');
  return code.replace(before, () => after);
}

function dispatch(code) {
  const start = code.indexOf('  step() {');
  const end = code.indexOf('\n  }\n', start) + 4;
  if (start < 0 || end < start) throw Error('Missing step');
  const old = code.slice(start, end);
  let count = 0;
  const calls = /this\._phase\('(\w+)', \(\) => (\{\n[\s\S]*?\n      \}|[^\n]+?)\);(?=\n)/g;
  // Keep a separate error boundary for every phase. A profiler installing
  // a different _phase must still see each call, including rejected steps.
  const inline = old.replace(calls, (_, name, body) => {
    count++;
    return `{if(!this.finished && !this._endReq) {
      try { ${body}; } catch (err) { this._internalError('${name}',err); }
    }}`;
  });
  if (count !== 15 || inline.includes('this._phase(')) throw Error('Incomplete step');
  const hot = inline.replace('step() {',
    'step() { if (this._phase !== basePhase) return coldStep.call(this);');
  const saved = 'const basePhase=BattleLifecycle.prototype._phase;\n' +
    'const coldStep=({' + old + '}).step;\n';
  return code.slice(0,start) + hot + code.slice(end) + '\n' + saved;
}

function intervals(code) {
  // No callback, expiry or removal can happen before this boundary. Advance
  // the prefix directly, snapshot the suffix before any user code runs.
  return replaceOne(code,'for (let j = 0; j < src.length; j++) arr[m++] = src[j];',`
          let prefix = 0;
          while (prefix < src.length) {
            const item = src[prefix];
            const next = item.timeLeft - dt;
            if (next <= 1e-9) break;
            if (item.onTick) {
              if (!(item.interval > 0) || item._acc + dt >= item.interval - 1e-9) break;
              item._acc += dt;
            }
            if (item.timeLeft !== Infinity) item.timeLeft = next;
            ++prefix;
          }
          for (let j = prefix; j < src.length; j++) arr[m++] = src[j];`);
}

function readiness(code) {
  // In this revision attackOverride and targetingOverride only read skill
  // data. On cooldown the merged profile is never used. Keep range refresh
  // and dirty-stat re-evaluation at the original boundary.
  const result = replaceOne(code,'  let prof = effectiveProfile(u);',`
  if (u.atkCd > 0 && !u._dirty) return;
  let prof = effectiveProfile(u);`);
  return replaceOne(result, '    if (!u.alive || !u.deployed || !u.canAct || !u.profile) continue;', `
    if (u.atkCd > dt + 1e-9 && !u._dirty) continue;
    if (!u.alive || !u.deployed || !u.canAct || !u.profile) continue;`);
}

function singleton(code) {
  // A single entry is its own snapshot, even through removal, replacement
  // and recursive emit. Keep the frame metadata and depth guard intact.
  const anchor='    const d = this._emitDepth++;';
  return replaceOne(code,anchor+'\n    // The hooks',anchor+`
    if(list.length === 1) {
      const only=list[0];
      this._frameCtx[d]=ctx;
      try {
        if(!only.removed) {
          this._frameName[d]=name;
          this._frameOwner[d]=only.owner;
          try { only.fn(ctx,this); }
          catch(e) { this._handlerError('hook:'+name,only.owner,e); }
          if(only.once) this.off(only);
        }
      } finally { this._emitDepth--; }
      return ctx;
    }
    // The hooks`);
}

const passes = new Map([
  ['dispatch',['battle/lifecycle',dispatch]],
  ['timers',['battle/status',intervals]],
  ['ready',['ai',readiness]],
  ['one',['battle/hooks',singleton]],
]);

export function installSteps(preset, base = resolve('third_party/stronghold-protocol/server/sim'), ready, revision = 'f25db976') {
  // Content fixes leave the six accelerated source files identical to their respective bases.
  const expected = new Map([
    ['f25db976', pins],
    ['f609299c', pins],
    ['8772b8fc', updated],
    ['ca1fe23d', updated],
  ]).get(revision);
  if (!expected) throw Error('Unsupported step revision');
  const components = preset === 'all' ? [...passes.keys()] : preset.split('+');
  if (!components.length || new Set(components).size !== components.length ||
      components.some(x => !passes.has(x))) throw Error('Unknown step preset');
  const mode = new Map(components.map(k => passes.get(k)));
  const jobs = new Map();
  for (const name of pins.keys()) {
    const url = pathToFileURL(resolve(base,name+'.js'));
    const code = normalized(name,readFileSync(url),expected);
    if (mode.has(name)) jobs.set(url.href, {name, source:mode.get(name)(code)});
  }
  const applied = new Set();
  const hook = registerHooks({
    load(url,ctx,next) {
      const value = next(url,ctx);
      const job = jobs.get(url);
      if (!job) return value;
      normalized(job.name,value.source,expected);
      const pending = applied.size < jobs.size;
      applied.add(job.name);
      if (pending && applied.size === jobs.size && ready) ready([...applied]);
      return {...value,source:job.source};
    }
  });
  return {applied,hook};
}
