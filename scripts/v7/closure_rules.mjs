// Offline inspection of registration-time lexical values. No callback is invoked to lower it.
import { Session } from 'node:inspector/promises';
import { createHash } from 'node:crypto';

export function fingerprint(fn) {
  let source=Function.prototype.toString.call(fn).replaceAll('\r\n','\n');
  // The offline state getter wraps the timer expression inside the deploy listener.
  // Remove just that getter when matching the frozen listener's source.
  const getter=",Symbol.for('ash.offline.street'),{get:()=>({kind:'street_dodge',deploy_seq:seq,key:STREET_KEY,prob:p,dec,steps:n,limit:cnt})})";
  if(source.includes(getter))source=source.replace('Object.defineProperty(battle.every(1,','battle.every(1,').replace(getter,'');
  // The Kazimierz scheduled call is nested in its damaged listener.
  const kazTimer = 'battle.after(0, deal, { owner: u })';
  const decorated = `Object.defineProperty(${kazTimer},Symbol.for('ash.offline.rider'),{value:{kind:'deferred_rider',target:t.id,damage:'true',amount}})`;
  source = source.replace(decorated, kazTimer);
  return createHash('sha256').update(source).digest('hex');
}

export class ClosureReader {
  constructor() {
    this.session = new Session();
    this.session.connect();
  }
  close() { this.session.disconnect(); }

  async properties(id) {
    return this.session.post('Runtime.getProperties', {objectId: id, ownProperties: true});
  }
  async inspect(fn, lower) {
    globalThis.__ashOfflineClosure = fn;
    try {
      const {result} = await this.session.post('Runtime.evaluate', {
        expression: 'globalThis.__ashOfflineClosure', objectGroup: 'field-export',
      });
      return await lower(result);
    } finally {
      delete globalThis.__ashOfflineClosure;
      await this.session.post('Runtime.releaseObjectGroup', {objectGroup: 'field-export'});
    }
  }

  async bindings(remote) {
    const {internalProperties} = await this.properties(remote.objectId);
    const scopes = internalProperties.find((p) => p.name === '[[Scopes]]').value;
    const result = new Map();
    for (const slot of (await this.properties(scopes.objectId)).result) {
      if (!slot.value || slot.value.description === 'Global') break;
      for (const entry of (await this.properties(slot.value.objectId)).result) {
        if (entry.value && !result.has(entry.name)) result.set(entry.name, entry.value);
      }
    }
    return result;
  }
}

// Adapter for the pinned oracle. Outer wrappers are shared by many unrelated callbacks.
// Verify the actual inner body before extracting any captures from a wrapper.
const WHILE_DEPLOYED = 'dbc79cf437c8e93107c9adde8b34ca21073b63f9347e665cc1ffc1bf96a44e46';
const FACTION_AURA = 'cd171b6ab20bf897217168e0afc51d5dda6527cd1bf088e939273fa7f08db5c2';
const RANGE_REGEN = '66c5a92d0b6000d87e1e02832ef3c13dbd20840bf74785aee600f89b3c1fc344';
const SCALE_MARKED = '4397b4b1f2c27e9ec9893c21a26f4339031ea1718c67c79cb3707dc0d740de36';
const WHILE_ACTIVE = '35271386931313864437d203c527351f49e00fbd2748acc58dd4054b9b09fac2';
const RADIUS_MARK = '60063af403bde28f92f6d98b120412cdbf1b752314b3b688c65977dbec20cfa1';
const SELF_LOSS = '55894107a2d8f92994afe5b29f2e3f98b371e8b6f77f1a5f6b5ec2d61a04a370';
const TILE_AURA = '9b98f19956369f2b6b5e7895a1a13f2cab718317cc7e9ba18d39862c9a6c6c0e';
const damagedFilters = new Map([
  ['737e4d949283a7c616f025fa95830c138f1ef8522b79f1f29473b0cfa3858707','enemy_ability'],
  ['a724fb7a879ebd69f181d01d4fe1f1e7b6badea45cfad353c7ee13ff54177403','requires_attack'],
  ['49d22d39cf709a9528ecffeb4e416014c7a08e2b70d8fe7283c2682e665da4b6','requires_enemy_source_on_owner'],
  ['5c8a18130a7b962b2f0313c1ce56ec8bf581d9e8201c485e129d7521482ec1cf','except_hp_loss'],
]);
// These pinned handlers guard on side, kind, ownership or equipment membership.
// A fresh enemy cannot already own an equipment instance. Keep all other dispatches unsupported.
const newEnemyFilters = new Map([
  ['1fe3224b010129e726b8a63d5595dad9d2ea23eb6a92b92ba609324fff46ea7b','ally'],
  ['b1f654dd1f6d8b7ee0ffbd3cf3a21562c212fd3b8f47cea024b1b0e3f49e442f','owner'],
  ['ef9c3ab01b7437a67fd341c09a1856c5c8d591412d3b2504a7e4d307eb49a2b0','owner'],
  ['7c87376fc448e01fc21eab8c90b2a198388127fd0f62e32993e9c0a64c078c1d','operator'],
  ['9bcbfd0cbc6954d79e24a09236be86626cbe1d37b33bd3d54b8b05ae3a7c3c00','operator'],
  ['f84943d176c45e634688aa326294888355b5c5fd39a3bf462e02814d4ffae7db','owner'],
  ['79cbfd170e997966f2421e4b3c80af47b8e524b49b94b4679a7b5c901da26fe8','owner'],
  ['03ad537ee3600ea7624611e1b25e7e811152aca09f1b73012c534320c0185f18','owner'],
  ['86c181b1aa70346aa4fa20ba0dcc5cd1d16d27a7439fc5eac35ebbb2242b466e','board_piece'],
  ['7cebe15c21a6deacdd0f0b576b5ab41d5272614c510164c2eccf851851486e53','equipped'],
  ['738faa527f5adc69e79ac54f374bc0f0e20299e6d361f5b5f83a4aea90c61803','operator'],
  ['a4af96d33625a305b9806b7a7788901e665ad5ad36bcc1f9afa3ec524811c66b','token'],
  ['19b863e672b0e75872823e01e9b644cae873f51851555d525b95bcde32b81476','operator'],
]);

async function fields(reader, remote) {
  return new Map((await reader.properties(remote.objectId)).result.map(p => [p.name, p.value]));
}

// Recognize a leading return for another entity before any user code, or a single
// owner-conditional assignment. Confirm the captured object is the registered owner.
async function ownerDeploy(reader, hook, symbol) {
  if (!hook.owner) return null;
  const source = Function.prototype.toString.call(hook.fn).trim();
  const guard = /^\((\w+)\)\s*=>\s*\{\s*if\s*\(\1\.unit\s*!==\s*(\w+)\s*\)\s*return\s*;/.exec(source)
    ?? /^\(\{\s*unit:\s*(\w+)\s*\}\)\s*=>\s*\{\s*if\s*\(\1\s*!==\s*(\w+)\s*(?:\)\s*return\s*;)/.exec(source);
  const assign = /^\((\w+)\)\s*=>\s*\{\s*if\s*\(\1\.unit\s*===\s*(\w+)\)\s*\2\.(mem|trait)\.(\w+)\s*=\s*(\w+)\s*;\s*\}$/.exec(source)
    ?? /^\(\{\s*unit:\s*(\w+)\s*\}\)\s*=>\s*\{\s*if\s*\(\1\s*===\s*(\w+)\)\s*\2\.(mem|trait)\.(\w+)\s*=\s*(\w+)\s*;\s*\}$/.exec(source);
  const wanted = symbol === 'e0d13e523ca6df58b03e6c1ab2297e84de0dc4d702eec73b16e57d554e009ee0';
  // Only foreign deployments may bypass a guarded delegate. The owner's callback
  // still requires its own native rule.
  const delegate = /^\((\w+)\)\s*=>\s*\{\s*if\s*\(\1\.unit\s*===\s*(\w+)\)\s*\w+\(\s*(?:\1)?\s*\);\s*\}$/.exec(source);
  const ownerOnly = symbol === '6699ef599c8a7af0398a32e97dcc11f6a1eca795c8fa373c4eabaa8483b43558'
    || symbol === 'b419dc557ff439120ed53ca7f0c8c5816e715c5e8cdf4f02af64e62fb6fec3c3' || delegate;
  const texas = symbol === '1e88d7e50220a59f3b6cec97d13b57d79f9e52b7722b9b5317c020c87288fb27';
  if (!guard && !assign && !wanted && !ownerOnly && !texas) return null;
  return reader.inspect(hook.fn,async remote => {
    const vars = await reader.bindings(remote);
    const binding = vars.get(guard?.[2] ?? assign?.[2] ?? delegate?.[2] ?? 'unit');
    if (!binding?.objectId) return null;
    globalThis.__ashOfflineOwner = hook.owner;
    try {
      const same = await reader.session.post('Runtime.callFunctionOn', {objectId:binding.objectId,
        functionDeclaration:'function(){return this === globalThis.__ashOfflineOwner}',returnByValue:true});
      if (!same.result.value) return null;
    } finally { delete globalThis.__ashOfflineOwner; }
    const descriptor = {symbol};
    if(symbol==='86ab1b99c0874fb9304bdff540d04f2faa5c1c826bbdf37b688fa44cea225d94'){
      const set=await reader.bindings(vars.get('set'));
      const key=set.get('STREET_KEY')?.value;
      if(typeof key!=='string')throw Error('Missing street dodge buff key');
      descriptor.street={key,prob:number(vars,'init'),dec:number(vars,'dec'),limit:number(vars,'cnt')};
    }
    if(symbol==='298e7ae7f56c38b981183e507eb58a624ceb7e01379e3dc7c94e335597cf2dac') {
      descriptor.extraLife=vars.get('second').value;
      if(typeof descriptor.extraLife!=='boolean') throw Error('Invalid extra defibrillator');
    }
    if(symbol==='0d361e3574cce03c4f3772e4899f3313aac02fcb6481945a6939114945514341') {
      descriptor.training=[['resist','resAt','res'],['atk','atkAt','atk'],['aspd','asAt','as']]
        .map(([attribute,when,what])=>({attribute,delay:number(vars,when),value:number(vars,what)}))
        .filter(x=>x.attribute==='resist'?x.value>0:x.value!==0);
    }
    if(symbol==='50737b54baf3a9a96e6e5c03102ef2cd824ac07fe7bb8c00af1f31ca12142e05'){
      descriptor.valor=await valorRule(reader,vars.get('check'));
    }
    if (symbol==='b419dc557ff439120ed53ca7f0c8c5816e715c5e8cdf4f02af64e62fb6fec3c3') {
      const cap=await reader.bindings(vars.get('gain'));
      const scale=await reader.bindings(vars.get('shieldScale'));
      const talent=await fields(reader,vars.get('t0'));
      descriptor.barrier={ratio:param(talent,'born_hp_ratio',0),cap:number(cap,'capRatio'),
        s2:param(await fields(reader,scale.get('b2')),'shield_scale',0)};
    }
    if (symbol === '742416e5965a8d07b456db6a9ae2f8a151f6473eae086745cef44bf2355b6546') {
      const params=await reader.bindings(vars.get('spawn'));
      descriptor.pack=params.get('wolfId')?.value;
      if (typeof descriptor.pack !== 'string') throw Error('Missing Vigil pack definition');
    }
    if (symbol === 'b30fceae6ccdb88b7087a0c34b5e0fdc567d233242dd61e7f585ec33f4bdb196') {
      descriptor.token = vars.get('tac')?.value;
      descriptor.engineDefault = vars.get('engineDefault')?.value;
      if (typeof descriptor.token !== 'string' || typeof descriptor.engineDefault !== 'boolean')
        throw new Error('Missing tactician talent token registration');
    }
    if (symbol === '6310cddb6c1a2c66c7098e883bd172cab75e04e408bba719a14304c8d407d5db') {
      descriptor.delay = number(vars,'iv');
      descriptor.atk = number(vars,'atk');
    }
    if (symbol === 'b016342c48f99a14ba5aef2bad5853f6c2cb894c245e5f62812eb37edc4851d0') {
      const inner=vars.get('fn');
      const digest=createHash('sha256').update(inner.description.replaceAll('\r\n','\n')).digest('hex');
      if (digest==='5d7cb68c7ab8b3856d1d9c5ea9378b6eb9cf59cbd2634026ba6a65d7343cf61f') {
        const params=await reader.bindings(inner);
        const growth=await reader.bindings(params.get('setShadows'));
        descriptor.wolf={initial:number(params,'initShadows'),interval:number(params,'interval'),
          capacity:number(params,'maxShadows'),per_block:number(growth,'perBlock')};
      }
    }
    if (texas) {
      const talent = await fields(reader,vars.get('t1'));
      descriptor.mods = {aspd:param(talent,'attack_speed',8),dmgTakenMul:1-param(talent,'damage_resistance',0.25)};
    }
    if (assign) {
      const literal = {true:true,false:false};
      const hunter = symbol === 'a532dd321476571bb7fb9c6337d036b3bf5ce603b31614430489d500025fa3c5';
      const v = Object.hasOwn(literal,assign[5]) ? literal[assign[5]] :
        /^\d+$/.test(assign[5]) ? Number(assign[5]) : hunter ? vars.get('max')?.value : undefined;
      if (typeof v === 'boolean' || Number.isFinite(v)) {
        descriptor.assignment = {object:assign[3]==='mem'?'memory':'trait',key:assign[4],value:v};
      }
    }
    return {kind:'deploy_filter',filter:'owner',descriptor};
  });
}
function param(map, key, fallback) {
  const v = map.get(key)?.value;
  return (typeof v === 'number' || (typeof v === 'string' && v !== '')) && Number.isFinite(+v) ? +v : fallback;
}
const number = (bindings, name) => {
  const value = bindings.get(name)?.value;
  if (!Number.isFinite(value)) throw new Error(`Missing finite capture ${name}`);
  return value;
};

const GARRISON_REFRESH = '909add0ffd5ed1a285c5374998c9e256b08e32a48c008115873a47692b7c92f5';
const BOND_REFRESH = '536051d41a92c506c0321e16006953a315d3f15f8c5cd3b60148cd40de4aa760';

export function scheduledLayerRule(symbol, key, scope="bond") {
  if (symbol === GARRISON_REFRESH) return {kind:'layer_refresh',scope:'garrison',key:''};
  if (symbol === BOND_REFRESH && typeof key === 'string') return {kind:'layer_refresh',scope,key};
}

async function serialized(reader, remote, declaration) {
  const reply = await reader.session.post('Runtime.callFunctionOn', {
    objectId:remote.objectId,functionDeclaration:declaration,returnByValue:true,
  });
  if (reply.exceptionDetails) throw Error('Cannot read layer registration');
  return reply.result.value;
}

const valorCheck='eb9025fe4edbe4a67e69ca263df515fc603841abde5ea9950cc7f5ea2a6c3b95';
async function valorRule(reader,fn){
  if(createHash('sha256').update(fn.description.replaceAll('\r\n','\n')).digest('hex')!==valorCheck)return null;
  const s=await reader.bindings(fn);
  return {kind:'valor',ratio:number(s,'ratio'),scale:number(s,'scale'),protect:number(s,'dr'),hold:number(s,'PROTECT_HOLD')};
}
export async function timerRule(reader, timer, duration) {
  const symbol = fingerprint(timer.fn);
  if(symbol==='70fb649d99fed5e642ff1ccd9e15c8753e17de4debc6714ec2f4c33beb38e8ed'){
    return reader.inspect(timer.fn,async remote=>{
      const outer=await reader.bindings(remote), s=await reader.bindings(outer.get('rateOf'));
      const player=s.get('pid').value, enemy=await fields(reader,s.get('enemy'));
      const layers=await serialized(reader,s.get('battle'),`function(){return {player:${JSON.stringify(player)},no_stack:!!(this.data.regulationLayers && this.data.rawBond?.('yanShip')?.noStack),temporary:this.tempLayers(${JSON.stringify(player)},'yanShip')}}`);
      return {kind:'yan_burst_recovery',layers,base:param(enemy,'ep_break_recover_speed_base',0),per:param(enemy,'ep_break_recover_speed_per_stack',0),cap:param(enemy,'ep_break_recover_speed_max',0)};
    });
  }
  if(symbol==='42b01b624438f3114c7b8d67fc92e921c8129d3c062d2888e76c56012356666f'){
    return reader.inspect(timer.fn,async remote=>{
      const s=await reader.bindings(remote);
      return {kind:'airborne_aura',key:s.get('key').value,resist:number(s,'resist'),block:number(s,'block')};
    });
  }
  if(symbol==='61e01ae0dcc4bfcce8d386213835af5bdfca73348442d3cf3c676598315afb68'){
    const {isFirstPeriod}=await import('../../third_party/stronghold-protocol/server/sim/content/support/index.js');
    return reader.inspect(timer.fn,async remote=>{
      const state=await reader.bindings(remote);
      const rows=await serialized(reader,state.get('raid'),"function(){return this.map(st=>({pid:st.pid,members:[...st.members.raidShip].map(u=>u.id),idle:st.bb.raidShip.no_attack_duration??null}))}");
      for(const r of rows){if(r.idle==null)r.idle=isFirstPeriod()?null:10;else if(!Number.isFinite(r.idle))throw Error('Invalid raid idle duration');}
      return {kind:'raid_poll',rows};
    });
  }
  if(symbol==='c275a63f37ad8eb0687bbebd65beae658443c85c3dc6479cd59a15bffb0247f9')return reader.inspect(timer.fn,async f=>{
    const scope=await reader.bindings(f);
    return {kind:'librator_tick',maximum:number(scope,'rampMax'),period:number(scope,'rampTime')};
  });
  if(symbol==='c4dd153783b100f1309fb0aa37b8ffc5fb00c84cd40444f292dc47acd820c778' && timer.owner?.skill?.kind==='passive')return {kind:'passive_animation_end'};
  if (symbol === GARRISON_REFRESH) return scheduledLayerRule(symbol);
  if (symbol === BOND_REFRESH) return reader.inspect(timer.fn,async f => {
    const vars=await reader.bindings(f), key=vars.get('key')?.value;
    const scope=await serialized(reader,vars.get('st'),"function(){if(this.refreshers instanceof Map)return 'core';if(this.map instanceof Map)return 'bond';throw Error('Unknown layer registry')}");
    if (typeof key !== 'string') throw Error('Missing deferred bond key');
    return scheduledLayerRule(symbol,key,scope);
  });
  if (symbol === 'da9031a90701b5e7a151be7a33a0c5a0c89879690aebd2d5177b32f3559981e9') {
    return reader.inspect(timer.fn,async remote => {
      const vars = await reader.bindings(remote);
      return {kind:'extradition',deploy_seq:number(vars,'seq'),atk:number(vars,'atk')};
    });
  }
  if(symbol==='238a5cae1541c4fe47de2280226612ffbe17fda2ea85dc7ff3af3432e8eebaa2'){
    return reader.inspect(timer.fn,async f=>{
      const vars=await reader.bindings(f);
      const predicate=vars.get('select')?.description;
      const profession=/^\(a\) => !!a && a\.kind === 'op' && a\.def\?\.profession === '([A-Z_]+)'$/.exec(predicate)?.[1];
      if(vars.get('mods')?.type!=='object')return {kind:'unknown',symbol};
      const mods=await serialized(reader,vars.get('mods'),'function(){return this}');
      if(!mods||!Object.values(mods).every(Number.isFinite))return {kind:'unknown',symbol};
      const attrs={key:vars.get('key').value,mods,strength:number(vars,'value'),interval:number(vars,'interval')};
      const plain=/^\(a\) => a\.kind === 'op' && a\.def\.profession === '([A-Z_]+)'$/.exec(predicate)?.[1];
      if(profession||plain)return {kind:'profession_aura',profession:profession??plain,...attrs};
      const flat=predicate?.replace(/\s+/g,' ');
      const behind=flat==="(a) => onGrid(unit, behindGrid, a) && a.kind === 'op' && (a.def?.profession === 'PIONEER' || a.def?.profession === 'WARRIOR')";
      const active=flat==="(a) => a !== unit && a.kind !== 'device' && unit.skill?.active && unit.skill.id === S2 && onGrid(unit, s2grid, a)";
      if(!behind&&!active)return {kind:'unknown',symbol};
      const bindings=await reader.bindings(vars.get('select'));
      const grid=await serialized(reader,bindings.get(behind?'behindGrid':'s2grid'),'function(){return this}');
      if(!Array.isArray(grid)||!grid.every(p=>Array.isArray(p)&&p.length===2&&p.every(Number.isSafeInteger)))throw Error('Invalid aura grid');
      const skill=active?bindings.get('S2')?.value:null;
      if(active && typeof skill!=='string')throw Error('Missing aura skill');
      return {kind:'grid_aura',grid,professions:behind?['PIONEER','WARRIOR']:[],skill,...attrs};
    });
  }
  if (symbol===valorCheck)return reader.inspect(timer.fn,fn=>valorRule(reader,fn));
  if (symbol === '72e325e127074384d69319fc0a522297f33f00c4e1262435ef34337f9a337b4d') {
    return reader.inspect(timer.fn,async remote=>{
      const params=await reader.bindings(remote);
      return {kind:'wolf_growth',deploy_seq:number(params,'seq'),capacity:number(params,'maxShadows'),
        per_block:number(await reader.bindings(params.get('setShadows')),'perBlock')};
    });
  }
  if (symbol === RANGE_REGEN) return {kind: 'range_regen', duration};
  if (symbol === SELF_LOSS) return reader.inspect(timer.fn, async remote => ({
    kind:'self_loss', ratio:number(await reader.bindings(remote), 'ratio'),
  }));
  if (symbol === TILE_AURA) return reader.inspect(timer.fn, async remote => {
    const bindings = await reader.bindings(remote);
    const o = await fields(reader, bindings.get('o'));
    if (o.has('active') || o.get('side')?.value !== 'enemy' ||
        o.get('tiles')?.description !== '() => unit.rangeKeySet' ||
        o.get('filter')?.description !== '(e) => e.hpRatio < num(t0.hp_ratio, 0.4)' ||
        o.get('mods')?.type !== 'object') return {kind:'unknown',symbol};
    const scope = await reader.bindings(o.get('filter'));
    const table = await fields(reader, scope.get('t0'));
    const mods = Object.fromEntries([...(await fields(reader, o.get('mods')))].map(([k,v])=>[k,v.value]));
    if (!Object.values(mods).every(Number.isFinite)) throw new Error('Unsupported aura modifiers');
    return {kind:'enemy_aura', key:o.get('key').value, threshold:param(table,'hp_ratio',0.4),
      duration:number(bindings,'dur'), mods};
  });
  // Only lower this live-unit wrapper after verifying its inner callback.
  if (symbol === '6765fcb5d00c4cba8a7e3eb192b1c7b3b0144e95f9ed3751fbc32d48f1536643') {
    return reader.inspect(timer.fn, async remote => {
      const inner = (await reader.bindings(remote)).get('fn');
      const bodyId=createHash('sha256').update(inner.description.replaceAll('\r\n','\n')).digest('hex');
      if(bodyId==='ce26ae182b92214006312d5651585417d0288866b24e1d9d7b4abe7b4167f460'){
        const v=await reader.bindings(inner);
        return {kind:'blocked_pulse',burn:number(v,'er'),arts:number(v,'sc')};
      }
      if(bodyId==='e2aa8bb73d4ca7a5fbae13893019a63f4e5c44c0a75c4aa4e23aacb79fc37009'){
        const v=await reader.bindings(inner),s3=await reader.bindings(v.get('s3On'));
        return {kind:'city_rest',count:number(v,'cnt'),hp:number(v,'hr'),element:number(v,'er'),interval:number(v,'iv'),shared:s3.get('isDef').value};
      }
      if(bodyId==='dc007e0a019048daf1cb429717e48ab2a88c4763ffe462a2c6a6a62811fbdf07'){
        const scope=await reader.bindings(inner);
        return {kind:'ash_aura',hp:number(scope,'hp'),resist:number(scope,'er'),active:number(scope,'mulS')};
      }
      if(bodyId==='ae34d63191e7c91099fe8626d562ebf863560f18517d240dc7ed1d32b4185e2c'){
        const scope=await reader.bindings(inner);
        return {kind:'lone_pulse',grid:await serialized(reader,scope.get('N4'),'function(){return this}'),
          key:'pasngr:lone',mods:{atkPct:number(scope,'atk'),spRecoveryFlat:number(scope,'spr')},duration:0.4};
      }
      if(bodyId!=='8b39380f6eb3a1767f7f6692a5da25f51b162517d3197bb61d08ad1b12f3b2ad')return {kind:'unknown',symbol};
      return {kind:'blocking_protect',resistance:number(await reader.bindings(inner),'dr')};
    });
  }
  if (![WHILE_DEPLOYED, WHILE_ACTIVE].includes(symbol)) return {kind: 'unknown', symbol};
  const wrapper = symbol;
  return reader.inspect(timer.fn, async (remote) => {
    const inner = (await reader.bindings(remote)).get('fn');
    const body = inner.description.replaceAll('\r\n', '\n');
    const symbol = createHash('sha256').update(body).digest('hex');
    if (symbol === 'f495ebb26b02c229b86ec06bc81b594f9f3422b2093b733601089ffb952696de' && wrapper === WHILE_DEPLOYED) {
      const scope=await reader.bindings(inner);
      return {kind:'ranger_count',radius:number(scope,'AROUND_RADIUS'),minimum:param(await fields(reader,scope.get('t0')),'cnt',3),resistance:number(scope,'dr')};
    }
    if (symbol === '9e2f960475a5b2d6bb43be02eb0a9067797ea2f5e8545cbeaa814b16ed994289' && wrapper === WHILE_ACTIVE) {
      const scope=await reader.bindings(inner);
      return {kind:'stored_charge_regen',key:'billro:t2',sp:param(await fields(reader,scope.get('t1')),'sp_recovery_per_sec',0.6)};
    }
    if (wrapper === WHILE_DEPLOYED && ['dfe79aa94ee47edef4145e0fac971c5e5086cc917ad4716c31204a04dca25e63','a45239db038ca28c69db2a1163fa4bb262eb8ce6e2a5235a453598ffc2532cc0'].includes(symbol)) {
      const scope=await reader.bindings(inner);
      const idle=symbol==='a45239db038ca28c69db2a1163fa4bb262eb8ce6e2a5235a453598ffc2532cc0';
      return {kind:'team_pulse',key:idle?'aglina:parttime':'aglina:field',idle,mods:idle?{hpRegen:number(scope,'hp')}:{aspd:number(scope,'aspd')},duration:number(scope,'AURA_DUR')};
    }
    if (symbol==='14dd2ceccde54ed2ae825e9ecce567fba95194d0a77a4e0d4ef69a7a4cc2e824' && wrapper===WHILE_DEPLOYED){
      const s=await reader.bindings(inner), burn=await reader.bindings(s.get('burnTiles'));
      return {kind:'burn_tiles',interval:number(burn,'AURA_IV'),duration:number(burn,'AURA_DUR'),
        slow:param(await fields(reader,burn.get('bb')),'move_speed',0)};
    }
    if (symbol === RADIUS_MARK && wrapper === WHILE_ACTIVE) {
      const scope = await reader.bindings(inner);
      const t0 = await fields(reader, scope.get('t0'));
      const bb = await fields(reader, scope.get('bb'));
      return {kind:'radius_mark', key:`cetsyr:mote:${timer.owner.id}`, radius:param(t0,'range_radius',1.15),
        duration:param(t0,'talent_duration',6), cooldown:param(t0,'cooldown',6),
        active_cooldown:scope.get('S1').value ? param(bb,'talent_cool_down',3) : param(t0,'cooldown',6),
        keep_active:scope.get('S3').value, alternate_active:scope.get('S2').value, heal_scale:param(t0,'heal_scale',0)};
    }
    if (symbol !== FACTION_AURA || wrapper !== WHILE_DEPLOYED) return {kind: 'unknown', symbol};
    const scope = await reader.bindings(inner);
    const filter = scope.get('isKjerag').description.match(/inFaction\(u, '([^']+)', \['([^']+)'\]\)/);
    if (!filter) throw new Error('Unrecognized faction selector');
    const key = body.match(/key: '([^']+)'/)[1];
    return {kind: 'faction_aura', key, bond: filter[1], nation: filter[2],
      after: number(scope, 'after'), duration: number(scope, 'AURA_DUR'),
      mods: {defFlat: number(scope, 'defv'), hpRegenRatio: number(scope, 'regen')}};
  });
}

export const isSkillAudience = hook => hook.name==='skillEnd'
    ? fingerprint(hook.fn)==='26e49ed93136c814fdd6bab33c627b337a5dfdf52a6543b0fede5c8419a03f51'
    : hook.name==='skillStart' && [
    'c90c8a6eb8ca9b14e2833736fb126a5de89572cc9b71fd0ebb15d352493fe92e',
    '08f8a241cfe98261dea56f91e2df900c925c9c1237543612bc89d4378307d97f',
    '7cebe15c21a6deacdd0f0b576b5ab41d5272614c510164c2eccf851851486e53',
  ].includes(fingerprint(hook.fn));

// Direct ownership filters are lowered separately from the closure they guard.
// A matched owner with an unported payload stops at that precise callback.
const OUTGOING='95f23ca7ac8cb71c3c6aec01c672e30cb1827a9a11b5605d5080171ea9d6fee4';
const INCOMING='7d5f8326ed9c45d8ce6ab75709bdb1822b976bcc01e3346c94b71fec62fad387';
const hitGuards=new Map([
  [OUTGOING,'source'],[INCOMING,'target'],
  ['bfb14be3a0d313ff04b4f26ef4671fd1d189f3d54d780aa515cad0771810c010','source'],
  ['f1b8a7d5e3c7834d063dda3ec828cd97496136e883bafae1e5be32dd1e65d090','source'],
  ['165fe844dc52e9bcf333703ed4fc704908e6be21b41132a9fb066d55fad90190','source'],
  ['a9c08f984882437135e2705c16d1d10acd8a0156f87d3ae088ae0a4852b6941e','source'],
  ['3ad96120ee10de9811978843fc2aa1419847e2211da88eec053570c0260c751d','source'],
  ['49d0f640b4772bc0e952aa714060600ac2c89364e5252ce3916c8c59503ba289','source'],
  ['9f202d17ad9ef372aa93489adbf9e12a3e064f45bd70ed7a28e811144d66d036','source'],
  ['a8f9d30af4510fd31fa31227b76679268145eee532183336ddb4a9797d591e3a','pack_owner'],
  ['c57218df02a9ce53f9d7360cf327e831cc174318b56c308e8a8345d010dada0f','pack'],
]);
export const guardedHit=h=>h.owner && hitGuards.has(fingerprint(h.fn));
export async function lowerHit(reader,h) {
  const outer=fingerprint(h.fn),guard=hitGuards.get(outer);
  return reader.inspect(h.fn,async remote=>{
    const vars=await reader.bindings(remote), unit=vars.get('unit');
    if(!unit || await serialized(reader,unit,'function(){return this.id}')!==h.owner.id) throw Error('Hit hook owner mismatch');
    if(outer==='49d0f640b4772bc0e952aa714060600ac2c89364e5252ce3916c8c59503ba289'){
      return {kind:'guarded_hit',guard,effect:{name:'passenger_analysis',key:vars.get('key').value,
        threshold:number(vars,'thr'),duration:number(vars,'dur'),multiplier:number(vars,'ds')}};
    }
    if(outer==='bfb14be3a0d313ff04b4f26ef4671fd1d189f3d54d780aa515cad0771810c010')
      return {kind:'guarded_hit',guard,effect:{name:'burst_damage',multiplier:number(vars,'mul')}};
    if(outer==='f1b8a7d5e3c7834d063dda3ec828cd97496136e883bafae1e5be32dd1e65d090')
      return {kind:'guarded_hit',guard,effect:{name:'low_hp_arts',ratio:number(vars,'cut'),multiplier:number(vars,'mul')}};
    if(outer==='165fe844dc52e9bcf333703ed4fc704908e6be21b41132a9fb066d55fad90190')
      return {kind:'guarded_hit',guard,effect:{name:'sleep_damage',scale:number(vars,'mercy')}};
    if(outer==='a9c08f984882437135e2705c16d1d10acd8a0156f87d3ae088ae0a4852b6941e'){
      const means=await serialized(reader,vars.get('means'),'function(){return {pct:this.pct,cap5:this.cap5,cap8:this.cap8,dur:this.dur}}');
      return {kind:'guarded_hit',guard,effect:{name:'demetr_means',...means}};
    }
    if(guard==='pack_owner')return {kind:'guarded_hit',guard,effect:{name:'pack_owner_pen',pen:number(vars,'pen')}};
    if(guard==='pack')return {kind:'guarded_hit',guard,effect:{name:'pack_bonus',pen:number(vars,'defPen'),guardMul:number(vars,'guardMul'),managed:!!(h.owner.ownerUnit?.kit && h.owner.ownerUnit.kit.generic!==true)}};
    const inner=outer===OUTGOING || outer===INCOMING ? vars.get('fn') : null;
    const digest=inner ? createHash('sha256').update(inner.description.replaceAll('\r\n','\n')).digest('hex') : outer;
    if(digest==='bebaed1651216e9384033f5358a9c95ee0b00207d1a0ee3f083616f91d4be3db')
      return {kind:'guarded_hit',guard,effect:{name:'skill_lift'}};
    if(digest==='a04ceb69c6c0d574fa0e0514fc513f5e99bbccf0df8cf1deb4507c83622864a5'){
      const p=await reader.bindings(inner);
      return {kind:'guarded_hit',guard,effect:{name:'flying_hit',scale:number(p,'sc'),silence:number(p,'sil')}};
    }
    if(digest==='3bb85f68a799efff8fe040dd9e37dfd458aff38412aec154f893005f096c7eaf'){
      const p=await reader.bindings(inner);
      return {kind:'guarded_hit',guard,effect:{name:'hp_scale',hpHi:number(p,'hpHi'),hpLo:number(p,'hpLo'),addHi:number(p,'addHi'),addLo:number(p,'addLo')}};
    }
    if(digest==='26d933fc3ad3ceeff59cec49b9bac0e0ab18770bb7e96f4810b22d55d0cd08c6'){
      const p=await reader.bindings(inner);
      return {kind:'guarded_hit',guard,effect:{name:'skill_crit',skill:'skchr_demetr_3',prob:number(p,'prob'),scale:number(p,'probScale')}};
    }
    if(digest==='3ad96120ee10de9811978843fc2aa1419847e2211da88eec053570c0260c751d'){
      return {kind:'guarded_hit',guard,effect:{name:'demetr_last'}};
    }
    if(digest==='0dd2371a6980f0902b3ca8a91b2cf62cb3ea0d2649c0b020ff218b0906f34e84'){
      const p=await reader.bindings(inner);
      return {kind:'guarded_hit',guard,effect:{name:'ethan_bind',prob:number(p,'prob'),duration:number(p,'bindDur')}};
    }
    return {kind:'guarded_hit',guard,effect:{name:'unknown',symbol:digest}};
  });
}

export async function damageCalculationRule(reader,h){
  const key=fingerprint(h.fn);
  if(key==='1e4a93020ee9fcbfdba6b31de1d44558f70d024b097a00c9e873727b8de64ed0'){
    return reader.inspect(h.fn,async f=>({kind:'weakness_damage',members:await serialized(reader,(await reader.bindings(f)).get('chaos'),'function(){return [...this].map(u=>u.id)}')}));
  }
  if(key==='b08cdde9e083fbabeae17dfda0be3b43767ac52db64389ddc5866d95bec80d7a'){
    return reader.inspect(h.fn,async f=>{
      const vars=await reader.bindings(f);
      return {kind:'soul_rend',key:vars.get('T2_KEY').value,duration:number(vars,'dur'),addition:number(vars,'add'),res:number(vars,'res')};
    });
  }
  return {kind:'unknown',symbol:key};
}
export async function hookRule(reader, hook, battle, data, garrisonScope) {
  const symbol = fingerprint(hook.fn);
  if(hook.name==='deploy' && symbol==='e6bf5f7da739e5cd43225b54f48c21d43bf0ea75483890e327e9a6f7d3055437')return {kind:'indom_deploy'};
  if(hook.name==='hit' && symbol==='6ca4919da2219c3516f330348ad46659738962127b2ad562fb1f3512aeba320f'){
    return reader.inspect(hook.fn,async f=>{const v=await reader.bindings(f);return {kind:'guarded_hit',guard:'pianist',effect:{echo:number(v,'echo'),trait:number(v,'traitScale')}};});
  }
  if(hook.name==='damaged' && symbol==='4641d766e244818efe7f5eccc83cc4a1f9206cb0bf4b6b0ad491ceec1f2ae2a2'){
    return reader.inspect(hook.fn,async f=>{
      const v=await reader.bindings(f);
      return {kind:'pianist_stacks',skill:v.get('S2').value,key:v.get('STACK').value,per:number(v,'per'),cap:number(v,'cap')};
    });
  }
  if(hook.name==='hit' && symbol==='6e01b62d683a086fa4e7bb7619e593120d5216dd6da6d42519e2830deb3305e7'){
    return reader.inspect(hook.fn,async f=>{
      const vars=await reader.bindings(f);
      return {kind:'minos_peak',sources:await serialized(reader,vars.get('list'),'function(){return this.map(s=>[s.unit.id,s.scale])}')};
    });
  }
  if(hook.name==='attack' && symbol==='c9f9719e278f05de73483bf0228bcf3cc60d7db1ba9bd49fe3d01ec7ecd42a99'){
    return reader.inspect(hook.fn,async f=>{
      const s=await reader.bindings(f), inner=await reader.bindings(s.get('lexicon'));
      const spec=await fields(reader,inner.get('lex'));
      return {kind:'logos_lexicon',prob:number(spec,'prob'),scale:number(spec,'scale'),sluggish:number(spec,'sluggish'),
        elem:number(spec,'elemScale'),emit:number(spec,'emit')};
    });
  }
  if(hook.name==='hit' && symbol==='29cfd4df14b359ee8b2e53c8c91bc10578d53ff1de53b16312468141f57783d9'){
    return reader.inspect(hook.fn,async f=>{const vars=await reader.bindings(f);return {kind:'guarded_hit',guard:'liesel',effect:{boost:number(vars,'boost')}};});
  }
  if(hook.name==='beforeAttack' && symbol==='26a2ede4b97998d389418b813144deb00c8806c5b834a78efab490163388e8a7'){
    return reader.inspect(hook.fn,async f=>{const vars=await reader.bindings(f);return {kind:'liesel_blast',minimum:number(vars,'minN')};});
  }
  if (hook.name === 'attack' && symbol === '571a1e6f31cfb996a759388a1201350dd221027cece7ea81a0577053ee085cd9') {
    return reader.inspect(hook.fn,async f=>{
      const v=await reader.bindings(f);
      return {kind:'command_shield',target:await serialized(reader,v.get('unit'),'function(){return this.id}'),
        key:'command:shield:'+await serialized(reader,v.get('mark'),'function(){return this.id}'),
        probability:await serialized(reader,v.get('p'),'function(){return this.prob}')};
    });
  }
  if (isSkillAudience(hook)) {
    return reader.inspect(hook.fn,async f=>{
      const isMap=symbol==='7cebe15c21a6deacdd0f0b576b5ab41d5272614c510164c2eccf851851486e53';
      const bindings=await reader.bindings(f);
      const members=await serialized(reader,bindings.get(isMap?'m':'set'),
        isMap?'function(){return [...this.keys()].map(u=>u.id)}':'function(){return [...this].map(u=>u.id)}');
      if(symbol==='c90c8a6eb8ca9b14e2833736fb126a5de89572cc9b71fd0ebb15d352493fe92e'){
        const bb=await fields(reader,bindings.get('bb')),player=bindings.get('pid')?.value;
        if(typeof player!=='string')throw Error('Missing Sargon skill-cast owner');
        return {kind:'sargon_speed',members,player,no_stack:!!(battle.data.regulationLayers&&battle.data.rawBond?.('sargonShip')?.noStack),
          base:param(bb,'base_time',0),rate:param(bb,'time_per_stack',0),aspd:param(bb,'base_attack_speed',0),cap:number(bindings,'maxStacks')};
      }
      if(['08f8a241cfe98261dea56f91e2df900c925c9c1237543612bc89d4378307d97f','26e49ed93136c814fdd6bab33c627b337a5dfdf52a6543b0fede5c8419a03f51'].includes(symbol)){
        const player=bindings.get('pid')?.value;
        if(typeof player!=='string')throw Error('Missing Sargon sand owner');
        return {kind:'sand_cast',members,player};
      }
      if(isMap){
        const grants=await serialized(reader,bindings.get('m'),"function(){return [...this].flatMap(([u,items])=>items.map(it=>({id:u.id,gid:it.gid,bb:it.bb,strings:it.bbStr})))}");
        return {kind:'skill_garrison',grants};
      }
      return {kind:'skill_audience',members,symbol};
    });
  }
  if (hook.name === 'bondLayersChanged') return reader.inspect(hook.fn,async f => {
    const vars = await reader.bindings(f);
    if (symbol === '2786f2795c6601def07d88ea1cad92e079b4f1b82a398cd6129090e4d8bdcca7') {
      const readers = await serialized(reader,vars.get('list'),
        'function(){return this.map(it=>({id:it.unit.id,gid:it.gid,effect:it.key,bb:it.bb,bonds:it.bonds}))}');
      return {kind:'layer_listener',scope:'garrison',targets:[],readers};
    }
    if(symbol==='470a4219517928f3b10cb3704e00d64c54fdf1124a188e7abc1af140cfa2eb04'){
      const rows=await serialized(reader,vars.get('st'),
        'function(){return [...this.refreshers].map(([key,fs])=>[key,fs.map(f=>Function.prototype.toString.call(f))])}');
      const readers=rows.flatMap(([target,bodies])=>bodies.map(body=>{
        const sig=createHash('sha256').update(body.replaceAll('\r\n','\n')).digest('hex');
        return sig==='b0d182e1b2396b673d7cf753a13fc229e7ebd305069c499c7a179dcde727b92d'?
          {target,effect:'kazimierz'}:{target,effect:'unknown',symbol:sig};
      }));
      return {kind:'layer_listener',scope:'core',targets:rows.map(([k])=>k),readers};
    }
    if (symbol === '92f852dbaac60f9168e12f14a90a444462438220f2c9e5693ddd33a49d76112c') {
      const targets = await serialized(reader,vars.get('st'),'function(){return [...this.map.keys()]}');
      const readers = [];
      for (const target of targets) {
        const st = vars.get('st');
        const size = (await reader.session.post('Runtime.callFunctionOn',{objectId:st.objectId,
          functionDeclaration:'function(k){return this.map.get(k).length}',arguments:[{value:target}]})).result.value;
        for (let i=0;i<size;i++) {
          const cb = (await reader.session.post('Runtime.callFunctionOn',{objectId:st.objectId,
            functionDeclaration:'function(k,i){return this.map.get(k)[i]}',arguments:[{value:target},{value:i}]})).result;
          const sig = remote => createHash('sha256').update(remote.description.replaceAll('\r\n','\n')).digest('hex');
          const inner = await reader.bindings(cb);
            if (sig(cb) === 'b0d182e1b2396b673d7cf753a13fc229e7ebd305069c499c7a179dcde727b92d'){
              readers.push({target,effect:'kazimierz'});continue;
            }
          if (cb.description !== '() => { apply(); chorusAura(); }' ||
              !inner.has('apply') || sig(inner.get('apply')) !== '4111ef99d7e642ea4ddc00800b58068b14e07c680da6e01ceae71d54e97d3129' ||
              !inner.has('chorusAura') || sig(inner.get('chorusAura')) !== '43a8b52432e7ca7d763547b124c4e3dcc6f5869c041ddf5b37eb70f7cc549224') {
            readers.push({target,effect:'unknown',symbol:sig(cb)});
            continue;
          }
          const binds = await reader.bindings(inner.get('apply'));
          const members = await serialized(reader,binds.get('members'),'function(){return this.map(u=>u.id)}');
          const bb = await serialized(reader,binds.get('bb'),'function(){return this}');
          const note = binds.get('NOTE').value, chorus = binds.get('CHORUS').value;
          const talent = battle.data.getEnemy(chorus)?.raw?.talents?.bb ?? {};
          readers.push({target,effect:'lethania',members,note,chorus,bb,talent});
        }
      }
      return {kind:'layer_listener',scope:'bond',targets,readers};
    }
    if (symbol === 'f9d2bc5e801659b4b5fdae66f72d72041de972303822401580e2561112d4dc3e') {
      const layered = await serialized(reader,vars.get('LAYERED'),'function(){return [...this]}');
      const members = await serialized(reader,vars.get('byPid'),
        'function(){return Object.values(this).map(s=>[s.pid,Object.keys(s.tiers).filter(k=>s.tiers[k])])}');
      const targets = members.flatMap(([pid,bonds])=>bonds.filter(k=>layered.includes(k)).map(k=>pid+'|'+k));
      return {kind:'layer_listener',scope:'player',targets,readers:[]};
    }
    return {kind:'unknown',symbol};
  });
  if (hook.name==='death' && symbol==='bcaf51670097ab2690e23d1437a090318d703233a51cf269ecbd3b6519000f1d') {
    return reader.inspect(hook.fn, async remote => ({
      kind:'redeploy_talent',mul:number(await reader.bindings(remote),'mul')
    }));
  }
  if (hook.name === 'damaged' && symbol === '5c8a18130a7b962b2f0313c1ce56ec8bf581d9e8201c485e129d7521482ec1cf') {
    return reader.inspect(hook.fn,async remote=>{
      const inner=(await reader.bindings(remote)).get('fn');
      if (!inner || createHash('sha256').update(inner.description.replaceAll('\r\n','\n')).digest('hex') !==
          '582a77e88da270d4456448bd040dae9675f38f19082a3b222f2a1c0d8dd24743') return {kind:'damage_filter',filter:'except_hp_loss',symbol};
      const bindings=await reader.bindings(inner);
      return {kind:'damaged_cold',prob:number(bindings,'pr'),duration:number(bindings,'d')};
    });
  }
  if (hook.name==='statusApplied' && symbol==='11eaebacfea2e727e2041b03434c00318bc5a5460c8f87df60cf8d88cc9b1fce') {
    return reader.inspect(hook.fn,async remote=>{
      const list=(await reader.bindings(remote)).get('list');
      const rows=(await reader.session.post('Runtime.callFunctionOn',{objectId:list.objectId,
        functionDeclaration:"function(){return this.map(it=>({owner:it.unit.id,gid:it.gid,bb:it.bb,strings:it.bbStr}))}",
        returnByValue:true})).result.value;
      return {kind:'garrison_status',rows:rows.map(it=>({...it,child:data.garrisons[it.strings.garrison_trigger_buff_garrison_key]??null}))};
    });
  }
  if (hook.name === 'death' && symbol === '8178c56e55e1bf8666268de84147210d130f02695576b75d0cef411ab3ec8090') {
    return reader.inspect(hook.fn, async remote => {
      const scope = await reader.bindings(remote);
      const bb = await fields(reader, scope.get('bb'));
      const pid = scope.get('pid').value, power = scope.get('power').value;
      const note = scope.get('NOTE').value, chorus = scope.get('CHORUS').value;
      const members=(await reader.session.post('Runtime.callFunctionOn',{objectId:scope.get('members').objectId,
        functionDeclaration:'function(){return this.map(u=>u.id)}',returnByValue:true})).result.value;
      const spec = {pid,power,note,chorus,dir:battle.getPlayer(pid)?.dir ?? 'RIGHT',has_note:!!battle.data.getEnemy(note)?.raw,
        members,atk:param(bb,'atk_base',0),atk_per:param(bb,'atk_per_stack',0),
        has_chorus:!!battle.data.getEnemy(chorus)?.raw,
        no_stack:!!(battle.data.regulationLayers && battle.data.rawBond?.('lethaniaShip')?.noStack),
        cap:power ? param(bb,'summon_cnt_max_2',20) : param(bb,'summon_cnt_max_1',10),
        prob:param(bb,'summon_prob_base',1), per:param(bb,'summon_prob_per_stack',0), max:param(bb,'summon_prob_max',1),
        big_prob:param(bb,'big_prob_base',0), big_per:param(bb,'big_prob_per_stack',0), big_max:param(bb,'big_prob_max',1)};
      return () => ({kind:'lethania_death',...spec,temporary:battle.tempLayers(pid,'lethaniaShip')});
    });
  }
  if (hook.name === 'kill' && symbol === 'bbd084a3fb4cb22c2db6cb094e49f725a34bca5e0542f8652f9e2c8c3690bd0b') {
    return reader.inspect(hook.fn, async remote => {
      const list = (await reader.bindings(remote)).get('list');
      try {
        await reader.session.post('Runtime.callFunctionOn', {objectId:list.objectId,
          functionDeclaration:'function(){ globalThis.__ashOfflineGarrisonRows = this; }'});
        const rows = globalThis.__ashOfflineGarrisonRows;
        if (!Array.isArray(rows)) throw new Error('Missing garrison registrations');
        return () => ({kind:'garrison_kill', rows:rows.map(it => ({
          owner:it.unit.id, gid:it.gid, payload:!!it.payload, count:it.cnt,
          threshold:Math.max(1, Number(it.bb.kill_count) || 1),effect:it.bbStr.garrison_type,
          bond:it.bbStr.bond_type,
          ...(battle.flags.layerGainsEnabled ? {grant:{gid:it.gid,bb:it.bb,strings:it.bbStr}} : {}),
          ...((scope)=>scope.mode==='grid'
            ? {mode:'grid',grid:scope.grid,exclude_self:scope.excludeSelf}
            : {mode:scope.mode})(garrisonScope(it))
        }))});
      } finally { delete globalThis.__ashOfflineGarrisonRows; }
    });
  }
  if(hook.name==='hit'&&symbol==='bfac086b8e224f0419b773bb6bf0366194501650521fb59d54d49d607b98dfc0')return reader.inspect(hook.fn,async remote=>{
    const bindings=await reader.bindings(remote);
    const prob=number(bindings,'prob');
    return {kind:'tremble_hit',prob,active_prob:param(await fields(reader,bindings.get('bb')),'prob',prob),
      penetration:number(bindings,'pen'),scale:number(bindings,'sc'),duration:number(bindings,'tr')};
  });
  if (hook.name==='hit' && symbol==='f03a0c8aaa0941ad6c8c90eb20f45aca7cc485b49a4ed19f2eba6e2d163b3936')
    return reader.inspect(hook.fn,async remote=>({kind:'sarkaz_ward',resistance:param(await fields(reader,(await reader.bindings(remote)).get('t1')),'damage_resistance',0.1)}));
  if (hook.name === 'deploy') {
    if (symbol === '28bed05e272f422194c6da1cfeedcef11cf7b5b442600efbf5b994f1a4f114b7') return {kind:'terrain_deploy'};
    if (newEnemyFilters.has(symbol)) {
      const spec={kind:'deploy_filter',filter:newEnemyFilters.get(symbol),descriptor:{symbol}};
      if(symbol==='ef9c3ab01b7437a67fd341c09a1856c5c8d591412d3b2504a7e4d307eb49a2b0' || symbol==='79cbfd170e997966f2421e4b3c80af47b8e524b49b94b4679a7b5c901da26fe8'){
        Object.assign(spec.descriptor,await reader.inspect(hook.fn,async f=>{
          const bb=await fields(reader,(await reader.bindings(f)).get('t0'));
          if(symbol.startsWith('ef9c'))return {threshold:param(bb,'cnt',2),atk:param(bb,'atk',0),high:param(bb,'kjera_t_1[high].atk',param(bb,'atk',0))};
          return {firstSnow:param(bb,'first_snow',0)};
        }));
      }
      if(symbol==='7c87376fc448e01fc21eab8c90b2a198388127fd0f62e32993e9c0a64c078c1d') {
        Object.assign(spec.descriptor,await reader.inspect(hook.fn,async f=>{
          const gift=(await reader.bindings(f)).get('gift');
          const vars=await reader.bindings(gift);
          return {sp:number(vars,'sp'),atk:number(vars,'atk')};
        }));
      }
      if(symbol==='86c181b1aa70346aa4fa20ba0dcc5cd1d16d27a7439fc5eac35ebbb2242b466e' ||
          symbol==='7cebe15c21a6deacdd0f0b576b5ab41d5272614c510164c2eccf851851486e53') {
        const solo=spec.filter==='board_piece';
        spec.descriptor.rows=await reader.inspect(hook.fn,async f=>{
          const vars=await reader.bindings(f);
          const obj=vars.get(solo?'byPid':'m');
          if(solo){
            const teams=await serialized(reader,obj,
              "function(){return Object.values(this).filter(s=>s.tiers.suntShip>=2).map(s=>[s.pid,Number(s.bb.suntShip.sp_ratio??1)])}");
            if(teams.length){
              spec.descriptor.sunt=Object.fromEntries(teams);
              spec.descriptor.golden=battle.allyUnits.filter(u=>u.def?.golden).map(u=>u.defId);
            }
          }
          const result=await reader.session.post('Runtime.callFunctionOn',{objectId:obj.objectId,returnByValue:true,
            functionDeclaration:solo?
             "function(){return Object.values(this).filter(s=>s.tiers.soloShip).flatMap(s=>[...s.members.soloShip].map(u=>({id:u.id,sp:Number(s.bb.soloShip.sp)||0})))}":
             "function(){return [...this].flatMap(([u,arr])=>arr.map(it=>({id:u.id,gid:it.gid,bb:it.bb,strings:it.bbStr})))}"});
          if(!Array.isArray(result.result.value))throw Error('Missing deployment registrations');
          return result.result.value;
        });
      }
      return spec;
    }
    const guarded = await ownerDeploy(reader,hook,symbol);
    if (guarded) return guarded;
  }
  if(hook.name==='kill' && ['ed72f07ab3855aedfdc1b7a9dace9cbe65d816e017116b194d4e21ca230e5e38','cd2fc8f9f1791d7ef5fa2b47c5d0ebeff20816ea73ff2e5eadd576babf081fed'].includes(symbol)){
    return reader.inspect(hook.fn,async f=>{
      const v=await reader.bindings(f);
      if(symbol.startsWith('ed72f07a')){
        const bb=await fields(reader,v.get('t0'));
        return {kind:'kill_talent',effect:'owner_stack',atk:param(bb,'atk',0),cap:Math.max(1,param(bb,'max_stack_cnt',15))};
      }
      return {kind:'kill_talent',effect:'skill_dp',skill:v.get('S1').value,extra:number(v,'extra')};
    });
  }
  if(hook.name==='heal' && ['0548fe1ca5873ec1644a147f980fdb5d9231eff83942c45e7e0d4d8d2a2de190','0337f6c05850b240381ae72f03c78b8a796c058b196f36b1a5e649aa14ba4545','9a1f8386f7127be7210c421256bbecb7bd926cd575d7f71a10bc6a60e79af51e'].includes(symbol)){
    return reader.inspect(hook.fn,async f=>{
      const v=await reader.bindings(f);
      if(symbol.startsWith('0548fe1c'))return {kind:'heal_talent',effect:'shield',scale:number(v,'sc'),boost:number(v,'boost'),duration:number(v,'sd')};
      if(symbol.startsWith('0337f6c0'))return {kind:'heal_talent',effect:'skill_boost',ratio:number(v,'hpRatio'),boost:number(v,'boost')};
      return {kind:'heal_talent',effect:'sp',amount:number(v,'sp')};
    });
  }
  if(hook.name==='elementHit' && symbol==='fe84403c6871a2d488d588737428beda041f9a3f1d5ab25fb2e414aba1550e69'){
    return reader.inspect(hook.fn,async f=>{
      const v=await reader.bindings(f),inner=v.get('fn');
      if(inner && createHash('sha256').update(inner.description.replaceAll('\r\n','\n')).digest('hex')==='da0d1e1715a41b51ce7992bd310e6cfcced2c51eed60577c047aff74abd4aedf'){
        return {kind:'blocking_element_scale',scale:number(await reader.bindings(inner),'epScale')};
      }
      return {kind:'unknown',symbol};
    });
  }
  if(hook.name==='damaged'){
    if(symbol==='b93b1ab420832396341e0b1d1248a0a8bde124f135074e168d2a756e62c0bcea')return reader.inspect(hook.fn,async f=>{
      const vars=await reader.bindings(f);
      return {kind:'after_hit',effect:{name:'defibrillate',...Object.fromEntries(['trig','trigB','healA','healB','durA','durB'].map(k=>[k,number(vars,k)]))}};
    });
    if(['d605088e8518b22d627ee24f117c69d14f4edad6e3cbbec92721e8eb6b68ab01','543a6d584918fd66366962e33ce1cd8d2de79d0bd1ca370d575078cded8cf620'].includes(symbol)){
      const yan=symbol.startsWith('d605088e'), bond=yan?'yanShip':'kazimierzShip';
      const {isCoreBond,bondRecord,isVersionData}=await import('../../third_party/stronghold-protocol/server/sim/content/support/index.js');
      return reader.inspect(hook.fn,async f=>{
        const v=await reader.bindings(f), bb=await serialized(reader,v.get('bb'),'function(){return {...this}}');
        const pid=v.get('pid')?.value;
        if(typeof pid!=='string')throw Error('Missing regulation rider player');
        return {kind:'after_hit',effect:{name:yan?'yan_rider':'kaz_rider',pid,bond,bb,core:isCoreBond(bond),version:isVersionData(),
          thresholds:bondRecord(bond)?.thresholds??[],noStack:!!(battle.data.regulationLayers&&battle.data.rawBond?.(bond)?.noStack),
          ...(yan?{members:await serialized(reader,v.get('set'),'function(){return [...this].map(u=>u.id)}')}:{} )}};
      });
    }
    if(symbol==='a39016c1caa016fece4eb88c501d5ef8a48423ce153ebdae0c30e3b5b9ac9f59')return reader.inspect(hook.fn,async f=>{
      const v=await reader.bindings(f);
      return {kind:'after_hit',effect:{name:'texas_drizzle',silence:number(v,'sil'),interval:number(v,'dotIv'),duration:number(v,'dotDur'),damage:number(v,'dot')}};
    });
    const simple=new Set(['13da8aed382a08014fd2eba60f5169e91c9070b6437c9884e8c4938a974bb30c']);
    if(simple.has(symbol))return {kind:'after_hit',effect:{name:'outgoing',symbol}};
    if(symbol==='551db0e192061068403302d4e96a1c0b7bd2d35064c4f01aca672fd4174c43a1')return reader.inspect(hook.fn,async fn=>{
      const v=await reader.bindings(fn);return {kind:'after_hit',effect:{name:'demetr_idle',idle:number(v,'idle')}};
    });
    if(symbol==='c9e905a35b03edcb3d2097de130b99872051288ce36873a5f52acd83ee21a329' || symbol==='a8bf867eab77eab0227b163fbfba47a638c3a12c938de895ec0bcb650570b71d')return reader.inspect(hook.fn,async fn=>{
      const v=await reader.bindings(fn);
      return {kind:'after_hit',effect: v.has('bonus')?{name:'vigil_bonus',scale:number(v,'bonus')}:
        {name:'wolf_bonus',scale:number(v,'s3Scale'),managed:!!(hook.owner.ownerUnit?.kit && hook.owner.ownerUnit.kit.generic!==true)}};
    });
    if(symbol==='f44976a3cc8b42455654a5c56491c4ba69344ec48a3c913c33c52eb5ac7001de')return reader.inspect(hook.fn,async f=>{
      const vars=await reader.bindings(f), sources=await serialized(reader,vars.get('st'),'function(){return [...this.dmgFns].map(([u,fs])=>[u.id,fs.map(f=>String(f))])}');
      return {kind:'after_hit',effect:{name:'bond_outgoing',sources:Object.fromEntries(sources.map(([u,fs])=>[u,fs.map(s=>createHash('sha256').update(s.replaceAll('\r\n','\n')).digest('hex'))]))}};
    });
    if(symbol==='6ffc1dfde255885076e3acd4ded941cc812bacc79d3e922fe066059cd33a633f')return reader.inspect(hook.fn,async f=>{
      const v=await reader.bindings(f);
      const players=await serialized(reader,v.get('byPid'),"function(){return Object.fromEntries(Object.entries(this).map(([pid,st])=>[pid,{tier:st.tiers.arcaneShip??0,members:[...(st.members.arcaneShip??[])].map(u=>u.id),bb:st.bb.arcaneShip??{},steady:st.tiers.steadShip??0}]))}");
      return {kind:'after_hit',effect:{name:'bond_damage',players}};
    });
  }
  if (hook.name === 'damaged' && damagedFilters.has(symbol)) return {kind:'damage_filter', filter:damagedFilters.get(symbol), symbol};
  if (symbol !== SCALE_MARKED) return {kind: 'unknown', symbol};
  return reader.inspect(hook.fn, async (remote) => {
    const table = (await reader.bindings(remote)).get('t0');
    const fields = (await reader.properties(table.objectId)).result;
    const raw = fields.find((p) => p.name === 'attack@trait_mul')?.value?.value;
    const factor = (typeof raw === 'number' || (typeof raw === 'string' && raw !== '')) &&
      Number.isFinite(Number(raw)) ? Number(raw) : 1.5;
    return {kind: 'scale_marked', key: `cetsyr:mote:${hook.owner.id}`, factor};
  });
}

export async function hitBondRule(reader,fn){
  const symbol=fingerprint(fn);
  if(symbol!=='63b236d97e152a07667ae06f06284167e11c8077c7317242ed9ead1653e0c0cd')return {symbol};
  return reader.inspect(fn,async remote=>{
    const scope=await reader.bindings(remote);
    return {symbol,pid:scope.get('pid').value,base:number(scope,'base'),ex:number(scope,'ex'),per:number(scope,'per')};
  });
}
