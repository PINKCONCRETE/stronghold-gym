import {guardedHit,lowerHit,damageCalculationRule} from './closure_rules.mjs';
// Offline-only oracle. Usage: node scripts/v7/capture_field.mjs DIRECTORY [FIELD [TICK [FIELD_SEED]]]
import assert from 'node:assert/strict';
import {createHash} from 'node:crypto';
import {execFileSync} from 'node:child_process';
import {readFileSync, mkdirSync, writeFileSync} from 'node:fs';
import {registerHooks} from 'node:module';
import {join} from 'node:path';
import {gunzipSync, gzipSync} from 'node:zlib';
import {lowerDeployBond} from './deploy_bond_rules.mjs';
import {lowerCoverage} from './coverage_rules.mjs';
import {ClosureReader, fingerprint, hookRule, isSkillAudience, timerRule, hitBondRule, scheduledLayerRule} from './closure_rules.mjs';

const opts=process.argv.slice(2);
const setupOption=opts.find(s=>s.startsWith('--register-prefix='));
const setupCount=setupOption?Number(setupOption.slice(18)):null;
if(setupOption)assert.ok(Number.isSafeInteger(setupCount)&&setupCount>0);
const domainOption=opts.find(s=>s.startsWith('--after-domain='));
const domain=domainOption?.slice(15);
if(domainOption)assert.ok(['bonds','garrisons','items','bands','choices'].includes(domain) && !setupOption);
const frameOption=opts.find(s=>s.startsWith('--frames='));
const frameCount=frameOption ? Number(frameOption.slice(9)) : 0;
assert.ok(Number.isSafeInteger(frameCount) && frameCount>=0);
const configOption = opts.find(s=>s.startsWith('--initial='));
const teamOption = opts.find(s=>s.startsWith('--boss-team='));
const bossOption = opts.find(s=>s.startsWith('--boss='));
const [dir, which = '57', tick = '1200', override] = opts.filter(s=>s!==domainOption && s!==setupOption && s!==frameOption && s!==configOption && s!==bossOption && s!==teamOption);
if (!dir) throw new Error('Missing output directory');
const protocol = 'third_party/stronghold-protocol';
const revision = 'f25db97670dc3562e12d36600449f99dc8d8e020';
assert.equal(execFileSync('git', ['-C', protocol, 'rev-parse', 'HEAD'], {encoding:'utf8'}).trim(), revision);
execFileSync('git', ['-C', protocol, 'diff', '--exit-code', 'HEAD', '--', 'server', 'shared', 'data']);
const archive = JSON.parse(gunzipSync(readFileSync('research/v6/raw/r13-fields.json.gz')));
const row = archive[Number(which)];
// Buff sequence is process-global and expired buffs may have consumed the last sequence.
const loader = registerHooks({load(url, context, next) {
  const result = next(url, context);
  if(url.endsWith('/sim/content/enemies/regulation.js')){
    const src=Buffer.from(result.source).toString();
    const call='b.after(delay, spawn, { holdsBattle: true });';
    assert.equal(src.split(call).length,2);
    return {...result,source:src.replace(call,
      "Object.defineProperty(b.after(delay, spawn, { holdsBattle: true }),Symbol.for('ash.offline.replacement'),{value:{kind:'death_replacement',parent:e.id,key,count,pos,route}});")};
  }
  if (url.endsWith('/kits/ops/op-logos.js')) {
    return {...result,source:Buffer.from(result.source).toString()+
      '\nexport const offlineShotSlow=p=>{const s=SLOWED.get(p);return s?{logosSlow:{orig:s.orig,by:[...s.by]}}:{}};\n'};
  }
  if(domainOption && url.endsWith('/sim/content/index.js')){
    const src=Buffer.from(result.source).toString(),k='try { mod.install(battle); } catch';
    assert.equal(src.split(k).length,2);
    return {...result,source:src.replace(k,'try { mod.install(battle); if(name==='+JSON.stringify(domain)+')return; } catch')};
  }
  if(setupOption && url.endsWith('/sim/Battle.js')) {
    const source=Buffer.from(result.source).toString(),marker='    if (this.contentFault) {';
    assert.equal(source.split(marker).length,2);
    return {...result,source:source.replace(marker,'    return;'+marker)};
  }
  if(setupOption && url.endsWith('/sim/content/index.js')) {
    const source=Buffer.from(result.source).toString();
    const marker='try { battle._setupUnit(u); } catch (e) {';
    assert.equal(source.split(marker).length,2);
    return {...result, source:source.replace(marker,'try { battle._setupUnit(u); if(battle.allyUnits.indexOf(u)+1==='+setupCount+')return; } catch (e) {')};
  }

  if (url.endsWith('/ops/chess_char_1_19-wildmn.js')) {
    const source=Buffer.from(result.source).toString(), marker='let deploys = 0;';
    assert.equal(source.split(marker).length,2);
    return {...result,source:source.replace(marker,marker+
      " Object.defineProperty(unit,Symbol.for('ash.offline.wildmn'),{get:()=>deploys});")};
  }
  if(url.endsWith('/ops/chess_char_3_19-vigil.js')){
    const src=Buffer.from(result.source).toString(),from="battle.every(0.1, () => {\n        const w = wolfOf(unit);";
    const normalized=src.replaceAll('\r\n','\n');
    assert.equal(normalized.split(from).length,2);
    const start=normalized.indexOf(from),tail="}, { owner: unit, immediate: true });",end=normalized.indexOf(tail,start)+tail.length;
    assert.ok(end>start);
    return {...result,source:normalized.slice(0,start)+"const packTimer="+normalized.slice(start,end)+
      " Object.defineProperty(packTimer.fn,Symbol.for('ash.offline.members'),{get:()=>[...cur].map(u=>u.id)});"+normalized.slice(end)};
  }
  if (url.endsWith('/ops/op-demetr.js')) {
    const source=Buffer.from(result.source).toString();
    const start="battle.every(1, (b, sc) => {", end="if (++n >= cnt) sc.cancel();";
    assert.equal(source.split(start).length,2);
    const from=source.indexOf(start), finish=source.indexOf("}, { owner: unit });",source.indexOf(end,from));
    assert.ok(finish>from);
    const until=finish+"}, { owner: unit })".length;
    return {...result,source:source.slice(0,from)+"Object.defineProperty("+source.slice(from,until)+
      ",Symbol.for('ash.offline.street'),{get:()=>({kind:'street_dodge',deploy_seq:seq,key:STREET_KEY,prob:p,dec,steps:n,limit:cnt})})"+source.slice(until)};
  }
  if (url.endsWith('/ops/chess_char_6_01-lemuen.js')) {
    let source=Buffer.from(result.source).toString();
    for (const [call, descriptor] of [
      ["battle.after(LEMUEN_SHELL_FLIGHT, () => blast(battle, unit, atk, x, y), { owner: unit })",
       "{kind:'lem_shell',power:atk,x,y}"],
      ["battle.after(LEMUEN_SHELL_INTERVAL, () => fire(i + 1), { owner: unit })",
       "{kind:'lem_fire',power:atk,deploy_seq:seq,next:i+1,locks}"],
    ]) {
      assert.equal(source.split(call).length,2);
      source=source.replace(call,"Object.defineProperty("+call+",Symbol.for('ash.offline.shell'),{value:"+descriptor+"})");
    }
    // Read the WeakMap against the complete entity roster, including retired enemies.
    return {...result, source:source+`
export function offlineWanted(b) {
  const W=bstate(b).wanted;
  return W ? {owners:[...W.lemuens].map(u=>u.id),sources:[...W.sources].map(([u,s])=>({
    owner:u.id, elapsed:b.units.filter(e=>s.time.has(e)).map(e=>[e.id,s.time.get(e)]), marks:[...s.marks].map(e=>e.id)
  }))} : null;
}`};
  }
  if (url.endsWith('/sim/content/bosses.js')) {
    const source = Buffer.from(result.source).toString();
    const marker = '  const P = { low: false, acc: Infinity, heldUntil: 0 };';
    assert.equal(source.split(marker).length, 2);
    const gun='const P = { last: null, n: 0, charge: null };';
    const pipe='const P = { acc: 0, atk: Infinity, heldUntil: 0 };';
    assert.equal(source.split(pipe).length,2);
    const mirror='b.after(Math.max(0, (s.time ?? 0) - b.time), () => {';
    const tail='if (u) u.mem.mirror = true;';
    for(const part of [gun,mirror,tail])assert.equal(source.split(part).length,2);
    return {...result,source:source.replace(marker,marker+" Object.defineProperty(e,Symbol.for('ash.offline.deer'),{value:P});")
      .replace(pipe,pipe+" Object.defineProperty(e,Symbol.for('ash.offline.pipe'),{value:P});")
      .replace(gun,gun+" Object.defineProperty(e,Symbol.for('ash.offline.gun'),{value:P});")
      .replace(mirror,'const mirrorTimer='+mirror)
      .replace(/(if \(u\) u\.mem\.mirror = true;\s*}\);)/,"$1 Object.defineProperty(mirrorTimer,Symbol.for('ash.offline.mirror'),{value:{kind:'boss_mirror',source:e.id,key,route:tpl.extraRoutes?.[s.routeIndex]?normalizeRoute(tpl.extraRoutes[s.routeIndex]):null}});")
      +"\nexport const offlineMirrors=b=>[...stOf(b).mirrored];\n"};

  }
  if(url.endsWith('/sim/content/garrisons/regulation.js')) return {...result,source:Buffer.from(result.source).toString()+"\nexport const offlineStackSpec=it=>({mode:scopeMode(it),grid:GRIDS[it.bbStr.range_id]??[],excludeSelf:gridExcludesSelf(it)});\n"};
  if (url.endsWith('/sim/content/tokens.js')) return {...result,source:Buffer.from(result.source).toString()+'\nexport const offlineTokenQuota=u=>({fromTokens:!!u.kit?.fromTokens,uncapped:SKILL_SUMMON_UNCAPPED.has(u.defId),limit:Number.isFinite(deployLimitOf(u))?deployLimitOf(u):null});\nexport const offlineLastOp=b=>Object.fromEntries([...stateOf(b).lastOp].map(([pid,u])=>[pid,u.id]));\n'};
  if (url.endsWith('/content/items/battle.js')) return {...result,source:Buffer.from(result.source).toString()+
    '\nexport const offlineItemField=b=>runtime(b).field;\n'};
  if(url.endsWith('/server/sim/projectiles.js')) return {...result,source:Buffer.from(result.source).toString()+'\nexport const offlineProjectileSeq=()=>seq;\n'};
  if (url.endsWith('/sim/battle/status.js')) {
    const source=Buffer.from(result.source).toString(), marker='    const buff = makeBuff(b);';
    assert.equal(source.split(marker).length,2);
    return {...result,source:source.replace(marker,marker+" if(buff.key==='boss:surge') Object.defineProperty(buff,Symbol.for('ash.surge.caster'),{value:this[Symbol.for('ash.cast.owner')]});")};
  }
  if (url.endsWith('/content/enemies.js')) {
    const source=Buffer.from(result.source).toString(), marker='  safe(b, e, () => a.fire(b, e, a));';
    assert.equal(source.split(marker).length,2);
    return {...result,source:source.replace(marker,"  const old=b[Symbol.for('ash.cast.owner')]; b[Symbol.for('ash.cast.owner')]=e; try {"+marker+" } finally { b[Symbol.for('ash.cast.owner')]=old; }")+
      '\nexport const offlineChalices = b => stOf(b).chalices ?? 0; export const offlineDeathWatch=b=>[...stOf(b).deathWatch].map(u=>u.id); export const offlineLpLoss=b=>stOf(b).lpLoss??0;\n'};
  }
  if(url.endsWith('/content/bonds/regulation.js')){
    const s=Buffer.from(result.source).toString(),marker='const until = new WeakMap();';
    assert.equal(s.split(marker).length,2);
    // Both after(0) riders capture the recipient and snapshotted ATK; keep this private timer state observable.
    const deferredRiders = source => {
      for (const [guard, owner, ty] of [['arcaneRiderDefers','src','arts'],['kazimierzRiderDefers','u','true']]) {
        const scheduled = `if (${guard}(dmg)) battle.after(0, deal, { owner: ${owner} });`;
        assert.equal(source.split(scheduled).length, 2);
        source = source.replace(scheduled, `if (${guard}(dmg)) Object.defineProperty(battle.after(0, deal, { owner: ${owner} }),Symbol.for('ash.offline.rider'),{value:{kind:'deferred_rider',target:t.id,damage:'${ty}',amount}});`);
      }
      return source;
    };
    const sand="  battle.on('tick', () => { if (sand.size) scan(); });";
    assert.equal(s.split(sand).length,2);
    const arm='    battle.after(1, loop2);';
    assert.equal(s.split('\n'+arm+'\n').length,2);
    const sandPulse = `    const timer=battle.after(1,loop2);
    st[Symbol.for('ash.offline.sand.generation')]=timer.seq;
    Object.defineProperty(loop2,Symbol.for('ash.offline.sand.pulse'), {get:()=>({
      kind:'sand_aura_pulse',player:pid,victim:e.id,generation:timer.seq,members:members.map(m=>m.id),
      base:num(tile[mag2Key+'.magic_damage_base']),per:num(tile[mag2Key+'.magic_damage_per_stack']),
      cap:tile[mag2Key+'.magic_damage_max']??null})});`;

    return {...result,source:deferredRiders(s).replace('\n'+arm+'\n','\n'+sandPulse+'\n').replace(marker,marker+" (battle[Symbol.for('ash.offline.kazWindow')]??=new Map()).set(pid,until);")
      .replace(sand,"  (battle[Symbol.for('ash.offline.sand')]??=new Map()).set(pid,{sand,tracked});"+sand)
      + "\nexport const offlineArcaneMembers=b=>b.players.filter(p=>reached(b,p.playerId,'arcaneShip',bondBb('arcaneShip',K.arcane).power_bond_char_cnt)).flatMap(p=>S.bondMembers(b,p.playerId,'arcaneShip').map(u=>u.id));\n"};
  }
  if (url.endsWith('/content/bonds/core.js')) {
    const s=Buffer.from(result.source).toString(), marker='const st = { deploys: 0 };';
    assert.equal(s.split(marker).length,2);
    const sira='const st = { n: 0 };';
    assert.equal(s.split(sira).length,2);
    return {...result,source:s.replace(sira,sira+" (battle[Symbol.for('ash.offline.siracusa')]??=new Map()).set(pid,{st,c,end,bb});")
      .replace(marker,marker+" (battle[Symbol.for('ash.offline.kazimierz')]??=new Map()).set(pid,st);")+
      '\nexport const offlineHitBonds = b => [...core(b).hitFns].map(([u,fs])=>[u.id,fs]);\n'};
  }
  if(url.endsWith('/kits/ops/chess_char_5_19-mlynar.js')){
    const s=Buffer.from(result.source).toString(), mark='      const hit = new Set();';
    assert.equal(s.split(mark).length,2);
    return {...result,source:s.replace(mark,mark+" (battle[Symbol.for('ash.offline.mlynarHits')]??=new Map()).set(unit.id,hit);")};
  }
  if (url.endsWith('/kits/ops/chess_char_6_02-sbell2.js')) {
    const needle='      const lay = () => {';
    const source=Buffer.from(result.source).toString();assert.equal(source.split(needle).length,2);
    return {...result,source:source.replace(needle,"      Object.defineProperty(unit, Symbol.for('ash.offline.snow'), {configurable:true,get:()=>({acc,dotAcc,ivN,ivS,slow,scale,maxL,iceId,snow:[...snow],last:battle.units.filter(e=>last.has(e)).map(e=>[e.id,last.get(e)])})});\n"+needle)};
  }
  if (url.endsWith('/server/sim/battle/lifecycle.js') || url.endsWith('/server/sim/battle/hooks.js')) {
    let source=Buffer.from(result.source).toString();
    const markers=url.endsWith('/hooks.js') ? [
      ["if (h.once) this.off(h);","if (name === 'tick') this._v7Hook?.(i);"],
      ["this._frameOwner[d] = h.owner;", "if(name==='bondLayersChanged')this._v7LayerHook?.(h);this._v7Registration?.(name,h,ctx,i,'before');"],
      ["try { h.fn(ctx, this); } catch (e) { this._handlerError(`hook:${name}`, h.owner, e); }", "this._v7Registration?.(name,h,ctx,i,'after');"],
    ] : [
      ["if (u.skill) u.skill.tick(dt);","this._v7Ally?.('allySkill',u);"],
      ["if (u.alive && u.kind !== 'device') updateAlly(this, u, dt);","this._v7Ally?.('allyEnd',u);"],
    ];
    for (const [needle,extra] of markers) {
      assert.equal(source.split(needle).length,2);
      source=source.replace(needle,needle+'\n'+extra);
    }
    if (url.endsWith('/hooks.js')) source += '\nexport const offlineSchedSeq=()=>schedSeq;\n';
    return {...result,source};
  }
  if (url.endsWith('/server/sim/ai.js')) {
    let source = Buffer.from(result.source).toString();
    const impact='(c) => resolveHit(b, u, prof, c.target, info, c.x, c.y)';
    assert.equal(source.split(impact).length,2);
    source=source.replace(impact,`Object.assign(${impact},{[Symbol.for('ash.offline.impact')]:{prof,info}})`);
    for (const [needle, point] of [
      ['export function updateEnemy(b, e, dt) {','enemyBegin'],
      ['if (e.atkCd > 0 && !stunned && !e.hidden) e.atkCd = attackCountdown(e.atkCd, dt);','enemyCooldown'],
      ['const winding = !e.hidden && !stunned && !unbalanced && enemyAttack(b, e, prevCd);','enemyAttack'],
    ]) {
      assert.equal(source.split(needle).length, 2);
      source = source.replace(needle, needle + "\n  b._v7Trace?.('" + point + "',e);");
    }
    return {...result,source};
  }
  if (url.endsWith('/sim/content/devices.js')) {
    const source=Buffer.from(result.source).toString();
    const call="duration: () => base + per * layers()";
    const marker="  const firstDelay = Math.max(0, num(first, iv));";
    assert.equal(source.split(call).length,2);
    assert.equal(source.split(marker).length,2);
    const annotated=source.replace(call, "duration:Object.assign(()=>base+per*layers(),{[Symbol.for('ash.wind.formula')]:{base,per,bond:bondId}})")
      .replace(marker,`Object.defineProperty(gust,Symbol.for('ash.wind.rule'),{get:()=>{
        const f=duration?.[Symbol.for('ash.wind.formula')];
        if(!f && !Number.isFinite(duration)) return null;
        return {kind:'cold_wind',player:playerId,owner_only:ownerOnly,base:f?.base??duration,per:f?.per??0,
          bond:f?.bond??null,temporary:f?battle.tempLayers(playerId,f.bond):0,no_stack:!!(f && battle.data.regulationLayers && battle.data.rawBond?.(f.bond)?.noStack),
          center:[(battle.rect.c0+battle.rect.c1)/2,(battle.rect.r0+battle.rect.r1)/2],cancelled:handle.cancelled,gusts:handle.gusts};
      }});\n`+marker);
    const afterWind="    handle.timer = battle.every(iv, gust);\n  });";
    assert.equal(annotated.split(afterWind).length,2);
    const first=annotated.replace(afterWind,afterWind+"\n  Object.defineProperty(handle.timer.fn,Symbol.for('ash.wind.rule'),{get:()=>{const rule=gust[Symbol.for('ash.wind.rule')]; return rule?{...rule,first_period:iv}:null;}});");
    return {...result,source:first +
      '\nexport const offlineTerrain = b => {const s=STATE.get(b); return s ? {codes:s.hasTerrain ? Array.from(s.terrain) : [],flow:s.flow.size>0,cells:Object.fromEntries([...s.flow].map(([k,f])=>[k,{dir:f.dir,fx:f.fx,fy:f.fy,bb:f.bb}])),turrets:s.turrets.size,platformOn:[...s.platformOn],platformOff:[...s.platformOff]} : null};\n'};
  }
  if (url.endsWith('/kits/shared/tier3.js')) {
    const marker = '  update.clear =';
    const source = Buffer.from(result.source).toString();
    assert.equal(source.split(marker).length, 2);
    return {...result, source:source.replace(marker,
      "  Object.defineProperty(update, Symbol.for('ash.offline.members'), {get: () => [...cur].map(u => u.id)});\n" + marker)};
  }
  if (!url.endsWith('/server/sim/buffs.js')) return result;
  return {...result, source: Buffer.from(result.source).toString() + '\nexport const offlineBuffSeq = () => buffSeq;\n'};
}});
const {getVersionData, setData} = await import('../../third_party/stronghold-protocol/server/data.js');
const {rememberOfficialBounds} = await import('../../third_party/stronghold-protocol/shared/plugins/officialBounds.js');
const data = getVersionData('act3autochess@V3_1_1', {log:{}});
setData(data);
rememberOfficialBounds(data);
const {unitInfo} = await import('../../third_party/stronghold-protocol/server/sim/snapshot.js');
const {Battle} = await import('../../third_party/stronghold-protocol/server/sim/Battle.js');
const {effectiveProfile,compileRoute} = await import('../../third_party/stronghold-protocol/server/sim/ai.js');
const {DataSource, normalizeRoute, normalizeToken} = await import('../../third_party/stronghold-protocol/server/sim/simdata.js');
const {lethaniaSummon} = await import('../../third_party/stronghold-protocol/server/sim/content/bonds/lethania.js');
const {offlineWanted} = await import('../../third_party/stronghold-protocol/server/sim/content/kits/ops/chess_char_6_01-lemuen.js');
const {BARD_REGEN_DUR, resolveProfile} = await import('../../third_party/stronghold-protocol/server/sim/professions.js');
const {SNAPSHOT_EVERY} = await import('../../third_party/stronghold-protocol/server/sim/constants.js');
const {offlineBuffSeq} = await import('../../third_party/stronghold-protocol/server/sim/buffs.js');
const {offlineSchedSeq}=await import('../../third_party/stronghold-protocol/server/sim/battle/hooks.js');
const {offlineProjectileSeq}=await import('../../third_party/stronghold-protocol/server/sim/projectiles.js');
const {offlineTerrain} = await import('../../third_party/stronghold-protocol/server/sim/content/devices.js');
const {offlineArcaneMembers}=await import('../../third_party/stronghold-protocol/server/sim/content/bonds/regulation.js');
const {offlineHitBonds} = await import('../../third_party/stronghold-protocol/server/sim/content/bonds/core.js');
const {offlineLastOp,offlineTokenQuota}=await import('../../third_party/stronghold-protocol/server/sim/content/tokens.js');
const {offlineItemField} = await import('../../third_party/stronghold-protocol/server/sim/content/items/battle.js');
const {KITS,offlineChalices,offlineDeathWatch,offlineLpLoss} = await import('../../third_party/stronghold-protocol/server/sim/content/enemies.js');
const {REGULATION_KITS} = await import('../../third_party/stronghold-protocol/server/sim/content/enemies/regulation.js');
const {DEATH_SPAWN,splitRegistrations}=await import('./split_enemy_rules.mjs');
const split=await splitRegistrations(KITS,REGULATION_KITS);
const {BOSS_KITS,templateOf,offlineMirrors} = await import('../../third_party/stronghold-protocol/server/sim/content/bosses.js');
const {offlineShotSlow} = await import('../../third_party/stronghold-protocol/server/sim/content/kits/ops/op-logos.js');
const {REGULATION_BOSS_KITS} = await import('../../third_party/stronghold-protocol/server/sim/content/regulation-bosses.js');
const {offlineStackSpec}=await import('../../third_party/stronghold-protocol/server/sim/content/garrisons/regulation.js');
const {amedicVariants,AMEDIC_BAND}=await import('../../third_party/stronghold-protocol/server/sim/content/bands/battle.js');
const {bondRecord,buffParams,unitBonds,battleStore,bandRecord,matchBands,isElite}=await import('../../third_party/stronghold-protocol/server/sim/content/support/index.js');
loader.deregister();

// A separate field configuration can exercise another roster and loadout under the frozen rules.
const initialFile = configOption?.slice(10);
const initial = initialFile ? JSON.parse(initialFile.endsWith('.gz')
  ? gunzipSync(readFileSync(initialFile)) : readFileSync(initialFile,'utf8')) : row.initial;
const archivedTrajectory = override === undefined && !configOption;
let options = {...initial, data:new DataSource(data, null), logger:{}};
let bossField, bossGroup;
if (bossOption) {
  assert.ok(!initialFile && override === undefined);
  const [file, groupIndex, fieldIndex] = bossOption.slice(7).split(',');
  const groups = JSON.parse(gunzipSync(readFileSync(file)), (_,v) =>
    v && typeof v === 'object' && '$number' in v ? Number(v.$number) : v);
  const group = bossGroup = groups[Number(groupIndex)];
  if (fieldIndex === 'all') {
    assert.equal(Number(tick),0,'A coupled trajectory starts before the first field step');
    const {captureBossGroup} = await import('./capture_boss_group.mjs');
    mkdirSync(dir,{recursive:true});
    await captureBossGroup({group, data, source:options.data, Battle, createFieldExporter, dir,
      frames:frameCount, team:teamOption?.slice('--boss-team='.length), revision});
    process.exit(0);
  }
  assert.ok(Number(tick) === 0 || group.fields.length === 1, 'Later shared-pool frames require every participating field');
  assert.ok(group.fields.length === 1 || frameCount <= 1, "Coupled fields need synchronized stepping");
  bossField = group.fields[Number(fieldIndex)];
  const {SharedBossPool} = await import('../../third_party/stronghold-protocol/server/match/finalAssault.js');
  const sharedBoss = new SharedBossPool(group.maxHp);
  sharedBoss.hp = bossField.firstStep.before;
  sharedBoss.byPlayer = new Map(bossField.firstStep.sharesBefore);
  options = {...bossField.initial, data:options.data, logger:{}, sharedBoss};
}
if (override !== undefined) {
  assert.ok(/^\d+$/.test(override) && Number(override) <= 0xffffffff);
  options.seed = Number(override);
}
const b = new Battle(options);
const bossOrder = bossGroup?.fields.length === 1 ? createHash('sha256') : null;
if (bossOrder) {
  const step = b.step;
  b.step = function(...args) {
    const before = this.sharedBoss.hp, tick = this.tickCount;
    const result = step.apply(this,args);
    if (this.tickCount !== tick) bossOrder.update(JSON.stringify([this.fieldId,tick,this.rng.state(),before,this.sharedBoss.hp])+'\n');
    return result;
  };
}
// The frozen Match archive carries the four inputs from the first real
// FieldRunner sweep. Rebuild the independent one-field LP clock after b.step(),
// including all leak rows and ability LP loss before the overtime check.
let matchClock;
if (bossOrder && bossGroup.config && Number(tick) === 0) {
  const {GameData} = await import('../../third_party/stronghold-protocol/server/match/gamedata.js');
  const gd = new GameData(data,options.modeId);
  const cfg = bossGroup.config;
  assert.equal(gd.combatTimeScale,cfg.combatTimeScale);
  assert.equal(gd.bossOvertimeDrainReal,cfg.overtimeDrainPerSec);
  matchClock = {changes:[], lp:cfg.teamLp, afterStep() {
    let leak = 0;
    for (const p of Object.values(b._perPlayer)) {
      for (const e of p.leaked) leak += Number.isFinite(e.lpr) && e.lpr >= 0 ? e.lpr : 1;
    }
    const due = gd.bossOvertimeDue(b.time,cfg.overtimeAfterReal);
    const lp = Math.max(0,cfg.teamLp - leak - offlineLpLoss(b) - due);
    if (lp !== this.lp) this.changes.push([b.tickCount,lp]);
    this.lp = lp;
    if (lp <= 0 && b.sharedBoss.hp > 0) b.forceEnd('forced');
  }};
}
if (bossField) assert.equal(b.rng.state(),bossField.initialFieldRng);
else if (archivedTrajectory) assert.equal(b.rng.state(), row.initialFieldRng);
let entityPeak = null, summonPeak = null;
function drain() {
  const entities = b.units.length;
  const summons = b.allyUnits.filter(u => u.alive && u.kind === 'token').length;
  if (!entityPeak || entities > entityPeak.entities) entityPeak = {tick:b.tickCount, entities, summons};
  if (!summonPeak || summons > summonPeak.summons) summonPeak = {tick:b.tickCount, entities, summons};
  if (b.tickCount % SNAPSHOT_EVERY === 0 || b.finished) b.drainEvents();
}
assert.ok(Number.isSafeInteger(+tick) && +tick >= 0);
while (b.tickCount < +tick && !b.finished) { b.step(); drain(); }
assert.ok(!b.finished && b.tickCount === +tick, 'Requested checkpoint must precede a live tick');
mkdirSync(dir, {recursive:true});
if (initialFile) writeFileSync(join(dir,'initial.json.gz'),gzipSync(JSON.stringify(initial)));
async function createFieldExporter(b, bossField, externalHooks = new Set()) {
const originals = new Map();
const reader = new ClosureReader();
const rules = new WeakMap();
const symbols = new WeakMap();
const hitBondRules=new WeakMap();
const skillStarts=new WeakMap();
let swiftSkillEnd;
const openingLists={};
function symbol(fn) {
  if (!symbols.has(fn)) symbols.set(fn, fingerprint(fn));
  return symbols.get(fn);
}
try {
  if(!b.started)for(const h of b._hooks.battleStart??[]){
    const sig=symbol(h.fn);
    if(!['4509cae54301dcd55e6f8c86e0f4e8c0838526888348c51e1745720bcebb7fa7','0f080c0fb70b873ad7c4fbd5ae9a48f530f49e9d317f7251deb5a07a026a7bf5'].includes(sig))continue;
    openingLists[sig]=await reader.inspect(h.fn,async f=>{
      const list=(await reader.bindings(f)).get('list');
      const result=await reader.session.post('Runtime.callFunctionOn',{objectId:list.objectId,returnByValue:true,functionDeclaration:"function(){return this.map(x=>[x.unit.id,x.gid])}"});
      return result.result.value;
    });
  }
  for (const u of b.units) {
    const fn=u.skill?.spec?.onStart;
    if(fn && symbol(fn)==='c94d016276111751b25400bfc26bd0afde8d6abc82fc8902ce6f74d153711362'){
      const params=await reader.inspect(fn,async remote=>{
        const vars=await reader.bindings(remote);
        const numbers=Object.fromEntries(['shots','s1','s2'].map(k=>[k,vars.get(k)?.value]));
        assert.ok(Number.isSafeInteger(numbers.shots) && numbers.shots>=1 && Number.isFinite(numbers.s1) && Number.isFinite(numbers.s2));
        return numbers;
      });
      const talent=b._hooks.skillStart.find(h=>h.owner===u && symbol(h.fn)==='6c2266b41a1a1f937a1c6fd53e0b05f5e87c3e9e4ba327c991885c7dad2526ee');
      if(talent) params.talent=await reader.inspect(talent.fn,async remote=>{
        const t0=(await reader.bindings(remote)).get('t0');
        const data=await reader.session.post('Runtime.callFunctionOn',{objectId:t0.objectId,returnByValue:true,functionDeclaration:'function(){return {atk:this.atk_scale??1,cold:this.cold??3}}'});
        return data.result.value;
      });
      skillStarts.set(fn,params);
    }
    if(fn && symbol(fn)==='e746b687f80c0f3d4a27b8c9f487ff225b8ab68fd73e26ae95e3d849980150ab'){
      skillStarts.set(fn,await reader.inspect(fn,async remote=>{
        const vars=await reader.bindings(remote);
        const slashes=vars.get('slashes').value,iv=vars.get('iv').value;
        assert.ok(Number.isSafeInteger(slashes) && slashes>=1 && Number.isFinite(iv) && iv>0);
        return {slashes,iv};
      }));
    }
    if (!fn || symbol(fn)!=='6bf92ec8e717448dc87deb4ce5a998ab80264fea13c9fef7122eac4afe971d05') continue;
    skillStarts.set(fn,await reader.inspect(fn,async remote=>{
      const vars=await reader.bindings(remote);
      const read=k=>vars.get(k)?.value;
      const n=read('n'), restart=read('restart'), announce=read('announce');
      assert.ok(Number.isSafeInteger(n) && n>=1 && typeof restart==='boolean' && typeof announce==='boolean');
      return {n,restart,announce};
    }));
  }
  for (const h of b._hooks.skillStart??[]) {
    if (symbol(h.fn)!=='e6a7433decc03f9979fba28ae432c85cac75c54e34bfd0a00863d0bd0f49ea60') continue;
    rules.set(h,await reader.inspect(h.fn,async remote=>{
      const vars=await reader.bindings(remote);
      const iv=vars.get('iv')?.value,add=vars.get('add')?.value,other=vars.get('exAdd')?.value;
      assert.ok([iv,add,other].every(Number.isFinite));
      return {kind:'ammo_talent',delay:iv,add,other};
    }));
  }
  for (const h of b._hooks.battleStart??[]) if(symbol(h.fn)==='85359b821f3c6d69f9d6a4c9d196f8881ba3c804fac16aafc59d99343357c7f3'){
    rules.set(h,await reader.inspect(h.fn,async fn=>{
      const vars=await reader.bindings(fn);
      const pid=await reader.session.post('Runtime.callFunctionOn',{objectId:vars.get('ps').objectId,returnByValue:true,functionDeclaration:'function(){return this.playerId}'});
      return {kind:'elite_command',player:pid.result.value,key:'band:'+vars.get('bandId').value,atk:vars.get('a').value,hp:vars.get('h').value};
    }));
  }
  for(const [event,sig,kind] of [
    ['death','57266392906cb787c7e9ea433f9489b00ca2cc1e1f954a75015dbf63a8c3d032','indom_death'],
    ['dollSwap','5fc906f62e456edd6e1892904908f3986fb7a7d879362724108f05f0408bf199','indom_swap'],
  ]) for(const h of b._hooks[event]??[]) if(symbol(h.fn)===sig){
    const bb=buffParams(bondRecord('indomShip'),'env_gbuff_new');
    const seats=b.players.flatMap(p=>{
      const state=p.bonds?.indomShip;
      if(!state?.active)return [];
      const ops=b.allyUnits.filter(u=>u.kind==='op' && u.ownerId===p.playerId);
      return [{pid:p.playerId,ops:ops.map(u=>u.id),ground:ops.filter(u=>u.def?.position==='MELEE').map(u=>u.id),
        tier:Math.max(1,state.tier||1),base:bb.base_prob??0,per:bb.prob_per_stack??0,sp:bb.sp??0,temporary:p.input?.tempLayers?.indomShip??0}];
    });
    rules.set(h,{kind,seats});
  }
  for (const h of b._hooks.battleStart??[]) if(symbol(h.fn)==='92c5fab12758e5f8b0fe339acf97d493ef274b2b37c192ebfedaadc91c2a16c1'){
    const variants=amedicVariants();
    const holders=b.players.filter(p=>matchBands(b,p.playerId).includes(AMEDIC_BAND)).map(p=>{
      const a=b.mapTile(p,9,2)[1],c=b.mapTile(p,9,10)[1];
      return {pid:p.playerId,columns:[Math.min(a,c),Math.max(a,c)],
        variants:bandRecord(p.bandId)?.effectRef===AMEDIC_BAND?amedicVariants(p.bandId):variants};
    });
    const keys=new Set(holders.flatMap(p=>p.variants.flatMap(v=>v.chars)));
    const defs=Object.fromEntries([...keys].map(key=>{
      const d=b.data.getToken(key);
      return [key,{skill:d.skill,profile:abilityData(resolveProfile(d,{})),talents:d.talents,immune:[...(d.immune??[])],tags:d.tags??[]}];
    }));
    const slots=(b.stage?.raw?.mapChars??b.stage?.mapChars??[]).filter(m=>keys.has(m.key) && Array.isArray(m.pos))
      .map(m=>({key:m.key,pos:m.pos,dir:m.dir??'RIGHT',multi_only:/multi_only/.test(String(m.alias))}));
    rules.set(h,{kind:'map_medics',holders,slots,defs,elites:b.allyUnits.filter(isElite).map(u=>u.id)});
  }
  const swift=b._hooks.skillEnd?.find(h=>symbol(h.fn)==='69bf1d63039ac8fa9c3109cdf28022aa5e6d61a1c4e8591b22e26b98974248af');
  if(swift) swiftSkillEnd=await reader.inspect(swift.fn,async remote=>{
    const byPid=(await reader.bindings(remote)).get('byPid');
    const data=await reader.session.post('Runtime.callFunctionOn',{objectId:byPid.objectId,returnByValue:true,functionDeclaration:"function(){return Object.fromEntries(Object.entries(this).filter(([,st])=>st.tiers.swiftShip).map(([pid,st])=>[pid,{bb:st.bb.swiftShip,members:[...st.members.swiftShip].map(u=>u.id)}]))}"});
    return data.result.value;
  });
  if(b._hooks.hit?.some(h=>symbol(h.fn)==='13306eaaf8600dace294401db5c228f0b6add5a0d658462d324b982e33c1d905')){
    for(const [,fs] of offlineHitBonds(b))for(const f of fs)hitBondRules.set(f,await hitBondRule(reader,f));
  }
  for(const h of b._hooks.damaged??[])if(symbol(h.fn)==='43b97b913c6ed9acf04b9fb0ca250b63c422b76ac9874e2251a452b2ceb1bd55'){
    const record=bondRecord('arcaneShip'),params=buffParams(record,'act3autochess_bond_eff_arcane_power[enemy]');
    h[Symbol.for('ash.arcane.rule')]={kind:'after_hit',effect:{name:'arcane_res',thresholds:record.thresholds,bb:params,noStack:!!(b.data.regulationLayers&&b.data.rawBond?.('arcaneShip')?.noStack)}};
  }
  for(const h of b._hooks.damageCalculate??[])rules.set(h,await damageCalculationRule(reader,h));
  for (const [event,on] of [["beforeAttack","26a2ede4b97998d389418b813144deb00c8806c5b834a78efab490163388e8a7"],["hit","29cfd4df14b359ee8b2e53c8c91bc10578d53ff1de53b16312468141f57783d9"],["attack","c9f9719e278f05de73483bf0228bcf3cc60d7db1ba9bd49fe3d01ec7ecd42a99"],["hit","6ca4919da2219c3516f330348ad46659738962127b2ad562fb1f3512aeba320f"]]) {
    for(const h of b._hooks[event]??[])if(symbol(h.fn)===on)rules.set(h,await hookRule(reader,h,b,data,offlineStackSpec));
  }
  for(const h of b._hooks.kill??[])if(['ed72f07ab3855aedfdc1b7a9dace9cbe65d816e017116b194d4e21ca230e5e38','cd2fc8f9f1791d7ef5fa2b47c5d0ebeff20816ea73ff2e5eadd576babf081fed'].includes(symbol(h.fn)))rules.set(h,await hookRule(reader,h,b,data,offlineStackSpec));
  for(const h of b._hooks.heal??[])if(['0548fe1ca5873ec1644a147f980fdb5d9231eff83942c45e7e0d4d8d2a2de190','0337f6c05850b240381ae72f03c78b8a796c058b196f36b1a5e649aa14ba4545','9a1f8386f7127be7210c421256bbecb7bd926cd575d7f71a10bc6a60e79af51e'].includes(symbol(h.fn)))rules.set(h,await hookRule(reader,h,b,data,offlineStackSpec));
  for(const h of b._hooks.elementHit??[])if(symbol(h.fn)==='fe84403c6871a2d488d588737428beda041f9a3f1d5ab25fb2e414aba1550e69')rules.set(h,await hookRule(reader,h,b,data,offlineStackSpec));
  for(const h of b._hooks.hit??[])if(symbol(h.fn)==='6e01b62d683a086fa4e7bb7619e593120d5216dd6da6d42519e2830deb3305e7')
    rules.set(h,await hookRule(reader,h,b,data,offlineStackSpec));
  for(const h of b._hooks.hit??[])if(guardedHit(h))rules.set(h,await lowerHit(reader,h));
  for (const s of b._sched) rules.set(s, await timerRule(reader, s, BARD_REGEN_DUR));
  for (const s of b._sched) {
    if(symbol(s.fn)==='ff6fc560672e3cd6d4c1b758340af07849d2e4c4f818976386471435bcb99228') {
      rules.set(s,{kind:'arcane_reveal',members:offlineArcaneMembers(b)});
    }
  }
  for(const t of b._sched)if(symbol(t.fn)==='9e079543e6b36824aeb9a0c890666a3307cb35a9ceb7961f4a8d6cc4c8dd06df'){
    const levels=Object.fromEntries(b.allyUnits.filter(u=>u.kind==='token' && u.ownerUnit===t.owner)
      .map(w=>[w.defId,Number(w.def?.talents?.find(x=>x?.bb?.taunt_level!=null)?.bb.taunt_level)||0]));
    rules.set(t,{kind:'pack_marks',levels});
  }
  for (const h of [...(b.flags.layerGainsEnabled ? b._hooks.bondLayersChanged ?? [] : []), ...(b._hooks.bardRegen ?? []), ...(b._hooks.damaged ?? []), ...(b._hooks.deploy ?? []),
      ...(b._hooks.attack??[]).filter(h=>symbol(h.fn)==='571a1e6f31cfb996a759388a1201350dd221027cece7ea81a0577053ee085cd9'),
      ...(b._hooks.skillStart??[]).filter(isSkillAudience), ...(b._hooks.skillEnd??[]).filter(isSkillAudience),
      ...(b._hooks.kill??[]).filter(h=>symbol(h.fn)==='bbd084a3fb4cb22c2db6cb094e49f725a34bca5e0542f8652f9e2c8c3690bd0b'),
      ...(b._hooks.death??[]).filter(h=>['8178c56e55e1bf8666268de84147210d130f02695576b75d0cef411ab3ec8090','bcaf51670097ab2690e23d1437a090318d703233a51cf269ecbd3b6519000f1d'].includes(symbol(h.fn))),
      ...(b._hooks.statusApplied??[]).filter(h=>symbol(h.fn)==='11eaebacfea2e727e2041b03434c00318bc5a5460c8f87df60cf8d88cc9b1fce'),
      ...(b._hooks.hit??[]).filter(h=>['f03a0c8aaa0941ad6c8c90eb20f45aca7cc485b49a4ed19f2eba6e2d163b3936','bfac086b8e224f0419b773bb6bf0366194501650521fb59d54d49d607b98dfc0'].includes(symbol(h.fn)))]) rules.set(h, h[Symbol.for('ash.arcane.rule')]??await hookRule(reader, h, b, data, offlineStackSpec));
  for(const hooks of Object.values(b._hooks)) for(const h of hooks) {
    const deploymentBond=await lowerDeployBond(reader,h,symbol(h.fn),b);
    if(deploymentBond){rules.set(h,deploymentBond);continue;}
    const coverage=await lowerCoverage(reader,h,symbol(h.fn),b);
    if(coverage?.kind==='stylist') {
      const owner=h.owner,key='token_10018_robrta_mach';
      const td=b.tokenDef(key,owner);
      coverage.token=null;
      if(td && (owner.def?.loadout?.skillIsDefault!==false || b.producesToken(owner,key,td))){
        const s=td.stats,profile=resolveProfile(td,{noAttack:true});
        if(profile.install || td.abnormal?.length || profile.canAttack)throw Error('Unsupported styling device profile');
        const staticInfo=unitInfo({id:0,kind:'token',side:'ally',def:td,defId:key,name:td.name,skin:owner.skin,
          ownerUnit:owner,ownerId:owner.ownerId,s:{maxHp:1,interval:1},x:0,y:0});
        for(const k of ['x','y','id','dir','facing','maxHp','atkInterval'])delete staticInfo[k];
        const stats=Object.fromEntries(['maxHp','atk','def','res','aspd','bat','blockCnt','spRecovery','tauntLevel','massLevel','hpRecoveryPerSec','cost','respawnTime']
          .filter(k=>s[k]!=null).map(k=>[k,s[k]]));
        coverage.token={key,name:td.name,stats:{...stats,moveSpeed:0,rangeRadius:0},overrides:{},profile,
          skill:td.skill,grid:td.rangeGrid??[[0,0]],damage:profile.dmgType,immune:[...(td.immune??[])],tags:td.tags??[],
          visual:staticInfo,nation:td.raw?.nationId??null,bonds:td.bonds??[],untargetable:!!td.untargetable,
          gift:stylingGift(td)};
      }
    }
    if(coverage)rules.set(h,coverage);
  }
} finally { reader.close(); }
const hasLayerGrants = b.flags.layerGainsEnabled && (b._garInstances??[]).some(it=>it.bbStr.garrison_type === 'garrison_add_bond');
function layerState() {
  const perHolder = {};
  for (const it of b._garInstances) if (it.bbStr.garrison_type === 'garrison_add_bond') {
    perHolder[it.unit.id] = unitBonds(it.unit).filter(id=>!(b.data.regulationLayers && b.data.rawBond?.(id)?.noStack));
  }
  const readers = (b._garInstances??[]).filter(it=>it.bonds && it.k >= 0);
  const noStack = [...new Set(b.players.flatMap(p=>Object.keys(p.bonds)))].filter(id=>b.data.regulationLayers && b.data.rawBond?.(id)?.noStack);
  return {holders:perHolder,noStack,caps:Object.fromEntries(battleStore(b,'support:layerCaps',()=>new Map())),
    steps:Object.fromEntries(readers.map(it=>[it.unit.id+'|'+it.gid,it.k])),
    temporary:Object.fromEntries(b.players.map(p=>[p.playerId,Object.fromEntries(Object.keys(p.bonds)
      .map(id=>[id,b.tempLayers(p.playerId,id)]).filter(([,n])=>n!==0))]))};
}
if (hasLayerGrants) {
  const emit = b.emit, after = b.after;
  let activeKey,activeScope;
  b._v7LayerHook=h=>{activeScope=rules.get(h)?.scope;};
  b.emit = function(name,ctx,...args) {
    if (name !== 'bondLayersChanged') return emit.call(this,name,ctx,...args);
    const previous = activeKey, previousScope=activeScope;
    activeKey = ctx.playerId+'|'+ctx.bondId;
    try {return emit.call(this,name,ctx,...args)} finally {activeKey = previous;activeScope=previousScope;}
  };
  b.after = function(seconds,fn,...args) {
    const t = after.call(this,seconds,fn,...args);
    const rule = activeKey === undefined ? null : scheduledLayerRule(symbol(fn),activeKey,activeScope);
    if (rule) rules.set(t,rule);
    return t;
  };
}
const wolfSpecs = new Map();
for (const h of b._hooks.deploy ?? []) {
  const spec=rules.get(h)?.descriptor?.wolf;
  if (spec) wolfSpecs.set(h.owner,spec);
}
if (wolfSpecs.size) {
  const every=b.every;
  b.every=function(seconds,fn,opts) {
    const timer=every.call(this,seconds,fn,opts);
    if (wolfSpecs.has(opts?.owner) && symbol(fn)==='72e325e127074384d69319fc0a522297f33f00c4e1262435ef34337f9a337b4d') {
      const {capacity,per_block}=wolfSpecs.get(opts.owner);
      rules.set(timer,{kind:'wolf_growth',deploy_seq:opts.owner.deploySeq,capacity,per_block});
    }
    return timer;
  };
}
const trainingByOwner = new Map();
for(const hook of b._hooks.deploy ?? []) {
  const training=rules.get(hook)?.descriptor?.training;
  if(training?.length)trainingByOwner.set(hook.owner,{list:training,index:0});
}
if(trainingByOwner.size) {
  const after=b.after;
  b.after=function(seconds,fn,opts){
    const timer=after.call(this,seconds,fn,opts),owner=opts?.owner;
    const st=trainingByOwner.get(owner);
    if(st && symbol(fn)==='f7d8db689e4d9061a2618c9c3811da97c13726687ac01b5871624dec0d83b537') {
      const {attribute,delay,value}=st.list[st.index++ % st.list.length];
      assert.equal(delay,seconds,'Unexpected training timer registration order');
      rules.set(timer,{kind:'deployment_training',deploy_seq:owner.deploySeq,attribute,value});
    }
    return timer;
  };
}
const extradition = new Map();
for (const hook of b._hooks.deploy ?? []) {
  const descriptor = rules.get(hook)?.descriptor;
  if (descriptor?.symbol === '6310cddb6c1a2c66c7098e883bd172cab75e04e408bba719a14304c8d407d5db') {
    extradition.set(hook.owner,descriptor.atk);
  }
}
if (extradition.size) {
  const after = b.after;
  b.after = function(seconds,fn,opts) {
    const timer = after.call(this,seconds,fn,opts);
    if (extradition.has(opts?.owner) && symbol(fn) === 'da9031a90701b5e7a151be7a33a0c5a0c89879690aebd2d5177b32f3559981e9') {
      rules.set(timer,{kind:'extradition',deploy_seq:opts.owner.deploySeq,atk:extradition.get(opts.owner)});
    }
    return timer;
  };
}

// A summoned styling device registers during deploy, after the initial closure scan.
function machineRule(h) {
  if(h.name!=='deploy' || !h.owner?.ownerUnit ||
      symbol(h.fn)!=='34e9976afdc65dc1133d80f06b8bdc4790794193fc3f81008b3706afb4f4adc8')return null;
  return {kind:'deploy_talent',...stylingGift(b.tokenDef(h.owner.defId,h.owner.ownerUnit))};
}
function stylingGift(td) {
  const talent=td?.talents?.find(t=>t?.bb && (t.bb.def!=null || t.bb.duration!=null));
  const count=text=>Number(/(\d+)层/.exec(text??'')?.[1])||0;
  return {effect:'styling_device',defense:Number(talent?.bb?.def)||0,
    duration:Number(talent?.bb?.duration)||0,layers:count(talent?.desc)||count(talent?.descRaw)||2};
}
function hook(h) {
  let rule = rules.get(h) ?? machineRule(h);
  if (typeof rule === 'function') rule = rule();
  if (!rule) {
    const id = symbol(h.fn);
    if (combatGuards[h.name]?.[id]) rule={kind:'combat_guard',guard:combatGuards[h.name][id]};
    else if (h.name === 'enemySpawn' && id === 'f9cecd1f48c9e63f7eb0925c5e1b810cd77668f41be7bd99243c94f96bcb64ab') rule = {kind:'enemy_kit'};
    else if (h.name === 'tick' && id === '9a785e300db04bda13673aaa1ff6fe4f66375ee6a6a29f9d251e02d91bcc3da5') rule={kind:'ability_clock'};
    else if (h.name === 'tick' && id === 'de7a533df040964895fca107d24f715cd2fd7dccbcd23dbcb7f2b5745de742f7') rule={kind:'area_layers'};
    else if (h.name === 'tick' && id === 'a7e9acf3e4895d7c2d8c010bbce11ad4aa1dbc325fe6afba71f3142c62857626') rule={kind:'terrain_tick'};
    else if (h.name === 'tick' && id === '21da8104c43a69ed1b3291025862a3cc48bf7c180521c0fb2d43a1de05075caf') rule={kind:'pursuit_tick'};
    else if (h.name === 'blocked' && id === 'ad9177b039cb8b8de4ec81c605fc568f93880e8d4035401e6cec68911e31fa3d') rule = {kind:'enemy_blocked'};
    else if (h.name === 'blocked' && id === 'f9d53894ec302c789c1f490e13e01899874d71b7a38cc1a2cf8e172856d73e87') rule = {kind:'crate_blocked'};
    else if (h.name === 'enemySpawn' && id === 'de399ed9fa139dc0e9eab554fb4638a9238a6af3e69c43a944d358b7decfc786') rule = {kind:'boss_kit'};
    else rule = h.name === 'heal' && id === 'c61026be3fe8a3c5266d21ca7c003d143abc20ecfac54a4dcc704dce800cf479'
        ? {kind:'except_regen', symbol:id} : {kind:'unknown', symbol:id};
  }
  return {owner:h.owner?.id ?? null, once:h.once, ...(h.priority ? {priority:h.priority}:{}), rule};
}
const enemyDefs = {};
const exclusions = {};
const combatGuards={
  fatal:{'5ce574233317bd92a7bd52a7cd071e74d6fd51efaf29fda93452c61d2c135c33':'fatal_owner'},
  kill:{c4ba2e5572a3e2fa5569e09872363dfc9d27e89ceeccc205e4ffe938e07779c8:'enemy_killed_ability',
    '6cd39ba6bae9f18502a5f95c80c19f157fc6e75885a6c9979a4ad78334af2633':'summon_kill'},
  death:{e705fbbb64eeb8d5fc92cc0b8eaa40c3fb1122391446939d150fb493cecfd43c:'death_watch',
    bcaf51670097ab2690e23d1437a090318d703233a51cf269ecbd3b6519000f1d:'redeploy',
    '8178c56e55e1bf8666268de84147210d130f02695576b75d0cef411ab3ec8090':'lethania_death',
    '738faa527f5adc69e79ac54f374bc0f0e20299e6d361f5b5f83a4aea90c61803':'operator_death'},
  beforeAttack:{
    f6a11d3c76cd9841b46923b16ada98b938a998f1c3d0da05db8aacaf7244b274:'enemy_source',
    '007655f721bd0ce77664ed68c00e7140ebe42eaa87ce4769c25c13efec2aeff2':'counsellor_line',
    e4c33db95c65b69e478b2bbf11542e731b65669106410d60feb69ec1bfd40e43:'medic_priority',
    e217a7759e025f7f908425d59590da37fbecd662aac33bae749dca643e512080:'funnel_target'},
  hit:{ddde0ae9437b00bd55c58a68d0eeca2e006e6f511d4f5e91cfedc56c13875d34:'enemy_source',
    bfac086b8e224f0419b773bb6bf0366194501650521fb59d54d49d607b98dfc0:'source_owner',
    f03a0c8aaa0941ad6c8c90eb20f45aca7cc485b49a4ed19f2eba6e2d163b3936:'ally_target',
    '13306eaaf8600dace294401db5c228f0b6add5a0d658462d324b982e33c1d905':'source_bonds',
    '449268ce70ff37b72129c26920aa8f937c23992ff98c5852db9d3b12bedc1ccc':'chalice',
    '746f68ea91c60e9bf710e19d67fa39b877a615f2a7657acbf6ef0e240cee90b8':'enemy_target_ability'},
  attack:{c764d227787a8f49b94e28965166274938c299688ff88cd1b3056aa906cc6f5a:'enemy_source'}
};
function abilityData(v, ancestors = new Set()) {
  if (typeof v === 'function') return {$callback:symbol(v)};
  if (v === undefined) return {$undefined:true};
  if (typeof v === 'number' && !Number.isFinite(v)) return {$number:String(v)};
  if (v === null || typeof v !== 'object') return v;
  if (v === b) return {$battle:true};
  if (b.units.includes(v)) return {$entity:v.id};
  if (ancestors.has(v)) throw new Error('Unsupported cycle in ability memory');
  ancestors.add(v);
  const map = x => abilityData(x, ancestors);
  let result;
  if (Array.isArray(v)) result = v.map(map);
  else if (v instanceof Set) result = {$set:[...v].map(map)};
  else if (v instanceof Map) result = {$map:[...v].map(([k,x])=>[map(k),map(x)])};
  else {
    assert.ok([Object.prototype,null].includes(Object.getPrototypeOf(v)), 'Unsupported object in ability memory');
    result = Object.fromEntries(Object.entries(v).map(([k,x])=>[k,map(x)]));
  }
  ancestors.delete(v);
  return result;
}
const definitions=[...b._pending];
const scheduledKeys=new Set(definitions.map(p=>p.enemyKey));
for (const p of definitions) {
  const d = b.data.getEnemy(p.enemyKey);
  if (!d || p.def) throw new Error(`Unknown spawn definition ${p.enemyKey}`);
  enemyDefs[p.enemyKey] = Object.fromEntries(['key','name','rank','spine','avatar','voice','golden','tier','motion','dmgType','applyWay','attackAnim','attackMoves',
    'tags','maxHp','atk','def','res','aspd','bat','moveSpeed','tauntLevel','massLevel','hpRecoveryPerSec','rangeRadius',
    'blockCnt','lpr','notCountInTotal','hitArea'].filter(k => d[k] != null).map(k=>[k,d[k]]));
  const effectKey = d.raw?.effectRef ?? p.enemyKey;
  if(Number(d.epResistance))enemyDefs[p.enemyKey].epResistance=Number(d.epResistance);
  enemyDefs[p.enemyKey].staticBody=!!d.staticBody;
  enemyDefs[p.enemyKey].immune=[...(d.immune??[])];
  const builder = KITS[effectKey] || REGULATION_KITS[effectKey];
  enemyDefs[p.enemyKey].ability = {factory:builder ? symbol(builder) : null,...split.get(builder),
    bossFactory:!!(BOSS_KITS[p.enemyKey] || REGULATION_BOSS_KITS[p.enemyKey]),
    talents:d.talent ?? {}, strings:d.raw?.talents?.bbStr ?? {}, skills:(d.skills ?? []).map(s=>
      s && Object.fromEntries(['prefabKey','cooldown','initCooldown','spCost','priority','bb','bbStr'].filter(k=>k in s).map(k=>[k,s[k]])))};
  const childParam=enemyDefs[p.enemyKey].ability.factory===DEATH_SPAWN?'DeadSpawn.enemy_key':
    enemyDefs[p.enemyKey].ability.factory==='23894b12dfced30c68bab9e9ec8e323adc0a8cd2b6efb17fcc041daabcd8032d'?'deathrattle.enemy_key':null;
  if (childParam) {
    const strings={...enemyDefs[p.enemyKey].ability.strings,...b.enemyOverrides[p.enemyKey]?.talents?.bbStr};
    const child=strings[childParam];
    if(child && !scheduledKeys.has(child)){scheduledKeys.add(child);definitions.push({enemyKey:child});}
  }
  if (enemyDefs[p.enemyKey].ability.factory === 'ec99c80f86c0fe51e1e41790ac8af684934d48601e8d5a743a4f701466285416') {
    enemyDefs[p.enemyKey].ability.rawRangeRadius = d.raw?.stats?.rawRangeRadius ?? null;
  }
  if(/^enemy_9017_achunt(?:_2)?$/.test(p.enemyKey)){
    const tpl=templateOf(b), patrolRoutes=[];
    for(const r of [...(tpl?.routes??[]),...(tpl?.extraRoutes??[])])if(r){
      try {patrolRoutes.push({legs:compileRoute(normalizeRoute(r),b.rect),patrol:!!r.steps?.some(s=>s?.t==='patrol')});}catch{}
    }
    const br=tpl?.branches?.boss_battle_multi_player;
    enemyDefs[p.enemyKey].ability.gun={rawAspd:Number.isFinite(Number(d.raw?.stats?.aspd))?Number(d.raw.stats.aspd):null,
      patrolRoutes,mirrorBranch:Array.isArray(br)&&br.length&&b.opts?.bossMirror!==false&&b.data.raw?.config?.version?.rules?.bossMirrorShare!==false?
        (br[0]??[]).map(s=>({key:s.key??s.enemyKey,time:s.time??0,route:tpl.extraRoutes?.[s.routeIndex]?normalizeRoute(tpl.extraRoutes[s.routeIndex]):null})):null};
  }
  if(/^enemy_9021_acduml(?:_2)?$|^enemy_9022_acdumm$/.test(p.enemyKey)){
    const tpl=templateOf(b);
    enemyDefs[p.enemyKey].ability.pipe={rawAspd:Number.isFinite(Number(d.raw?.stats?.aspd))?Number(d.raw.stats.aspd):null,
      hasPatrol:[...(tpl?.routes??[]),...(tpl?.extraRoutes??[])].some(r=>r?.steps?.some(x=>x?.t==='patrol')),
      hasMirror:b.players.length>=2 && b.opts?.bossMirror!==false && b.data.raw?.config?.version?.rules?.bossMirrorShare!==false && !!tpl?.branches?.boss_battle_multi_player?.length};
  }
  if(p.enemyKey==='enemy_9023_acdums') {
    enemyDefs[p.enemyKey].ability.supplyExempt=['aceffect_enemy_2','aceffect_enemy_2_2'].some(id=>
      b.data.rawEffect(id)?.buffs?.some(rec=>String(rec.bbStr?.enemy_exclude??'').split('|').includes(p.enemyKey)));
  }
  const effect = p.mods?.roundEnemyExcludeEffect;
  if (effect) exclusions[effect] = b.data.rawEffect(effect)?.buffs?.[0]?.bbStr?.enemy_exclude?.split('|') ?? [];
}
const withGun=Object.values(enemyDefs).some(d=>d.ability.gun);
const spawnConfig = {rect:b.rect, routes:b.routes, start:b.grid.specialTiles('start')[0] ?? null,
  end:b.grid.specialTiles('end')[0] ?? null, defs:enemyDefs, exclusions, overrides:b.enemyOverrides};
// Compile static season records only. Entity identity, counters, buffs, hooks and clocks are allocated by Rust.
if (b._hooks.death?.some(h=>symbol(h.fn)==='8178c56e55e1bf8666268de84147210d130f02695576b75d0cef411ab3ec8090')) {
  spawnConfig.summons = {};
  for (const key of ['enemy_9025_aclts','enemy_9026_acltm']) {
    const raw = b.data.getEnemy(key)?.raw;
    if (!raw) continue;
    const opts = lethaniaSummon(key,raw);
    const def = normalizeToken(key,opts.def);
    spawnConfig.summons[key] = {name:def.name,tier:def.tier,spine:def.spine,avatar:def.avatar,
      stats:def.stats, overrides:opts.stats,profile:abilityData(resolveProfile(def, opts.kit.trait)),
      bleed:def.talents[0]?.bb?.['Bleeding.hp_ratio']??0, interval:def.talents[0]?.bb?.['Bleeding.interval']??1,
      damage:def.dmgType,abnormal:def.abnormal,untargetable:def.untargetable,skill:def.skill,
      immune:[...(def.immune??[])],tags:def.tags??[],nation:def.raw?.nationId??null,bonds:def.bonds??[]};
  }
}
const finite = n => Number.isFinite(n) ? n : null;
function action(u) {
  const prof=u.side==='ally' && u.profile ? effectiveProfile(u) : null;
  const targetSpec=prof ? Object.fromEntries(['hitSleep','canHitFly','dollHitsFly','groundOnly','skipEnemy','fortress','attackRangeRadius','strictAttackRange','priority','hitAllBlocked','maxTargets','rangeTiles'].filter(k=>prof[k]!=null).map(k=>[k,abilityData(prof[k])])) : null;
  return {targetSpec,...(u.side==='enemy'?{staticBody:!!u.def?.staticBody}:{}),birthCell:u.mem.lethaniaBirthCell ?? null,birthIds:u.mem.lethaniaBirthTargetIds ?? null,birthLocal:!!u.mem.lethaniaBirthMode,blockedBy:u.blockedBy?.id ?? null,blocking:u.blocking.map(e=>e.id),moving:!!u.moving,swing:!!u.swing,
    swingTargets:u.swingTargets?.map(t=>t.id) ?? null,stand:finite(u.atkStandUntil),cut:finite(u.atkStandCutAt),
    pause:finite(u.pauseUntil),unbalance:finite(u.unbalanceUntil),carried:!!u.mem.carrier,
    fly:u.motion === 'FLY',ground:!!u.ground,pursuit:!!u.mem.lethaniaPursuit,blockFly:!!u.profile?.blockFly,
    melee:u.profile?.melee ?? u.def?.applyWay === 'MELEE',damage:u.profile?.dmgType || u.def?.dmgType || null,
    anim:u.def?.attackAnim ?? null,attackMoves:!!(u.profile?.attackMoves ?? u.def?.attackMoves),
    canTarget:u.profile?.canTarget ? symbol(u.profile.canTarget) : null,blockFree:!!u.profile?.blockFree,
    speedFloor:u.mem.moveSpeedFloor ?? 0,fearMove:!!u.mem.fearMove,origin:[u.spawnX ?? u.x,u.spawnY ?? u.y]};
}
function enemyTrace(u) {
  return {attackCd:u.atkCd,position:[u.x,u.y],hp:u.hp,dirty:u._dirty,route:u.route,action:action(u),rng:b.rng.state(),events:b._evq.length};
}
function replacementTimer(s){
    const rule=s[Symbol.for('ash.offline.replacement')];
    return rule?{...rule,route:normalizeRoute(rule.route)}:null;
}
function skillState(u) {
  if (!u.skill) return null;
  const s=u.skill, result={};
  for (const key of ['id','kind','spType','rule','noSkill','active','pending','sp','charges','maxCharges','baseSpCost',
    '_spCostMul','timeLeft','duration','ammoLeft','ammoMax','opReadyAt','nextCastAt','manual','triggerAllies','healSkill',
    'triggerRanges','bb','_trigTile','_trigKeys','_trigSet','activations','lastStart','ammo','initSp',
    'triggerEnemies','triggerHpAtMost','triggerGrid','attackTriggerRanges','_buffKey']) {
    if (Object.hasOwn(s,key)) result[key]=abilityData(s[key]);
  }
  result.hasAttack=!!s.spec.attack;
  result.onHit=s.spec.onHit?symbol(s.spec.onHit):null;
  result.onAttack=s.spec.onAttack?symbol(s.spec.onAttack):null;
  result.onTick=s.spec.onTick ? symbol(s.spec.onTick) : null;
  if (s.noSkill && u.kind === 'token' && u.uid != null) {
    result.endRules={grid:u.rangeGrid ?? [[0,0]],extraKeys:[...(u.extraRangeKeys ?? [])]};
  }
  if (!s.noSkill) {
    const tg=s.spec.targeting;
    result.endRules={onEnd:s.spec.onEnd ? symbol(s.spec.onEnd) : null, baseProfile:abilityData(u.profile),
      changesRange:!!(tg && (tg.rangeGrid || tg.rangeExtend || tg.noRangeExtend)),
      grid:u.rangeGrid ?? [[0,0]],extraKeys:[...(u.extraRangeKeys ?? [])]};
    result.startRules={onStart:s.spec.onStart?symbol(s.spec.onStart):null,params:skillStarts.get(s.spec.onStart)??null,
      mods:abilityData(s.spec.mods??null),flags:abilityData(s.spec.flags??null),targeting:!!s.spec.targeting};
    if(s.rule==='ACTIVE_RANGE' || s.rule==='CUSTOM_RANGE' || (s.rule==='SP_FULL' && s.spec.targeting) || (s.kind==='duration' && s.spec.attack) || (s.kind==='passive' && (s.spec.attack || s.spec.targeting))) {
      result.startRules.window={targeting:abilityData(s.spec.targeting),attack:abilityData(s.spec.attack)};
      for(const k of ['_trigDir','_trigExt']) if(Object.hasOwn(s,k)) result[k]=s[k];
    }
    result.skillAnimUntil=finite(u.skillAnimUntil);
    result.activateOnDeploy=!!s.spec.activateOnDeploy;
  }
  return result;
}
function allyTrace(u) {
  return {skill:skillState(u),attackCd:u.atkCd,hadTarget:u.trait?.hadTarget ?? null,hp:u.hp,dirty:u._dirty,
    nextBuffSeq:offlineBuffSeq(),rng:b.rng.state(),events:b._evq.length};
}
const usesGarrisonStart=(b._hooks.deploy??[]).some(h=>rules.get(h)?.effect==='garrison_start');
const usesStylingDevice=b.allyUnits.some(u=>u.def?.charId==='char_484_robrta');
const usesDeploymentBonds=(b._hooks.deploy??[]).some(h=>rules.get(h)?.kind==='deploy_bond');
function unit(u) {
  const owned=usesDeploymentBonds && u.kind==='op' ? unitBonds(u) : null;
  const base=u.def?.bonds??[];
  const effective=owned && (owned.length!==base.length || owned.some((id,i)=>id!==base[i]));
  // Do not read lazy getters here. Unit.s can rescale HP and change later events.
  const attack = u.skill?.attackOverride();
  const targeting = u.skill?.targetingOverride();
  const overrides = {};
  if (attack) {
    for (const k of ['noAttack','noAttackUnlessSkill','heal','allInRange','rangeAoe']) {
      if (Object.hasOwn(attack,k)) overrides[k] = !!attack[k];
    }
    if (attack.dmgType) overrides.dmgType = attack.dmgType;
    if (Object.hasOwn(attack,'canAttack')) overrides.canAttack = attack.canAttack ? symbol(attack.canAttack) : null;
  }
  if (targeting?.allInRange != null) overrides.allInRange = !!targeting.allInRange;
  return {id:u.id, kind:u.kind, side:u.side, defId:u.defId, owner:u.ownerId ?? null, alive:u.alive, action:action(u),
    ...(u.skill ? {skill:skillState(u)} : {}),
    ...(u.kind==='op'||(u.kind==='token' && u.uid!=null) ? {deployment:{home:[u.homeR,u.homeC],body:u.body??null,
      downAtHome:!!u.downAtHome,...(u.kind==='token' && u.ownerUnit?{quota:offlineTokenQuota(u)}:{}),...(u.def?.profession?{profession:u.def.profession}:{}),persist:abilityData(u.persist),aggro:u.aggroSeq??null,uid:u.uid??null}}:{}),
    extras:{...(u.side==="ally" && Number(u.def?.epResistance)?{epResistance:Number(u.def.epResistance)}:{}),...(u.stats.elem?{elementCredit:u.stats.elem}:{}),immune:[...(u.def?.immune??[])],defTags:u.def?.tags??[],enemyProfile:u.side==='enemy'?abilityData(u.profile):null,removedReason:u.removeReason??null,
      cachedStats:abilityData(u._s),combat:u.side==='ally' && u.profile ? abilityData(effectiveProfile(u)) : null,
      ...(u.defId==='enemy_9023_acdums' && u.skillAnimUntil>0 ? {enemySkillAnimUntil:u.skillAnimUntil}:{}),
      ...(u[Symbol.for('ash.offline.pipe')]?{pipeState:abilityData(u[Symbol.for('ash.offline.pipe')]),...(u.skillAnimUntil>0?{enemySkillAnimUntil:u.skillAnimUntil}:{})}:{}),
      ...(u[Symbol.for('ash.offline.gun')]?{gunState:abilityData(u[Symbol.for('ash.offline.gun')]),...(u.skillAnimUntil>0?{enemySkillAnimUntil:u.skillAnimUntil}:{})}:{}),
      ...(u[Symbol.for('ash.offline.deer')] ? {deerState:abilityData(u[Symbol.for('ash.offline.deer')]),...(u.skillAnimUntil>0 ? {enemySkillAnimUntil:u.skillAnimUntil} : {})} : {}),
      ...(Object.hasOwn(u,Symbol.for('ash.offline.wildmn'))?{wildManeDeploys:u[Symbol.for('ash.offline.wildmn')]}:{}),
      ...(effective?{effectiveBonds:owned}:{}),
      ...(usesStylingDevice && u.kind==='op'?{positionClass:u.def?.position??null}:{}),
      dmg:u.stats.dmg,kills:u.stats.kills,attacks:u.stats.attacks,elem:u.elem,burstPending:u.burstPending,
      trait:abilityData(Object.fromEntries(Object.entries(u.trait).filter(([k])=>k!=='hadTarget'))),
      memory:abilityData(Object.fromEntries(Object.entries(u.mem).filter(([k])=>!['ab','airPx','airPy','airAtk','airMul','terrain','redist','snow','motes','lethaniaBirthCell','lethaniaBirthMode','lethaniaBirthTargetIds','lethaniaEmptyInitialized','lethaniaHadEnemies'].includes(k)))),
      ...(u.mem.slbellAura?{shredMembers:u.mem.slbellAura[Symbol.for('ash.offline.members')]}:{}),
      ownerUnit:u.ownerUnit?.id ?? null,countdown:u.countdown,deathAt:finite(u.deathAt),
      dir:u.dir,redist:u.mem.redist ?? null,noInspire:!!u.mem.noInspire,terrainImmune:!!u.mem.terrainImmune,
      snow:u[Symbol.for('ash.offline.snow')] ?? null,snowS2:abilityData(u.mem.sbellS2 ?? null),
      rangeExtend:u._rangeExtend ?? null,baseExtend:u._baseExtend ?? null,respawnAt:finite(u.respawnAt),
      rateSent:u._rateSent ?? null,rateDirty:!!u._rateDirty,cachedInterval:u._s?.interval ?? null,
      lastAttack:finite(u.lastAttackAt),hadEnemies:u.mem.lethaniaHadEnemies ?? null,emptyInit:u.mem.lethaniaEmptyInitialized ?? null},
    route:u.route, spawnSeq:u.spawnSeq, deploySeq:u.deploySeq,
    spawnMeta:u.kind === 'enemy' ? {...(u.uniteRuntime?{uniteRuntime:true}:{}),lpr:u.lpr, blockWeight:u.blockWeight, sourcePlayerId:u.sourcePlayerId ?? null,
      bounty:u.bounty ?? null, counted:u.counted, inTotal:u.inTotal, tag:u.tag ?? null, mods:u.mods ?? null} : null,
    terrainMem:Object.fromEntries(['terrain','airAtk','airMul','airPx','airPy'].filter(k=>Object.hasOwn(u.mem,k)).map(k=>[k,u.mem[k]])),
    deployed:u.deployed, removed:u.removed, hidden:u.hidden, deployedAt:Number.isFinite(u.deployedAt) ? u.deployedAt : null,
    nation:u.def?.raw?.nationId ?? null, bonds:u.def?.bonds ?? [], tile:[u.tileR, u.tileC],
    position:[u.x,u.y], range:[...u.rangeKeySet ?? u.rangeKeys ?? []], auraRatio:u.profile?.auraRatio ?? 0.1,
    attackCd:u.atkCd, hadTarget:u.trait?.hadTarget ?? null,
    attackProfile:u.profile ? {noAttack:!!u.profile.noAttack,noAttackUnlessSkill:!!u.profile.noAttackUnlessSkill,
      heal:!!u.profile.heal, dmgType:u.profile.dmgType ?? null, allInRange:!!u.profile.allInRange,
      rangeAoe:!!u.profile.rangeAoe,canAttack:u.profile.canAttack ? symbol(u.profile.canAttack) : null,
      active:!!u.skill?.active,overrides} : null,
    ...(u.uid==null && Number.isFinite(u.aggroSeq) && (u.aggroSeq<0 || u.kind==='token' && u.aggroSeq!==u.deploySeq) ? {mapAggro:u.aggroSeq}:{}),
    hasBodyRect:!!u.hitArea, practice:!!u.mem?.practiceTarget, enemyAbility:abilityData(u.mem?.ab ?? null),
    leader:!!u.isBoss, taken:u.stats.taken, lastHit:Number.isFinite(u.lastHitAt) ? u.lastHitAt : null,
    skillActive:!!u.skill?.active && u.skill.kind !== 'passive', chargeTimes:u.mem?.motes?.map(t => Number.isFinite(t) ? t : null) ?? null,
    base:u.base, cultivation:u.cultMul, hp:u.hp, dirty:u._dirty, cachedMax:u._s?.maxHp ?? null,
    bossPool:!!u.bossPool, heal:u.stats.heal, customHealThrough:typeof u.profile?.healThrough === 'function', regenAcc:u._regenAcc ?? null,
    buffs:u.buffs.map(v => ({key:v.key, details:abilityData(Object.fromEntries(['maxStacks','refresh','injury','observeInjury','damageReduction','reductionGroup','tags','shield','shieldHits','keepEmptyShield','injuryPriority','shieldType','persist'].map(k=>[k,v[k]]))),
      ...(v[Symbol.for('ash.surge.caster')] ? {tickOwner:v[Symbol.for('ash.surge.caster')].id} : {}),
      ...(v.data == null ? {} : {data:abilityData(v.data)}), source:v.source?.id ?? null, duration:Number.isFinite(v.duration) ? v.duration : null,
      timeLeft:Number.isFinite(v.timeLeft) ? v.timeLeft : null, mods:v.mods, flags:v.flags, stacks:v.stacks,
      seq:v.seq, visible:v.visible, status:v.status, interval:v.interval, acc:v._acc,
      onTick:v.onTick ? symbol(v.onTick) : null, onExpire:v.onExpire ? symbol(v.onExpire) : null,
      onRemove:v.onRemove ? symbol(v.onRemove) : null})),
  };
}
function openingInputs(){
  const pieces=Object.fromEntries(b.allyUnits.map(u=>{
    // Copy static presentation/loadout fields without reading or dirtying live stats.
    const proxy=Object.create(u,{s:{value:{maxHp:1,interval:1}}});
    const visual=unitInfo(proxy);
    for(const k of ['x','y','maxHp','atkInterval']) delete visual[k];
    return [u.id,{visual,bonds:unitBonds(u),carry:u.carry??null,defer:!!u.deferDeploy}];
  }));
  return {pieces,openingLists,garrisons:(b._garInstances??[]).map(it=>({id:it.unit.id,gid:it.gid,effect:it.key,bb:it.bb,strings:it.bbStr,payload:!!it.payload,...offlineStackSpec(it)})),mirrors:b.players.map(p=>!!p.mirror),rowBottomUp:b.data.raw?.config?.version?.rules?.deployOrder==='rowBottomUp',
    startCooldown:b.flags.startOpCooldown,devices:b.opts.devices===false?[]:(b.stage.devices??[]).filter(d=>d.raw && typeof d.raw.active==='boolean'?d.raw.active:!d.hidden&&d.active!==false).map(d=>({role:d.role,key:d.key,row:d.row,col:d.col}))};
}
function state() {
  return structuredClone({format:5, revision, tick:b.tickCount, time:b.time, dt:b.dt, rng:b.rng.state(),
    ...(!b.started?{opening:openingInputs()}:{}),lifecycle:{...([...b[Symbol.for('ash.offline.mlynarHits')]??[]].some(([,hit])=>hit.size)?{mlynarHits:Object.fromEntries([...b[Symbol.for('ash.offline.mlynarHits')]].filter(([,hit])=>hit.size).map(([id,hit])=>[id,[...hit].map(u=>u.id)]))}:{}),...(b[Symbol.for('ash.offline.siracusa')]?{siracusa:Object.fromEntries([...b[Symbol.for('ash.offline.siracusa')]].map(([pid,p])=>[pid,{n:p.st.n,c:p.c,end:p.end,bb:p.bb}]))}:{}),...(b[Symbol.for('ash.offline.sand')]?{sargonSand:Object.fromEntries([...b[Symbol.for('ash.offline.sand')]].map(([pid,s])=>[pid,{tiles:[...s.sand],tracked:[...s.tracked].map(([e,st])=>[e.id,{...st,generation:st[Symbol.for('ash.offline.sand.generation')]}])}]))}:{}),...(withGun?{bossMirrors:offlineMirrors(b)}:{}),...(hasLayerGrants||usesGarrisonStart ? {layerState:layerState()} : {}),...(b[Symbol.for('ash.offline.kazWindow')]?{kazWindows:Object.fromEntries([...b[Symbol.for('ash.offline.kazWindow')]].map(([pid,m])=>[pid,Object.fromEntries(b.units.filter(u=>m.has(u)).map(u=>[u.id,m.get(u)]))]))}:{}),...(b[Symbol.for('ash.offline.kazimierz')]?{kazimierzDeploys:Object.fromEntries([...b[Symbol.for('ash.offline.kazimierz')]].map(([pid,st])=>[pid,st.deploys]))}:{}),...(b._garInstances?.length?{garrisonCaps:b._garInstances.map(it=>({id:it.unit.id,gid:it.gid,cap:finite(it.cap),cnt:it.cnt,stack:!!it._stackApplied}))}:{}),layerGains:!!b.flags.layerGainsEnabled,schedulerSeq:offlineSchedSeq(),projectileSeq:offlineProjectileSeq(),projectiles:b.projectiles.list.map(p=>({...abilityData(p),
      ...offlineShotSlow(p),impact:abilityData(p.onHit?.[Symbol.for('ash.offline.impact')] ?? null)})),finished:b.finished,reason:b.reason ?? null,timeLimit:b.timeLimit,
      started:b.started,autoFinish:!!b.autoFinish,killed:b.killed,resolved:b.resolved,errors:b.errorCount,
      lastOperator:offlineLastOp(b),resourceNumbers:!!b.opts.resourceNumbers,
      itemField:b._hooks.death?.some(h=>symbol(h.fn)==='738faa527f5adc69e79ac54f374bc0f0e20299e6d361f5b5f83a4aea90c61803')?abilityData(offlineItemField(b)):null,
      settlement:{rosters:Object.fromEntries(b.players.map(p=>[p.playerId,p.units.map(u=>[u.id,u.uid,u.name])])),
        lpLoss:offlineLpLoss(b),bossHp:b.sharedBoss?.hp??null,
        ...(b.sharedBoss?{bossMaxHp:b.sharedBoss.maxHp,bossShares:[...b.sharedBoss.byPlayer]}:{}),unspawned:abilityData(b.unspawned??[]),result:abilityData(b._result??null)},
      ...(bossField && offlineWanted(b) ? {wanted:offlineWanted(b)} : {}),
      ...(swiftSkillEnd?{swiftSkillEnd}:{}),
      hitBonds:b._hooks.hit?.some(h=>symbol(h.fn)==='13306eaaf8600dace294401db5c228f0b6add5a0d658462d324b982e33c1d905')?offlineHitBonds(b).map(([id,fns])=>[id,fns.map(f=>hitBondRules.get(f)??{symbol:symbol(f)})]):[],
      chalices:b._hooks.hit?.some(h=>symbol(h.fn)==='449268ce70ff37b72129c26920aa8f937c23992ff98c5852db9d3b12bedc1ccc')?offlineChalices(b):0,deathWatch:b._hooks.death?.some(h=>symbol(h.fn)==='e705fbbb64eeb8d5fc92cc0b8eaa40c3fb1122391446939d150fb493cecfd43c')?offlineDeathWatch(b):[],
      leakedCount:b.leakedCount,killedInTotal:b.killedInTotal,leakedInTotal:b.leakedInTotal,drainEvery:SNAPSHOT_EVERY,
      release:b._toRelease.map(u=>u.id),attackSeq:b._attackSeq,kind:b.kind},
    board:{version:b.grid.version,...(b.grid.specialTiles('telin').length?{portals:{entrances:b.grid.specialTiles('telin'),exits:b.grid.specialTiles('telout'),ends:b.grid.specialTiles('end')}}:{}),layers:b.grid.tiles.map((t,k)=>{
      const r=Math.floor(k/21), c=k%21;
      if(!b.grid.inRect(r,c)) return 0;
      return (t.pass === 'ALL' ? 1 : 0) | (b.grid.unblockable[k] ? 2 : 0)
        | (b.grid.deepWater[k] ? 4 : 0) | (t.pass!=='NONE' ? 8 : 0) | (t.terrain==='infection' ? 16 : 0)
        | (b.grid.isLow(r,c) && !b._elevated?.has(k) ? 32 : 0) | (b.grid.isLow(r,c)?64:0);
    }),obstacles:[...b.grid.obstacle],occupants:Array.from(b._occ,u=>u?.id ?? null),enemiesDirty:!!b._enemiesDirty,
      buckets:b._ebUsed.map(k=>[k,b._eb[k].map(u=>u.id)]), tileBuckets:b._etUsed.map(k=>[k,b._et[k].map(u=>u.id)]),
      endRequested:!!b._endReq,allyTargets:[...(b._allyTargets ?? [])].map(u=>u.id)},
    spawnConfig, terrain:offlineTerrain(b), entitySeq:b._idSeq, deploySeq:b._deploySeq, spawnSeq:b._spawnSeq, total:b.total, sharedBoss:!!b.sharedBoss,
    nextBuffSeq:offlineBuffSeq(), dpMax:b.flags.dpMax, dpPerSec:b.flags.dpPerSec, recordEvents:b.recordEvents,
    pending:b._pending.map(p=>({at:p.time, key:p.enemyKey, routeIndex:p.routeIndex, explicitRoute:p.route ? normalizeRoute(p.route) : null,
      mods:p.mods, pos:p.pos, source:p.sourcePlayerId, owner:p.ownerPlayerId, bounty:p.bounty, tag:p.tag,
      count:p.countInTotal ?? null, inTotal:p.inTotal, precounted:p.precounted})), events:b._evq,
    attackCommit:b._attackCommit ? [...b._attackCommit].map(([id,targets])=>[id,targets.map(t=>t.id)]) : null,
    units:b.units.map(unit), allies:b.allyUnits.map(u=>u.id), enemies:b.enemies.map(u=>u.id),
    players:b.players.map(p=>({id:p.playerId, half:p.half ?? null, dp:p.dp, total:b._perPlayer[p.playerId].total, healing:b._perPlayer[p.playerId].healingDone,
      counters:{bonds:abilityData(p.bonds),...abilityData(Object.fromEntries(Object.entries(b._perPlayer[p.playerId]).filter(([k])=>k!=='total'&&k!=='healingDone')))}})),
    timers:b._sched.map(s=>({seq:s.seq, owner:s.owner?.id ?? null, interval:s.interval, count:s.count ?? null,
      ...(s.holdsBattle?{holdsBattle:true}:{}),
      members:(originals.get(s) ?? s.fn)[Symbol.for('ash.offline.members')] ?? null,
      due:s.due, cancelled:s.cancelled, rule:replacementTimer(s) ?? (originals.get(s)??s.fn)[Symbol.for('ash.offline.sand.pulse')] ?? s[Symbol.for('ash.offline.rider')] ?? s[Symbol.for('ash.offline.mirror')] ?? s[Symbol.for('ash.offline.street')] ?? (s[Symbol.for('ash.offline.shell')]?abilityData(s[Symbol.for('ash.offline.shell')]):null) ?? (originals.get(s)??s.fn)[Symbol.for('ash.wind.rule')] ?? rules.get(s) ?? (symbol(originals.get(s)??s.fn)==='c4dd153783b100f1309fb0aa37b8ffc5fb00c84cd40444f292dc47acd820c778' && s.owner?.skill?.kind==='passive' ? {kind:'passive_animation_end'} : null) ?? (symbol(originals.get(s)??s.fn)==='55894107a2d8f92994afe5b29f2e3f98b371e8b6f77f1a5f6b5ec2d61a04a370' && spawnConfig.summons?.[s.owner?.defId]
        ? {kind:'self_loss',ratio:spawnConfig.summons[s.owner.defId].bleed} : {kind:'unknown',symbol:symbol(originals.get(s)??s.fn)})})),
    hooks:Object.fromEntries(Object.entries(b._hooks)
      .filter(([,list])=>!list.length || list.some(h=>!externalHooks.has(h)))
      .map(([name,list])=>[name,list.filter(h=>!externalHooks.has(h)).map(hook)])),
  });
}
return {state,originals,rules,symbol,enemyTrace,allyTrace,machineRule};
}
const {state,originals,rules,symbol,enemyTrace,allyTrace,machineRule}=await createFieldExporter(b,bossField);
function save(name, value) {
  writeFileSync(join(dir, name + '.json.gz'), gzipSync(JSON.stringify(value)));
}
const boundaries = [];
const input = state();
if(domainOption){assert.equal(+tick,0);save(domain,input);process.exit(0);}
if(setupOption) {
  assert.equal(+tick,0);
  assert.ok(setupCount<=input.units.length);
  const units=input.units.slice(0,setupCount);
  save('registered',{units,pieces:Object.fromEntries(units.map(u=>[u.id,input.opening.pieces[u.id]])),
    hooks:input.hooks,nextBuffSeq:input.nextBuffSeq,timers:input.timers,schedulerSeq:input.lifecycle.schedulerSeq});
  process.exit(0);
}
save('input',{entry:'tick', state:input});
// Fingerprints group identical bodies. Each registration retains its owner and order.
// Distinct closures with the same body can still carry different captures.
const unresolved = [];
for (const t of input.timers) {
  if (t.rule.kind === 'unknown') unresolved.push({site:`scheduled[${t.seq}]`,owner:t.owner,symbol:t.rule.symbol});
}
for (const [name, list] of Object.entries(input.hooks)) {
  for (const [i, h] of list.entries()) {
    if (h.rule.kind === 'unknown') unresolved.push({site:`hooks.${name}[${i}]`,owner:h.owner,symbol:h.rule.symbol});
  }
}
for (const u of b.units) {
  for (const [i,a] of (u.mem?.ab?.list ?? []).entries()) for (const [name,value] of Object.entries(a)) {
    if (typeof value === 'function') unresolved.push({site:`abilities[${i}].${name}`,owner:u.id,symbol:symbol(value)});
  }
  for (const buff of u.buffs) for (const [name,value] of Object.entries(buff)) {
    if (typeof value === 'function') unresolved.push({site:`buffs[${buff.seq}].${name}`,owner:u.id,symbol:symbol(value)});
  }
  for (const [name,value] of Object.entries(u.skill?.spec ?? {})) {
    if (typeof value === 'function') unresolved.push({site:`skill.spec.${name}`,owner:u.id,symbol:symbol(value)});
  }
}
for (const p of b.projectiles.list) {
  if (p.onHit) unresolved.push({site:`projectiles[${p.id}].onHit`,owner:p.source?.id,symbol:symbol(p.onHit)});
}
writeFileSync(join(dir,'callbacks.json'), JSON.stringify({field:+which,tick:+tick,unresolved},null,2)+'\n');
const runScheduled = b._runScheduled;
b._runScheduled = function(...args) {
  for (const s of this._sched) {
    if (originals.has(s)) continue;
    const fn = s.fn;
    originals.set(s,fn);
    s.fn = function(...args) {
      boundaries.push({at:'enter',seq:s.seq,state:state()});
      const result = fn.apply(this,args);
      boundaries.push({at:'return',seq:s.seq,state:state()});
      return result;
    };
  }
  return runScheduled.apply(this,args);
};
const phase = b._phase;
const clamp = b._clampPos;
b._v7Trace = (at,u) => boundaries.push({at,seq:u.id,state:structuredClone(enemyTrace(u))});
b._v7Ally=(at,u)=>boundaries.push({at,seq:u.id,state:structuredClone(allyTrace(u))});
// Optional individual callback snapshots retain the source's current runtime state and RNG.
if(process.env.ASH_V7_CAPTURE_COVERAGE) {
  const seen=new Set();
  b._v7Registration=(name,h,ctx,i,at)=>{
    if(name!=='deploy')return;
    const rule=rules.get(h)??machineRule(h);
    if(rule?.kind==='deploy_bond'){
      const active=rule.effect==='kazimierz'?ctx.unit.kind==='op' && ctx.unit.ownerId===rule.layers.player:
        rule.effect==='garrison_start'?rule.rows.some(r=>r.id===ctx.unit.id):
        rule.effect==='kaz_window'?ctx.unit.ownerId===rule.player && unitBonds(ctx.unit).includes('kazimierzShip'):
        rule.effect==='ration_sp'?ctx.unit===h.owner:rule.members.includes(ctx.unit.id);
      if(!active)return;
    }else if(!['wildfire','injury_aura','deploy_talent','conditional_stat','librator','stylist'].includes(rule?.kind)||ctx.unit!==h.owner)return;
    const key=rule.kind==='conditional_stat'?'toggle-'+rule.condition:rule.mode??rule.effect??rule.kind;
    if(seen.has(key))return;
    if(at==='before')save(key+'-input',{entry:'deploy_hook',state:state()});
    else {
      save(key+'-result',{index:i,target:ctx.unit.id,initial:!!ctx.initial,state:state()});
      seen.add(key);
    }
  };
}
const registrationObserver=b._v7Registration;
b._v7Registration=(name,h,ctx,i,at)=>{
  if(name==='deploy' && h.owner===ctx.unit && rules.get(h)?.descriptor?.wolf)
    boundaries.push({at:at==='before'?'wolfDeployStart':'wolfDeployEnd',seq:ctx.unit.id,state:state()});
  registrationObserver?.(name,h,ctx,i,at);
};
b._v7Hook=seq=>boundaries.push({at:'tickHandler',seq,state:state()});
b._clampPos = function(u) {
  const result = clamp.call(this,u);
  if (inEnemies) this._v7Trace('enemyEnd',u);
  return result;
};
let inEnemies = false;
const emit = b.emit;
const spawnToken = b.spawnToken;
const setupUnit = b._setupUnit;
b._setupUnit = function(u, ...args) {
  const trace = inAllies && u.kind === 'token' && u.mem.lethaniaPursuit;
  if (trace) boundaries.push({at:'tokenAllocated',seq:u.id,state:state()});
  const result=setupUnit.call(this,u,...args);
  if (trace) boundaries.push({at:'tokenSetup',seq:u.id,state:state()});
  return result;
};
b.spawnToken = function(owner, key, r, c, opts) {
  if (inAllies && opts?.lethaniaPursuit)
    boundaries.push({at:`summon:${owner}:${key}@${r},${c}`,state:state()});
  return spawnToken.apply(this,arguments);
};
const event = b._ev;
let spawning = false;
let inAllies=false,openingPhase=false;
b._ev = function(tuple) {
  const result = event.call(this,tuple);
  if(inAllies && this.recordEvents && tuple[0]==='atk'){
    const u=this.units.find(u=>u.id===tuple[1]), t=this.units.find(t=>t.id===tuple[2]);
    boundaries.push({at:'allyTarget',seq:u.id,state:{target:t.id,targetHp:t.hp,sourceDamage:u.stats.dmg,attacks:u.stats.attacks,
      events:this._evq.length,rng:this.rng.state(),attackSeq:this._attackSeq}});
  }
  if (spawning && tuple[0] === 'spawn' && tuple[1].kind === 'enemy') {
    boundaries.push({at:'spawnAllocated',seq:tuple[1].id,state:state()});
  }
  return result;
};
b.emit = function(name, ctx) {
  if (inAllies && name === 'death' && ctx.unit.side === 'enemy')
    boundaries.push({at:'enemyRemoved',seq:ctx.unit.id,state:state()});
  const token = inAllies && name==='deploy' && ctx.unit.kind==='token' && ctx.unit.mem.lethaniaPursuit;
  if (token) boundaries.push({at:'tokenDeploy',seq:ctx.unit.id,state:state()});
  const result = emit.call(this,name,ctx);
  if(openingPhase && name==="deploy") boundaries.push({at:"initialDeploy",seq:ctx.unit.id,state:state()});
  if (token) boundaries.push({at:'tokenDeployed',seq:ctx.unit.id,state:state()});
  if (spawning && name === 'deploy' && ctx.unit.side === 'enemy') boundaries.push({at:name,seq:ctx.unit.id,state:state()});
  if (spawning && name === 'enemySpawn') boundaries.push({at:name,seq:ctx.enemy.id,state:state()});
  return result;
};
b._phase = function(name, fn) {
  inEnemies = name === 'enemies';
  inAllies=name==='allies';openingPhase=name==='start';
  spawning = name === 'spawns';
  if (name === 'buffs') save('buff-input', {entry:'buffs', state:state()});
  const out = phase.call(this,name,fn);
  inEnemies = false;
  inAllies=false;openingPhase=false;
  spawning = false;
  boundaries.push({at:name,state:state()});
  return out;
};
b.step();
boundaries.push({at:'tickEnd',state:state()});
drain();
delete b._phase;
b.emit = emit;
delete b.spawnToken;
delete b._setupUnit;
delete b._ev;
delete b._v7Trace;
delete b._v7Ally;
delete b._v7Hook;
delete b._v7Registration;
delete b._clampPos;
b._runScheduled = runScheduled;
for (const [s,fn] of originals) s.fn = fn;
save('expected', boundaries);
// Pin the *whole* oracle trajectory, including any observer effect.
function saveFrame() {
  if(b.tickCount-Number(tick)>frameCount)return;
  const folder=join(dir,'frames');
  mkdirSync(folder,{recursive:true});
  writeFileSync(join(folder,b.tickCount+'.json.gz'),gzipSync(JSON.stringify(state())));
}
if(frameCount)saveFrame();
if (bossField) {
  const {before,sharesBefore,...expected} = bossField.firstStep;
  const observed = {after:b.sharedBoss.hp,sharesAfter:[...b.sharedBoss.byPlayer],rng:b.rng.state(),tick:b.tickCount,
    total:b.total,killed:b.killed,resolved:b.resolved,entities:b.units.length};
  if (Number(tick) === 0) assert.deepEqual(observed,expected);
  if (bossOrder) {
    if (matchClock) matchClock.afterStep();
    while (!b.finished && (matchClock || b.tickCount < bossField.ticks)) {
      b.step();
      drain();
      if(frameCount)saveFrame();
      matchClock?.afterStep();
    }
    assert.equal(b.tickCount,bossField.ticks);
    assert.equal(bossOrder.digest('hex'),bossGroup.orderSha256);
    // FieldRunner checks the team LP after stepping all live fields. The final
    // post-step frame and the external forceEnd boundary are distinct snapshots.
    if (matchClock) {
      assert.deepEqual(matchClock.changes,bossGroup.lpChanges);
      assert.equal(b.finished,true);
      assert.equal(b.sharedBoss.hp,bossGroup.finalHp);
      assert.deepEqual([...b.sharedBoss.byPlayer],bossGroup.byPlayer);
      assert.equal(b.rng.state(),bossField.rng);
      assert.deepEqual(JSON.parse(JSON.stringify(b.result())),bossField.result);
      save('match-end',state());
    }

  }
  assert.equal(b.errorCount,0);
  const opening = {revision,field:b.fieldId,fieldId:b.fieldId,fieldSeed:options.seed,kind:b.kind,tick:Number(tick),
    scope:frameCount > 1 ? 'continuous field frames' : 'single diagnostic tick',observed};
  writeFileSync(join(dir,'manifest.json'), JSON.stringify(opening)+'\n');
  console.log(JSON.stringify(opening));
  process.exit(0);
}
while (!b.finished) { b.step(); drain(); if(frameCount)saveFrame(); }
const terminal = createHash('sha256').update(JSON.stringify(b.result())).digest('hex');
assert.equal(b.errorCount, 0);
if (archivedTrajectory) {
  assert.deepEqual([terminal,b.tickCount,b.rng.state()], [row.terminalSha256,row.ticks,row.finalFieldRng]);
  assert.deepEqual([entityPeak.entities,summonPeak.summons], [row.peakEntities,row.peakSummons]);
}
const manifest = {revision, field:+which, fieldId:row.fieldId, round:row.round, fieldSeed:options.seed,
  matchSeed:row.matchSeed, tick:+tick, terminalTicks:b.tickCount, terminal, finalRng:b.rng.state(),
  archivedTrajectory, entityPeak, summonPeak, terminalRoster:{
    entries:b.units.length,alive:b.units.filter(u=>u.alive).length,active:b.units.filter(u=>u.alive&&u.deployed&&!u.hidden).length,
    activeEnemies:b.enemies.filter(u=>u.alive&&u.deployed&&!u.hidden).length,liveSummons:b.allyUnits.filter(u=>u.alive&&u.kind==='token').length}};
writeFileSync(join(dir,'manifest.json'), JSON.stringify(manifest)+'\n');
console.log(JSON.stringify(manifest));
