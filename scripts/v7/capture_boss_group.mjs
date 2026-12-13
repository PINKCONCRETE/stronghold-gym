// Offline coupled oracle from frozen match constructors, in original construction and field-runner order.
import assert from 'node:assert/strict';
import {createHash} from 'node:crypto';
import {writeFileSync} from 'node:fs';
import {join} from 'node:path';
import {gzipSync} from 'node:zlib';

export async function captureBossGroup({group,data,source,Battle,createFieldExporter,dir,frames,team,revision}) {
  const {SharedBossPool}=await import('../../third_party/stronghold-protocol/server/match/finalAssault.js');
  const {GameData}=await import('../../third_party/stronghold-protocol/server/match/gamedata.js');
  const {MatchBoss}=await import('../../third_party/stronghold-protocol/server/match/match/bossRounds.js');
  const {FieldRunner}=await import('../../third_party/stronghold-protocol/server/match/fields.js');
  const save=(file,value)=>writeFileSync(join(dir,file+'.json.gz'),gzipSync(JSON.stringify(value)));
  const gd=new GameData(data,group.fields[0].initial.modeId);
  const players=group.fields.flatMap(f=>f.initial.players);
  const lp=players[0].lpForBoss;
  assert.ok(Number.isFinite(lp) && players.every(p=>p.lpForBoss===lp));
  const pool=new SharedBossPool(group.maxHp);
  pool.hp=group.hp;
  // Older constructor archives predate the overtime-policy field. Their invocation must identify the team.
  const overtimeAfterReal=group.config?.overtimeAfterReal ?? (()=>{
    assert.ok(['with-bot','human'].includes(team),'Specify --boss-team=with-bot or --boss-team=human for legacy archives');
    return players.length>1 && team==='with-bot' ? gd.bossOvertimeAfterReal : gd.bossLevelTime(group.round)||gd.bossOvertimeAfterReal;
  })();
  const config={teamLp:lp,combatTimeScale:gd.combatTimeScale,overtimeAfterReal,overtimeDrainPerSec:gd.bossOvertimeDrainReal};
  const weights=group.config?.seatEntryLp;
  if(weights)config.seatEntryLp=weights;
  if(group.config)assert.deepEqual(group.config,config);
  const seats=weights?.map((weight,seat)=>weight==null?null:{seat,lpAtFinal:weight,lp:weight,dirty(){}});
  const seatValues=()=>seats?.map(p=>p?.lp??null);
  const match=Object.assign(new MatchBoss(),{gd,bossPool:pool,teamLp:lp,bossOvertimeStartReal:overtimeAfterReal,
    alivePlayers:()=>seats?.filter(Boolean)??[],overtimeApplied:0,markPublic(){},flush(){},reportError(where,error){throw Error(where,{cause:error});}});
  match._syncTeamLp();
  const entries=group.fields.map(f=>{
    const battle=new Battle({...f.initial,data:source,logger:{},sharedBoss:pool});
    assert.equal(battle.rng.state(),f.initialFieldRng);
    const externalHooks=new Set([
      battle.on('enemyLeak',ctx=>match._bossLeak(ctx?.enemy),{priority:-1000,owner:'match'}),
      battle.on('lpLoss',ctx=>match._teamLpLoss(ctx?.amount),{priority:-1000,owner:'match'}),
    ]);
    return {fieldId:f.fieldId,kind:battle.kind,players:f.initial.players.map(p=>p.playerId),battle,externalHooks};
  });
  match.fields=entries;
  const order=createHash('sha256');
  let steps=0,firstDamage=null;
  const firstSweep=[];
  const checkpoints=[];
  let observedLp=lp;
  const lpChanges=[], seatLpChanges=[];
  const states=[];
  const skillPhases = new Set();
  for(const [i,e] of entries.entries()){
    const {battle:b}=e;
    const exporter=await createFieldExporter(b,group.fields[i],e.externalHooks);
    states.push(exporter.state);
    if(process.env.ASH_V7_CAPTURE_POOL_TICK){
      const select=Number(process.env.ASH_V7_CAPTURE_POOL_TICK);
      if(!Number.isSafeInteger(select)||select<0)throw Error('Invalid audited tick');
      const prefix='pool-tick-'+e.fieldId, emit=b.emit, step=b.step;
      let recording=false, rows=[];
      b.step=function(...args){
        recording=this.tickCount===select;
        if(recording) save(prefix+'-input',{entry:'tick',state:exporter.state()});
        const result=step.apply(this,args);
        if(recording){rows.push({at:'tickEnd',state:exporter.state()});save(prefix+'-checkpoints',rows);recording=false;rows=[];}
        return result;
      };
      b.emit=function(name,ctx){
        if(recording && name==='damaged' && ctx.target?.bossPool && ctx.amount>0){
          rows.push({at:'poolHit',seq:ctx.target.id,state:exporter.state()});
        }
        const result=emit.call(this,name,ctx);
        if(recording && name==='enemySpawn'){
          rows.push({at:name,seq:ctx.enemy.id,state:exporter.state()});
        }
        return result;
      };
    }
    if(process.env.ASH_V7_CAPTURE_SPLIT_DEATH){
      const emit=b.emit;
      let captured=false;
      b.emit=function(name,ctx){
        const parts=ctx?.unit?.mem?.ab?.list;
        if(captured || name!=='death' || ctx.reason!=='killed' || !parts?.some(p=>p.death &&
            createHash('sha256').update(p.death.toString().replaceAll('\r\n','\n')).digest('hex')===
            'ccdd5d30af33e08bc4efa220d8682482c5a8265be78bdb463f59d782f3ba80fb'))return emit.call(this,name,ctx);
        captured=true;
        const prefix='split-death-'+e.fieldId;
        save(prefix+'-before',{entry:'death-phase',state:exporter.state()});
        const result=emit.call(this,name,ctx);
        save(prefix+'-after',{victim:ctx.unit.id,killer:ctx.killer?.id??null,state:exporter.state()});
        return result;
      };
    }
    if(process.env.ASH_V7_CAPTURE_SAND_PULSE){
      const original=b._runScheduled, seen=new Set();
      b._runScheduled=function(...args){
        if(seen.size<3) for(const timer of this._sched){
          const fn=timer.fn, rule=fn[Symbol.for('ash.offline.sand.pulse')];
          if(!rule || exporter.originals.has(timer) || timer.due>this.time+1e-9) continue;
          exporter.originals.set(timer,fn);
          timer.fn=(...params)=>{
            const before=exporter.state(), result=fn(...params), after=exporter.state();
            const rearmed=after.lifecycle.schedulerSeq>before.lifecycle.schedulerSeq;
            const hit=before.units.find(u=>u.id===rule.victim)?.taken!==after.units.find(u=>u.id===rule.victim)?.taken;
            const phase=hit?'sand-hit':rearmed?'sand-rearm':'sand-stale';
            if(!seen.has(phase)){
              seen.add(phase);
              save(phase+'-before',{entry:'callback',state:before});
              save(phase+'-after',{seq:timer.seq,state:after});
            }
            return result;
          };
        }
        return original.apply(this,args);
      };
    }
    if(process.env.ASH_V7_CAPTURE_PROJECTILE_SLOW) for(const u of b.allyUnits){
      const sk=u.skill;
      if(sk?.id!=='skchr_logos_3') continue;
      const original=sk.tick;
      sk.tick=function(dt){
        if(!this.active || skillPhases.has('shot-slow') && skillPhases.has('shot-expiry')) return original.call(this,dt);
        const enemyShots=b.projectiles.list.filter(p=>p.source?.side==='enemy' && p.speedChangeable);
        const inside=enemyShots.some(p=>u.rangeKeySet?.has(Math.round(p.y)*21+Math.round(p.x)));
        const phase=this.timeLeft<=dt+1e-9?'shot-expiry':inside?'shot-slow':null;
        if(!phase || skillPhases.has(phase)) return original.call(this,dt);
        skillPhases.add(phase);
        save(phase+'-before',{entry:'skill-tick',state:states[i]()});
        const result=original.call(this,dt);
        save(phase+'-after',{owner:u.id,state:states[i]()});
        return result;
      };
    }
    if(process.env.ASH_V7_CAPTURE_VIGIL) for(const u of b.allyUnits){
      const sk=u.skill;
      if(!sk || !sk.spec?.onTick || createHash('sha256').update(sk.spec.onTick.toString().replaceAll('\r\n','\n')).digest('hex')
          !== '1fcf159880806490415620ff3d01810b861164e7ae255c82d3932babe0be1560') continue;
      const original=sk.tick;
      sk.tick=function(dt){
        if(!this.active || skillPhases.size===3) return original.call(this,dt);
        const phase=this.timeLeft<=dt+1e-9?'expiry':
          u.mem.vigilAcc+dt>=this.bb.interval-1e-9 && u.mem.vigilDp+this.bb.cost<=this.bb.value+1e-9?'grant':'clock';
        if(skillPhases.has(phase))return original.call(this,dt);
        skillPhases.add(phase);
        save('vigil-'+phase+'-before',{entry:'skill-tick',state:states[i]()});
        const result=original.call(this,dt);
        save('vigil-'+phase+'-after',{owner:u.id,state:states[i]()});
        return result;
      };
    }
    const sync=b._bossSync;
    if(process.env.ASH_V7_CAPTURE_DEPLETION==='1') b._bossSync=function(...args) {
      const depleted=pool.hp<=0 && this.enemies.some(u=>u.alive && u.bossPool);
      if (depleted) {
        save('depleted-'+e.fieldId+'-input',{entry:'bossSync',state:states[i]()});
        save('depleted-'+e.fieldId+'-hooks',Object.fromEntries(['kill','death'].map(k=>[k,
          (this._hooks[k]||[]).map(h=>({owner:h.owner?.id,source:h.fn.toString()}))])));
      }
      const value=sync.apply(this,args);
      if (depleted) save('depleted-'+e.fieldId+'-after',states[i]());
      return value;
    };
    const original=b.step;
    b.step=function(...args){
      const tick=this.tickCount,before=pool.hp,sharesBefore=tick===0?[...pool.byPlayer]:null;
      const result=original.apply(this,args);
      assert.equal(this.tickCount,tick+1);
      steps++;
      order.update(JSON.stringify([e.fieldId,tick,this.rng.state(),before,pool.hp])+'\n');
      if(tick===0){
        firstSweep.push(e.fieldId);
        assert.deepEqual({before,sharesBefore,after:pool.hp,sharesAfter:[...pool.byPlayer],rng:this.rng.state(),
          tick:this.tickCount,total:this.total,killed:this.killed,resolved:this.resolved,entities:this.units.length},group.fields[i].firstStep);
      }
      if(!firstDamage && before!==pool.hp){
        firstDamage={step:steps,fieldId:e.fieldId,tick,before,after:pool.hp};
        assert.deepEqual(firstDamage,group.firstDamage);
      }
      return result;
    };
  }
  const initial=states.map(state=>({entry:'tick',state:state()}));
  const signature=s=>[s.nextBuffSeq,s.lifecycle.schedulerSeq,s.lifecycle.projectileSeq];
  assert.ok(initial.every(f=>f.state.tick===0 && !f.state.lifecycle.started));
  for(const f of initial)assert.deepEqual(signature(f.state),signature(initial[0].state));
  save('input',{config,fields:initial});
  const runner=new FieldRunner(match,entries,{emit:false,onDone(){},onTick:r=>match._bossTick(r)});
  const tail = Number(process.env.ASH_V7_TAIL_SWEEPS ?? 0);
  assert.ok(Number.isSafeInteger(tail) && tail >= 0);
  const lastSweep = Math.max(...group.fields.map(f=>f.ticks));
  const damages = new Map(group.damageChanges ?? []);
  let playersAtSweep = group.finalAssault?.players;
  while(!runner.done){
    runner._tick();
    runner._checkDone();
    if(observedLp!==match.teamLp){
      observedLp=match.teamLp;
      lpChanges.push([runner.ticks,observedLp]);
      if(seats)seatLpChanges.push([runner.ticks,seatValues()]);
    }
    if(damages.has(runner.ticks))
      playersAtSweep=playersAtSweep.map((p,i)=>({...p,bossDamage:damages.get(runner.ticks)[i]}));
    if(tail && runner.ticks===lastSweep-tail){
      const fields=states.map(state=>({entry:'tick',state:state()}));
      if(process.env.ASH_V7_CAPTURE_HOOKS==='1') {
        for(const {fieldId,battle} of entries){
          save('tail-timers-'+fieldId,battle._sched.map(t=>({seq:t.seq,source:t.fn.toString()})));
          save('tail-hooks-'+fieldId,Object.fromEntries(Object.entries(battle._hooks).map(([name,list])=>[name,
            list.map(h=>({owner:h.owner?.id,source:h.fn.toString()}))])));
        }
      }
      save('tail-input',{config:{...config,teamLp:match.teamLp},fields,tick:runner.ticks,
        overtimeApplied:match.overtimeApplied,...(playersAtSweep?{finalAssault:{...group.finalAssault,players:playersAtSweep}}:{})});
    }
    if((tail && runner.ticks>lastSweep-tail) || runner.ticks<=frames || (firstDamage && runner.ticks===firstDamage.tick+1)){
      const snapshots=states.map(state=>state());
      const name='sweep-'+runner.ticks;
      save(name,{at:'sweep',tick:runner.ticks,teamLp:match.teamLp,hp:pool.hp,shares:[...pool.byPlayer],overtimeApplied:match.overtimeApplied,...(seats?{seatLp:seatValues()}:{}),...(tail && playersAtSweep?{matchPlayers:playersAtSweep}:{}),fields:snapshots});
      checkpoints.push({sweep:runner.ticks,steps,file:name+'.json.gz',hp:pool.hp,byPlayer:[...pool.byPlayer],
        teamLp:match.teamLp,globalSeq:signature(snapshots[0]),rng:entries.map(e=>e.battle.rng.state())});
    }
    assert.ok(steps<=group.steps,'Frozen match remained live beyond its recorded steps');
  }
  if(group.lpChanges)assert.deepEqual(lpChanges,group.lpChanges);
  if(group.seatLpChanges)assert.deepEqual(seatLpChanges,group.seatLpChanges);
  assert.deepEqual(firstSweep,group.firstSweep);
  assert.deepEqual(firstDamage,group.firstDamage);
  assert.equal(steps,group.steps);
  const orderSha256=order.digest('hex');
  assert.equal(orderSha256,group.orderSha256);
  assert.equal(pool.hp,group.finalHp);
  assert.deepEqual([...pool.byPlayer],group.byPlayer);
  for(const [i,{battle:b}] of entries.entries()){
    assert.equal(b.errorCount,0);
    assert.equal(b.tickCount,group.fields[i].ticks);
    assert.equal(b.rng.state(),group.fields[i].rng);
    assert.deepEqual(JSON.parse(JSON.stringify(b.result())),group.fields[i].result);
  }
  const report={revision,config,fieldOrder:firstSweep,initialSeq:signature(initial[0].state),checkpoints,
    firstDamage,steps,...(seats?{seatLp:seatValues(),seatLpChanges}:{}),sweeps:runner.ticks,orderSha256,teamLp:match.teamLp,hp:pool.hp,byPlayer:[...pool.byPlayer],
    fields:entries.map(({battle:b})=>({fieldId:b.fieldId,tick:b.tickCount,rng:b.rng.state(),reason:b.result().reason}))};
  writeFileSync(join(dir,'manifest.json'),JSON.stringify(report,null,2)+'\n');
  console.log(JSON.stringify(report));
}
