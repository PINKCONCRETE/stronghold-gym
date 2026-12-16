import assert from 'node:assert/strict';
import {test} from 'node:test';
import {existsSync} from 'node:fs';
import {installSteps} from '../src/ash_sim/node_worker/exact_steps.mjs';

const sim = new URL('../third_party/stronghold-protocol/server/sim/', import.meta.url);
const available=existsSync(new URL('Battle.js',sim));
const run=available?test:test.skip;
const load=async (name,ref=false)=>import(new URL(name+'.js'+(ref?'?plain':''),sim).href);
if(available){
  const config=installSteps('all');
  await load('Battle');
  assert.equal(config.applied.size,4);
  config.hook.deregister();
}

test('unknown modes are rejected before installation',()=>{
  assert.throws(()=>installSteps('dispatch+bad'),/preset/);
  assert.throws(()=>installSteps('ready+ready'),/preset/);
});

run('unmodified diagnostic callbacks see all step boundaries',async()=>{
  const {BattleLifecycle}=await load('battle/lifecycle');
  const phases=[];
  const b=new BattleLifecycle();
  Object.assign(b,{started:true,_hooks:{tick:true},_toRelease:[],tickCount:0,dt:.25,
    _phase(name){ phases.push(name); },_compactEnemies(){}});
  b.step();
  assert.deepEqual(phases,['scheduled','spawns','dp','buffs','attackCommit','enemies',
    'enemyIndex','allies','rate','projectiles','redeploy','boss','tickHook','endCheck']);
  assert.equal(b.tickCount,1);
});

run('phase errors, forced termination and reentrant step remain isolated',async()=>{
  const play=async ref=>{
    const {BattleLifecycle}=await load('battle/lifecycle',ref);
    const history=[];
    const b=new BattleLifecycle();
    Object.assign(b,{started:true,dt:.5,tickCount:2,_hooks:{},players:[],allyUnits:[],enemies:[],
      _toRelease:[],_internalError(k,e){history.push([k,e.message]);},
      _runScheduled(){this.step();throw new Error('scheduled failure');},
      _processSpawns(){history.push('spawns');},_tickBuffs(){history.push('buffs');this._endReq='timeout';},
      _compactEnemies(){history.push('compact');},forceEnd(reason){history.push(reason);this.finished=true;}
    });
    b.step();
    return [history,b.tickCount,b._stepping,b.finished];
  };
  const actual=await play(false);
  assert.deepEqual(actual,await play(true));
  assert.deepEqual(actual[0],[['scheduled','scheduled failure'],'spawns','buffs','compact','compact','timeout']);
});

run('one hook can remove itself, install a replacement and emit recursively',async()=>{
  const play=async ref=>{
    const {BattleHooks}=await load('battle/hooks',ref);
    const frame=new BattleHooks();
    const history=[];
    const list=[{owner:'old',fn(ctx,b){
      history.push(['outer',b._emitDepth,b._frameOwner[0]]);
      list[0]={owner:'new',fn(v,m){history.push(['new',v.t,m._emitDepth,m._frameOwner[1]]);}};
      b.emit('pulse',{t:2});
      throw new Error('safe');
    }}];
    Object.assign(frame,{_hooks:{pulse:list},_emitDepth:0,_frameCtx:[],_frameName:[],_frameOwner:[],
      _handlerError(...args){history.push([args[0],args[1],args[2].message]);}});
    frame.emit('pulse',{t:1});frame.emit('pulse',{t:3});
    const old=list[0];old.once=true;frame.off=h=>{assert.equal(h,old);list.pop();};
    frame.emit('pulse',{t:4});
    return [history,frame._emitDepth,list.length,frame._frameCtx];
  };
  const a=await play(false);
  assert.deepEqual(a,await play(true));
  assert.equal(a[0].length,5);
  assert.deepEqual(a.slice(1,3),[0,0]);
});

run('periodic ticks, replacement, death, expiry and regeneration agree',async()=>{
  const play=async(ref,kill)=>{
    const {BattleStatus}=await load('battle/status',ref);
    const frame=new BattleStatus();
    const order=[];
    const old={id:4,timeLeft:.3,onTick(){order.push('removed');}};
    const fresh={id:5,timeLeft:.825,onTick(){order.push('new');}};
    const u={alive:true,removed:false,deployed:true,hp:6,s:{maxHp:30,hpRegen:2},buffs:[
      {id:0,timeLeft:Infinity},{id:1,timeLeft:1.2},
      {id:2,timeLeft:2,interval:.3,_acc:0,onTick(){order.push('pulse');}},
      {id:3,timeLeft:.2,onExpire(){order.push('expire');u.buffs.splice(u.buffs.indexOf(old),1,fresh);if(kill)u.alive=false;}},
      old,
    ]};
    Object.assign(frame,{units:[u],_safe(fn){fn();},_removeBuffAt(unit,i){unit.buffs.splice(i,1);},
      heal(a,b,delta){order.push(['heal',delta]);a.hp+=delta;}});
    const rows=[];
    for(let i=0;i<26;i++){
      frame._tickBuffs(.1);
      rows.push([u.alive,u.hp,u._regenAcc,u.buffs.map(x=>[x.id,x.timeLeft,x._acc]),order.slice()]);
    }
    return rows;
  };
  for(const k of [false,true])assert.deepEqual(await play(false,k),await play(true,k));
});
