// Compare the actual frozen methods and the hybrid methods, including synchronous callbacks.
import assert from 'node:assert/strict';
import {dlopen} from 'node:ffi';
import {SkillRuntime} from '../third_party/stronghold-protocol/server/sim/skills.js';
import {installSkillState} from '../src/ash_sim/node_worker/skill_state.mjs';

const signature=(...args)=>({return:'i32',arguments:args});
const lib=dlopen(process.argv[2],{
  ash_skill_recharge:signature('buffer','u32','f64','f64','u8'),
  ash_skill_begin:signature('buffer','u32','u8','u8','f64','f64'),
});
class Hybrid extends SkillRuntime {}
installSkillState(Hybrid,lib.functions);

const state=s=>[s.sp,s.charges,s.active,s.pending,s.activations,s.opReadyAt,s.lastStart,
  s.timeLeft,s.ammoLeft,s.ammoMax,s.nextCastAt,s.unit.skillAnimUntil,s.spTotal];
function run(type, config, operation) {
  const {max=2,kind='duration',sp=0,charges=0,cost=10,active=false,noSp=false,live=true,
    hook=false,attack=false,noSkill=false,stopInStart=false,duration=2,ammo=3}=config;
  const log=[];
  const unit={id:11,alive:live,deployed:true,s:{flags:{noSp},spCostFlat:0,interval:1.75}};
  const battle={time:11.5,_hooks:{spGain:hook,skillStart:true,skillEnd:true},
    _ev:event=>log.push(event),after:(t)=>log.push(['after',t]),removeBuff:()=>log.push(['remove']),
    resourceNumber:(_u,key,value,reason)=>log.push([key,value,reason]),
    emit(name,ctx) {
      log.push([name,ctx.amount,ctx.reason,...state(ctx.skill)]);
      if(name==='spGain') {
        ctx.amount*=0.7;
        ctx.skill.spCostMul=0.5;
      }
      if(name==='skillStart' && ctx.skill.kind==='ammo') ctx.skill.ammoLeft+=2;
    }};
  const s=Object.assign(Object.create(type.prototype),{unit,battle,kind,noSkill,
    maxCharges:max,baseSpCost:cost,_spCostMul:1,sp,charges,active,manual:true,duration,ammo,
    spec:{attack},opReadyAt:0,nextCastAt:0,pending:false,activations:0,
    timeLeft:0,ammoLeft:0,ammoMax:0,_applyMods(){log.push(['apply',...state(this)]);},
    _call(fn,{reason}){log.push([fn,reason,...state(this)]);if(fn==='onStart'&&stopInStart)this.end('callback');}});
  const result=operation(s);
  return [result,state(s),log];
}
let cases=0;
function compare(config,operation) {
  assert.deepEqual(run(Hybrid,config,operation),run(SkillRuntime,config,operation),
    'frozen state/callback mismatch: '+JSON.stringify(config));
  cases++;
}
for(const max of [1,2,4,64,65]) for(const charges of [0,1,max]) {
  for(const cost of [0,1,10]) for(const sp of [0,0.25,cost-1e-9,cost-0.5e-9,cost,cost+0.5,2*cost]) {
    const config={max,charges,cost,sp};
    compare(config,s=>s._normalize());
    for(const gain of [1/30,0,3,40,Infinity]) compare(config,s=>s.gainSp(gain,'skill'));
  }
}
for(const active of [false,true]) for(const noSp of [false,true]) for(const hook of [false,true])
  for(const silent of [false,true]) for(const ignoreLock of [false,true]) for(const reason of ['init','time','bond'])
    compare({active,noSp,hook,sp:8},s=>s.gainSp(6,reason,silent,{ignoreLock}));
compare({max:2},s=>{for(let i=0;i<300;i++)s.gainSp(1/30);return s.spTotal;});
for(const kind of ['instant','charges','duration','ammo','toggle','passive'])
  for(const free of [false,true]) for(const charges of [0,1,2])
    for(const active of [false,true]) for(const live of [false,true])
      for(const stopInStart of [false,true]) for(const attack of [false,true])
        compare({kind,charges,active,live,stopInStart,attack,sp:2.5},s=>s.activate('test',{free}));
for(const kind of ['duration','ammo','toggle']) for(const duration of [-1,0,0.002,1,Infinity])
  compare({kind,duration,ammo:0,charges:1},s=>s.activate());
console.log(JSON.stringify({equal:true,cases}));
