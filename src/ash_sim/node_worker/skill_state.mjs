// Numeric skill-state transitions on the fixed V3_1_1 rules. Skills may re-enter
// from hooks; all native results are written back before any observable JS callback.
// SPDX-License-Identifier: GPL-3.0-or-later
import {AUTO_OP_COOLDOWN} from '../../../third_party/stronghold-protocol/server/sim/constants.js';

const validCapacity = skill => Number.isInteger(skill.maxCharges) && skill.maxCharges>=1 && skill.maxCharges<=64;
const resourceReason = reason => reason==='bond' || reason==='talent' || reason==='skill';
export const skillCounts=process.env.ASH_SKILL_COUNTS==='1'
  ? {normalize:0, gains:0, casts:0, gainHookFallbacks:0} : null;

export function installSkillState(SkillRuntime,native) {
  const proto=SkillRuntime.prototype;
  const normalize=proto._normalize, gain=proto.gainSp, activate=proto.activate;
  // One scratch region per JS isolate. No native call retains it or invokes JS.
  const state=new Float64Array(4);
  function recharge(skill,cost,amount,normalizeOnly) {
    state[0]=skill.sp;
    state[1]=skill.charges;
    if(native.ash_skill_recharge(state,skill.maxCharges,cost,amount,normalizeOnly)!==0) return false;
    if(skillCounts) skillCounts[normalizeOnly?'normalize':'gains']++;
    skill.sp=state[0];
    skill.charges=state[1];
    return true;
  }
  proto._normalize=function() {
    if(this.noSkill || this.kind==='passive') return;
    if(!validCapacity(this) || !recharge(this,this.spCost,0,1)) normalize.call(this);
  };
  proto.gainSp=function(amount,reason='time',silent=false,options={}) {
    if(this.noSkill || this.kind==='passive' || !(amount>0)) return 0;
    // A spGain hook can change the cost, remove the skill or re-enter before the
    // gain takes effect. The authoritative hook path owns its full transition.
    if(!silent && this.battle._hooks.spGain) {
      if(skillCounts) skillCounts.gainHookFallbacks++;
      return gain.call(this,amount,reason,silent,options);
    }
    if(!validCapacity(this) || !Number.isFinite(amount)) return gain.call(this,amount,reason,silent,options);
    if(reason!=='init' && !options.ignoreLock &&
       ((this.active && this.isTimed) || this.unit.s.flags.noSp)) return 0;
    const cost=this.spCost;
    if(cost<=0 || (this.charges>=this.maxCharges && this.sp>=cost)) return 0;
    const notify=resourceReason(reason);
    const before=notify ? this.spTotal : 0;
    if(!recharge(this,cost,amount,0)) return gain.call(this,amount,reason,silent,options);
    if(notify) this.battle.resourceNumber?.(this.unit,'sp',this.spTotal-before,reason);
    return amount;
  };
  proto.activate=function(reason='manual',options={}) {
    const free=!!options.free;
    if(this.noSkill || this.kind==='passive' || (!free && !this.ready) ||
       (this.active && this.isTimed) || !this.unit.alive || !this.unit.deployed) return false;
    if(!validCapacity(this)) return activate.call(this,reason,options);
    const kind=this.kind==='duration'?1:this.kind==='ammo'?2:this.kind==='toggle'?3:0;
    state[0]=this.sp;
    state[1]=this.charges;
    if(native.ash_skill_begin(state,this.maxCharges,kind,Number(free),this.duration,this.ammo)!==0)
      return activate.call(this,reason,options);
    if(skillCounts) skillCounts.casts++;
    const b=this.battle,u=this.unit;
    this.sp=state[0];
    this.charges=state[1];
    this.activations++;
    this.lastStart=b.time;
    if(this.manual) this.opReadyAt=b.time+AUTO_OP_COOLDOWN;
    this.active=true;
    if(kind) {
      this.timeLeft=state[2];
      this.ammoLeft=this.ammoMax=state[3];
      this._applyMods();
    } else {
      this.pending=!!this.spec.attack;
      if(this.spec.mods || this.spec.flags || this.spec.targeting) this._applyMods();
    }
    b._ev(['skill',u.id,1]);
    u.skillAnimUntil=b.time+0.5;
    this._call('onStart',{reason});
    if(b._hooks.skillStart) b.emit('skillStart',{unit:u,skill:this,reason});
    if(this.active && this.ammoLeft>this.ammoMax) this.ammoMax=this.ammoLeft;
    if(!this.isTimed && !this.pending) {
      this.end('instant');
      if(!this.active && !this.spec.attack && !this._beforeAttack && u.alive && u.s.interval>0)
        this.nextCastAt=b.time+u.s.interval;
    }
    return true;
  };
}
