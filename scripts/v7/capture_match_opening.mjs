// Offline differential fixture. The native runtime receives mode, seat count, seed and player intents only.
import assert from 'node:assert/strict';
import {execFileSync} from 'node:child_process';
import {readFileSync,writeFileSync} from 'node:fs';
import {gzipSync} from 'node:zlib';
import {getVersionData,setData} from '../../third_party/stronghold-protocol/server/data.js';
import {rememberOfficialBounds} from '../../third_party/stronghold-protocol/shared/plugins/officialBounds.js';
const version='act3autochess@V3_1_1';
const revision='f25db97670dc3562e12d36600449f99dc8d8e020';
const git=(...args)=>execFileSync('git',['-C','third_party/stronghold-protocol',...args],{encoding:'utf8'}).trim();
assert.equal(git('rev-parse','HEAD'),revision);
git('diff','--exit-code','HEAD','--','server','shared','data');
const log={};
const data=getVersionData(version,{log});
setData(data); rememberOfficialBounds(data);
const {Match}=await import('../../third_party/stronghold-protocol/server/match/Match.js');
const {VirtualScheduler}=await import('../../third_party/stronghold-protocol/server/match/scheduler.js');
const {encodeTacticalObservation,recordTacticalMove,tacticalSlots}=await import('../../src/ash_sim/node_worker/tactical_encoding.mjs');
const {SNAPSHOT_EVERY}=await import('../../third_party/stronghold-protocol/server/sim/constants.js');
const {FIELD,tileKey}=await import('../../third_party/stronghold-protocol/server/match/board.js');
const cases=[];
// Extra arguments are action tapes. They contain no battle or Oracle input states.
const secondFields=process.argv.includes('--second-fields');
const nextOpening=secondFields || process.argv.includes('--next-opening');
const afterCombat=nextOpening || process.argv.includes('--post-combat');
const tapes=process.argv.slice(3).filter(arg=>arg!=='--post-combat' && arg!=='--next-opening' && arg!=='--second-fields');
const policy=tapes.length?tapes.flatMap(path=>readFileSync(path,'utf8').trim().split(/\r?\n/).map(line=>JSON.parse(line))):null;
for(const [modeId,cfg] of Object.entries(data.config.modes)){
  if(policy && modeId!=='mode_multi_abyss')continue;
  for(const attempt of policy??[0, 97330, 0xfe43e023]){
    const seed=policy?attempt.seed:attempt;
    const count=policy?4:cfg.type==='SINGLE'?1:seed===0?2:4;
    const seats=Array.from({length:count},(_,i)=>({seat:i,playerId:'p_'+i,name:'RL-'+i,isBot:false,connected:true,
      ...(attempt.loadout?{loadout:attempt.loadout}:{})}));
    const sched=new VirtualScheduler();
    const m=new Match({mode:cfg.type==='SINGLE'?'solo':'coop',difficulty:cfg.difficulty,modeId,version,seats,seed,data,log,
      scheduler:sched,clientCombat:false,botRehearsal:0,battleContent:'full',send:()=>true,broadcast:()=>{},onEnd:()=>{}});
    m.start();
    for(const p of m.order) m.handle(p.playerId,{t:'g.infoReady',setupRevision:m.setupRevision});
    for(let i=0;m.phase!=='BAND_DRAFT';i++){assert(i<100);assert(sched.runNext());}
    const setup={
      seed:m.seed,schedule:{stageId:m.stageId,factions:[...m.factions],bossId:m.bossId,hiddenBossId:m.hiddenBossId,
      ...m.factions.schedule},rng:Object.fromEntries(['Setup','Shop','Waves','Draft','Bots','Meta'].map(n=>[n.toLowerCase(),m['rng'+n].state()])),
      groups:m.bondChoice?.groups??null,disabled:m.disabledBonds,staticOff:m.staticInactiveBonds,banned:m.bannedChess,
      stock:[...m.pool.entries].map(([id,e])=>[id,e.left]),
    };
    const context = {currentModeCfg:{teammate_visibility:'visible'},idBuckets:new Map()};
    for(const k of ['prepStepsBySeat','commandBlockedStateBySeat','bandMaskOverrideBySeat',
      'freezeBlockedShopBySeat','moveCountBySeat','visitedTilesBySeat','selfRotatedBySeat'])context[k]=new Map();
    const masks=[];
    const wires=[];
    function observe(){
      const pid=m.draftTurn(),d=m.draft;
      return {phase:m.phase,active:pid!=null?m.players.get(pid).seat:null,cursor:d.idx,
        order:d.order.map(id=>m.players.get(id).seat),
        seats:m.order.map(p=>({band:p.bandId,lp:p.lp,skips:d.skipsLeft[p.playerId]})),
        bands:pid?m.gd.bandIds().filter(id=>!m.bandTaken(id,pid)):[]};
    }
    function mask(){
      const o=encodeTacticalObservation(m.draftTurn(),'band',m,context);
      assert(!o.placeTileMaskFlat.some(x=>x)&&!o.equipTargetMaskFlat.some(x=>x));
      masks.push(Buffer.from(o.primaryMask).toString('hex'));
      wires.push(o.binBuf.toString('base64'));
    }
    const tape=[],states=[observe()];
    if(!policy && count>1 && m.draft.skipsLeft[m.draftTurn()]>0){
      mask(); const pid=m.draftTurn();tape.push({t:'skip',seat:m.players.get(pid).seat});
      m.handle(pid,{t:'g.bandSkip'}); states.push(observe());
    }
    while(m.draftTurn()){
      mask(); const pid=m.draftTurn(),before=observe();
      const index=policy?attempt.picks[tape.length].action[0]-64:(seed+tape.length*17)%before.bands.length;
      const id=before.bands[index];
      if(policy)assert.equal(attempt.picks[tape.length].seat,before.active);
      tape.push({t:'pick',seat:before.active,band:id});
      m.handle(pid,{t:'g.band',bandId:id});states.push(observe());
      assert(tape.length<=count+1);
    }
    let roundOpening;
    const dispatch=m.dispatch;
    m.dispatch=function(p,hook,...args){
      if(hook==='onRoundStart'&&!roundOpening){
        roundOpening=structuredClone({phase:m.phase,round:m.round,wave:m.wave,
          rng:Object.fromEntries(['Setup','Shop','Waves','Draft','Bots','Meta'].map(n=>[n.toLowerCase(),m['rng'+n].state()])),
          seats:m.order.map(ps=>({seat:ps.seat,band:ps.bandId,lp:ps.lp,funds:ps.funds,fundsGained:ps.stats.fundsGained,
            shop:ps.shop,command:ps.command,round:ps.round,ready:ps.ready,diyBring:ps.diyBring,bonds:ps.bonds}))});
      }
      return dispatch.call(this,p,hook,...args);
    };
    for(let i=0;!roundOpening;i++){
      assert(i<100);assert(sched.runNext());
      if(m.phase==='CUSTOM_CHECK')for(const p of m.order)if(p.diyBring==null)m.handle(p.playerId,{t:'g.diyBring',slots:m._diyChoice(p)});
    }
    for(let i=0;m.phase!=='PREP'&&m.phase!=='SP_DRAFT';i++){assert(i<100);assert(sched.runNext());}
    const firstPrep=m.phase==='PREP' ? encodeTacticalObservation(m.order[0].playerId,'prep',m,context).binBuf.toString('base64'):null;
    const commandDraft=m.order.some(p=>p.commandDrafts.length>0);
    let purchase=null,placement=null;
    if(!policy&&firstPrep&&!commandDraft){
      const ps=m.order[0];
      const slots=encodeTacticalObservation(ps.playerId,'prep',m,context).primaryMask.slice(0,5);
      const available=Array.from(slots,(bit,i)=>bit?i:-1).filter(i=>i>=0);
      if(available.length){
        const index=available[(seed+tape.length)%available.length];
        const ret=m.handle(ps.playerId,{t:'g.buy',slot:index});
        assert(ret.ok); context.prepStepsBySeat.set(ps.playerId,1);
        const snapshot=()=>structuredClone({uidSeq:m.uidSeq,hand:ps.hand,temp:ps.temp,funds:ps.funds,round:ps.round,shop:ps.shop,
          board:Array.from({length:36},(_,t)=>ps.board.get(tileKey(FIELD.r0+Math.floor(t/9),FIELD.c0+t%9))??null),
          counters:ps.counters,layers:ps.layers,command:ps.command,bonds:ps.bonds,stats:{gold:ps.stats.gold,buys:ps.stats.buys},
          rng:Object.fromEntries(['Setup','Shop','Waves','Draft','Bots','Meta'].map(n=>[n.toLowerCase(),m['rng'+n].state()])),
          stock:[...m.pool.entries].map(([id,e])=>[id,e.left])});
        const post=encodeTacticalObservation(ps.playerId,'prep',m,context);
        purchase={slot:index,state:snapshot(),wire:post.binBuf.toString('base64')};
        const hand=ps.hand.findIndex(p=>p?.kind==='chess');
        if(hand>=0){
          const choices=Array.from(post.placeTileMaskFlat.slice(hand*36,(hand+1)*36),(v,i)=>v?i:-1).filter(i=>i>=0);
          assert(choices.length);
          const tile=choices[(seed+cases.length)%choices.length],dir=(seed+cases.length)%4;
          const rc=[FIELD.r0+Math.floor(tile/9),FIELD.c0+tile%9],uid=ps.hand[hand].uid;
          assert(m.handle(ps.playerId,{t:'g.move',uid,to:{area:'board',row:rc[0],col:rc[1]},dir:['RIGHT','UP','DOWN','LEFT'][dir]}).ok);
          context.prepStepsBySeat.set(ps.playerId,2);
          recordTacticalMove(context,ps.playerId,uid,null,rc);
          placement={hand,tile,dir,state:snapshot(),wire:encodeTacticalObservation(ps.playerId,'prep',m,context).binBuf.toString('base64')};
        }
      }
    }
    const readies=[],fields=[],battles=[];
    if(firstPrep&&!commandDraft){
      if(policy){
        for(const {seat,action:[primary,tile,dir]} of attempt.prepTape){
          const ps=m.order[seat];
          const to={area:'board',row:FIELD.r0+Math.floor(tile/9),col:FIELD.c0+tile%9};
          let intent;
          if(primary<5)intent={t:'g.buy',slot:primary};
          else if(primary===63)intent={t:'g.ready',ready:true};
          else{
            assert(primary>=37&&primary<55);
            const slots=tacticalSlots(ps),i=primary-37;
            const piece=i<10?slots.benchSlots[i]:slots.boardSlots[i-10];
            intent={t:'g.move',uid:piece.uid,to,dir:['RIGHT','UP','DOWN','LEFT'][dir]};
          }
          assert(m.handle(ps.playerId,intent).ok);
        }
        assert(m.order.every(p=>p.ready));
      }else{
      for(const ps of m.order){
        assert(m.handle(ps.playerId,{t:'g.ready',ready:true}).ok);
        const next=m.order.find(p=>!p.ready);
        readies.push({wire:next?encodeTacticalObservation(next.playerId,'prep',m,context).binBuf.toString('base64'):null,
          state:structuredClone({uidSeq:m.uidSeq,active:next?.seat??null,
            rng:Object.fromEntries(['Setup','Shop','Waves','Draft','Bots','Meta'].map(n=>[n.toLowerCase(),m['rng'+n].state()])),
            seats:m.order.map(p=>({ready:p.ready,hand:p.hand,temp:p.temp,
              board:Array.from({length:36},(_,t)=>p.board.get(tileKey(FIELD.r0+Math.floor(t/9),FIELD.c0+t%9))??null),
              funds:p.funds,round:p.round,bonds:p.bonds,shop:p.shop,command:p.command,layers:p.layers,counters:p.counters}))})});
      }
      }
      const create=m.newBattle;
      m.newBattle=function(opts,...args){
        fields.push(structuredClone({...opts,resourceNumbers:true,content:'full'}));
        const b=create.call(this,opts,...args);
        battles.push(b);
        return b;
      };
      for(let i=0;fields.length<count;i++){assert(i<100);assert(sched.runNext());}
    }
    const combatState=battles.length?structuredClone({rng:Object.fromEntries(['Setup','Shop','Waves','Draft','Bots','Meta'].map(n=>[n.toLowerCase(),m['rng'+n].state()])),
      seats:m.order.map(ps=>({ready:ps.ready,funds:ps.funds,prepsEnded:ps.prepsEnded,round:ps.round,shop:ps.shop,command:ps.command,layers:ps.layers,bonds:ps.bonds,counters:ps.counters,
        hand:ps.hand,temp:ps.temp,board:Array.from({length:36},(_,i)=>ps.board.get(tileKey(FIELD.r0+Math.floor(i/9),FIELD.c0+i%9))??null)}))}):null;
    const receipts=battles.map(b=>{
      assert.equal(b.tickCount,0);
      while(!b.finished){assert(b.tickCount<30000);b.step();if(b.tickCount%SNAPSHOT_EVERY===0||b.finished)b.drainEvents();}
      return {ticks:b.tickCount,rng:b.rng.state(),result:b.result()};
    });
    if(afterCombat){
      assert(policy && battles.length===count);
      m._finishCombat(f=>f.battle.result());
      let plan=null, options=null, uniteReceipt=null;
      const start=m.startUnite;
      m.startUnite=function(p){
        plan={helpers:p.helpers.map(s=>s.playerId),leakers:p.leakers.map(s=>s.playerId),leaked:p.leaked,
          notReentered:Object.fromEntries(p.notReentered)};
        start.call(this,p);
        options=fields.at(-1);
        const b=battles.at(-1);
        assert.equal(options.kind,'unite');
        while(!b.finished){assert(b.tickCount<30000);b.step();if(b.tickCount%SNAPSHOT_EVERY===0||b.finished)b.drainEvents();}
        uniteReceipt={ticks:b.tickCount,rng:b.rng.state(),result:b.result()};
      };
      const seatsAfter=m.order.map(p=>({commandMarks:p.commandMarks,tempLayers:p.tempLayers??null,pendingLayerGains:p.pendingLayerGains??null}));
      m._afterCombat();
      assert(['SETTLE','UNITE'].includes(m.phase));
      if(m.phase==='UNITE')m.settle(m.unitePlan,uniteReceipt.result);
      assert.equal(m.phase,'SETTLE');
      const settledState=()=>structuredClone({round:m.round,rng:Object.fromEntries(['Setup','Shop','Waves','Draft','Bots','Meta'].map(n=>[n.toLowerCase(),m['rng'+n].state()])),
        uniteResult:m.uniteResultView??null,seats:m.order.map(p=>({lp:p.lp,stats:p.stats,creditedKills:p.creditedKills,pendingFunds:p.pendingFunds,
          command:p.command,commandMarks:p.commandMarks,counters:p.counters,layers:p.layers,tempLayers:p.tempLayers??null,pendingLayerGains:p.pendingLayerGains??null,
          bounties:p.bounties,bonds:p.bonds,alive:p.alive}))});
      const settlement=settledState();
      if(nextOpening){
        const state=()=>structuredClone({phase:m.phase,round:m.round,wave:m.wave,
          rng:Object.fromEntries(['Setup','Shop','Waves','Draft','Bots','Meta'].map(n=>[n.toLowerCase(),m['rng'+n].state()])),
          seats:m.order.map(p=>({lp:p.lp,stats:p.stats,funds:p.funds,pendingFunds:p.pendingFunds,shop:p.shop,command:p.command,ready:p.ready,
            hand:p.hand,temp:p.temp,round:p.round,layers:p.layers,bonds:p.bonds,counters:p.counters,
            board:Array.from({length:36},(_,i)=>p.board.get(tileKey(FIELD.r0+Math.floor(i/9),FIELD.c0+i%9))??null)}))});
        let opening;
        const dispatch=m.dispatch;
        m.dispatch=function(p,hook,...args){
          if(hook==='onRoundStart' && !opening)opening=state();
          return dispatch.call(this,p,hook,...args);
        };
        m.afterSettle();
        assert.equal(opening.round,2);
        for(let i=0;m.phase==='ROUND_START';i++){assert(i<100);assert(sched.runNext());}
        const prep=state();
        assert.equal(prep.phase,'PREP');
        const wire=encodeTacticalObservation(m.order[0].playerId,'prep',m,context).binBuf.toString('base64');
        const turns=[];
        for(const {seat,action} of attempt.nextPrepTape??[]){
          const ps=m.order[seat], [primary,tile,direction]=action;
          assert.equal(m.order.find(p=>!p.ready),ps);
          let intent;
          if(primary<5)intent={t:'g.buy',slot:primary};
          else if(primary===5)intent={t:'g.refresh'};
          else if(primary===7)intent={t:'g.freeze'};
          else if(primary===63)intent={t:'g.ready',ready:true};
          else{
            assert(primary>=37&&primary<55);
            const slots=tacticalSlots(ps), index=primary-37;
            const piece=index<10?slots.benchSlots[index]:slots.boardSlots[index-10];
            const rc=[FIELD.r0+Math.floor(tile/9),FIELD.c0+tile%9];
            intent={t:'g.move',uid:piece.uid,to:{area:'board',row:rc[0],col:rc[1]},dir:['RIGHT','UP','DOWN','LEFT'][direction]};
          }
          assert(m.handle(ps.playerId,intent).ok);
          turns.push({seat,action,state:state(),uidSeq:m.uidSeq,stock:[...m.pool.entries].map(([id,e])=>[id,e.left])});
        }
        if(secondFields){
          const first=fields.length;
          for(const ps of m.order.filter(p=>!p.ready))assert(m.handle(ps.playerId,{t:'g.ready',ready:true}).ok);
          for(let i=0;fields.length<first+count;i++){assert(i<100);assert(sched.runNext());}
          const receipts=battles.slice(first).map(b=>{
            assert.equal(b.tickCount,0);
            while(!b.finished){assert(b.tickCount<30000);b.step();if(b.tickCount%SNAPSHOT_EVERY===0||b.finished)b.drainEvents();}
            return {ticks:b.tickCount,rng:b.rng.state(),result:b.result()};
          });
          const normalFields=fields.slice(first),endPrep=state();
          m._finishCombat(f=>f.battle.result());
          plan=null;options=null;uniteReceipt=null;
          m._afterCombat();
          if(m.phase==='UNITE')m.settle(m.unitePlan,uniteReceipt.result);
          assert.equal(m.phase,'SETTLE');
          const settled=settledState();
          opening=null;
          m.afterSettle();
          assert.equal(opening.round,3);
          for(let i=0;m.phase==='ROUND_START';i++){assert(i<100);assert(sched.runNext());}
          cases.push({seed,mode:modeId,fields:normalFields,receipts,endPrep,plan,options,uniteReceipt,settlement:settled,
            nextOpening:opening,nextPhase:m.phase,nextWire:m.phase==='PREP'?encodeTacticalObservation(m.order[0].playerId,'prep',m,context).binBuf.toString('base64'):null});
        }else cases.push({mode:modeId,seed,seats:count,tape,prepTape:attempt.prepTape,opening,prep,wire,...(turns.length?{turns}:{})});
      }else cases.push({mode:modeId,seed,seats:count,tape,prepTape:attempt.prepTape,seatsAfter,plan,options,uniteReceipt,settlement});
    }else cases.push(policy?{mode:modeId,seed,seats:count,checkpoint:attempt.checkpoint??null,tape,prepTape:attempt.prepTape,fields,receipts,combatState}:
      {mode:modeId,seed,seats:count,setup,tape,states,masks,wires,roundOpening,firstPrep,commandDraft,purchase,placement,readies,fields,receipts,combatState});
    m.dispose();
  }
}
writeFileSync(process.argv[2]??'research/v7/raw/v73/match-opening.json.gz',gzipSync(JSON.stringify({revision,cases})));
