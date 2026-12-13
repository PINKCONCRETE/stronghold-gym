import {createHash} from 'node:crypto';

const SIRACUSA='01951bb45f189e3bd013fb4461bcd02adcb6af5cb39b5a2d73bd4a30929d871f';
const KAZIMIERZ='893a0d18376e6bc5eda100a7d5fc35c9b6598e95860f20a693138211a50e6633';
const RAID='9fcefef885378febbde7b27c479768dea533d27e614550431954517959237c8e';
const WINDOW_DEPLOY='9748eda582b872208c228b3bd36da502d2ed0691686914896ebb6e415e4b9089';
const WINDOW_SKILL='5e442e38085f70a3c42f97a9d3e1ef7db2fd3ef7cfda65878a955ece444a68a7';
const GARRISON='3db63cd2ba46de7eaf4cf560b92e4223569085032b9ba3b44105e931b736ef0c';
const RATIONS='f481e39c57bb87519408833d2955c28d9a7e0964090f39e849293ab8b60ba519';
export const KAZIMIERZ_REFRESH='b0d182e1b2396b673d7cf753a13fc229e7ebd305069c499c7a179dcde727b92d';

async function read(reader, remote, declaration) {
  const reply=await reader.session.post('Runtime.callFunctionOn',{
    objectId:remote.objectId,functionDeclaration:declaration,returnByValue:true});
  if(reply.exceptionDetails)throw Error('Cannot read registered deployment bond');
  return reply.result.value;
}

export async function lowerDeployBond(reader,h,symbol,battle) {
  if((h.name==='deploy' && symbol===WINDOW_DEPLOY)||(h.name==='skillStart' && symbol===WINDOW_SKILL)){
    return reader.inspect(h.fn,async fn=>{
      const scope=await reader.bindings(fn), player=scope.get('pid')?.value,duration=scope.get('duration')?.value;
      if(typeof player!=='string'||!Number.isFinite(duration))throw Error('Missing Kazimierz damage window');
      const core=await read(reader,scope.get('S'),'function(){return this.isCoreBond("kazimierzShip")}');
      return {kind:'deploy_bond',effect:'kaz_window',player,duration,core};
    });
  }
  if(h.name==='deploy' && symbol===GARRISON){
    return reader.inspect(h.fn,async fn=>{
      const v=await reader.bindings(fn);
      const rows=await read(reader,v.get('m'),"function(){return Array.from(this,([u,items])=>items.map(it=>({id:u.id,gid:it.gid,bonds:it.bonds,divide:Math.max(1,Number(it.bb.divide_num)||1),atk:Number(it.bb.atk)||0,hp:Number(it.bb.max_hp)||0,duration:Number(it.bb.duration)||0}))).flat()}");
      if(!rows.every(r=>Array.isArray(r.bonds)))throw Error('Missing garrison deployment bonds');
      return {kind:'deploy_bond',effect:'garrison_start',rows};
    });
  }
  if(h.name!=='deploy'||![SIRACUSA,KAZIMIERZ,RAID,RATIONS].includes(symbol))return null;
  return reader.inspect(h.fn,async fn=>{
    const v=await reader.bindings(fn);
    if(symbol===RAID) return {kind:'deploy_bond',effect:'raid_revive',
      members:await read(reader,v.get('raid'),"function(){return this.flatMap(st=>[...st.members.raidShip].map(u=>u.id))}")};
    if(symbol===RATIONS){
      const each=v.get('each')?.value;
      if(!h.owner || !Number.isFinite(each))throw Error('Missing ration owner or amount');
      return {kind:'deploy_bond',effect:'ration_sp',each};
    }
    const player=v.get('pid')?.value;
    if(typeof player!=='string')throw Error('Missing bond owner seat');
    const bond=symbol===SIRACUSA?'siracusaShip':'kazimierzShip';
    const layers={player,no_stack:!!(battle.data.regulationLayers && battle.data.rawBond?.(bond)?.noStack),
      temporary:battle.tempLayers(player,bond)};
    const bb=await read(reader,v.get('bb'),'function(){return this}');
    const amount=k=>Number.isFinite(Number(bb[k]))?Number(bb[k]):0;
    const members=await read(reader,v.get(symbol===SIRACUSA?'memberSet':'members'),'function(){return Array.from(this,u=>u.id)}');
    if(symbol===SIRACUSA){
      const six=v.get('six')?.value;
      if(typeof six!=='boolean')throw Error('Missing Siracusa deployment tier');
      return {kind:'deploy_bond',effect:'siracusa',layers,members,six,
        duration:[amount('base_duration'),amount('duration_per_stack')],
        aspd:[amount('base_attack_speed'),amount('attack_speed_per_stack')]};
    }
    const apply=v.get('apply');
    if(apply?.type!=='function'||createHash('sha256').update(apply.description.replaceAll('\r\n','\n')).digest('hex')!==KAZIMIERZ_REFRESH)return null;
    return {kind:'deploy_bond',effect:'kazimierz',layers,members,step:amount('atk_when_born'),
      cap:[amount('base_max_atk_when_born'),amount('max_atk_when_born_per_stack')]};
  });
}
