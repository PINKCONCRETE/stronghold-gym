// Lower registered coverage and deployment closures only when their frozen bodies match.
import {createHash} from 'node:crypto';

const wildfire = '362b6603aed6f3b88092b6cb99ed2c4ef4316bdff273ef36e1f4a27fa08dbbe1';
const coverage = new Map([
  ['cbf36ff430a879f5b4a018d8c11588995fbefe4063abce293b7e215e6896b1cd',['deploy','death','tick']],
  ['564a1703f7f6230c2c2d1a4d509609d8bfb15af39487bd9f2bea2149ec193b5a',['skillStart','skillEnd']],
  ['73bf414cad68b130fbd50289aadd77ef99f0660b40d1ae6cf8acec1168b3a65e',['hit']],
]);
const effects = [
  {kind:'reflection', covers:'06e71de6bdc57c5e22e3a84e3960168e871d9aec4773fac08aab4fc72e7bb6e5',
   targets:'5d020b4d9e4c6b5d1870fe18e19515ce18f8539180b5fd23424cc877ae98aeda',
   observer:'c0bd97124ab680aede3e55081f32e3638a84acd74752e512dac65219a636780a', scale:'scale'},
  {kind:'mark', covers:'07a0fb476f7fe9c4e36d8dde80206d25569738a8c729723005e6709b6097387a',
   targets:'f5191c60ed0a98c9cd13104a4c2db184fe95bdb89d1c9fb12afc8f1662005172',
   observer:'9e6f512cc530d071d3a21b3b9e98340c45475b027eec83d09470c77f04d9733a', scale:'extra'},
];
const signature = remote => remote?.type === 'function' ?
  createHash('sha256').update(remote.description.replaceAll('\r\n','\n')).digest('hex') : null;
function number(scope, name) {
  const value=scope.get(name)?.value;
  if(!Number.isFinite(value))throw Error('Missing numeric capture '+name);
  return value;
}

const toggleCheck = 'bc6ad09147c1d421a5ee500b62ec28ad693644d0f811cabd52c26a2fdc2fa8d6';
const toggleDeploy = 'b948054752897a1f0865bdf5a989aead2488e337916123d299eb75ffc90a9d89';
const predicates = new Map([
  ['a65a0848996858ebedc6bf9974906f155bef11d560bfe8d8447f1bea5ac96f94','blocking'],
  ['6e756cfd03cc3a05d6a3a615999527ae0cfb95f692a733435334a9767e14cf75','unblocked'],
  ['2514aac809cba4d120d1a27aad6787c8d8e63792c7b22741ff0533e4985baca1','always'],
  ['ee37a6072c3ef47ba997a73107463349fdd9c4a2de7a9d9902aa1725767d1bed','hp_above'],
]);

async function capturedObject(reader, value) {
  if(value?.subtype==='null')return null;
  if(value?.type!=='object' || !value.objectId)throw Error('Expected object capture');
  const reply=await reader.session.post('Runtime.callFunctionOn',{objectId:value.objectId,
    functionDeclaration:'function(){return this}',returnByValue:true});
  if(reply.exceptionDetails)throw Error('Invalid object capture');
  return reply.result.value;
}

async function lowerToggle(reader, hook, symbol) {
  const wrapper=hook.name==='deploy' && symbol===toggleDeploy;
  if(!wrapper && !(symbol===toggleCheck && ['tick','battleStart'].includes(hook.name)))return null;
  return reader.inspect(hook.fn,async remote=>{
    const check=wrapper ? (await reader.bindings(remote)).get('check') : remote;
    if(signature(check)!==toggleCheck)return null;
    const scope=await reader.bindings(check);
    const condition=predicates.get(signature(scope.get('cond')));
    if(!condition || scope.get('mods')?.type==='function')return null;
    const mods=await capturedObject(reader,scope.get('mods'));
    const extra=await capturedObject(reader,scope.get('extra'));
    if(!extra || Object.keys(extra).some(k=>k!=='flags') || (mods && !Object.values(mods).every(Number.isFinite)))return null;
    if(extra.flags && !Object.values(extra.flags).every(x=>typeof x==='boolean'))return null;
    const key=scope.get('key')?.value;
    if(typeof key!=='string')throw Error('Missing conditional talent key');
    const gate=condition==='hp_above' ? number(await reader.bindings(scope.get('cond')),'gate') : null;
    return {kind:'conditional_stat',key,condition,gate,mods,flags:extra.flags??null};
  });
}

export async function lowerCoverage(reader, hook, symbol, battle) {
  if(hook.name==='tick' && symbol==='66acfd99464897632a875a8c9b501d7c678e9af3a781dd792798a5bf07e3839b') {
    return reader.inspect(hook.fn,async remote=>{
      const scope=await reader.bindings(remote);
      const player=scope.get('pid')?.value;
      if(typeof player!=='string')throw Error('Missing sand owner');
      return {kind:'sand_scan',player};
    });
  }
  if(hook.name==='tick' && symbol==='502f6470b317c94527693a2385b95244e8c7176f7462814fabfd100538bba9e3') {
    return reader.inspect(hook.fn,async remote=>{
      const scope=await reader.bindings(remote);
      const key=scope.get('WEIGHTLESS_KEY')?.value;
      if(typeof key!=='string')throw Error('Missing weightless aura key');
      return {kind:'weightless_aura',key,ratio:number(scope,'hiRatio')};
    });
  }
  if (hook.name==='death' && symbol==='836f659ef00affdd5e6a027c4bd234aac71644bf09a203b228ee20dc4ee233ff') {
    return reader.inspect(hook.fn,async remote=>{
      const scope=await reader.bindings(remote);
      const grid=await capturedObject(reader,scope.get('grid'));
      const talent=await capturedObject(reader,scope.get('t'));
      return {kind:'nearby_death_heal',grid,ratio:Number(talent.hp_ratio)||0};
    });
  }
  if (!hook.owner) return null;
  const librator={deploy:'6699ef599c8a7af0398a32e97dcc11f6a1eca795c8fa373c4eabaa8483b43558',
    skillStart:'7767fbfd6bb440f0da55a4a27e6feaf4f7862da5cfa75c402605a99aafd353db',
    skillEnd:'25fc19709ea81be6e5ee80359668ec7c688437a8d876ad48b46e5638f9126810'};
  if(librator[hook.name]===symbol)return reader.inspect(hook.fn,async remote=>{
    const vars=await reader.bindings(remote);
    return {kind:'librator',initial:number(vars,'rampInit')};
  });
  if(hook.name==='deploy' && symbol==='d8f57615df2837c9d4ca57a3d3347c54d4545686032db771fa85a14628b4ace9'){
    return reader.inspect(hook.fn,async fn=>({kind:'stylist',stock:number(await reader.bindings(fn),'stockCap')}));
  }
  const toggle=await lowerToggle(reader,hook,symbol);
  if(toggle)return toggle;
  if (symbol === wildfire && hook.name === 'deploy') return reader.inspect(hook.fn,async fn=>{
    const vars=await reader.bindings(fn);
    const maxRule=vars.get('maxRule')?.value;
    if(typeof maxRule!=='boolean') throw Error('Missing wildfire maximum policy');
    return {kind:'wildfire', sp:[number(vars,'spLo'),number(vars,'spHi')],
      aspd:[number(vars,'asLo'),number(vars,'asHi')],max_rule:maxRule};
  });
  if(hook.name==='deploy' && symbol==='34e12cfa8c70e1849f22af2c136ceb17094fa3748d0cc637973cb1ea78ae090a') {
    return reader.inspect(hook.fn,async remote=>{
      const vars=await reader.bindings(remote), every=vars.get('every')?.value;
      if(typeof every!=='boolean')throw Error('Missing Wild Mane deployment policy');
      return {kind:'deploy_talent',effect:'waiting_cost',cut:number(vars,'cut'),cap:number(vars,'cap'),every};
    });
  }
  if(hook.name==='deploy' && symbol==='f41fccae235512b932db7ececcd561935056d9bd338b088f188d7b301aeec37f') {
    return reader.inspect(hook.fn,async remote=>({kind:'deploy_talent',effect:'first_attack',
      atk:number(await reader.bindings(remote),'atk')}));
  }
  if (!coverage.get(symbol)?.includes(hook.name)) return null;
  return reader.inspect(hook.fn,async fn=>{
    const vars=await reader.bindings(fn);
    if (signature(vars.get('sync'))!=='7d46bb1b1f6e0d29e98dd2560de7caf2f61042218afb28913e23fbeb8113fa92') return null;
    const effect=effects.find(s=>s.covers===signature(vars.get('covers')) && s.targets===signature(vars.get('targets')));
    if (!effect) return null;
    const props=await reader.properties(vars.get('effect').objectId);
    const observer=props.result.find(p=>p.name==='observeInjury')?.value;
    if (signature(observer)!==effect.observer) return null;
    const scale=number(await reader.bindings(observer),effect.scale);
    const key=vars.get('key')?.value;
    if(typeof key!=='string') throw Error('Missing injury effect key');
    const peers=effect.kind==='reflection' ? [...new Set(battle.allyUnits.filter(
      unit=>unit.def?.charId===hook.owner.def?.charId).map(u=>u.defId))] : [];
    return {kind:'injury_aura',mode:effect.kind,key,observer:effect.observer,scale,peers};
  });
}
