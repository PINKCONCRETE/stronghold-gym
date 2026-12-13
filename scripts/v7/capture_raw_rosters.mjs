// Offline Oracle for the exact _addPlayer boundary. No hook or skill has been installed yet.
import assert from 'node:assert/strict';
import {execFileSync} from 'node:child_process';
import {registerHooks} from 'node:module';
import {readFileSync,writeFileSync} from 'node:fs';
import {gzipSync,gunzipSync} from 'node:zlib';
import {getVersionData,setData} from '../../third_party/stronghold-protocol/server/data.js';
import {rememberOfficialBounds} from '../../third_party/stronghold-protocol/shared/plugins/officialBounds.js';
const rev='f25db97670dc3562e12d36600449f99dc8d8e020';
const git=(...args)=>execFileSync('git',['-C','third_party/stronghold-protocol',...args],{encoding:'utf8'}).trim();
assert.equal(git('rev-parse','HEAD'),rev);
git('diff','--exit-code','HEAD','--','server','shared','data');
const data=getVersionData('act3autochess@V3_1_1',{log:{}});setData(data);rememberOfficialBounds(data);
const [input,output]=process.argv.slice(2);
const rows=JSON.parse(gunzipSync(readFileSync(input)));
const snapshots=[];
const hook=registerHooks({load(url,ctx,next) {
  const r=next(url,ctx);
  if(!url.endsWith('/server/sim/Battle.js'))return r;
  const src=Buffer.from(r.source).toString(),marker='    // ---- spawns';
  assert.equal(src.split(marker).length,2);
  return {...r,source:src.replace(marker,"    globalThis[Symbol.for('ash.roster.oracle')](this);\n"+marker)};
}});
globalThis[Symbol.for('ash.roster.oracle')]=b=>{
  snapshots.push(b.units.map(u=>{
    const d=u.def;
    return structuredClone({id:u.id,kind:u.kind,side:u.side,defId:u.defId,charId:d.charId??null,
      owner:u.ownerId,uid:u.uid,ownerUnit:u.ownerUnit?.id??null,dir:u.dir,skin:u.skin,
      home:[u.homeR,u.homeC],position:[u.x,u.y],base:u.base,rangeGrid:u.rangeGrid,profession:d.profession??null,
      nation:d.raw?.nationId??null,bonds:d.bonds??[],name:u.name,tier:d.tier,golden:!!d.golden,spine:d.spine,avatar:d.avatar,
      skillId:d.skill?.id??null,skillIndex:d.skill?.index??null,moduleId:d.loadout?.moduleId??null,
      items:u.items??[],itemProgress:u.itemProgress??null,garrisonTags:u.garrisonTags??null,carryState:u.carry??null,
      commandReserveFor:u.commandReserveFor??null,deferDeploy:!!u.deferDeploy,cultivate:u.cultivate,cultivation:u.cultMul,
      hp:u.hp,alive:u.alive,deployed:u.deployed,dirty:u._dirty});
  }));
};
const {Battle}=await import('../../third_party/stronghold-protocol/server/sim/Battle.js');
const {DataSource}=await import('../../third_party/stronghold-protocol/server/sim/simdata.js');
for(const row of rows)new Battle({...row.initial,data:new DataSource(data,null),logger:{}});
hook.deregister();
assert.equal(snapshots.length,rows.length);
writeFileSync(output,gzipSync(JSON.stringify({revision:rev,fields:snapshots})));
