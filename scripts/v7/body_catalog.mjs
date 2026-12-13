// Compose static loadouts from season data. Intern shared stats and ranges across skills and potentials.
import {diyBodies} from './diy_body_catalog.mjs';
import {tokenBodies} from './token_body_catalog.mjs';
export function bodyCatalog(data, ds) {
  const pool=[], ids=new Map();
  function intern(value) {
    const key=JSON.stringify(value);
    if(!ids.has(key)){ids.set(key,pool.length);pool.push(value);}
    return ids.get(key);
  }
  const operators={};
  for(const id of Object.keys(data.chess).sort()) {
    const raw=data.chess[id];
    if(raw.isDiy) continue;
    const def=ds.getChess(id);
    if(!def)continue;
    const skills=[...new Set([def.loadout?.skillIndex,...(raw.skills??[]).map(s=>s.index)].filter(Number.isInteger))];
    const modules=[...new Set([null,...(raw.modules??[]).map(m=>m.uniEquipId),...(raw.modules?.length?['none']:[])])];
    const variants={};
    for(const moduleId of modules){
      const rows={};
      for(const skillIndex of skills){
        const pots=[];
        for(let potential=1;potential<=6;potential++){
          const d=ds.getChess(id,{skillIndex,moduleId,potential});
          const stats={...d.stats,moveSpeed:0,rangeRadius:0};
          pots.push(intern([intern(stats),intern(d.rangeGrid),d.skill?.id??null,d.skill?.index??null,d.loadout?.moduleId??null]));
        }
        rows[skillIndex]=pots;
      }
      variants[moduleId??'-']=rows;
    }
    operators[id]={name:def.name,tier:def.tier,golden:def.golden,spine:def.spine,avatar:def.avatar,
      profession:def.profession,charId:def.charId,bonds:def.bonds,nation:def.raw.nationId??null,
      defaultSkill:def.loadout?.skillIndex??null,defaultPotential:def.loadout?.potential??6,variants};
  }
  return {pool,operators,tokens:tokenBodies(data,ds,intern),diy:diyBodies(data,intern)};
}
