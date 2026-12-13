import {checkDiyPick,diyPool,diySlot,isPrototypePick,lockedSelection} from '../../third_party/stronghold-protocol/shared/diy.js';
import {unitForm} from '../../third_party/stronghold-protocol/shared/standIn.js';
import {DataSource} from '../../third_party/stronghold-protocol/server/sim/simdata.js';

// Slots in the same tier with the same normal/elite statuses share a body table.
export function diyBodies(data,intern) {
  const slots={},groups={};
  for(const [id,r] of Object.entries(data.chess)){
    if(!r.isDiy)continue;
    const group=JSON.stringify([r.tier,r.isGolden,r.status,diySlot(id,data).golden.status]);
    slots[id]=group;
    if(groups[group])continue;
    const records={};
    for(const charId of diyPool(r.tier,{data})){
      const ds=new DataSource(data,null);
      const form=unitForm(data.backups,charId,r.status);
      const elite=unitForm(data.backups,charId,diySlot(id,data).golden.status);
      if(!form||!elite)continue;
      const prototype=isPrototypePick(data,r.tier,charId);
      const locked=prototype?lockedSelection(data,r.tier,charId):null;
      const modules=locked?[locked.uniEquipId]:[null,...elite.modules.map(m=>m.uniEquipId)];
      const skills=locked?[locked.skillIndex]:form.skills.map(s=>s.index);
      for(const skillIndex of skills)for(const uniEquipId of modules) {
        const pick={charId,skillIndex,uniEquipId};
        if(!('ok' in checkDiyPick(id,pick,data)))continue;
        const variants=[];
        for(let potential=1;potential<=6;potential++){
          const d=ds.getChess(id,{diy:pick,potential});
          if(!d)throw Error('legal DIY without a body: '+JSON.stringify(pick));
          variants.push(intern({name:d.name,tier:d.tier,golden:d.golden,spine:d.spine,avatar:d.avatar,
            charId:d.charId,profession:d.profession,nation:d.raw.nationId??null,bonds:d.bonds??[],
            base:intern({...d.stats,moveSpeed:0,rangeRadius:0}),range:intern(d.rangeGrid),
            skillId:d.skill?.id??null,skillIndex:d.skill?.index??null,moduleId:d.loadout?.moduleId??null,prototype}));
        }
        records[[charId,skillIndex,uniEquipId??'-'].join('/')]=variants;
        if(prototype) {
          for(const si of [skillIndex,null])for(const mod of [uniEquipId,null,'none']) {
            if('ok' in checkDiyPick(id,{charId,skillIndex:si,uniEquipId:mod},data))records[[charId,si??'-',mod??'-'].join('/')]=variants;
          }
        } else if(uniEquipId===null)records[[charId,skillIndex,'none'].join('/')]=variants;
      }
    }
    groups[group]=records;
  }
  return {slots,groups};
}
