// Every row is static. Owner IDs in the keys refer to chess definitions, never runtime entity IDs.
export function tokenBodies(data,ds,intern) {
  const out={};
  for(const [id,raw] of Object.entries(data.tokens)){
    function body(t){
      const stats={...t.stats,moveSpeed:0,rangeRadius:0};
      return intern({name:t.name,tier:t.tier,golden:!!t.golden,spine:t.spine,avatar:t.avatar,
        charId:t.charId??null,profession:t.profession??null,nation:t.raw?.nationId??null,bonds:t.bonds??[],
        base:intern(stats),range:intern(t.rangeGrid),skillId:t.skill?.id??null,skillIndex:t.skill?.index??null,moduleId:t.loadout?.moduleId??null});
    }
    const first=ds.getToken(id);
    if(!first)continue;
    const owners={};
    for(const chess of Object.keys(raw.variants??raw.byOwner??{})){
      for(const owner of [chess,chess.replace(/_a$/,'_b')]){
        const r=data.chess[owner],d=ds.getChess(owner);
        if(!r||!d||r.isDiy||owners[owner])continue;
        const selections={};
        const skills=[...new Set([d.loadout?.skillIndex,...(r.skills??[]).map(s=>s.index)].filter(Number.isInteger))];
        const modules=[...new Set([null,...(r.modules??[]).map(m=>m.uniEquipId),...(r.modules?.length?['none']:[])])];
        for(const mod of modules) for(const skill of skills){
          const limits=[];
          for(let p=1;p<=6;p++){
            const v=ds.getToken(id,owner,{skillIndex:skill,moduleId:mod,potential:p});
            limits.push(body(v));
          }
          selections[[skill,mod??'-'].join('/')]=limits;
        }
        owners[owner]=selections;
      }
    }
    out[id]={base:body(first),owners};
  }
  return out;
}
