// Immutable, normal-field tile and device facts for the opening policy observation.
import {buildDeployMap,FIELD,tileKey} from '../../third_party/stronghold-protocol/server/match/board.js';
import {dirVec} from '../../third_party/stronghold-protocol/server/sim/dir.js';

export function openingGeometry(stage){
  const deploy=buildDeployMap(stage);
  const devices=stage.devices.filter(d=>!d.hidden);
  const isBlower=d=>(d.key||d.tokenKey||'').includes('blower')||d.role==='blower';
  const flags=[
    devices.some(isBlower),
    devices.some(d=>/cnnon|cannon/.test(d.key||d.tokenKey||'')),
    devices.some(d=>d.role==='coldWind'||(d.key||d.tokenKey||'').includes('acblzd')),
    devices.some(d=>d.role==='mireController'||(d.key||d.tokenKey||'').includes('mire')),
  ];
  const tiles=[];
  for(let r=FIELD.r0;r<=FIELD.r1;r++)for(let c=FIELD.c0;c<=FIELD.c1;c++){
    const tile=stage.tiles[stage.rows[r]?.[c]]??{}, key=tile.tileKey??'tile_forbidden';
    const local=devices.filter(d=>d.pos?.[0]===r&&d.pos?.[1]===c);
    let dx=0,dy=0;
    for(const d of devices.filter(isBlower)){
      if(!d.pos)continue;
      const [dr,dc]=dirVec(d.dir||'RIGHT'),[sr,sc]=d.pos;
      if((dr===0&&r===sr&&(dc>0?c>=sc:c<=sc))||(dc===0&&c===sc&&(dr>0?r>=sr:r<=sr))){dx=dc;dy=dr;}
    }
    tiles.push({key,cls:deploy.get(tileKey(r,c))??null,dx,dy,
      infection:tile.special==='infection'||key==='tile_infection',
      mire:tile.special==='mire'||key==='tile_mire',
      grass:tile.special==='duelGrass'||key==='tile_duel_grassland',
      speed:tile.special==='speedup'||key==='tile_speedup',
      crate:local.some(d=>d.role==='crate'||d.role==='mound'),
      platform:local.some(d=>d.role==='platform'||d.role==='waterPlatform')});
  }
  return {flags,tiles};
}
