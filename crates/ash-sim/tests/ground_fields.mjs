import fs from 'node:fs';
import { Grid } from '../../../third_party/stronghold-protocol/server/sim/grid.js';
import { GEO } from '../../../third_party/stronghold-protocol/shared/constants.js';
const dir = new URL('../../../third_party/stronghold-protocol/data/versions/act3autochess-v3_1_1/', import.meta.url);
const stages = JSON.parse(fs.readFileSync(new URL('stages.json', dir)));
const rects = { normal: GEO.NORMAL_RECT, unite: GEO.UNITE_RECT, boss: GEO.BOSS_RECT };
for (const [id, st] of Object.entries(stages)) {
  if (process.argv[2] && process.argv[2] !== id) continue;
  for (const [name, rect] of Object.entries(rects)) {
    if (process.argv[3] && process.argv[3] !== name) continue;
    const grid = new Grid({ ...st, legend: st.tiles }, rect);
    const cells = [];
    for (let r = rect.r0; r <= rect.r1; r++) for (let c = rect.c0; c <= rect.c1; c++) {
      if (grid.walkable(r,c)) cells.push([r,c]);
    }
    if (!cells.length) continue;
    const end = cells.at(-1), a = cells[Math.floor(cells.length / 2)], b = cells[Math.floor(cells.length / 3)];
    const ops = [null, [a,'crate',true], [a,'block',true], [b,'block',true], [a,'crate',false],
      [a,'block',false], [a,'block',false], [b,'block',false], [end,'block',true]];
    for (let i = 0; i < ops.length; i++) {
      if (ops[i]) { const [tile, kind, on] = ops[i]; grid.setObstacle(...tile, on, kind); }
      for (const diagonal of [true,false]) for (const ignore of [false,true]) {
        const f = grid.flowField(...end, { allowDiagonal: diagonal, ignoreObstacles: ignore });
        console.log(JSON.stringify({ id, name, bounds:[rect.r0,rect.r1,rect.c0,rect.c1], end,
          prefix:ops.slice(1,i+1), diagonal, ignore, version:grid.version, dist:[...f.dist], next:[...f.next],
          extra: ['parent','pen','official','cost','deep'].map(k=>[...f[k]]) }));
      }
    }
  }
}
