// Exercise the selected referee with synthetic boards. No journal, art or saved match required.
import assert from 'node:assert/strict';
import { join } from 'node:path';
import { pathToFileURL } from 'node:url';

const load = file => import(pathToFileURL(join(process.argv[2], file)).href);
const { getVersionData, setData } = await load('server/data.js');
const data = getVersionData('act3autochess@V3_1_1', { log: {} });
setData(data);
const { rememberOfficialBounds } = await load('shared/plugins/officialBounds.js');
rememberOfficialBounds(data);
const { makeBattle, chessRec } = await load('test/helpers/battleHarness.js');
const { DataSource } = await load('server/sim/simdata.js');
const enemies = await load('server/sim/content/enemies.js');
const modeId = 'mode_single_20';
const tank = chessRec({
  id: 'wall', profession: 'TANK', rangeGrid: [[0, 0]], skill: null,
  stats: { blockCnt: 1, maxHp: 1e6, atk: 0, def: 0, res: 0 },
});

function lane() {
  const h = makeBattle({
    modeId, autoFinish: false, content: 'generic', extraContent: [enemies],
    defs: { enemies: data.enemies, chess: { wall: tank } },
    units: [{ uid: 1, chessId: 'wall', row: 9, col: 4 }],
  });
  h.step();
  return h;
}

// A parasite replaces a nearby kill with a walker. A leak breaks a perfect clear and leaves the wave total alone.
{
  const h = lane(), b = h.battle;
  h.spawn('enemy_9030_acpara', { pos: [9, 8] });
  const victim = h.spawn('enemy_1000_gopro_2', { pos: [9, 8] });
  const total = b.total;
  b.kill(victim, null);
  const gift = h.enemy('enemy_1221_dzomg');
  assert.ok(gift && gift.counted && !gift.inTotal);
  b.leak(gift);
  assert.equal(b.total, total);
  assert.equal(b.leakedCount, 1);
  assert.equal(b.leakedInTotal, 0);
  const receipt = Object.values(b.result().perPlayer)[0];
  assert.equal(receipt.perfect, false);
  assert.equal(receipt.leaked[0].lpr, 1);
  assert.equal(b.errorCount, 0);
}

// Require a real boosted hit for both variants. Merely observing no stun is insufficient.
for (const key of ['enemy_1375_ltnclr', 'enemy_1375_ltnclr_2']) {
  const h = lane(), wall = h.unit(1), hp = wall.hp;
  const wind = h.spawn(key, { pos: [9, 8] });
  h.run(1.5);
  assert.ok(wind.findBuff('reg:boost'));
  assert.ok(h.runUntil(() => wall.hp < hp, 20));
  assert.equal(wind.findBuff('reg:boost'), null);
  assert.ok(!wall.s.flags.stun);
  assert.equal(h.battle.errorCount, 0);
}

// Use the two real infection tiles on m04. The shield is a separate kind of token.
{
  const machine = 'token_10018_robrta_mach';
  const start = units => makeBattle({
    modeId, data: new DataSource(data), stageId: 'act3autochess_m04', autoFinish: false, units,
  });
  const owner = { uid: 1, chessId: 'chess_char_3_19_a', row: 10, col: 7, dir: 'RIGHT', skillIndex: 0 };
  const h = start([
    { kind: 'token', uid: 2, ownerUid: 1, tokenId: machine, row: 10, col: 6, dir: 'RIGHT' },
    owner,
    { uid: 3, chessId: 'chess_char_4_14_a', row: 11, col: 7, skillIndex: 0 },
    { kind: 'token', uid: 4, ownerUid: 3, tokenId: 'token_10032_jesca2_jckshd', row: 11, col: 6 },
  ]);
  h.battle.start();
  const shield = h.unit(4), before = shield.hp;
  const auto = start([owner]);
  auto.battle.start();
  for (const field of [h, auto]) {
    const devices = field.allies().filter(u => u.defId === machine);
    assert.equal(devices.length, 1);
    const [dev] = devices;
    assert.ok(dev.findBuff('terrain:infection'));
    const hp = dev.hp;
    field.run(2.1);
    assert.equal(dev.hp, hp);
    assert.ok(dev.alive);
    field.battle.retreat(field.unit(1));
    assert.equal(dev.removeReason, 'expired');
    assert.equal(field.battle.errorCount, 0);
  }
  assert.ok(shield.hp < before);
}

// A device can also lose HP by design. Compare the same device on a normal
// tile so that Stainless S2's own drain stays visible in both battles.
{
  const run = (chessId, skillIndex, tokenId, col) => {
    const h = makeBattle({
      modeId, data: new DataSource(data), stageId: 'act3autochess_m04', autoFinish: false,
      units: [
        { uid: 1, chessId, row: 10, col: 7, dir: 'RIGHT', skillIndex },
        { uid: 2, kind: 'token', tokenId, ownerUid: 1, row: 10, col, dir: 'LEFT' },
      ],
    });
    h.battle.start();
    const dev = h.unit(2), hp = dev.hp;
    assert.equal(dev.defId, tokenId);
    assert.equal(Boolean(dev.findBuff('terrain:infection')), col === 6);
    h.run(2.1);
    assert.ok(dev.alive);
    assert.equal(h.battle.errorCount, 0);
    return hp - dev.hp;
  };
  const owners = Object.values(data.chess).filter(c => c.subProfessionId === 'craftsman');
  for (const [id, skill] of [
    ['token_10018_robrta_mach', 0], ['token_10041_cathy_catsld', 0],
    ['token_10027_ironmn_pile1', 0], ['token_10027_ironmn_pile2', 1], ['token_10027_ironmn_pile3', 2],
  ]) {
    const forms = owners.filter(c => c.tokens?.includes(id));
    assert.equal(forms.length, 2, id);
    for (const form of forms) {
      const dry = run(form.chessId, skill, id, 5);
      assert.equal(run(form.chessId, skill, id, 6), dry, id);
      if (id === 'token_10027_ironmn_pile2') assert.ok(dry > 0);
      else assert.equal(dry, 0, id);
    }
  }
}
