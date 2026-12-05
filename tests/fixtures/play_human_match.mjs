import assert from 'node:assert/strict';
import path from 'node:path';
import { pathToFileURL } from 'node:url';

const [protocol, name] = process.argv.slice(2);
const load = rel => import(pathToFileURL(path.join(protocol, rel)).href);
const { startServer } = await load('server/index.js');
const { TestClient } = await load('test/helpers/wsClient.js');
const { attachWsSimClient } = await load('test/match/simClient.js');
const { getVersionData } = await load('server/data.js');
const { DataSource } = await load('server/sim/simdata.js');

const version = 'act3autochess@V3_1_1';
const server = await startServer({ port: 0, host: '127.0.0.1', assetIndex: false, seedFn: () => 69,
  matchHost: { matchOptions: { botRehearsal: 0, timerScale: 0.04, combatSpeed: 100 } } });
let client, sim;
try {
  assert.equal((await fetch(server.url)).status, 200);
  client = await TestClient.connect('ws://127.0.0.1:' + server.port + '/ws');
  const welcome = await client.hello(name);
  client.id = welcome.playerId;
  sim = attachWsSimClient(client, { ds: new DataSource(getVersionData(version), null), withCs: true });
  const ok = async msg => {
    const reply = await client.request(msg, 15000);
    assert.equal(reply.t, 'ok', JSON.stringify({ msg, reply }));
  };
  await ok({ t: 'room.create', mode: 'solo', difficulty: 'NORMAL', version: undefined, soloUnlimited: true });
  const room = await client.waitFor('room.state', x => !!x.content);
  assert.equal(room.version, version);
  await ok({ t: 'room.contentReady', cs: room.content.cs, ok: true });
  await ok({ t: 'room.start' });
  const info = await client.waitFor('m.public', p => p.phase === 'INFO_CHECK', 15000);
  assert.equal((await client.request({ t: 'g.buy', slot: 0 })).t, 'error');
  if (info.bondChoice) await ok({ t: 'g.bondGroup', idx: 0, setupRevision: info.setupRevision || 0 });
  await ok({ t: 'g.infoReady', setupRevision: info.setupRevision || 0 });
  const seen = new Set();
  while (true) {
    const next = await client.waitFor(null, p => p.t === 'm.result' ||
      (p.t === 'm.public' && ['BAND_DRAFT', 'CUSTOM_CHECK', 'SP_DRAFT', 'PREP'].includes(p.phase) &&
       !seen.has(p.phase + p.round)), 20000);
    if (next.t === 'm.result') {
      assert.ok(next.reason === 'defeat' || next.reason === 'eliminated' || next.victory);
      break;
    }
    seen.add(next.phase + next.round);
    if (next.phase === 'BAND_DRAFT') await ok({ t: 'g.band', bandId: 'band_amiya' });
    else if (next.phase === 'CUSTOM_CHECK') await ok({ t: 'g.diyBring', slots: [] });
    else if (next.phase === 'SP_DRAFT') await ok({ t: 'g.choice', idx: 0 });
    else {
      if (next.round === 1) {
        const own = await client.waitFor('m.private', p => p.canReady && p.shop.slots.some(Boolean));
        const slot = own.shop.slots.findIndex(s => s?.kind === 'chess' && !s.sold && s.price <= own.funds);
        assert.ok(slot >= 0);
        await ok({ t: 'g.buy', slot });
        const updated = await client.waitFor('m.private', p => p.hand.some(Boolean) && p.shop.slots[slot]?.sold);
        const uid = updated.hand.find(u => u?.kind === 'chess').uid;
        let placed = false;
        for (let row = 9; row <= 12 && !placed; row++) {
          for (let col = 2; col <= 10 && !placed; col++) {
            const r = await client.request({ t: 'g.move', uid, to: { area: 'board', row, col }, dir: 'UP' });
            placed = r.t === 'ok';
          }
        }
        assert.ok(placed);
      }
      await ok({ t: 'g.ready', ready: true });
    }
    if (sim.error) throw sim.error;
  }
  assert.ok(sim.starts.length);
} finally {
  sim?.close();
  await client?.terminate();
  await server.close();
}
