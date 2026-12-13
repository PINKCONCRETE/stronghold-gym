// A complete fixed-tick normal battlefield. The parent owns the multiplayer clock.
import {workerData} from 'node:worker_threads';
import {getVersionData, setData} from '../../../third_party/stronghold-protocol/server/data.js';
import {rememberOfficialBounds} from '../../../third_party/stronghold-protocol/shared/plugins/officialBounds.js';

const data = getVersionData('act3autochess@V3_1_1', {log:{}});
setData(data);
rememberOfficialBounds(data);
if (process.env.ASH_MATCH_LIBRARY) await import('./native_match.mjs');
const {Battle} = await import('../../../third_party/stronghold-protocol/server/sim/Battle.js');
const {DataSource} = await import('../../../third_party/stronghold-protocol/server/sim/simdata.js');
const {runNormalField} = await import('./normal_field_trace.mjs');
const source = new DataSource(data, null);
const {port, flag} = workerData;
const signal = new Int32Array(flag);
const measured = workerData.measure ? (await import('./field_metrics.mjs')).measureFields() : null;
function simulate(opts) {
  try {
    const battle = new Battle({...opts, data:source, logger:{}});
    const metrics = measured && {ticks:0, ns:0, equippedCasts:0};
    if (measured) measured.set(battle, metrics);
    const receipt = runNormalField(battle);
    if (measured) receipt.metrics = metrics;
    return receipt;
  } catch (error) {
    return {error:String(error)};
  }
}
port.on('message', fields => {
  try {
    port.postMessage(fields.map(simulate));
  } finally {
    Atomics.store(signal, 0, 1);
    Atomics.notify(signal, 0);
  }
});
