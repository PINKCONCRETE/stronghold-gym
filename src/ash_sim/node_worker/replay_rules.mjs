// Preload for explicit replay imports only. Bind both migration workers to the
// same audited checkout before they import any game modules.
import { selectProtocol } from './select_protocol.mjs';

const [directory, version, recorded] = process.argv.slice(2);
selectProtocol(directory);
const { versionById } = await import('../../../third_party/stronghold-protocol/shared/versions.js');
if (!version || !versionById(version)) throw Error('Unknown replay version');
const { buildContentSet } = await import('../../../third_party/stronghold-protocol/server/plugins/contentSet.js');
const expected = buildContentSet({ registry: {}, version }).cs;
if (!recorded || expected !== recorded) {
  throw Error('rules fingerprint mismatch for ' + version + ': recorded ' + recorded + ', expected ' + expected);
}
