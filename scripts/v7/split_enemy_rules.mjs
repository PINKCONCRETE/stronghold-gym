// Lower the lexical flags of the pinned TIMES registrations once, without running combat callbacks.
import assert from 'node:assert/strict';
import {ClosureReader, fingerprint} from './closure_rules.mjs';

export const DEATH_SPAWN = '077184cb117e6fca93c27d404f2cf8c178e211f58cbdfffd6941864f8f272ee7';
const TIMES = '63dc3b6be5d1bb9d4e16091588b2cb827835cf1f033a877f9ff49e64241227d4';
export async function splitRegistrations(...registries) {
  const entries = new Map();
  const reader = new ClosureReader();
  try {
    for (const builder of new Set(registries.flatMap(r => Object.values(r)))) {
      const factory = fingerprint(builder);
      if (factory === DEATH_SPAWN) {
        const parts = builder({t:{}, tS:{}});
        assert.deepEqual(parts.map(p => Object.keys(p)), [['death']]);
        assert.equal(fingerprint(parts[0].death), 'ccdd5d30af33e08bc4efa220d8682482c5a8265be78bdb463f59d782f3ba80fb');
      } else if (factory === TIMES) {
        const value = await reader.inspect(builder, async fn => (await reader.bindings(fn)).get('artsOnly')?.value);
        assert.equal(typeof value, 'boolean');
        entries.set(builder, {timesArtsOnly:value});
      }
    }
  } finally { reader.close(); }
  return entries;
}
