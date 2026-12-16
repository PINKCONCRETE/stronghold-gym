// Optional source-level counters, attached AFTER the verified step transforms.
// Run in a separate serial audit, never while timing. None of the values feed
// back into the policy, the simulator or the equality digest.
import { writeFileSync } from 'node:fs';
import { registerHooks } from 'node:module';
import { resolve } from 'node:path';
import { pathToFileURL } from 'node:url';

export const counts = {
  battle_steps: 0,
  enemy_updates: 0,
  ally_attacks: 0,
  buff_snapshot_entries: 0,
  hook_snapshot_entries: 0,
  attack_profile_calls: 0,
  phase_dispatch_calls: 0,
  queued_client_events: 0,
};

export function countWork(root, output, fast) {
  const patches = new Map();
  function track(path, anchor, key, expected = 1, assignment = false) {
    const url = pathToFileURL(resolve(root, 'server/sim', path + '.js')).href;
    const jobs = patches.get(url) ?? [];
    jobs.push(source => {
      if (source.split(anchor).length !== expected + 1) throw Error('Unrecognized counter: ' + key);
      // The snapshot loops lack braces. Count each actual reference copied.
      const body = assignment ? '{ ' + anchor + ' ++ashWork.' + key + '; }'
                              : anchor + ' ++ashWork.' + key + ';';
      return source.replaceAll(anchor, body);
    });
    patches.set(url, jobs);
  }
  // The accelerated lifecycle retains a cold copy for overridden phase handlers.
  track('battle/lifecycle', 'this._stepping = true;', 'battle_steps', fast ? 2 : 1);
  track('battle/lifecycle', '_phase(name, fn) {', 'phase_dispatch_calls');
  track('battle/status', 'arr[m++] = src[j];', 'buff_snapshot_entries', 1, true);
  track('battle/hooks', 'arr[i] = list[i];', 'hook_snapshot_entries', 1, true);
  track('battle/events', 'this._evq.push(tuple);', 'queued_client_events');
  track('ai', 'export function effectiveProfile(u) {', 'attack_profile_calls');
  track('ai', 'export function updateEnemy(b, e, dt) {', 'enemy_updates');
  track('ai', 'export function performAttack(b, u, prof, targets, opts = null) {', 'ally_attacks');
  const applied = new Set();
  registerHooks({
    load(url, context, next) {
      const result = next(url, context);
      const jobs = patches.get(url);
      if (!jobs) return result;
      const instrumented = jobs.reduce((source, patch) => patch(source),
        Buffer.from(result.source).toString('utf8'));
      applied.add(url);
      return { ...result, source: 'import {counts as ashWork} from ' +
        JSON.stringify(import.meta.url) + ';\n' + instrumented };
    },
  });
  process.once('exit', code => {
    if (!code && patches.size === applied.size) {
      writeFileSync(output, JSON.stringify(counts), { flag: 'wx' });
    }
  });
}
