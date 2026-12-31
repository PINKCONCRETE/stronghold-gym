// Loaded before any protocol modules. A preview must use a clean, reviewed tree
// for both catalogs. Never change the season submodule or let a branch name act as a pin.
import {execFileSync} from 'node:child_process';
import {readFileSync, realpathSync} from 'node:fs';
import Module from 'node:module';
import {relative, resolve} from 'node:path';
import {fileURLToPath, pathToFileURL} from 'node:url';

const preview = process.env.ASH_PREVIEW_PROTOCOL;
if (preview !== undefined && !process.execArgv.includes('./scripts/v7/catalog_source.mjs'))
  throw new Error('Build preview catalogs with Cargo so the resolver runs before imports');
const track = preview === undefined ? 'season01' : 'preview';
const pin = new URL(`../../crates/ash-sim/rules/${track}.rev`, import.meta.url);
export const rev = readFileSync(pin, 'utf8').trim();
const frozen = new URL('../../third_party/stronghold-protocol/', import.meta.url);
const root = preview ?? fileURLToPath(frozen);
const git = (...args) => execFileSync('git', ['-C', root, ...args], {encoding:'utf8'}).trim();
if (relative(realpathSync(git('rev-parse','--show-toplevel')), realpathSync(root)))
  throw new Error('Expected a protocol repository root');
if (!/^[a-f0-9]{40}$/.test(rev) || git('rev-parse','HEAD') !== rev)
  throw new Error(`Expected ${track} protocol at ${rev}`);
if (git('status','--porcelain','--untracked-files=all','--','data','server','shared'))
  throw new Error('Protocol rules contain local changes');

if (preview !== undefined) {
  if (!Module.registerHooks) throw new Error('Preview builds require Node.js 22.15+');
  const to = pathToFileURL(resolve(root)).href + '/';
  // Only rebase relative imports into the protocol. Imports inside that checkout
  // resolve normally and therefore cannot mix the two rule registries.
  Module.registerHooks({
    resolve(specifier, context, nextResolve) {
      if (specifier.startsWith('.') && context.parentURL?.startsWith('file:')) {
        const url = new URL(specifier, context.parentURL).href;
        if (url.startsWith(frozen.href)) return nextResolve(to + url.slice(frozen.href.length), context);
      }
      return nextResolve(specifier, context);
    },
  });
}
