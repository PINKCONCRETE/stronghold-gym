// Resolve absolute and relative imports to one verified upstream checkout.
import { realpathSync } from 'node:fs';
import { registerHooks } from 'node:module';
import { sep } from 'node:path';
import { pathToFileURL } from 'node:url';
import { identifyProtocol } from './protocol_pin.mjs';

const here = new URL('.', import.meta.url).href;
const vendor = new URL('../../../third_party/stronghold-protocol/', here);

export function selectProtocol(directory, expected = '') {
  const root = realpathSync(directory);
  const source = pathToFileURL(root + sep);
  const pin = identifyProtocol(root);
  if (expected && !pin.revision.startsWith(expected)) {
    throw Error('Expected Stronghold-Protocol ' + expected + ', found ' + pin.revision);
  }
  if (vendor.href !== source.href) {
    // The installed wheel contains Gym only. Redirect its imports (including
    // absolute file: URLs) to one independently installed, verified checkout.
    registerHooks({
      resolve(specifier, context, next) {
        if (context.parentURL?.startsWith(here) && /^(?:file:|\.\.?\/)/.test(specifier)) {
          const url = new URL(specifier, context.parentURL).href;
          if (url.startsWith(vendor.href)) specifier = source.href + url.slice(vendor.href.length);
        }
        return next(specifier, context);
      }
    });
  }
  return {root, pin};
}
