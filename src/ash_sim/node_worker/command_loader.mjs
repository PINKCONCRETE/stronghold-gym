// Keep the frozen bridge and its rules fingerprint intact. Substitute only its
// observation import in workers explicitly launched for the command action profile.
import {registerHooks} from 'node:module';
const bridge = new URL('./tactical_bridge.mjs',import.meta.url).href;
const encoder = new URL('./command_actions.mjs',import.meta.url).href;
registerHooks({
  resolve(specifier,context,nextResolve) {
    if (context.parentURL === bridge && specifier === './tactical_encoding.mjs')
      return {url:encoder,shortCircuit:true};
    return nextResolve(specifier,context);
  },
});
