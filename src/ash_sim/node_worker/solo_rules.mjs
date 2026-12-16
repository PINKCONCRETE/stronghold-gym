// The legacy Node bridges also use the fixed solo-20 rules.
import { selectProtocol } from './select_protocol.mjs';
selectProtocol(process.env.ASH_SOLO_PROTOCOL_ROOT, '8772b8fc');
