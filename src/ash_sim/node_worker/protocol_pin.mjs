// Identify rules from what Node actually reads, including the checkout of a
// wheel user who has no Git metadata. Windows CRLF and LF checkouts agree.
import { createHash } from 'node:crypto';
import { readdirSync, readFileSync } from 'node:fs';
import { join } from 'node:path';

const revisions = new Map([
  ['8a9a6df98ca8b122d8b269d31245f9437a17ddc247d38b7a598f30787c8d9f9c',
   'f25db97670dc3562e12d36600449f99dc8d8e020'],
  ['91840e31a7de4523599edaabc3ea8ad7cbf9ed36788ea12f1650fdcb7a50fc57',
   'f609299c537f34bae314fa17a6f78d92214b1a92'],
  ['21d54c6eb231232d0046eda94653d68484b7b2e20d3c60e2a1ebef601a77e9a3',
   '8772b8fc778f38d7cbeb5e588c0f8bd5d81d22d4'],
  ['b61c7abed8eef38e71952749c604ac704a40dddd30bb8b847f2e9b9b51daf5c8',
   'ca1fe23db016241a3b4d79bbec52c14f433d9a8b'],
]);

export function identifyProtocol(root) {
  const paths = [];
  function visit(dir) {
    for (const entry of readdirSync(join(root, dir), { withFileTypes: true })) {
      const name = dir + '/' + entry.name;
      if (entry.isSymbolicLink()) throw Error('Unexpected link in rules tree: ' + name);
      if (entry.isDirectory()) visit(name);
      else if (/\.(?:[cm]?js|json)$/.test(name)) paths.push(name);
    }
  }
  for (const dir of ['server', 'shared', 'data']) visit(dir);
  const hash = createHash('sha256');
  for (const name of paths.sort()) {
    const raw = readFileSync(join(root, name));
    const content = raw.includes(13) ? raw.toString('utf8').replaceAll('\r\n', '\n') : raw;
    hash.update(name + '\0').update(createHash('sha256').update(content).digest());
  }
  const rules_sha256 = hash.digest('hex');
  const revision = revisions.get(rules_sha256);
  if (!revision) {
    throw Error('Unknown Stronghold-Protocol rules or data (' + rules_sha256 +
                '). Use the clean pinned submodule or a supported checkout.');
  }
  return { revision, rules_sha256 };
}
