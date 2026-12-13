// Re-run the accepted hidden match and verify every recorded frame against the timed panel.
import {readFileSync, writeFileSync} from 'node:fs';
import {createHash} from 'node:crypto';
import {runTeacher} from './teacher_match.mjs';
const [requestPath,panelPath,outPath]=process.argv.slice(2);
const req=JSON.parse(readFileSync(requestPath));
const [expected]=readFileSync(panelPath,'utf8').trim().split(/\r?\n/).map(x=>JSON.parse(x));
const {rows,header}=runTeacher(req);
const digest=createHash('sha256').update(JSON.stringify(header));
for (const row of rows) digest.update(row.frame);
const hash=digest.digest('hex');
if (hash!==expected.hash || rows.length!==expected.labels) throw new Error('Hidden trajectory mismatch');
writeFileSync(outPath,JSON.stringify({hash,rules:expected.rules, encoding:expected.encoding,
  ...header, frame_hashes:rows.map(r=>createHash('sha256').update(r.frame).digest('hex'))}),
  {flag:'wx'});
