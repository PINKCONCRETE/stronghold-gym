// Single-match binary protocol for the exact teacher collector.
import fs from 'node:fs';
import {runTeacher} from './teacher_match.mjs';

const req = JSON.parse(fs.readFileSync(0, 'utf8'));
const {header, rows} = runTeacher(req);
process.stdout.write(JSON.stringify(header) + '\n');
for (const {frame} of rows) process.stdout.write(frame);
