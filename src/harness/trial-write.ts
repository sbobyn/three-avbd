// Writing trial records to a directory (Node only; ./trial-file.ts has the format). A record
// is never overwritten: the comparison and qualification tools refuse an existing file the same
// way, so a result on disk is the run that wrote it. Dev-only: not part of the package.

import { existsSync, mkdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';
import { encodeTrialRecord, parseTrialRecord, trialFileName } from './trial-file.ts';
import type { TrialRecord } from './trial.ts';

/** Write each record as `trialFileName` in `dir` (made if missing) and return the file names. Nothing is written if any name repeats or already exists. */
export function writeTrialRecords(dir: string, records: TrialRecord[]): string[] {
  const named = records.map((record) => ({ name: trialFileName(record), body: encodeTrialRecord(record) }));
  const names = named.map((n) => n.name);
  const repeated = names.find((n, i) => names.indexOf(n) !== i);
  if (repeated) throw new Error(`trial records: two records would be written as ${repeated}`);
  const existing = names.find((n) => existsSync(join(dir, n)));
  if (existing) throw new Error(`trial records: ${existing} already exists; records are never overwritten`);
  mkdirSync(dir, { recursive: true });
  for (const { name, body } of named) writeFileSync(join(dir, name), body, { flag: 'wx' });
  return names;
}

export const readTrialRecord = (path: string): TrialRecord => parseTrialRecord(readFileSync(path, 'utf8'));
