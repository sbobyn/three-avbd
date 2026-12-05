// Preloaded with --import (tests/hold-yield.test.ts): every reference Solver a test makes steps with
// Solver.holdYield on, so a test file written for the default runs with the option forced on. It wraps
// Joint.initialize (each step's first call on a joint), and on exit reports on stderr how many solvers it set.
import { writeSync } from 'node:fs';
import { Joint } from '../../src/avbd3d/ref/forces.ts';
import type { Solver } from '../../src/avbd3d/ref/solver.ts';

const forced = new WeakSet<Solver>();
let count = 0;
const initialize = Joint.prototype.initialize;
Joint.prototype.initialize = function (this: Joint): boolean {
  const { solver } = this;
  if (!forced.has(solver)) {
    forced.add(solver);
    count++;
  }
  solver.holdYield = true;
  return initialize.call(this);
};
// (writeSync: a pipe's asynchronous write would be lost at exit)
process.on('exit', () => writeSync(2, `holdYield forced on ${count} solvers\n`));
