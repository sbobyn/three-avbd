// rotatingCompaction (STE-3748), host side, on a recording fake device (no GPU). Off or absent, every module, write and
// dispatch is exactly the default's; on, the only difference is the topology module's compaction priority: the two
// named rewrites below, each matching the default module once. 2D never asks for it.

import assert from 'node:assert/strict';
import { test } from 'node:test';
import { PRELUDE as PRELUDE_2D } from '../src/avbd2d/gpu/layout.ts';
import { PRELUDE_3D, TOPOLOGY_ACCESSORS_3D } from '../src/avbd3d/gpu/layout.ts';
import { GpuSolver3D } from '../src/avbd3d/gpu/solver.ts';
import { bendTopologyWGSL } from '../src/avbd3d/gpu/wgsl-bending.ts';
import { makeTopologyWGSL } from '../src/core/wgsl-topology.ts';
import { fakeDevice } from './helpers/fake-gpu-log.ts';
import { rigidScene, rigidWorld, solverScenarios } from './helpers/sleep-scenarios.ts';

const ROTATING: [string, string][] = [
  [`  return pi > pj || (pi == pj && i > j);
}

fn neighbour(b: u32, e: u32) -> i32 {`, `  return pi > pj || (pi == pj && i > j);
}

// Compaction's priority (rotatingCompaction): re-hashed each step, so the bodies that beat all their neighbours change
fn compactionBeats(i: u32, j: u32) -> bool {
  let seed = hash32(params.step * 0x9e3779b9u);
  let pi = hash32(i ^ seed);
  let pj = hash32(j ^ seed);
  return pi > pj || (pi == pj && i > j);
}

fn neighbour(b: u32, e: u32) -> i32 {`],
  ['      if (j >= 0 && !beats(b, u32(j))) { isMax = false; }', '      if (j >= 0 && !compactionBeats(b, u32(j))) { isMax = false; }'],
];
const rotate = (code: string): string => {
  for (const [from, to] of ROTATING) {
    assert.equal(code.split(from).length, 2, 'each rewrite matches the default topology module once');
    code = code.replace(from, to);
  }
  return code;
};
const isTopology = (l: string) => l.startsWith('module') && l.includes('fn colorCount(');

test('makeTopologyWGSL: rotatingCompaction off is the default text; on, only the compaction priority differs', () => {
  for (const prelude of [PRELUDE_3D, PRELUDE_2D]) {
    for (const [clashing, particles, apart, keep] of [[undefined, false, false, false], [7, true, false, false], [7, false, true, true]] as const) {
      const plain = makeTopologyWGSL(prelude, TOPOLOGY_ACCESSORS_3D, '', clashing, particles, apart, keep);
      assert.equal(makeTopologyWGSL(prelude, TOPOLOGY_ACCESSORS_3D, '', clashing, particles, apart, keep, false), plain);
      assert.equal(makeTopologyWGSL(prelude, TOPOLOGY_ACCESSORS_3D, '', clashing, particles, apart, keep, true), rotate(plain));
    }
  }
  // The four-endpoint (bending) variant still applies on top of it
  const rotating = makeTopologyWGSL(PRELUDE_3D, TOPOLOGY_ACCESSORS_3D, '', 7, true, false, false, true);
  assert.ok(bendTopologyWGSL(rotating).includes('compactionBeats(b, u32(j))'));
});

test('rotatingCompaction: a solver or World off is the default exactly; on, only the topology module differs', async () => {
  for (const [name, run] of Object.entries(solverScenarios)) {
    const plain = run({});
    assert.deepEqual(run({ rotatingCompaction: false }), plain, name);
    const on = run({ rotatingCompaction: true });
    assert.deepEqual(on, plain.map((l) => (isTopology(l) ? rotate(l) : l)), name);
    assert.ok(plain.some(isTopology), `${name}: a topology module`);
  }
  for (const extra of [{}, { sleep: true }] as const) {
    const plain = await rigidWorld(extra);
    assert.deepEqual(await rigidWorld({ ...extra, rotatingCompaction: false }), plain);
    assert.deepEqual(await rigidWorld({ ...extra, rotatingCompaction: true }), plain.map((l) => (isTopology(l) ? rotate(l) : l)));
  }
});

test('rotatingCompaction must be a boolean', async () => {
  for (const bad of [1, 'yes', null]) {
    assert.throws(() => new GpuSolver3D(fakeDevice(8).device, rigidScene(), { rotatingCompaction: bad as never }), /rotatingCompaction must be boolean/);
    await assert.rejects(rigidWorld({ rotatingCompaction: bad as never }), /rotatingCompaction must be true or false/);
  }
});

test('rotatingCompaction: off, the colour adaptation is the default exactly; on, rounds never shrink below 8', () => {
  // Readbacks (colours in use, clashes): a quiet start, clashes, a quiet stretch, more colours, then a long quiet tail
  const reads: [number, number][] = [[3, 0], [3, 0], [3, 0], [3, 0], [9, 2], [9, 1], ...Array<[number, number]>(9).fill([9, 0]), [12, 0], [12, 0], ...Array<[number, number]>(16).fill([5, 0]), [4, 0]];
  const trace = (options: { rotatingCompaction?: boolean }) => {
    const s = new GpuSolver3D(fakeDevice(8).device, rigidScene(), options);
    const out = [[s.colorCap, s.colorRounds]];
    for (const [colors, clashes] of reads) {
      s.adaptColors({ pairs: 0, contacts: 0, overflow: 0, manifolds: 0, colors, clashes });
      out.push([s.colorCap, s.colorRounds]);
    }
    return out;
  };
  // (cap, rounds) after each read, as the adaptation before the option gave them (2026-12-04)
  const plain = [[8, 16], [8, 16], [8, 16], [6, 12], [6, 12], [14, 24], [18, 32], [18, 32], [18, 32], [12, 28], [12, 28], [12, 28], [12, 24], [12, 24], [12, 24], [12, 20], [17, 20], [17, 20], [17, 20], [8, 16], [8, 16], [8, 16], [8, 12], [8, 12], [8, 12], [8, 8], [8, 8], [8, 8], [8, 4], [8, 4], [8, 4], [8, 4], [8, 4], [8, 4], [8, 4]];
  assert.deepEqual(trace({}), plain);
  assert.deepEqual(trace({ rotatingCompaction: false }), plain);
  // On: the same caps, and the rounds stop at 8
  assert.deepEqual(trace({ rotatingCompaction: true }), plain.map(([cap, rounds]) => [cap, Math.max(8, rounds)]));
});
