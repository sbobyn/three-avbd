import assert from 'node:assert/strict';
import test from 'node:test';
import type { GpuContact, GpuCounters3D } from 'three-avbd/advanced';
import { projectTactilePad, readTactilePad, tactilePadGrid, tactilePadSize } from '../examples/tactile-pad.ts';

const [width, thickness, depth] = tactilePadSize;
const { columns, rows, cellAreaM2 } = tactilePadGrid;
const pad = { index: 3, enabled: true };
const load = { index: 7, enabled: true };

function point(x: number, z: number, normalN: number): GpuContact {
  return {
    a: load.index, b: pad.index, feature: 0, stick: false,
    rA: [0, -1, 0], rB: [x, thickness / 2, z],
    normal: [0, 1, 0], pen: [1, 1, 1], lam: [-normalN, 0, 0],
  };
}

function sampledWorld(contacts: GpuContact[], overrides: Partial<GpuCounters3D> = {}) {
  return {
    stepCount: 14, sdfCollisionsEnabled: false, ccd: null,
    solver: {
      sleeping: false,
      async readCounters() {
        return { pairs: 1, contacts: contacts.length, manifolds: 1, overflow: 0, clashes: 0, colors: 1, ...overrides };
      },
      async readContactList() { return contacts; },
    },
  };
}

test('tactile pad accumulates projected normal load in newtons and cell-average pressure in pascals', () => {
  const near = point(-.07, -.05, 1);
  const sameCell = { ...point(-.065, -.045, 2), lam: [-2, .05, -.1] };
  const far = { ...point(.07, .05, 5), normal: [.6, .8, 0] };
  const readout = projectTactilePad([near, sameCell, far], pad.index, load.index);
  assert.ok(readout);
  assert.equal(readout.normalLoadN, 7);
  assert.equal(readout.pressurePa[0], 3 / .0004);
  assert.equal(readout.pressurePa[columns * rows - 1], 4 / .0004);
  assert.equal(readout.pressurePa.filter(Boolean).length, 2);
  const [x, z] = readout.centerOfPressureM!;
  assert.ok(Math.abs(x - .08 / 7) < 1e-12);
  assert.ok(Math.abs(z - .06 / 7) < 1e-12);
  assert.equal(readout.pressurePa.reduce((sum, pressure) => sum + pressure * cellAreaM2, 0), 7);
});

test('tactile pad uses its own anchor and inverts the normal when the slots trade roles', () => {
  const padInB = point(.03, -.03, 2);
  const padInA = { ...padInB, rA: padInB.rB, rB: padInB.rA, normal: [0, -1, 0] };
  assert.deepEqual(projectTactilePad([padInA], load.index, pad.index), projectTactilePad([padInB], pad.index, load.index));
});

test('tactile pad keeps boundary points and filters other pairs and faces', () => {
  const corner = point(width / 2 + 1e-8, depth / 2, 2);
  const side = { ...point(0, 0, 5), normal: [1, 0, 0] };
  const bottom = { ...point(0, 0, 5), rB: [0, -thickness / 2, 0], normal: [0, -1, 0] };
  const outside = point(width / 2 + .01, 0, 5);
  const otherPair = { ...point(0, 0, 5), a: 9 };
  const readout = projectTactilePad([corner, side, bottom, outside, otherPair], pad.index, load.index);
  assert.ok(readout);
  assert.equal(readout.normalLoadN, 2);
  assert.equal(readout.pressurePa[columns * rows - 1], 2 / cellAreaM2);
  assert.deepEqual(readout.centerOfPressureM, [width / 2, depth / 2]);
});

test('a completed World sample carries its step and the load read from its contact rows', async () => {
  const sample = await readTactilePad(sampledWorld([point(.025, -.018, 9.81)]), pad, load);
  assert.equal(sample.step, 14);
  assert.ok(sample.readout);
  assert.equal(sample.readout.normalLoadN, 9.81);
});

test('a complete unloaded step has zero pressure and no centre of pressure', async () => {
  for (const contacts of [[], [point(0, 0, 0)]]) {
    const sample = await readTactilePad(sampledWorld(contacts), pad, load);
    assert.equal(sample.step, 14);
    assert.ok(sample.readout);
    assert.equal(sample.readout.normalLoadN, 0);
    assert.deepEqual(sample.readout.pressurePa, new Float64Array(rows * columns));
    assert.equal(sample.readout.centerOfPressureM, null);
  }
});

test('tactile pad marks unavailable reads without presenting a zero load', async () => {
  const row = point(0, 0, 4);
  const unavailable = [
    [{ ...sampledWorld([]), stepCount: 0 }, load, 'before-step'],
    [sampledWorld([]), { ...load, enabled: false }, 'inactive-pair'],
    [{ ...sampledWorld([]), sdfCollisionsEnabled: true }, load, 'unsupported-world'],
    [{ ...sampledWorld([]), ccd: { minSpeed: 1 } }, load, 'unsupported-world'],
    [sampledWorld([row], { overflow: 2 }), load, 'overflow'],
    [sampledWorld([], { stepHeld: 1 }), load, 'overflow'],
    [sampledWorld([], { contacts: 1 }), load, 'incomplete-contacts'],
    [sampledWorld([{ ...row, lam: [NaN, 0, 0] }]), load, 'incomplete-contacts'],
  ] as const;
  for (const [world, partner, reason] of unavailable) {
    assert.deepEqual(await readTactilePad(world, pad, partner), { step: world.stepCount, readout: null, reason });
  }
  const world = sampledWorld([row]);
  world.solver.readContactList = async () => { world.stepCount++; return [row]; };
  assert.deepEqual(await readTactilePad(world, pad, load), { step: 14, readout: null, reason: 'step-changed' });
});
