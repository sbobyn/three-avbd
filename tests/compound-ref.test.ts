// The reference compound (STE-3343 WC-10, ../src/avbd3d/ref/compound.ts): opt-in, one Manifold a touching child
// pair. Checked here:
//   - a one-child compound is the body of its shape, bit for bit (box; capsule; sphere as a zero-length capsule),
//     so a child collides exactly as that body does;
//   - per-child-pair manifolds: their children, normals, frictions, and no contact between one compound's children;
//   - an L and a dumbbell against the same parts welded with fixed joints (design §9.2 case 7), at rest and in a flat
//     3 m/s landing, 2 s: poses within 1 cm (measured: 0.05 mm and 0.8 mm for the L, 0.11 mm and 2.8 mm for the
//     dumbbell);
//   - compoundShape's record size and radius against src/lib/compound.ts composeCompound's.
// The demo's scenes never construct a Compound: tests/avbd3d-ref.test.ts holds the oracle fixtures unchanged.

import assert from 'node:assert/strict';
import { test } from 'node:test';
import { cylinderHull } from '../src/avbd3d/hull.ts';
import { Rigid } from '../src/avbd3d/ref/body.ts';
import { Capsule } from '../src/avbd3d/ref/capsule.ts';
import { Compound, compoundShape } from '../src/avbd3d/ref/compound.ts';
import { Joint } from '../src/avbd3d/ref/forces.ts';
import { Manifold } from '../src/avbd3d/ref/manifold.ts';
import { Solver } from '../src/avbd3d/ref/solver.ts';
import { composeCompound } from '../src/lib/compound.ts';
import { axisAngle, DUMBBELL_PARTS, floor, L_PARTS, refCompound, turn, weldedParts } from './helpers/compounds.ts';
import { random } from './helpers/meshes.ts';

type CompoundPart = Parameters<typeof composeCompound>[0][number];

const manifolds = (s: Solver) => s.forces.filter((f): f is Manifold => f instanceof Manifold);
const pose = (b: Rigid) => [...b.positionLin, ...b.positionAng];

test('a one-child compound is the body of its shape, bit for bit', () => {
  const tilt = axisAngle([1, 0.4, 0.2], 0.5);
  const cases: [string, (s: Solver, position: number[], velocity: number[]) => Rigid, (s: Solver, position: number[], velocity: number[], body: Rigid) => Rigid][] = [
    ['box', (s, p, v) => { const b = new Rigid(s, [0.3, 0.2, 0.5], 1, 0.4, p, v); b.positionAng.set(tilt); return b; },
      (s, p, v, b) => new Compound(s, compoundShape([{ shape: 'box', position: [0, 0, 0], rotation: [0, 0, 0, 1], size: [0.3, 0.2, 0.5], friction: 0.4 }]), b.mass, b.moment, 0.4, p, tilt, v)],
    // (Dyadic sizes: a child's capsule radius and half length are read back from its size, h = size.y / 2 - r)
    ['capsule', (s, p, v) => new Capsule(s, 0.125, 0.25, 1, 0.4, p, tilt, v),
      (s, p, v, b) => new Compound(s, compoundShape([{ shape: 'capsule', position: [0, 0, 0], rotation: [0, 0, 0, 1], size: [0.25, 0.75, 0.25], friction: 0.4 }]), b.mass, b.moment, 0.4, p, tilt, v)],
    ['sphere', (s, p, v) => new Capsule(s, 0.15, 0, 1, 0.4, p, tilt, v),
      (s, p, v, b) => new Compound(s, compoundShape([{ shape: 'sphere', position: [0, 0, 0], rotation: [0, 0, 0, 1], size: [0.3, 0.3, 0.3], friction: 0.4 }]), b.mass, b.moment, 0.4, p, tilt, v)],
  ];
  for (const [name, plain, compound] of cases) {
    // Dropped and thrown onto a floor and a resting box, so it meets a fixed and a dynamic body
    const a = new Solver();
    const b = new Solver();
    for (const s of [a, b]) {
      floor(s);
      new Rigid(s, [0.4, 0.4, 0.4], 1, 0.5, [0.25, 0, 0.2]);
    }
    const one = plain(a, [-0.3, 0.1, 0.8], [1.5, 0, -1]);
    const two = compound(b, [-0.3, 0.1, 0.8], [1.5, 0, -1], one);
    assert.ok(two instanceof Compound);
    let touched = 0;
    for (let step = 0; step < 150; step++) {
      a.step();
      b.step();
      assert.deepEqual(pose(two), pose(one), `${name}, step ${step}`);
      if (manifolds(b).some((m) => m.childA >= 0 || m.childB >= 0)) touched++;
    }
    assert.ok(touched > 50, `${name}: the compound's child manifolds were in play (${touched} steps)`);
  }
});

test('one manifold a touching child pair; children never collide with each other', () => {
  // An L lying with its bar on the floor, a second L dropped across it, and two children of one compound overlapping
  const s = new Solver();
  floor(s, 0.8);
  const L = refCompound(s, L_PARTS, { friction: 0.3, position: [0, 0, 0.1] });
  const overlapping: CompoundPart[] = [
    { shape: 'box', size: [0.4, 0.4, 0.4], friction: 0.2 },
    { shape: 'sphere', radius: 0.25, position: [0.1, 0, 0], friction: 0.6 },
  ];
  const lump = refCompound(s, overlapping, { position: [2, 0, 0.2] });
  for (let step = 0; step < 30; step++) s.step();
  const own = manifolds(s).filter((m) => m.bodyA === lump || m.bodyB === lump);
  // Its box and sphere both reach the floor; nothing between its own children (a body never pairs with itself)
  assert.ok(own.length >= 1 && own.every((m) => m.bodyB !== m.bodyA));
  const onFloor = manifolds(s).filter((m) => m.bodyA === L);
  assert.equal(onFloor.length, 1, 'the L rests on its bar only');
  const m = onFloor[0];
  assert.equal(m.childA, 0);
  assert.equal(m.childB, -1);
  assert.equal(m.contacts.length, 4);
  assert.ok(Math.abs(m.friction - Math.sqrt(0.3 * 0.8)) < 1e-15, 'friction: the child\'s with the floor\'s');
  assert.ok(Math.abs(m.basis[2] - 1) < 1e-9, 'normal +z (B to A)');
  // A second L across the first: child pairs between the two compounds
  const top = refCompound(s, L_PARTS, { friction: 0.3, position: [0, 0.05, 0.75], rotation: axisAngle([0, 0, 1], Math.PI / 2) });
  for (let step = 0; step < 60; step++) s.step();
  const between = manifolds(s).filter((x) => x.bodyA === top && x.bodyB === L);
  assert.ok(between.length >= 1, 'the Ls touch');
  for (const x of between) assert.ok(x.childA >= 0 && x.childB >= 0 && x.contacts.length > 0);
  // A joint keeps bodies apart, as for body pairs
  const j = new Solver();
  floor(j);
  const a = refCompound(j, L_PARTS, { position: [0, 0, 0.1] });
  const b = new Rigid(j, [0.2, 0.2, 0.2], 1, 0.5, [0.15, 0, 0.2]);
  new Joint(j, a, b, [0, 0, 0], [0, 0, 0], 0, 0);
  for (let step = 0; step < 5; step++) j.step();
  assert.equal(manifolds(j).filter((x) => (x.bodyA === b && x.bodyB === a) || (x.bodyA === a && x.bodyB === b)).length, 0);
});

test('an L and a dumbbell against the same parts welded with fixed joints: within 1 cm after 2 s (design case 7)', () => {
  const rows: string[] = [];
  for (const [name, parts] of [['L', L_PARTS], ['dumbbell', DUMBBELL_PARTS]] as const) {
    for (const impact of [false, true]) {
      const position = impact ? [0.1, 0.05, 1] : [0, 0, 0.1];
      const rotation = impact ? axisAngle([0, 0, 1], 0.7) : [0, 0, 0, 1];
      const velocity = impact ? [0, 0, -3] : [0, 0, 0];
      const a = new Solver();
      floor(a);
      const c = refCompound(a, parts, { position, rotation, velocity });
      const b = new Solver();
      floor(b);
      const welded = weldedParts(b, parts, { position, rotation, velocity });
      // The first part's centre, from the compound's pose: its offset in the principal frame
      const composed = composeCompound(parts);
      const p0 = parts[0].position ?? [0, 0, 0];
      const r = composed.rotation;
      const local = turn([-r[0], -r[1], -r[2], r[3]], [0, 1, 2].map((k) => p0[k] - composed.centerOfMass[k]));
      let worst = 0;
      for (let step = 0; step < 120; step++) {
        a.step();
        b.step();
        const x = turn(Array.from(c.positionAng), local);
        worst = Math.max(worst, Math.hypot(...[0, 1, 2].map((k) => c.positionLin[k] + x[k] - welded[0].positionLin[k])));
      }
      rows.push(`${name} ${impact ? 'impact' : 'rest'} ${(worst * 1000).toFixed(3)} mm`);
      assert.ok(worst < 0.01, `${name} ${impact ? 'impact' : 'rest'}: ${worst} m`);
      // The compound uses fewer constraints: no joints
      assert.equal(a.forces.filter((f) => f instanceof Joint).length, 0);
    }
  }
  console.log(`reference compound against welded parts, worst over 2 s: ${rows.join('; ')}`);
});

test('compound bounds include the round tread between vertices and the far rim of an offset wheel', () => {
  const rotation = axisAngle([0, 1, 0], Math.PI / 8);
  const wheels = (rolling: boolean) => composeCompound([-1, 1].map(x => ({
    shape: 'hull', hull: cylinderHull(0.5, 0.2, 8, { rolling }), position: [x, 0, 0], rotation,
  })));
  const round = wheels(true), plain = wheels(false);
  const record = compoundShape(round.children.map(c => ({ ...c, hull: c.hull! })));
  for (const body of [record, round]) {
    [3, 0.4, 1].forEach((width, i) => assert.ok(Math.abs(body.size[i] - width) < 1e-12));
    assert.ok(Math.abs(body.radius - Math.hypot(1.5, 0.2)) < 1e-12);
  }
  assert.ok(plain.size[0] < 2.95 && plain.radius < round.radius);
  assert.deepEqual(plain.moments, round.moments);
});

test('compoundShape\'s size and radius are composeCompound\'s', () => {
  const rand = random(5);
  const q = () => axisAngle([rand() - 0.5, rand() - 0.5, rand() - 0.5], Math.PI * rand());
  const v = () => [rand() - 0.5, rand() - 0.5, rand() - 0.5] as [number, number, number];
  for (let n = 0; n < 50; n++) {
    const parts: CompoundPart[] = Array.from({ length: 1 + Math.floor(rand() * 5) }, (_, i) => {
      const k = i % 3;
      if (k === 0) return { shape: 'box', size: [0.1 + rand(), 0.1 + rand(), 0.1 + rand()], position: v(), rotation: q() };
      if (k === 1) return { shape: 'sphere', radius: 0.05 + rand() * 0.3, position: v() };
      return { shape: 'capsule', radius: 0.05 + rand() * 0.2, halfLength: rand() * 0.4, position: v(), rotation: q() };
    });
    const composed = composeCompound(parts);
    const shape = compoundShape(composed.children.map((c) => ({ shape: c.shape as 'box', position: c.position, rotation: c.rotation, size: c.size, friction: c.friction })));
    for (let k = 0; k < 3; k++) assert.ok(Math.abs(shape.size[k] - composed.size[k]) < 1e-9, `compound ${n}: size ${shape.size} against ${composed.size}`);
    assert.ok(Math.abs(shape.radius - composed.radius) < 1e-9, `compound ${n}: radius ${shape.radius} against ${composed.radius}`);
  }
});

test('compoundShape refusals', () => {
  const box = { shape: 'box', position: [0, 0, 0], rotation: [0, 0, 0, 1], size: [1, 1, 1], friction: 0.5 } as const;
  assert.throws(() => compoundShape([]), /0 children; 1 to 16 fit/);
  assert.throws(() => compoundShape(Array(17).fill(box)), /17 children/);
  assert.throws(() => compoundShape([{ ...box, size: [1, 0, 1] }]), /children\[0\]\.size must be positive/);
  assert.throws(() => compoundShape([{ ...box, shape: 'hull' as 'box' }]), /must be 'box', 'sphere' or 'capsule'/);
  assert.throws(() => compoundShape([{ ...box, shape: 'sphere', size: [1, 1, 2] }]), /diameter/);
  assert.throws(() => compoundShape([{ ...box, rotation: [0, 0, 0, 2] }]), /unit quaternion/);
  assert.throws(() => new Compound(new Solver(), compoundShape([box]), -1, [1, 1, 1], 0.5, [0, 0, 0]), /finite and non-negative/);
});
