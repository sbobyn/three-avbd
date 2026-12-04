// The cape crowd's CPU side (examples/cape-crowd-scene.ts): the ring layout and World sizing a count
// gets, the count slider, the collar's skin weights and cape elements, and the animation being a pure
// function of time. The scene itself runs through World in tests-gpu/cape-crowd.gpu.test.ts.
import assert from 'node:assert/strict';
import { test } from 'node:test';
import { BONES, CAPE, contactDistanceFor, CAPE_CONSTRAINTS, CAPE_PARTICLES, capePairs, collarSkin, COUNTS, countAt, crowdLayout, EXTRA_BODIES, GAITS, gaitAt, makeSkeleton, type Path, peakLimbSpeed, positionOf, poseSkeleton, PRESETS, PROXIES, RINGS, SLIDER_STEPS, START, started, worldOptions } from '../examples/cape-crowd-scene.ts';

test('cape crowd: rings hold every figure at least a spacing apart, and the World is sized for exactly what is built', () => {
  for (const count of [1, 2, 9, 10, 16, 64, 256, 1000, 4096]) {
    const layout = crowdLayout(count);
    assert.equal(layout.rings.reduce((n, r) => n + r.count, 0), count, `${count}: every figure on a ring`);
    for (const r of layout.rings) if (r.count > 1) assert.ok((2 * Math.PI * r.radius) / r.count >= RINGS.spacing - 1e-9, `${count}: ring ${r.radius} too crowded`);
    assert.ok(layout.half > layout.rings[layout.rings.length - 1].radius + 1, 'walls clear of the outer ring');
    const options = worldOptions(count);
    assert.equal(options.maxBodies, count * (PROXIES.length + 1) + EXTRA_BODIES);
    assert.equal(options.maxParticles, count * CAPE_PARTICLES);
    assert.equal(options.maxTargets, count * BONES.length);
  }
  assert.throws(() => crowdLayout(0), RangeError);
});

test('cape crowd: the slider runs from 1 to 4,096 figures, each preset within a notch of its position', () => {
  assert.equal(countAt(0), COUNTS.min);
  assert.equal(countAt(SLIDER_STEPS), COUNTS.max);
  let last = 0;
  for (let p = 0; p <= SLIDER_STEPS; p++) {
    assert.ok(countAt(p) >= last, `non-decreasing at ${p}`);
    last = countAt(p);
  }
  for (const preset of PRESETS) assert.ok(Math.abs(countAt(positionOf(preset)) / preset - 1) < 0.08, `preset ${preset}: ${countAt(positionOf(preset))}`);
  assert.ok(PRESETS.includes(COUNTS.start) && COUNTS.start < COUNTS.max);
});

test('cape crowd: collar weights are a partition of unity on the spine, a shoulder and the neck; the cape\'s elements are as counted', () => {
  const { bones, weights } = collarSkin();
  assert.equal(bones.length, 4 * CAPE.nx);
  for (let i = 0; i < CAPE.nx; i++) {
    const w = weights.slice(4 * i, 4 * i + 4);
    assert.ok(w.every((x) => x >= 0));
    assert.ok(Math.abs(w.reduce((a, b) => a + b) - 1) < 1e-12);
    assert.ok(bones.slice(4 * i, 4 * i + 4).every((b) => b >= 0 && b < BONES.length));
  }
  const { cloth, bend } = capePairs();
  assert.equal(cloth.length + bend.length, CAPE_CONSTRAINTS);
});

test('cape crowd: a skeleton\'s pose is a pure function of time (posing at t after other times gives the same matrices as a fresh skeleton)', () => {
  const path: Path = { radius: 3.7, angle: 0.4, direction: -1, phase: 1.3 };
  for (const gait of [GAITS.walk, GAITS.run]) {
    const a = makeSkeleton();
    const b = makeSkeleton();
    for (const t of [0.3, 5.1, 0.02]) poseSkeleton(a.root, a.bones, path, gait, t);
    poseSkeleton(b.root, b.bones, path, gait, 2.75);
    poseSkeleton(b.root, b.bones, path, gait, 0.02);
    a.bones.forEach((bone, k) => assert.deepEqual(bone.matrixWorld.elements, b.bones[k].matrixWorld.elements, BONES[k]));
    // On its ring, facing along it
    const hips = a.bones[0].matrixWorld.elements;
    assert.ok(Math.abs(Math.hypot(hips[12], hips[14]) - path.radius) < 0.05);
  }
  // The run's limbs are faster than the walk's, and the interpolated gaits lie between
  const walk = peakLimbSpeed(gaitAt(0));
  const half = peakLimbSpeed(gaitAt(0.5));
  const run = peakLimbSpeed(gaitAt(1));
  assert.ok(walk.relative < half.relative && half.relative < run.relative);
  assert.deepEqual(gaitAt(1), { ...GAITS.run });
  // The speculative contact distance is the fastest limb end's travel in one step, rounded up to the millimetre
  for (const [gait, dt] of [[GAITS.walk, 1 / 120], [GAITS.run, 1 / 120], [GAITS.walk, 1 / 60]] as const) {
    const s = contactDistanceFor(gait, dt);
    const travel = peakLimbSpeed(gait).world * dt;
    assert.ok(s >= travel && s < travel + 0.001, `${s} for ${travel}`);
  }
  assert.equal(worldOptions(16, 'run').particleContactDistance, contactDistanceFor(GAITS.run, 1 / 120));
});

test('cape crowd: figures start standing (the rest pose their garments hang from) and break into stride over START, then walk as in full stride half START behind', () => {
  const path: Path = { radius: 3.7, angle: 0.4, direction: -1, phase: 1.3 };
  for (const gait of [GAITS.walk, GAITS.run]) {
    const rest = makeSkeleton();
    rest.root.updateMatrixWorld(true);
    const a = makeSkeleton();
    poseSkeleton(a.root, a.bones, path, gait, 0, START);
    // At time 0 every bone is turned as at rest (the arms' small roll aside) and the hips at their rest height
    a.bones.forEach((bone, k) => {
      const turned = /^arm[LR]$/.test(BONES[k]) ? 0.07 : 0;
      assert.ok(Math.abs(2 * Math.acos(Math.min(1, Math.abs(bone.quaternion.w))) - turned) < 1e-12, `${BONES[k]} at rest`);
      assert.deepEqual(bone.position.toArray(), rest.bones[k].position.toArray(), `${BONES[k]} at rest`);
    });
    // Smooth into stride, then the full stride delayed by START / 2
    assert.deepEqual(started(0, START), { amount: 0, walked: 0 });
    assert.deepEqual(started(START, START), { amount: 1, walked: START / 2 });
    const h = 1e-6;
    assert.ok(Math.abs((started(START - h, START).walked - started(START - 2 * h, START).walked) / h - 1) < 1e-5, 'pace reaches full at START');
    for (const t of [START, 1.7, 4.2]) {
      const b = makeSkeleton();
      const c = makeSkeleton();
      poseSkeleton(b.root, b.bones, path, gait, t, START);
      poseSkeleton(c.root, c.bones, path, gait, t - START / 2);
      b.bones.forEach((bone, k) => bone.matrixWorld.elements.forEach((e, i) => assert.ok(Math.abs(e - c.bones[k].matrixWorld.elements[i]) < 1e-12, `${BONES[k]} at ${t}`)));
    }
  }
});
