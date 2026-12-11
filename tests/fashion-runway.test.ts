// The fashion runway's CPU side (examples/fashion-runway-scene.ts): every outfit's panels clear the
// mannequin's proxies at the rest pose it is built on, pins and soft follows name real vertices with
// normalised skins, the catwalk loop is continuous, and the walk integrates through a change of pace
// without a jump. The scene itself runs through World in tests-gpu/fashion-runway.gpu.test.ts.

import assert from 'node:assert/strict';
import test from 'node:test';
import {
  advanceWalker, capacityFor, DEFAULTS, gaitAt, garmentShape, LOOP_LENGTH, loopAt, makeMannequin, OUTFITS, type OutfitName, PACE, poseMannequin,
  PROXIES, THICKNESS, walkerStart, worldOptions,
} from '../examples/fashion-runway-scene.ts';
import { nearestGap, proxyShapes } from '../examples/fashion-runway-shapes.ts';

const outfits = Object.keys(OUTFITS) as OutfitName[];

test('fashion runway: every outfit is built clear of the body, its pins and follows on real vertices with skins summing to 1', () => {
  const { root, bones } = makeMannequin();
  poseMannequin(root, bones, gaitAt(PACE.start), walkerStart());
  const shapes = proxyShapes(bones);
  assert.equal(shapes.length, PROXIES.length);
  for (const name of outfits) {
    const s = garmentShape(name, root, bones);
    const n = s.positions.length / 3;
    assert.ok(n > 500 && n < 5000, `${name}: ${n} vertices`);
    assert.equal(s.index.length % 3, 0);
    assert.ok(s.index.every((v) => v >= 0 && v < n), `${name}: index in range`);
    const used = new Uint8Array(n);
    for (const v of s.index) used[v] = 1;
    assert.ok(used.every((u) => u === 1), `${name}: every vertex is in a triangle`);
    const pinned = new Set(s.pins.vertices);
    assert.ok(pinned.size > 0 && pinned.size === s.pins.vertices.length, `${name}: pins distinct`);
    const skins = [s.pins, ...s.follows];
    for (const k of skins) {
      assert.equal(k.bones.length, 4 * k.vertices.length);
      for (let i = 0; i < k.vertices.length; i++) {
        const w = k.weights.slice(4 * i, 4 * i + 4);
        assert.ok(Math.abs(w.reduce((a, b) => a + b, 0) - 1) < 1e-12 && w.every((x) => x >= 0), `${name}: skin weights of vertex ${k.vertices[i]}`);
      }
    }
    // Free vertices clear every proxy by at least a millimetre (their particles' radius included)
    let gap = Infinity;
    for (let v = 0; v < n; v++) if (!pinned.has(v)) gap = Math.min(gap, nearestGap(s.positions.slice(3 * v, 3 * v + 3), THICKNESS, shapes).gap);
    assert.ok(gap > 0.001, `${name}: a free vertex ${gap} m from the body`);
  }
});

test('fashion runway: the catwalk loop is continuous and closes', () => {
  let prev = loopAt(0);
  const steps = 2000;
  for (let k = 1; k <= steps; k++) {
    const at = loopAt((k * LOOP_LENGTH) / steps);
    const d = Math.hypot(at.x - prev.x, at.z - prev.z);
    assert.ok(Math.abs(d - LOOP_LENGTH / steps) < 1e-6, `step ${k}: ${d}`); // a chord of the turns is shorter than its arc by about 6e-8 m
    const turn = Math.abs(((at.yaw - prev.yaw + 3 * Math.PI) % (2 * Math.PI)) - Math.PI);
    assert.ok(turn < 0.02, `heading jumps at ${k}`);
    prev = at;
  }
  const end = loopAt(LOOP_LENGTH);
  assert.ok(Math.hypot(end.x - loopAt(0).x, end.z - loopAt(0).z) < 1e-9);
});

test('fashion runway: the walk starts standing, then distance and phase follow the pace without a jump', () => {
  const w = walkerStart();
  const dt = 1 / 120;
  advanceWalker(w, gaitAt(0), dt);
  assert.ok(w.distance < 1e-4 && w.phase < 1e-3, 'standing at first');
  for (let k = 0; k < 240; k++) advanceWalker(w, gaitAt(0), dt);
  const before = { ...w };
  advanceWalker(w, gaitAt(PACE.max), dt);
  assert.ok(Math.abs(w.distance - before.distance - gaitAt(PACE.max).speed * dt) < 1e-12);
  assert.ok(Math.abs(w.phase - before.phase - 2 * Math.PI * gaitAt(PACE.max).stride * dt) < 1e-12);
});

test('fashion runway: World options hold the outfit, accessories, proxies and bones', () => {
  for (const name of outfits) {
    const c = capacityFor({ ...DEFAULTS, outfit: name });
    const o = worldOptions({ ...DEFAULTS, outfit: name });
    assert.ok(o.maxParticles >= c.particles && o.maxBodies >= c.bodies, name);
    assert.equal(o.particleIterations, 20);
    assert.equal(o.particleMarginFraction, 0.1);
  }
  const bare = capacityFor({ ...DEFAULTS, accessories: [] });
  assert.equal(bare.bodies, PROXIES.length + 2);
});
