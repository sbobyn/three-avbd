// Drawing between steps (STE-3757, 2026-12-05; src/lib/interpolate.ts, docs/API.md "Drawing between steps"):
// blendPose, the CPU twin of the node BodyMesh draws with under World.create({ interpolate: true }). The shader is not
// run here (no browser or render check); these tests stand for it because the two are written step for step side by
// side (src/lib/interpolate.ts, steps (1) to (4)).
//
// Bounds, stated before the first run (the STE-3757 design reply, accepted by the lead 2026-12-05). Pairs of f32
// poses: positions within ±1000 m, rotations random unit quaternions, the turn between the two from 0 to π − 0.01 rad
// (half of them stored as the far quaternion's negative, −q, the same turn):
//   α = 0: the position is the step-start position bit for bit; the rotation within 2e-7 of the step-start quaternion
//     in each component (one normalize).
//   α = 1: the same for the pose now.
//   α = 0.5: the position the midpoint within one f32 ulp of its size in each component; the rotation within 1e-6 rad
//     of the slerp midpoint of the short turn (nlerp's midpoint is slerp's), whichever sign the far end is stored with.
//   A record flagged disabled (2) or cold (4) is drawn as it is now (the bounds of α = 1) at α 0, 0.25 and 0.5; one
//     flagged only dirty (1) blends as an unflagged one, bit for bit.

import assert from 'node:assert/strict';
import { test } from 'node:test';
import { blendPose } from '../src/lib/interpolate.ts';

const f = Math.fround;

/** A seeded generator in [0, 1). */
function rng(seed: number): () => number {
  let s = seed >>> 0;
  return () => {
    s = (s + 0x6d2b79f5) >>> 0;
    let t = s;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

const qmul = (a: number[], b: number[]): number[] => [
  a[3] * b[0] + a[0] * b[3] + a[1] * b[2] - a[2] * b[1],
  a[3] * b[1] - a[0] * b[2] + a[1] * b[3] + a[2] * b[0],
  a[3] * b[2] + a[0] * b[1] - a[1] * b[0] + a[2] * b[3],
  a[3] * b[3] - a[0] * b[0] - a[1] * b[1] - a[2] * b[2],
];
const unit = (q: number[]): number[] => {
  const n = Math.hypot(...q);
  return q.map((x) => x / n);
};
/** The turn (rad, 0 to π) between two unit quaternions as rotations. */
const angle = (a: number[], b: number[]): number => {
  const s = a[0] * b[0] + a[1] * b[1] + a[2] * b[2] + a[3] * b[3] < 0 ? -1 : 1;
  return 2 * Math.atan2(Math.hypot(...a.map((x, k) => x - s * b[k])), Math.hypot(...a.map((x, k) => x + s * b[k])));
};
/**
 * f64 slerp of the short turn from a to b, at t. The f32 inputs are normalized first and the angle taken with atan2:
 * acos of their dot (corrected 2026-12-05, after the first run) rounds a turn of 1e-4 rad to 0 or to the wrong size.
 */
function slerp(a0: number[], b0: number[], t: number): number[] {
  const a = unit(a0), b = unit(b0);
  const d = a[0] * b[0] + a[1] * b[1] + a[2] * b[2] + a[3] * b[3];
  const c = d < 0 ? b.map((x) => -x) : b;
  const w = 2 * Math.atan2(Math.hypot(...a.map((x, k) => x - c[k])), Math.hypot(...a.map((x, k) => x + c[k])));
  if (w < 1e-12) return a.slice();
  return unit(a.map((x, k) => (Math.sin((1 - t) * w) * x + Math.sin(t * w) * c[k]) / Math.sin(w)));
}
const ulp = (x: number): number => 2 ** Math.floor(Math.log2(Math.max(Math.abs(x), 2 ** -126))) * 2 ** -23;

interface Pair { p0: number[]; q0: number[]; p1: number[]; q1: number[]; turn: number }

/** Pairs of f32 poses with turns from 0 to π − 0.01, every other one with the far end stored as −q. */
function pairs(n: number): Pair[] {
  const r = rng(3757);
  const out: Pair[] = [];
  for (let k = 0; k < n; k++) {
    const q0 = unit([r() - 0.5, r() - 0.5, r() - 0.5, r() - 0.5]).map(f);
    const axis = unit([r() - 0.5, r() - 0.5, r() - 0.5]);
    const turn = k === 0 ? 0 : k === 1 ? 1e-4 : k === 2 ? Math.PI - 0.01 : r() * (Math.PI - 0.01);
    const dq = [...axis.map((a) => a * Math.sin(turn / 2)), Math.cos(turn / 2)];
    let q1 = unit(qmul(q0, dq)).map(f);
    if (k % 2) q1 = q1.map((x) => -x);
    const p0 = [0, 1, 2].map(() => f((r() - 0.5) * 2000));
    const p1 = p0.map((x) => f(x + (r() - 0.5) * 20));
    out.push({ p0, q0, p1, q1, turn: angle(q0, q1) });
  }
  return out;
}

test('blendPose: alpha 0 and 1 give the step-start pose and the pose now', () => {
  for (const { p0, q0, p1, q1 } of pairs(400)) {
    const a = blendPose(p0, q0, 0, p1, q1, 0);
    assert.deepEqual(a.position, p0, 'α 0: position bit for bit');
    for (let k = 0; k < 4; k++) assert.ok(Math.abs(a.rotation[k] - q0[k]) <= 2e-7, `α 0: rotation ${a.rotation} against ${q0}`);
    const b = blendPose(p0, q0, 0, p1, q1, 1);
    assert.deepEqual(b.position, p1, 'α 1: position bit for bit');
    for (let k = 0; k < 4; k++) assert.ok(Math.abs(b.rotation[k] - q1[k]) <= 2e-7, `α 1: rotation ${b.rotation} against ${q1}`);
  }
});

test('blendPose: alpha 0.5 gives the midpoint and half the short turn, whichever sign the far end is stored with', () => {
  let worstTurn = 0, worstPos = 0;
  for (const { p0, q0, p1, q1, turn } of pairs(400)) {
    const m = blendPose(p0, q0, 0, p1, q1, 0.5);
    for (let k = 0; k < 3; k++) {
      const want = (p0[k] + p1[k]) / 2;
      const d = Math.abs(m.position[k] - want) / ulp(want);
      worstPos = Math.max(worstPos, d);
      assert.ok(d <= 1, `α 0.5: position ${m.position[k]} against ${want} (${d} ulp)`);
    }
    const e = angle(m.rotation, slerp(q0, q1, 0.5));
    worstTurn = Math.max(worstTurn, e);
    assert.ok(e <= 1e-6, `α 0.5, turn ${turn}: ${e} rad from the slerp midpoint`);
    const flipped = blendPose(p0, q0, 0, p1, q1.map((x) => -x), 0.5);
    assert.ok(angle(flipped.rotation, m.rotation) <= 1e-6, 'the far end stored as −q: the same turn');
  }
  console.log(`blendPose at 0.5: position within ${worstPos.toFixed(2)} ulp, rotation within ${worstTurn.toExponential(2)} rad of slerp`);
});

test('blendPose: a disabled or cold record is drawn as it is now; a dirty one blends as an unflagged one', () => {
  for (const { p0, q0, p1, q1 } of pairs(100)) {
    for (const flags of [2, 4, 6, 7]) {
      for (const alpha of [0, 0.25, 0.5]) {
        const b = blendPose(p0, q0, flags, p1, q1, alpha);
        assert.deepEqual(b.position, p1, `flags ${flags}, α ${alpha}: position`);
        for (let k = 0; k < 4; k++) assert.ok(Math.abs(b.rotation[k] - q1[k]) <= 2e-7, `flags ${flags}, α ${alpha}: rotation`);
      }
    }
    for (const alpha of [0, 0.25, 0.5, 1]) assert.deepEqual(blendPose(p0, q0, 1, p1, q1, alpha), blendPose(p0, q0, 0, p1, q1, alpha), `dirty only, α ${alpha}`);
  }
});
