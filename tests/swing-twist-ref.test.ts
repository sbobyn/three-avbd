// The 3D CPU reference's SwingTwist (src/avbd3d/ref/swing-twist.ts, STE-3697): opt-in, so the
// oracle fixtures are untouched (tests/oracle3d*.test.ts). Its frame and angles, its gradients
// against finite differences, a ball joint's motion while its limits do not act, and the limits'
// stops. The GPU is checked against it in tests-gpu/swing-twist.gpu.test.ts.

import assert from 'node:assert/strict';
import { test } from 'node:test';
import { Rigid } from '../src/avbd3d/ref/body.ts';
import { Joint } from '../src/avbd3d/ref/forces.ts';
import { qaddv, qmul, qnormalize, quat, rotate, vec3 } from '../src/avbd3d/ref/math.ts';
import { SwingTwist, swingTwistAngles, swingTwistFrame } from '../src/avbd3d/ref/swing-twist.ts';
import { Solver } from '../src/avbd3d/ref/solver.ts';

const DEG = Math.PI / 180;

/** A 1 kg 0.1 x 0.1 x 1 rod hanging along -z from a static block, its twist axis -z (y: world x), moving at angular velocity w. */
function rod(w: number[], gravity = true) {
  const solver = new Solver();
  if (!gravity) solver.gravity = 0;
  const top = new Rigid(solver, [0.2, 0.2, 0.2], 0, 0.5, [0, 0, 5]);
  const body = new Rigid(solver, [0.1, 0.1, 1], 100, 0.5, [0, 0, 4.5]);
  body.velocityAng.set(w);
  body.velocityLin.set([-0.5 * w[1], 0.5 * w[0], 0]);
  const st = new SwingTwist(solver, top, body, [0, 0, 0], [0, 0, 0.5], swingTwistFrame([0, 0, -1], [1, 0, 0]));
  return { solver, top, body, st };
}

/** The cone's half-angle in the direction the swing has now (rad), for a rod scene. */
function coneAt(st: SwingTwist, rotB: ArrayLike<number>): number {
  // B's axis in the joint frame (A is the static, unturned block): frame⁻¹ rotB rest⁻¹ frame x̂
  const nB = rotate(vec3(), rotB, [0, 0, -1]);
  const y = rotate(vec3(), st.frame, [0, 1, 0]);
  const z = rotate(vec3(), st.frame, [0, 0, 1]);
  const by = nB[0] * y[0] + nB[1] * y[1] + nB[2] * y[2];
  const bz = nB[0] * z[0] + nB[1] * z[1] + nB[2] * z[2];
  const r = Math.hypot(by, bz);
  const c = -bz / r;
  const s = by / r;
  return 1 / Math.sqrt((c * c) / st.swingY ** 2 + (s * s) / st.swingZ ** 2);
}

test('swingTwistFrame puts x on the twist axis and y on the swing axis', () => {
  const f = swingTwistFrame([0, 0, -2], [1, 0.5, 0.3]);
  const close = (a: ArrayLike<number>, b: number[]) => Math.max(...b.map((v, k) => Math.abs(a[k] - v))) < 1e-12;
  assert.ok(close(rotate(vec3(), f, [1, 0, 0]), [0, 0, -1]));
  const l = Math.hypot(1, 0.5);
  assert.ok(close(rotate(vec3(), f, [0, 1, 0]), [1 / l, 0.5 / l, 0]));
  // Without one (or one along the axis), a perpendicular
  for (const g of [swingTwistFrame([1, 2, 3]), swingTwistFrame([1, 2, 3], [2, 4, 6])]) {
    const x = rotate(vec3(), g, [1, 0, 0]);
    const y = rotate(vec3(), g, [0, 1, 0]);
    assert.ok(Math.abs(x[0] * y[0] + x[1] * y[1] + x[2] * y[2]) < 1e-12);
  }
  assert.throws(() => swingTwistFrame([0, 0, 0]));
});

test('swingTwistAngles: the swing tips the axis, the twist turns about it', () => {
  const frame = swingTwistFrame([0, 0, 1]);
  const id = [0, 0, 0, 1];
  // A twist of 0.7 about z, then a swing of 0.4 about x (world): rotB = swing·twist
  const twist = [0, 0, Math.sin(0.35), Math.cos(0.35)];
  const swing = [Math.sin(0.2), 0, 0, Math.cos(0.2)];
  const q = [
    swing[3] * twist[0] + swing[0] * twist[3] + swing[1] * twist[2] - swing[2] * twist[1],
    swing[3] * twist[1] - swing[0] * twist[2] + swing[1] * twist[3] + swing[2] * twist[0],
    swing[3] * twist[2] + swing[0] * twist[1] - swing[1] * twist[0] + swing[2] * twist[3],
    swing[3] * twist[3] - swing[0] * twist[0] - swing[1] * twist[1] - swing[2] * twist[2],
  ];
  const a = swingTwistAngles(id, q, id, frame);
  assert.ok(Math.abs(a.swing - 0.4) < 1e-12 && Math.abs(a.twist - 0.7) < 1e-12, `${a.swing} ${a.twist}`);
});

test('the swing and twist gradients, and the cone curvature, are the derivatives of their rows (finite differences)', () => {
  const solver = new Solver();
  const A = new Rigid(solver, [0.3, 0.3, 0.3], 1, 0.5, [0, 0, 5]);
  const B = new Rigid(solver, [0.1, 0.1, 1], 1, 0.5, [0, 0, 4.5]);
  const st = new SwingTwist(solver, A, B, [0, 0, 0], [0, 0, 0.5], swingTwistFrame([0.2, -0.1, -1], [1, 0.3, 0]));
  st.swingY = 0.9;
  st.swingZ = 0.4;
  type Eval = { swing: number; swingC: number; twist: number; swingGrad: Float64Array; twistGrad: Float64Array; curvature: number; phiGrad: Float64Array };
  const fresh = (): Eval => ({ swing: 0, swingC: 0, twist: 0, swingGrad: vec3(), twistGrad: vec3(), curvature: 0, phiGrad: vec3() });
  const evaluate = (qa: ArrayLike<number>, qb: ArrayLike<number>) => (st as unknown as { evaluate(e: Eval, a: ArrayLike<number>, b: ArrayLike<number>): Eval }).evaluate(fresh(), qa, qb);
  // A fixed pseudo-random sequence
  let seed = 7;
  const rnd = () => ((seed = (seed * 16807) % 2147483647) / 2147483647) - 0.5;
  let worst = 0;
  let worstCurvature = 0;
  let checked = 0;
  for (let trial = 0; trial < 300; trial++) {
    const qa = qnormalize(quat(), quat(rnd(), rnd(), rnd(), rnd()));
    const qb = qnormalize(quat(), quat(rnd(), rnd(), rnd(), rnd()));
    const e = evaluate(qa, qb);
    if (e.swing < 0.15 || e.swing > 2.9) continue;
    checked++;
    const n = rotate(vec3(), qmul(quat(), qa, st.frame), [1, 0, 0]);
    const h = 1e-6;
    for (let k = 0; k < 3; k++) {
      const plus = [0, 0, 0];
      const minus = [0, 0, 0];
      plus[k] = h;
      minus[k] = -h;
      // B turned (world), then A: A's gradient is B's negated
      const bp = evaluate(qa, qaddv(quat(), qb, plus));
      const bm = evaluate(qa, qaddv(quat(), qb, minus));
      const ap = evaluate(qaddv(quat(), qa, plus), qb);
      const am = evaluate(qaddv(quat(), qa, minus), qb);
      worst = Math.max(worst, Math.abs((bp.swingC - bm.swingC) / (2 * h) - e.swingGrad[k]), Math.abs((ap.swingC - am.swingC) / (2 * h) + e.swingGrad[k]));
      if (Math.abs(bp.twist - bm.twist) < 1 && Math.abs(ap.twist - am.twist) < 1) {
        worst = Math.max(worst, Math.abs((bp.twist - bm.twist) / (2 * h) - e.twistGrad[k]), Math.abs((ap.twist - am.twist) / (2 * h) + e.twistGrad[k]));
      }
      // The half-angle θlim(φ) = swing - swingC: its gradient θlim'·∇φ, θlim' = -swingGrad·x̂
      const lim = (x: Eval) => x.swing - x.swingC;
      const dlim = -(e.swingGrad[0] * n[0] + e.swingGrad[1] * n[1] + e.swingGrad[2] * n[2]);
      worst = Math.max(worst, Math.abs((lim(bp) - lim(bm)) / (2 * h) - dlim * e.phiGrad[k]));
    }
    // Turning B about the twist axis x̂ (as A holds it) turns φ alone, one for one: θlim''
    const H = 1e-4;
    const lp = evaluate(qa, qaddv(quat(), qb, [n[0] * H, n[1] * H, n[2] * H]));
    const lm = evaluate(qa, qaddv(quat(), qb, [-n[0] * H, -n[1] * H, -n[2] * H]));
    const second = (lp.swing - lp.swingC - 2 * (e.swing - e.swingC) + (lm.swing - lm.swingC)) / (H * H);
    worstCurvature = Math.max(worstCurvature, Math.abs(second - e.curvature) / Math.max(1, Math.abs(e.curvature)));
  }
  assert.ok(checked > 100, `${checked} poses checked`);
  assert.ok(worst < 1e-6, `gradient off by ${worst}`);
  // A second difference (h = 1e-4): its truncation and round-off, relative
  assert.ok(worstCurvature < 1e-4, `curvature off by ${worstCurvature}`);
});

test('with limits that never act, it moves as a ball joint, bit for bit', () => {
  const w = [1.5, 0.4, 0.2];
  const limited = rod(w);
  limited.st.swingY = 1.2;
  limited.st.swingZ = 1;
  limited.st.lower = -1;
  limited.st.upper = 1;
  const plain = new Solver();
  const top = new Rigid(plain, [0.2, 0.2, 0.2], 0, 0.5, [0, 0, 5]);
  const body = new Rigid(plain, [0.1, 0.1, 1], 100, 0.5, [0, 0, 4.5]);
  body.velocityAng.set(w);
  body.velocityLin.set([-0.5 * w[1], 0.5 * w[0], 0]);
  new Joint(plain, top, body, [0, 0, 0], [0, 0, 0.5], Infinity, 0);
  let largest = 0;
  for (let s = 0; s < 240; s++) {
    limited.solver.step();
    plain.step();
    assert.ok(!limited.st.atLimit);
    largest = Math.max(largest, limited.st.swing);
    assert.deepEqual([...limited.body.positionLin, ...limited.body.positionAng], [...body.positionLin, ...body.positionAng], `step ${s + 1}`);
  }
  assert.ok(largest > 0.3, `swung to ${largest}`);
});

test('a swing into a circular or elliptical cone stops within 1°', () => {
  // Tip speed 3 m/s (3 rad/s on the 1 m rod), no gravity: circular 0.6 rad; elliptical 0.8 about y
  // (world x) and 0.3 about z, hit along each axis and on the diagonal
  const cases: [string, number[], [number, number]][] = [
    ['circle', [3, 0, 0], [0.6, 0.6]],
    ['ellipse, about y', [3, 0, 0], [0.8, 0.3]],
    ['ellipse, about z', [0, 3, 0], [0.8, 0.3]],
    ['ellipse, diagonal', [2.1, 2.1, 0], [0.8, 0.3]],
  ];
  for (const [name, w, [y, z]] of cases) {
    const { solver, body, st } = rod(w, false);
    st.swingY = y;
    st.swingZ = z;
    let past = 0;
    let acted = false;
    for (let s = 0; s < 240; s++) {
      solver.step();
      past = Math.max(past, st.swing - coneAt(st, body.positionAng));
      acted ||= st.atLimit;
    }
    assert.ok(acted, `${name}: the cone acted`);
    assert.ok(past < 1 * DEG, `${name}: ${past / DEG}° past the cone`);
  }
  // Hit along the ellipse's long axis with a 1e-3 rad/s nudge off it: the rim's curvature, applied
  // explicitly, kicked the rod 0.19 rad about its own axis on impact (4 rad/s), 92° within the
  // second, before its geometric stiffness was stamped; now it twists less than 0.1°
  const { solver, st } = rod([4, 1e-3, 0], false);
  st.swingY = 0.8;
  st.swingZ = 0.3;
  let twisted = 0;
  for (let s = 0; s < 60; s++) {
    solver.step();
    twisted = Math.max(twisted, Math.abs(st.twist));
  }
  assert.ok(twisted < 0.1 * DEG, `twisted ${twisted / DEG}°`);
});

test('a twist into its limits stops within 1°, also a body light about the axis, and by the ±π seam', () => {
  // The rod spun about its own axis at 6 rad/s (its moment there is 1/50 of the others: a hinge's
  // limit row on the same rod creeps through at 0.1 rad/s, see docs/FINDINGS.md 2026-12-03)
  const spun = rod([0, 0, 6], false);
  spun.st.lower = -0.5;
  spun.st.upper = 0.5;
  let past = 0;
  for (let s = 0; s < 240; s++) {
    spun.solver.step();
    past = Math.max(past, spun.st.twist - 0.5, -0.5 - spun.st.twist);
  }
  assert.ok(past < 1 * DEG, `${past / DEG}° past the twist limit`);
  // The block turned 2.5 rad about z, limits ±3.0, spun up into +3 (B twists about -z: negative w)
  const turned = new Solver();
  turned.gravity = 0;
  const top = new Rigid(turned, [0.2, 0.2, 0.2], 0, 0.5, [0, 0, 5]);
  top.positionAng.set([0, 0, Math.sin(1.25), Math.cos(1.25)]);
  const body = new Rigid(turned, [0.1, 0.1, 1], 100, 0.5, [0, 0, 4.5]);
  body.velocityAng.set([0, 0, -4]);
  const st = new SwingTwist(turned, top, body, [0, 0, 0], [0, 0, 0.5], swingTwistFrame([0, 0, -1], rotate(vec3(), [0, 0, -Math.sin(1.25), Math.cos(1.25)], [1, 0, 0])));
  st.lower = -3;
  st.upper = 3;
  let last = 0;
  let jump = 0;
  let highest = 0;
  let acted = false;
  for (let s = 0; s < 120; s++) {
    turned.step();
    jump = Math.max(jump, Math.abs(st.twist - last));
    last = st.twist;
    highest = Math.max(highest, st.twist);
    acted ||= st.atLimit;
  }
  // It reaches the limit on its own side and stops there (then drifts back off it: nothing holds it)
  assert.ok(acted && highest > 3 - 1 * DEG && highest < 3 + 1 * DEG, `highest twist ${highest}`);
  assert.ok(st.twist > 2.5 && st.twist <= 3 + 1 * DEG, `twist ${st.twist}`);
  assert.ok(jump < 0.1, `twist jumped ${jump}`);
});
