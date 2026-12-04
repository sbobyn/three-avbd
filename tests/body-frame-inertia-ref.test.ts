// Body-frame inertia in the 3D CPU reference (STE-3696, Solver.bodyFrameInertia, src/avbd3d/ref/solver.ts):
//   - off (the default) is the demo's code: tests/avbd3d-ref.test.ts holds it to the upstream fixtures; here,
//     on and off are bit-identical on every demo scene whose dynamic bodies have three equal moments;
//   - worldInertia is R diag(I) Rᵀ, and gyroscopicSpin solves its implicit equation to second order without
//     growing |I ω|;
//   - analytic values: a capsule across a 10° slope rolls at its axial moment's acceleration, a turned long box
//     on a hinge has the physical pendulum's period;
//   - torque-free spin: with the gyroscopic term the intermediate axis flips (without it, or without the option,
//     it never does), and the |L| a spinning body loses is the quaternion step's, not the option's: re-deriving
//     ω with the step's exact inverse after each step keeps |L| (docs/FINDINGS.md "Body-frame inertia").
// GPU behaviour is in tests-gpu/body-frame-inertia.gpu.test.ts.

import assert from 'node:assert/strict';
import { test } from 'node:test';
import { Rigid } from '../src/avbd3d/ref/body.ts';
import { Capsule, capsuleMassProperties } from '../src/avbd3d/ref/capsule.ts';
import { Hinge } from '../src/avbd3d/ref/hinge.ts';
import { diagonal, mat3, mul, qinverse, qmul, qnormalize, quat, rotate, rotateInv, transpose, vec3, type V3 } from '../src/avbd3d/ref/math.ts';
import { scenes } from '../src/avbd3d/ref/scenes.ts';
import { gyroscopicSpin, Solver, worldInertia } from '../src/avbd3d/ref/solver.ts';

const equalMoments = (b: Rigid) => b.moment[0] === b.moment[1] && b.moment[1] === b.moment[2];
const xTurn = (a: number) => [Math.sin(a / 2), 0, 0, Math.cos(a / 2)];
const yTurn = (a: number) => [0, Math.sin(a / 2), 0, Math.cos(a / 2)];

test('on and off are bit-identical on every demo scene whose bodies have equal moments', () => {
  let equal = 0;
  for (const scene of scenes) {
    const off = new Solver();
    const on = new Solver();
    on.bodyFrameInertia = true;
    scene.build(off);
    scene.build(on);
    if (!on.bodies.every(equalMoments)) continue;
    equal++;
    for (let f = 0; f < 200; f++) {
      off.step();
      on.step();
    }
    off.bodies.forEach((b, i) => {
      assert.deepEqual([...on.bodies[i].positionLin, ...on.bodies[i].positionAng, ...on.bodies[i].velocityAng], [...b.positionLin, ...b.positionAng, ...b.velocityAng], `${scene.name} body ${i}`);
    });
  }
  // Ground, Static Friction, Stack, Stack Ratio and Soft Body at least
  assert.ok(equal >= 5, `${equal} scenes`);
});

test('worldInertia is R diag(I) Rᵀ / h², and gyroscopicSpin solves I ω\' + h ω\' × I ω\' = I ω to second order', () => {
  const q = qnormalize(quat(), [0.3, -0.5, 0.2, 0.8]);
  const I = [1.25, 1.04, 0.29];
  // R from the turned axes, as columns
  const R = mat3();
  for (let k = 0; k < 3; k++) {
    const c = rotate(vec3(), q, [k === 0 ? 1 : 0, k === 1 ? 1 : 0, k === 2 ? 1 : 0]);
    for (let i = 0; i < 3; i++) R[i * 3 + k] = c[i];
  }
  const want = mul(mat3(), mul(mat3(), R, diagonal(mat3(), I[0], I[1], I[2])), transpose(mat3(), R));
  const got = worldInertia(mat3(), q, I, 4);
  for (let k = 0; k < 9; k++) assert.ok(Math.abs(got[k] * 4 - want[k]) < 1e-14, `entry ${k}`);
  for (const [i, j] of [[1, 3], [2, 6], [5, 7]]) assert.equal(got[i], got[j], 'symmetric');

  // Equal moments: ω itself (the same array, so the default arithmetic follows)
  const w = vec3(3, -1, 2);
  assert.equal(gyroscopicSpin(vec3(), q, [2, 2, 2], w, 1 / 60), w);
  // The implicit equation's residual, in the body frame, is second order in h (one Newton step from ω)
  for (const h of [1 / 60, 1 / 240]) {
    const out = gyroscopicSpin(vec3(), q, I, w, h);
    const wb = rotateInv(vec3(), q, w);
    const xb = rotateInv(vec3(), q, out);
    const L = [I[0] * xb[0], I[1] * xb[1], I[2] * xb[2]];
    const c = [xb[1] * L[2] - xb[2] * L[1], xb[2] * L[0] - xb[0] * L[2], xb[0] * L[1] - xb[1] * L[0]];
    const r = Math.hypot(...[0, 1, 2].map((k) => I[k] * (xb[k] - wb[k]) + h * c[k]));
    const first = h * Math.hypot(...[0, 1, 2].map((k) => [wb[1] * I[2] * wb[2] - wb[2] * I[1] * wb[1], wb[2] * I[0] * wb[0] - wb[0] * I[2] * wb[2], wb[0] * I[1] * wb[1] - wb[1] * I[0] * wb[0]][k]));
    console.log(`h ${h.toFixed(4)}: residual ${r.toExponential(2)} (the explicit term ${first.toExponential(2)})`);
    assert.ok(r < first * h * 20, `residual ${r}`);
    assert.ok(Math.hypot(...L) <= Math.hypot(I[0] * wb[0], I[1] * wb[1], I[2] * wb[2]) * (1 + 1e-12), '|I ω| does not grow');
  }
  // A spin far past what a step resolves stays finite and does not grow
  const fast = gyroscopicSpin(vec3(), q, I, vec3(300, -200, 100), 1 / 60);
  const fb = rotateInv(vec3(), q, fast);
  const sb = rotateInv(vec3(), q, [300, -200, 100]);
  assert.ok(fast.every(Number.isFinite));
  assert.ok(Math.hypot(I[0] * fb[0], I[1] * fb[1], I[2] * fb[2]) <= Math.hypot(I[0] * sb[0], I[1] * sb[1], I[2] * sb[2]) * (1 + 1e-12));
});

test('a capsule across a 10° slope rolls at its axial moment\'s acceleration with the option, its transverse one without', () => {
  // As tests-gpu/capsules.gpu.test.ts, in the reference (z up, g 10): the capsule's axis on world x, so the
  // default applies its transverse moment about the rolling axis. Bound stated before measuring: the
  // acceleration from the distance travelled in 2 s within 2 % of g sin θ / (1 + I / m r²), I the axial
  // moment with the option, the transverse one without.
  const th = (10 * Math.PI) / 180;
  const { mass, moments } = capsuleMassProperties(0.2, 0.4, 1);
  const g = 10 * Math.sin(th);
  for (const on of [true, false]) {
    const s = new Solver();
    s.bodyFrameInertia = on;
    const slope = new Rigid(s, [6, 40, 1], 0, 0.8, [0, 0, 0]);
    slope.positionAng.set(xTurn(th));
    const n = rotate(vec3(), slope.positionAng, [0, 0, 1]);
    const down = [0, -Math.cos(th), -Math.sin(th)];
    const off = 0.5 + 0.2 - 0.01;
    const start = [n[0] * off, n[1] * off - down[1] * 10, n[2] * off - down[2] * 10];
    const cap = new Capsule(s, 0.2, 0.4, 1, 0.8, start, [0, 0, Math.SQRT1_2, Math.SQRT1_2]);
    for (let k = 0; k < 120; k++) s.step();
    const d = [0, 1, 2].reduce((a, i) => a + (cap.positionLin[i] - start[i]) * down[i], 0);
    const a = d / 2;
    const want = g / (1 + (on ? moments[1] : moments[0]) / (mass * 0.04));
    console.log(`capsule, ${on ? 'on' : 'off'}: ${a.toFixed(4)} m/s² from the distance against ${want.toFixed(4)}`);
    assert.ok(Math.abs(a / want - 1) < 0.02, `${on}: ${a} against ${want}`);
  }
});

test('a turned long box on a hinge has the physical pendulum\'s period with the option', () => {
  // A 1 x 0.1 x 0.2 box hanging from one end (local x down), hinged about world x, which is its local z.
  // Bound stated before measuring: within 1 % of 2π √(I_pivot / m g d) at 5°; without, reported.
  const period = (on: boolean) => {
    const s = new Solver();
    s.bodyFrameInertia = on;
    const b = new Rigid(s, [1, 0.1, 0.2], 1000, 0.5, [0, 0, 0]);
    const amp = (5 * Math.PI) / 180;
    b.positionAng.set(qmul(quat(), xTurn(amp), yTurn(Math.PI / 2)));
    const c = rotate(vec3(), b.positionAng, [-0.5, 0, 0]);
    b.positionLin.set([-c[0], -c[1], 2 - c[2]]);
    new Hinge(s, null, b, [0, 0, 2], [-0.5, 0, 0], [1, 0, 0]);
    const m = b.mass;
    const T0 = 2 * Math.PI * Math.sqrt((m * 1.01 / 12 + m * 0.25) / (m * 10 * 0.5)) * (1 + amp ** 2 / 16 + (11 * amp ** 4) / 3072);
    const angle = () => {
      const x = rotate(vec3(), b.positionAng, [1, 0, 0]);
      return Math.atan2(x[1], -x[2]);
    };
    let prev = angle();
    const cross: number[] = [];
    for (let k = 1; k <= 600; k++) {
      s.step();
      const a = angle();
      if ((prev > 0 && a <= 0) || (prev < 0 && a >= 0)) cross.push((k - 1 + prev / (prev - a)) / 60);
      prev = a;
    }
    return (2 * (cross[cross.length - 1] - cross[0])) / (cross.length - 1) / T0 - 1;
  };
  const on = period(true);
  const off = period(false);
  console.log(`hinge pendulum: period error ${(100 * on).toFixed(3)} % with the option, ${(100 * off).toFixed(2)} % without`);
  assert.ok(Math.abs(on) < 0.01, `${100 * on} %`);
});

/**
 * A 0.2 x 0.5 x 1 box turned and spun at 2 rad/s about body axis `axis` (1 % about the others) for 10 s
 * with no gravity. `exact`: after each step ω is re-derived from the step's turn with the exact inverse of
 * the quaternion step (2 vec(Δq) / (Δq.w h)) instead of the velocity update's 2 vec(Δq) / h.
 */
function spin(mode: 'off' | 'on' | 'no gyroscopic', axis: number, exact: boolean) {
  const s = new Solver();
  s.gravity = 0;
  s.bodyFrameInertia = mode !== 'off';
  s.gyroscopic = mode === 'on';
  const b = new Rigid(s, [0.2, 0.5, 1], 1000, 0.5, [0, 0, 0]);
  b.positionAng.set(qnormalize(quat(), [0.3, -0.5, 0.2, 0.8]));
  const wb = [0.02, 0.02, 0.02];
  wb[axis] = 2;
  b.velocityAng.set(rotate(vec3(), b.positionAng, wb));
  const I = b.moment;
  const state = () => {
    const x = rotateInv(vec3(), b.positionAng, b.velocityAng);
    const L = rotate(vec3(), b.positionAng, [I[0] * x[0], I[1] * x[1], I[2] * x[2]]);
    return { L, n: Math.hypot(...L), E: 0.5 * (I[0] * x[0] ** 2 + I[1] * x[1] ** 2 + I[2] * x[2] ** 2) };
  };
  const s0 = state();
  let lowest = 1;
  const e: V3 = vec3(axis === 0 ? 1 : 0, axis === 1 ? 1 : 0, axis === 2 ? 1 : 0);
  for (let k = 0; k < 600; k++) {
    s.step();
    if (exact) {
      const p = qmul(quat(), b.positionAng, qinverse(quat(), b.initialAng));
      const sg = p[3] < 0 ? -1 : 1;
      for (let i = 0; i < 3; i++) b.velocityAng[i] = (2 * p[i] * sg * 60) / Math.abs(p[3]);
    }
    const st = state();
    lowest = Math.min(lowest, rotate(vec3(), b.positionAng, e).reduce((a, x, i) => a + x * st.L[i], 0) / st.n);
  }
  const s1 = state();
  return { ratio: s1.n / s0.n, energy: s1.E / s0.E, lowest, turned: Math.acos(Math.min(1, s0.L.reduce((a, x, i) => a + x * s1.L[i], 0) / (s0.n * s1.n))) };
}

test('torque-free: the gyroscopic term flips the intermediate axis; the |L| lost is the quaternion step\'s', () => {
  // Bounds stated before measuring: the intermediate axis flips (its axis against L at some point) with the
  // option and the gyroscopic term, never without either; with the exact inverse, |L| and the energy of the
  // stable spins within 0.1 % of their start (they lose 7.4 % and 14 % without it, the option on or off), the
  // intermediate one's energy within 10 % (implicit Euler's dissipation, reported).
  for (const axis of [0, 1, 2]) {
    for (const exact of [false, true]) {
      const rows = (['off', 'no gyroscopic', 'on'] as const).map((mode) => [mode, spin(mode, axis, exact)] as const);
      for (const [mode, r] of rows) {
        console.log(`spin about ${'xyz'[axis]}, ${mode}${exact ? ', exact inverse' : ''}: |L| ×${r.ratio.toFixed(4)}, energy ×${r.energy.toFixed(4)}, L turned ${((r.turned * 180) / Math.PI).toFixed(3)}°, lowest cos(axis, L) ${r.lowest.toFixed(3)}`);
        const flips = r.lowest < -0.9;
        assert.equal(flips, axis === 1 && mode === 'on', `${mode} ${axis}: flip ${flips}`);
        if (exact && axis !== 1) {
          assert.ok(Math.abs(r.ratio - 1) < 1e-3 && Math.abs(r.energy - 1) < 1e-3, `${mode} ${axis}: |L| ×${r.ratio}, energy ×${r.energy}`);
        }
        if (exact && axis === 1 && mode === 'on') assert.ok(r.energy > 0.9 && r.energy <= 1 + 1e-9, `energy ×${r.energy}`);
      }
    }
  }
});
