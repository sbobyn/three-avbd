// stickByForce on a creased heightfield cell (STE-3767 with STE-3769): headless Dawn, M4 Max only. The scene is
// scripts/valley-slab.ts's (on main since #375, its `sbf` part, the same code): a box slab 1 × 0.1 × 0.6 m (density
// 500, μ 0.6) on a 3 × 3-sample heightfield with 2 m cells (μ 0.6) tilted 6° (heights −tan 6° z), with sample (0, 1)
// moved by δ = (2 / √2) tan 1.13° so cell (0, 0)'s two triangles meet at 1.13° along its diagonal (lowered: the ridge;
// raised: the valley; δ = 0: coplanar). The slab lies in the base plane's tilt over the cell's centre, turned 20° about
// the normal, its lowest corner 1 mm above the surface. Through World, dt 1/60, 10 iterations, otherwise default
// options; World.read() every 10 steps. docs/FINDINGS.md 2026-12-05 "Why a slab slides on a creased cell" (#375): by
// default the ridge and the valley creep under #366's 10 µm stick threshold's lock-out; the option stops them.
//
// Bounds, set 2026-12-05 after the scratch figures of #375 were seen (the lead's; |d| is the slab's centre's move
// over the window, steps 600-1,200 and 1,200-1,800):
//   1. With stickByForce the ridge and the valley each move ≤ 0.5 mm over 600-1,200 and ≤ 0.1 mm over 1,200-1,800.
//   2. The coplanar slab moves ≤ 0.1 mm in both windows, with and without the option.
//   3. By default the ridge and the valley each move ≥ 3 mm in both windows (the scene still tests something: if the
//      default ever holds them, this fails).
//   4. With the option, at step 1,200, the stick bit is set on at least 90% of the slab's normal load (|λ_n|).
// #375's scratch figures (M4 Max, the #372 branch at 29414de), |d| per window 600-1,200, 1,200-1,800:
//   default: coplanar 0.02, 0.00; ridge 5.94, 6.62; valley 8.44, 7.81 mm.
//   stickByForce: coplanar 0.02, 0.00; ridge 0.02, 0.01; valley 0.29, 0.05 mm; the stick bit on 100% of the load
//   over 600-1,800 for all three.
// Expectation, written before this file first ran: the same code on the same solver, so the figures repeat to the
// printed digits.
// First run (2026-12-05, M4 Max): bounds 1-4 held and the expectation held; every figure repeats #375's to the printed
// digits (the stick bit on 100% of |λ_n| at step 1,200 for all three with the option; by default the valley 0%).

import assert from 'node:assert/strict';
import { B_POS, BODY_FLOATS } from '../src/avbd3d/gpu/layout.ts';
import { World } from '../src/lib/index.ts';
import type { Quat } from '../src/lib/index.ts';
import { gpuTest } from './device.ts';

type V = number[];
const moved = (p: V, q: V) => Math.hypot(p[0] - q[0], p[1] - q[1], p[2] - q[2]);
const mm = (x: number) => (x * 1000).toFixed(2);
function qrot(q: V, v: V): V {
  const [x, y, z, w] = q, tx = 2 * (y * v[2] - z * v[1]), ty = 2 * (z * v[0] - x * v[2]), tz = 2 * (x * v[1] - y * v[0]);
  return [v[0] + w * tx + (y * tz - z * ty), v[1] + w * ty + (z * tx - x * tz), v[2] + w * tz + (x * ty - y * tx)];
}
const qm = (a: V, b: V): V => [a[3] * b[0] + a[0] * b[3] + a[1] * b[2] - a[2] * b[1], a[3] * b[1] - a[0] * b[2] + a[1] * b[3] + a[2] * b[0], a[3] * b[2] + a[0] * b[1] - a[1] * b[0] + a[2] * b[3], a[3] * b[3] - a[0] * b[0] - a[1] * b[1] - a[2] * b[2]];

type Kind = 'coplanar' | 'ridge' | 'valley';
const TILT = Math.tan((6 * Math.PI) / 180), N = 3, CELL = 2, SIZE = CELL * (N - 1), LO = -SIZE / 2;

/** One slab's run: |d| over 600-1,200 and 1,200-1,800, and the share of |λ_n| with the stick bit at step 1,200. */
async function slab(device: GPUDevice, kind: Kind, on: boolean) {
  const delta = (CELL / Math.SQRT2) * Math.tan((1.13 * Math.PI) / 180) * (kind === 'valley' ? 1 : kind === 'ridge' ? -1 : 0);
  const heights = new Float32Array(N * N);
  for (let i = 0; i < N; i++) for (let j = 0; j < N; j++) heights[i * N + j] = -TILT * (LO + i * CELL);
  heights[1] += delta;
  const H = (i: number, j: number) => heights[i * N + j];
  const h = (x: number, z: number) => {
    const fj = (x - LO) / CELL, fi = (z - LO) / CELL, j = Math.min(N - 2, Math.max(0, Math.floor(fj))), i = Math.min(N - 2, Math.max(0, Math.floor(fi)));
    const u = fj - j, v = fi - i;
    return u >= v ? H(i, j) + u * (H(i, j + 1) - H(i, j)) + v * (H(i + 1, j + 1) - H(i, j + 1)) : H(i, j) + v * (H(i + 1, j) - H(i, j)) + u * (H(i + 1, j + 1) - H(i + 1, j));
  };
  const w = await World.create({ device, maxBodies: 4, dt: 1 / 60, iterations: 10, ...(on ? { stickByForce: true } : {}) });
  try {
    const terrain = w.addHeightfield({ heights, rows: N, columns: N, size: [SIZE, SIZE], friction: 0.6 })!;
    const ax = Math.atan(TILT), qTilt: V = [Math.sin(ax / 2), 0, 0, Math.cos(ax / 2)], n = qrot(qTilt, [0, 1, 0]), s = Math.sin(Math.PI / 18);
    const q = qm([n[0] * s, n[1] * s, n[2] * s, Math.cos(Math.PI / 18)], qTilt);
    const centre = [LO + CELL / 2, 0, LO + CELL / 2];
    let lift = -Infinity;
    for (const [sx, sz] of [[-0.5, -0.3], [0.5, -0.3], [-0.5, 0.3], [0.5, 0.3], [0, 0]]) { const c = qrot(q, [sx, -0.05, sz]); lift = Math.max(lift, h(centre[0] + c[0], centre[2] + c[2]) - c[1]); }
    const body = w.addBox({ size: [1, 0.1, 0.6], position: [centre[0], lift + 0.001, centre[2]], rotation: q as Quat, density: 500, friction: 0.6 })!;
    const at = new Map<number, V>();
    let stuck = 0, load = 0;
    for (let step = 1; step <= 1800; step++) {
      w.step();
      if (step % 10 === 0) await w.read();
      if (step % 600 !== 0) continue;
      const buf = await w.solver.readBodies(), o = body.index * BODY_FLOATS + B_POS;
      at.set(step, Array.from(buf.subarray(o, o + 3)));
      if (step === 1200) {
        for (const c of await w.solver.readContactList()) {
          if (!((c.a === body.index && c.b === terrain.index) || (c.b === body.index && c.a === terrain.index))) continue;
          load += Math.abs(c.lam[0]);
          if (c.stick) stuck += Math.abs(c.lam[0]);
        }
      }
    }
    const d = [moved(at.get(1200)!, at.get(600)!), moved(at.get(1800)!, at.get(1200)!)];
    const share = load > 0 ? stuck / load : 0;
    console.log(`  ${kind}, ${on ? 'stickByForce' : 'default'}: |d| ${mm(d[0])}, ${mm(d[1])} mm; stick bit on ${(100 * share).toFixed(1)}% of |λ_n| at step 1,200`);
    return { d, share };
  } finally {
    w.destroy();
  }
}

gpuTest('stickByForce: the coplanar slab holds with and without the option (bound 2)', async (device) => {
  for (const on of [false, true]) {
    const r = await slab(device, 'coplanar', on);
    assert.ok(r.d[0] <= 1e-4 && r.d[1] <= 1e-4, `coplanar, ${on ? 'stickByForce' : 'default'}: ${mm(r.d[0])}, ${mm(r.d[1])} mm (≤ 0.1 mm)`);
    if (on) assert.ok(r.share >= 0.9, `coplanar, stickByForce: stick bit on ${r.share} of |λ_n| at step 1,200 (≥ 0.9; bound 4)`);
  }
});

for (const kind of ['ridge', 'valley'] as const) {
  gpuTest(`stickByForce: the ${kind} slab creeps by default and holds with the option (bounds 1, 3, 4)`, async (device) => {
    const off = await slab(device, kind, false);
    assert.ok(off.d[0] >= 3e-3 && off.d[1] >= 3e-3, `${kind}, default: ${mm(off.d[0])}, ${mm(off.d[1])} mm (≥ 3 mm each; bound 3)`);
    const on = await slab(device, kind, true);
    assert.ok(on.d[0] <= 5e-4, `${kind}, stickByForce: ${mm(on.d[0])} mm over 600-1,200 (≤ 0.5 mm; bound 1)`);
    assert.ok(on.d[1] <= 1e-4, `${kind}, stickByForce: ${mm(on.d[1])} mm over 1,200-1,800 (≤ 0.1 mm; bound 1)`);
    assert.ok(on.share >= 0.9, `${kind}, stickByForce: stick bit on ${on.share} of |λ_n| at step 1,200 (≥ 0.9; bound 4)`);
  });
}
