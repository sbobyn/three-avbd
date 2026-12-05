// STE-3764 slice 2: releaseSlidingAnchors on the geometry path, in the compounds page's pours. Headless Dawn, M4 Max
// only; counts and poses, no timings.
//
//   node --experimental-transform-types --no-warnings scripts/release-sliding-anchors-geometry.ts [count] [deep]
//
// count (item 7): the compounds page's pour of 2,000 (examples/compounds-scene.ts, as tests-gpu/compounds-page's run),
//   600 steps, with and without the option. After every step, the contacts that end it with their stick bit set and
//   their tangential force at the cone (|λ_t| ≥ SLIDING_CONE_FRACTION μ|λ_n|, λ_t not zero; μ 0.6, every pair of the
//   pour: terrain and compounds alike) are counted: with the option these are the contacts it releases at the next
//   step's start if they are matched again (the narrowphase-equivalent edit and the reuse edit together: the reuse
//   branch's share cannot be told from the contact buffer, so it is not split); without it, those it would release.
//   Reported: the total over the pour, the peak in one step and its step, and the steps with any.
//   Expected (stated before the run): tens to hundreds of releases a step while the pour lands (steps 30-200: tumbling
//   compounds slide at the cone with stick bits from earlier in-cone iterations), falling to a few by step 600; the
//   totals of the two arms within a factor of 2.
// deep (item 8): the compounds page's pour of 10,000 (its seed, 10,000), solidHeightfields 'columns', ccd off, 300
//   steps, World.read() every step, with the option, and the default as a control. Deep count as scripts/spin-probe.ts
//   `count` (docs/FINDINGS.md "How often"): bodies gaining more than 10 rad/s in one step, of them more than 0.10 m deep
//   in that step or the next. Lost as tests-gpu/compounds-page (non-finite, off the terrain or a part point 0.2 m under
//   the ground), checked every 60 steps.
//   Expected (stated before the run): the control reproduces the recorded 119 exactly (or stop: the harness is not the
//   recorded one); with the option 0 lost (the lead's requirement), the deep count logged, about the default's (the
//   landings are not slides).

import { buildCompounds, COUNTS, groundHeights, pileLayout, worldOptions } from '../examples/compounds-scene.ts';
import { SLIDING_CONE_FRACTION } from '../src/avbd3d/ref/body.ts';
import { transform, vec3 } from '../src/avbd3d/ref/math.ts';
import { heightfieldCorners, type Heightfield } from '../src/queries/heightfield.ts';
import { type Body, World } from '../src/lib/index.ts';
import { device, skip } from '../tests-gpu/device.ts';

if (!device) {
  console.log(`skipped: ${skip}`);
  process.exit(0);
}
const gpu = device;
const info = gpu.adapterInfo;
const adapter = [info?.vendor, info?.architecture, info?.description].filter(Boolean).join(' · ') || 'unknown';
console.log(`adapter: ${adapter}`);
if (/swiftshader|llvmpipe|softpipe|software|cpu/i.test(adapter)) {
  console.log('STOP: a software adapter');
  process.exit(1);
}
const parts = process.argv.slice(2);
const want = (p: string) => parts.length === 0 || parts.includes(p);
const MU = 0.6;
const f = (x: number, d = 2) => x.toFixed(d);

/** World y of the ground under (x, z), or null off the grid (tests-gpu/compounds-page.gpu.test.ts). */
function groundY(hf: Heightfield, x: number, z: number): number | null {
  const u = (x - hf.xs[0]) / hf.cell[0], v = (z - hf.zs[0]) / hf.cell[1];
  if (!(u >= 0 && v >= 0 && u <= hf.columns - 1 && v <= hf.rows - 1)) return null;
  const j = Math.min(Math.floor(u), hf.columns - 2), i = Math.min(Math.floor(v), hf.rows - 2);
  const t = 2 * (i * (hf.columns - 1) + j) + (u - j >= v - i ? 0 : 1);
  const [a, b, c] = heightfieldCorners(hf, t).map(([r, s]) => [hf.xs[s], hf.local[r * hf.columns + s], hf.zs[r]]);
  const e1 = [b[0] - a[0], b[1] - a[1], b[2] - a[2]], e2 = [c[0] - a[0], c[1] - a[1], c[2] - a[2]];
  const n = [e1[1] * e2[2] - e1[2] * e2[1], e1[2] * e2[0] - e1[0] * e2[2], e1[0] * e2[1] - e1[1] * e2[0]];
  return a[1] - (n[0] * (x - a[0]) + n[2] * (z - a[2])) / n[1] + hf.center[1];
}
/** The lowest points of a compound's parts (the page test's). */
function partPoints(body: Body): number[][] {
  const out: number[][] = [];
  for (const c of body.compound!.shape.children) {
    const [x, y, z] = c.size;
    if (c.shape === 'box') {
      for (let k = 0; k < 8; k++) out.push([...transform(vec3(), body.position, body.rotation, transform(vec3(), c.position, c.rotation, [(k & 1 ? 0.5 : -0.5) * x, (k & 2 ? 0.5 : -0.5) * y, (k & 4 ? 0.5 : -0.5) * z]))]);
      continue;
    }
    const r = x / 2;
    const h = Math.max(y / 2 - r, 0);
    for (const s of [-1, 1]) {
      const p = transform(vec3(), body.position, body.rotation, transform(vec3(), c.position, c.rotation, [0, s * h, 0]));
      out.push([p[0], p[1] - r, p[2]]);
    }
  }
  return out;
}

if (want('count')) {
  const limit = Math.fround(SLIDING_CONE_FRACTION);
  for (const release of [true, false]) {
    const count = COUNTS.start;
    const world = await World.create({ device: gpu, ...worldOptions(pileLayout(count)), ...(release ? { releaseSlidingAnchors: true } : {}) });
    try {
      const scene = buildCompounds(world, count, groundHeights());
      scene.fill();
      let total = 0, peak = 0, peakStep = 0, steps = 0;
      const by: number[] = [];
      for (let s = 1; s <= 600; s++) {
        world.step();
        const cs = await world.solver.readContactList();
        let n = 0;
        for (const c of cs) {
          const t = Math.hypot(c.lam[1], c.lam[2]);
          if (c.stick && t > 0 && t >= limit * MU * Math.abs(c.lam[0])) n++;
        }
        total += n;
        if (n > 0) steps++;
        if (n > peak) { peak = n; peakStep = s; }
        if (s % 50 === 0) by.push(n);
      }
      console.log(`pour of ${count}, ${release ? 'releaseSlidingAnchors' : 'default'}: contacts at the cone with a stick bit after a step ${total} over 600 steps (in ${steps} steps), peak ${peak} at step ${peakStep}; at steps 50, 100, ..., 600: ${by.join(', ')}`);
    } finally {
      world.destroy();
    }
  }
}

if (want('deep')) {
  for (const release of [false, true]) {
    const count = 10_000;
    const world = await World.create({ device: gpu, ...worldOptions(pileLayout(count)), solidHeightfields: 'columns', ...(release ? { releaseSlidingAnchors: true } : {}) });
    try {
      const scene = buildCompounds(world, count, groundHeights());
      scene.fill();
      const hf = scene.terrain.heightfield!.heightfield;
      const deep = (body: Body) => {
        let w = -Infinity;
        for (const p of partPoints(body)) {
          const g = groundY(hf, p[0], p[2]);
          if (g !== null) w = Math.max(w, g - p[1]);
        }
        return w;
      };
      const lost = new Set<number>();
      const prevW = new Map<Body, number>(), deepAfter = new Map<Body, number>(), gained = new Set<Body>();
      let pending: Body[] = [];
      for (let s = 1; s <= 300; s++) {
        world.step();
        await world.read();
        for (const body of pending) deepAfter.set(body, Math.max(deepAfter.get(body)!, deep(body)));
        pending = [];
        for (const body of scene.pile) {
          const w = Math.hypot(...body.angularVelocity), w0 = prevW.get(body) ?? 0;
          if (w - w0 > 10 && !gained.has(body)) {
            gained.add(body);
            deepAfter.set(body, deep(body));
            pending.push(body);
          }
          prevW.set(body, w);
        }
        if (s % 60 === 0) {
          for (const b of scene.pile) {
            for (const p of partPoints(b)) {
              const g = p.every(Number.isFinite) ? groundY(hf, p[0], p[2]) : null;
              if (g === null || p[1] < g - 0.2) { lost.add(b.index); break; }
            }
          }
        }
      }
      const deepOnes = [...gained].filter((b) => (deepAfter.get(b) ?? 0) > 0.1);
      console.log(`pour of ${count}, 'columns', ccd off, 300 steps, ${release ? 'releaseSlidingAnchors' : 'default (control; recorded 119)'}: lost ${lost.size}; bodies gaining > 10 rad/s in a step ${gained.size}, of them > 0.10 m deep in that step or the next ${deepOnes.length}, the deepest ${f(Math.max(0, ...deepOnes.map((b) => deepAfter.get(b)!)), 3)} m`);
      if (!release && deepOnes.length !== 119) {
        console.log('STOP: the control does not reproduce the recorded 119');
        process.exit(1);
      }
    } finally {
      world.destroy();
    }
  }
}
process.exit(0);
