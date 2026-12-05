// Landings that keep their energy as spin (STE-3762; docs/FINDINGS.md 2026-12-05 "Landings that keep their energy as
// spin"). The compounds page's pour (examples/compounds-scene.ts, its seed a parameter as in
// scripts/columns-acceptance.ts, whose placement and part points this copies) with `solidHeightfields: 'columns'`.
// Headless Dawn, World level, M4 Max only. No solver change.
//
//   trace count seed ccd body step [readFrom]
//         after steps step-2, step-1 and step: the body's speed, spin, kinetic energy and deepest part point; its
//         contacts from that step's buffers (partner, normal onto the body, C0, λ n, |λ t|, the anchor's distance from
//         the centre); the angular impulse of the normal λ over the step (r × −λ_n n × dt) against its angular
//         momentum, and the bound Σ|r||λ|dt. λ is the contact buffer's word as read after the step: **indicative**,
//         and so is that comparison. Then the energy (kinetic, and potential m g y) of the body and every compound it
//         touched over the step, per body; and twins with ccd switched off just before `step` and before `step` − 1
//         (the variants stay compiled, minSpeed 0). `readFrom`: World.read() every step from that step (the read
//         cadence decides when contact storage grows, so which steps are held, so the step numbers; the trace of
//         body 1550 read every step from step 40).
//   count [seeds] [arms]
//         the pour of 10,000, ccd off and on, steps 1-300, World.read() every step: how many bodies ever gain more
//         than 10 rad/s in one step, and how many of those have a part point more than 0.10 m under the ground in that
//         step or the next; of those, how many were already more than 0.02 m deep the step before. `arms`: with
//         WorldOptions.stepStartArms (STE-3762 slice 2).
//   twin count seed ccd body step [readFrom]
//         (STE-3762 slice 2) trace's run and reads up to step − 1, then World.save; step `step` in the original, in a
//         default World restored from the snapshot (the control) and in one with stepStartArms restored from it: the
//         body's |ω|, |v| and deepest part point after it, and the energy over it of the body and the compounds it
//         touches. A snapshot restores into a World with either setting and continues with that World's.
//
// Expectations, stated before each run (2026-12-05):
//   trace 10000 10002 on 2208 43: another compound, falling fast, lands on one end of the L-block and levers its other
//     end into the ground; the spin comes out of the solve (the same with ccd off for that step; the turn check does
//     not take compounds); the energy is plausible, the partner losing more kinetic energy than 2208 gains. (Right
//     but for the energy: the pair lost only 12 J of about 479, 2.5%.)
//   trace 2000 2002 off 1550 56 40: terrain contacts only; the spin comes from the new terrain contact under one corner
//     as a lever, and the body loses energy overall. (Right but for the energy: +2.3 J of 590.)
//   count: hundreds of bodies gain more than 10 rad/s in a step without ccd (edge landings), a few tens of them end
//     more than 0.10 m deep; with ccd fewer deep, not 0. (The deep counts right; the gain count wrong: 3,148-3,513.)
// STE-3762 slice 2 (bounds fixed with the lead, 2026-12-05):
//   count 10000,10002 (the control, on main with the option compiled out): reproduces the table above exactly, or stop.
//     (Right: every cell.)
//   count 10000,10002 arms: the gain counts 10-40% lower, the ccd-off deep counts about halved (guesses). The rule for
//     the link to 2208 and 1550, fixed before the run: both ccd-off deep counts ≤ 60 supports it; both ≥ 95 refutes it;
//     otherwise inconclusive; the ccd-on cells no higher than the default's. (Gains right, 17-19% lower; deep 75 and 71,
//     37% and 42% lower, short of half: inconclusive; ccd on 9 and 10, lower.)
//   twin: the control restored step reproduces the recorded one (2208: 22.48 rad/s, 0.163 m deep; 1550: +2.30 J), or
//     the twins are not used; with stepStartArms, 2208 well below 22.48 rad/s and its deepest part point less than
//     0.10 m deep, 1550's energy change over the step ≤ 0. (Controls exact. 2208 wrong: 23.05 rad/s, 0.154 m, the pair
//     −121.76 J; 1550 right: −271.32 J, 15.98 rad/s, 0.133 m.)
// STE-3762, the depth at the twin events (definitions and prediction fixed with the lead before the run, 2026-12-05):
//   twin also prints, for the default and the option, the deepest part point after the event step (box corner or
//   capsule-end bottom; its part), its height h0 above the ground at the step start (the snapshot's pose), and the
//   event step's terrain contacts on that part (child bits 22-25 of the key): "near" is an anchor within 0.05 m of
//   the point in the body frame (a quarter of the smallest part extent); for a near one, C0, final λ and the normal
//   penalty against the body's m/dt². Classified: no near contact and h0 > 0.01 m (contactMargin): candidate 1, late
//   first contact; no near contact and h0 ≤ 0.01 m: candidate 3 variant, selection or truncation (h0 ≤ 0: already in
//   the ground; else within the margin); a near contact and more than 0.10 m deep: candidate 3, under-resolution.
//   Prediction: candidate 1 at both events, default and option. The ω r dt estimate printed beside the measured fall
//   is indicative. (1550 right: h0 0.020 m, no terrain contact on that part within 0.593 m. 2208 wrong by the fixed
//   classes: h0 0.006 m, within the margin, no terrain contact on that part within 0.438 m, so the selection or
//   truncation variant of candidate 3. The same in default and option.)
//
// STE-3762, 2208's corner inside the margin (2026-12-05), stated before the run:
//   margin   the pour's L-block on flat ground (a box floor; a heightfield, the default solid mode; 'columns'), its
//            bar tilted about z so its near bottom corners are 5 mm in the ground and its far ones at h = −2 (a
//            control), +2, +6, +9 and +12 mm; one World step; the step's ground contacts on the bar near each far
//            corner (anchor within 0.05 m, body frame) and their C0. Expected from the code: no contact at any h > 0 in
//            any ground mode (box-box clipping and the triangle's face and vertex paths keep a point only when it is at
//            most 1e-5 m above the reference plane, PLANE_EPSILON / POLY_PLANE_EPSILON; contactMargin enters C0 only;
//            'columns' adds only vertices behind the plane); the −2 mm control and the near corners get a contact,
//            C0 about margin − depth (+0.008 and +0.005).
//            (Right, every ground and h. The first run read the bar's top corners as the far ones, a selection bug in
//            this part, fixed before the second run with the same definitions.)
//   node --experimental-transform-types --no-warnings scripts/spin-probe.ts margin
//   node --experimental-transform-types --no-warnings scripts/spin-probe.ts trace 10000 10002 on 2208 43
//   node --experimental-transform-types --no-warnings scripts/spin-probe.ts trace 2000 2002 off 1550 56 40
//   node --experimental-transform-types --no-warnings scripts/spin-probe.ts count 10000,10002
//   node --experimental-transform-types --no-warnings scripts/spin-probe.ts count 10000,10002 arms
//   node --experimental-transform-types --no-warnings scripts/spin-probe.ts twin 10000 10002 on 2208 43
//   node --experimental-transform-types --no-warnings scripts/spin-probe.ts twin 2000 2002 off 1550 56 40
import { DROP, JITTER, KINDS, MIX, PILE, PITCH, pileLayout, TERRAIN, groundHeights, worldOptions } from '../examples/compounds-scene.ts';
import { B_ANGVEL, B_MOMENT, B_POS, B_ROT, B_SIZE, B_VEL, BODY_FLOATS, CONTACT_WORDS, K_LAM, K_PEN, K_RA, K_RB, M_GEO, MANIFOLD_WORDS } from '../src/avbd3d/gpu/layout.ts';
import { transform, vec3 } from '../src/avbd3d/ref/math.ts';
import { heightfieldCorners, type Heightfield } from '../src/queries/heightfield.ts';
import { type Body, type Quat, type Vec3, World } from '../src/lib/index.ts';
import { device, skip } from '../tests-gpu/device.ts';

if (!device) {
  console.log(`skipped: ${skip}`);
  process.exit(0);
}
const gpu: GPUDevice = device;
const info = gpu.adapterInfo;
console.log(`adapter: ${[info?.vendor, info?.architecture, info?.description].filter(Boolean).join(' · ') || 'unknown'}`);
const f = (x: number, d = 2) => x.toFixed(d);
const v3 = (a: number[], d = 2) => `(${a.map((x) => f(x, d)).join(', ')})`;

/** mulberry32, as the page's generator. */
function random(seed: number): () => number {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = a;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}
/** The highest sample of the grid cells within `r` of (x, z), as the page's. */
function areaTop(heights: ArrayLike<number>, x: number, z: number, r: number): number {
  const n = TERRAIN.samples, cell = TERRAIN.size / (n - 1);
  const at = (v: number) => Math.min(Math.max(Math.floor((v + TERRAIN.size / 2) / cell), 0), n - 1);
  let top = -Infinity;
  for (let i = at(z - r); i <= Math.min(at(z + r) + 1, n - 1); i++) for (let j = at(x - r); j <= Math.min(at(x + r) + 1, n - 1); j++) top = Math.max(top, heights[i * n + j]);
  return top;
}
/** The page's terrain and pour (buildCompounds with fill()), its generator seeded with `seed`. */
function place(world: World, count: number, seed: number, heights: Float32Array): { terrain: Body; pile: Body[] } {
  const { columns, half } = pileLayout(count);
  const n = TERRAIN.samples;
  const terrain = world.addHeightfield({ heights, rows: n, columns: n, size: [TERRAIN.size, TERRAIN.size], friction: TERRAIN.friction })!;
  const rand = random(seed);
  const pile: Body[] = [];
  for (let k = 0; k < count; k++) {
    const per = columns * columns;
    const layer = Math.floor(k / per);
    const x = (k % columns) * PITCH - half + (rand() - 0.5) * JITTER;
    const z = Math.floor((k % per) / columns) * PITCH - half + (rand() - 0.5) * JITTER;
    const position: Vec3 = [x, areaTop(heights, x, z, 0.8) + DROP + layer * PITCH, z];
    const q = [rand() - 0.5, rand() - 0.5, rand() - 0.5, rand() - 0.5];
    const l = Math.hypot(...q) || 1;
    const body = world.addCompound({ parts: [...KINDS[MIX[k % MIX.length]]], position, rotation: q.map((c) => c / l) as Quat, ...PILE });
    if (!body) throw new Error(`the World refused compound ${k}`);
    pile.push(body);
  }
  return { terrain, pile };
}

/** World y of the ground under (x, z), or null off the grid (tests-gpu/compounds-page.gpu.test.ts). */
function groundY(hf: Heightfield, x: number, z: number): number | null {
  const u = (x - hf.xs[0]) / hf.cell[0], v = (z - hf.zs[0]) / hf.cell[1];
  if (!(u >= 0 && v >= 0 && u <= hf.columns - 1 && v <= hf.rows - 1)) return null;
  const j = Math.min(Math.floor(u), hf.columns - 2), i = Math.min(Math.floor(v), hf.rows - 2);
  const t = 2 * (i * (hf.columns - 1) + j) + (u - j >= v - i ? 0 : 1);
  const [a, b, c] = heightfieldCorners(hf, t).map(([r, s]) => [hf.xs[s], hf.local[r * hf.columns + s], hf.zs[r]]);
  const e1 = [b[0] - a[0], b[1] - a[1], b[2] - a[2]], e2 = [c[0] - a[0], c[1] - a[1], c[2] - a[2]];
  const nn = [e1[1] * e2[2] - e1[2] * e2[1], e1[2] * e2[0] - e1[0] * e2[2], e1[0] * e2[1] - e1[1] * e2[0]];
  return a[1] - (nn[0] * (x - a[0]) + nn[2] * (z - a[2])) / nn[1] + hf.center[1];
}
/** The lowest points of a compound's parts: box corners, capsule-end and sphere bottoms (the page test's). */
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

async function make(count: number, seed: number, ccd: string, heights: Float32Array, arms = false) {
  const world = await World.create({ device: gpu, ...worldOptions(pileLayout(count)), solidHeightfields: 'columns', ...(ccd === 'on' ? { ccd: true } : {}), ...(arms ? { stepStartArms: true } : {}) });
  return { world, ...place(world, count, seed, heights) };
}

const heights = groundHeights();
const qrot = (q: number[], v: number[]) => {
  const [x, y, z, w] = q;
  const t = [2 * (y * v[2] - z * v[1]), 2 * (z * v[0] - x * v[2]), 2 * (x * v[1] - y * v[0])];
  return [v[0] + w * t[0] + (y * t[2] - z * t[1]), v[1] + w * t[1] + (z * t[0] - x * t[2]), v[2] + w * t[2] + (x * t[1] - y * t[0])];
};
const qinv = (q: number[]) => [-q[0], -q[1], -q[2], q[3]];
const cross = (a: number[], b: number[]) => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
const len = (a: number[]) => Math.hypot(...a);
/** Slot i's mass, rotation, velocities, angular momentum (world) and kinetic energy (principal moments, body frame). */
function state(b: Float32Array, i: number) {
  const o = i * BODY_FLOATS, m = b[o + B_SIZE + 3];
  const q = [...b.subarray(o + B_ROT, o + B_ROT + 4)], v = [...b.subarray(o + B_VEL, o + B_VEL + 3)], w = [...b.subarray(o + B_ANGVEL, o + B_ANGVEL + 3)];
  const moments = [...b.subarray(o + B_MOMENT, o + B_MOMENT + 3)];
  const local = qrot(qinv(q), w);
  const L = qrot(q, local.map((x, k) => x * moments[k]));
  const ke = 0.5 * m * (v[0] ** 2 + v[1] ** 2 + v[2] ** 2) + 0.5 * local.reduce((a, x, k) => a + moments[k] * x * x, 0);
  return { m, q, v, w, L, ke, y: b[o + B_POS + 1] };
}
interface Internals { read(b: GPUBuffer, size: number, offset?: number): Promise<ArrayBuffer>; storage: { parity: number; manifoldBuffers: GPUBuffer[]; contactBuffers: GPUBuffer[] }; manifoldCapacity: number; contactCapacity: number }
/** The last step's manifolds touching slot i: partner, normal onto i, and per point C0, λ and the anchor from i's centre. */
async function contactsOf(world: World, i: number, b: Float32Array) {
  const s = world.solver as unknown as Internals;
  const c = await world.solver.readCounters();
  const pairs = Math.min(c.manifolds, s.manifoldCapacity), points = Math.min(c.contacts, s.contactCapacity);
  const last = 1 - s.storage.parity;
  const [mw, cw] = await Promise.all([s.read(s.storage.manifoldBuffers[last], Math.max(1, pairs) * MANIFOLD_WORDS * 4), s.read(s.storage.contactBuffers[last], Math.max(1, points) * CONTACT_WORDS * 4)]);
  const mu = new Uint32Array(mw), mf = new Float32Array(mw), cf = new Float32Array(cw), cu = new Uint32Array(cw);
  const q = state(b, i).q;
  const out: { other: number; n: number[]; c0: number[]; lam: number[][]; r: number[][]; key: number[]; local: number[][]; pen: number[][] }[] = [];
  for (let m = 0; m < pairs; m++) {
    const o = m * MANIFOLD_WORDS;
    if (mu[o] !== i && mu[o + 1] !== i) continue;
    // The normal points from b to a (a > b): onto i when i is a
    const isA = mu[o] === i;
    const n = [...mf.subarray(o + M_GEO, o + M_GEO + 3)].map((x) => (isA ? x : -x));
    const c0: number[] = [], lam: number[][] = [], r: number[][] = [], key: number[] = [], local: number[][] = [], pen: number[][] = [];
    for (let k = mu[o + 2]; k < mu[o + 2] + (mu[o + 3] & 15) && k < points; k++) {
      const w = k * CONTACT_WORDS;
      c0.push(cf[w + K_RB + 3]);
      lam.push([...cf.subarray(w + K_LAM, w + K_LAM + 3)]);
      r.push(qrot(q, [...cf.subarray(w + (isA ? K_RA : K_RB), w + (isA ? K_RA : K_RB) + 3)]));
      key.push(cu[w + K_RA + 3]);
      local.push([...cf.subarray(w + (isA ? K_RA : K_RB), w + (isA ? K_RA : K_RB) + 3)]);
      pen.push([...cf.subarray(w + K_PEN, w + K_PEN + 3)]);
    }
    out.push({ other: isA ? mu[o + 1] : mu[o], n, c0, lam, r, key, local, pen });
  }
  return out;
}

const part = process.argv[2];
if (part === 'trace') {
  const [count, seed, ccd, target, at] = [Number(process.argv[3]), Number(process.argv[4]), process.argv[5], Number(process.argv[6]), Number(process.argv[7])];
  const readFrom = Number(process.argv[8] ?? Infinity);
  const main = await make(count, seed, ccd, heights);
  const pileOf = new Map(main.pile.map((p) => [p.index, p]));
  const hf = main.terrain.heightfield!.heightfield;
  const deepest = (body: Body) => {
    let w = -Infinity;
    for (const p of partPoints(body)) {
      const g = groundY(hf, p[0], p[2]);
      if (g !== null) w = Math.max(w, g - p[1]);
    }
    return w;
  };
  for (let s = 1; s <= at - 3; s++) {
    main.world.step();
    if (s >= readFrom) await main.world.read();
  }
  const snaps: Record<number, Float32Array> = {};
  const partners = new Set<number>();
  for (let s = at - 2; s <= at; s++) {
    main.world.step();
    const b = await main.world.solver.readBodies();
    snaps[s] = b;
    await main.world.read();
    const me = state(b, target);
    const cs = await contactsOf(main.world, target, b);
    console.log(`\nafter step ${s}: body ${target} |v| ${f(len(me.v))} v ${v3(me.v)}, ω ${v3(me.w)} |ω| ${f(len(me.w))}, KE ${f(me.ke, 3)} J, m ${f(me.m)}, deepest part point ${f(deepest(pileOf.get(target)!), 3)} m`);
    let impulse = [0, 0, 0];
    for (const c of cs) {
      const terrain = c.other === main.terrain.index;
      if (!terrain) partners.add(c.other);
      const ps = terrain ? null : state(b, c.other);
      // A contact pushes the body along n by −λ_n (λ ≤ 0); the tangent rows' directions are not read
      for (let k = 0; k < c.c0.length; k++) impulse = impulse.map((x, a) => x + cross(c.r[k], c.n.map((y) => -c.lam[k][0] * y))[a] * main.world.solver.params.dt);
      console.log(`  ${terrain ? 'TERRAIN' : `#${c.other} (|v| ${f(len(ps!.v))}, |ω| ${f(len(ps!.w))}, deepest ${f(deepest(pileOf.get(c.other)!), 3)} m)`} n onto it ${v3(c.n)}; C0 [${c.c0.map((x) => f(x, 3)).join(' ')}]; λ n [${c.lam.map((l) => f(l[0], 1)).join(' ')}] |λ t| [${c.lam.map((l) => f(Math.hypot(l[1], l[2]), 1)).join(' ')}]; |r| [${c.r.map((x) => f(len(x))).join(' ')}]`);
    }
    const bound = cs.reduce((a, c) => a + c.lam.reduce((t, l, k) => t + len(c.r[k]) * len(l), 0), 0) * main.world.solver.params.dt;
    console.log(`  angular impulse of the normal λ (indicative): ${v3(impulse, 3)}; angular momentum ${v3(me.L, 3)} |L| ${f(len(me.L), 3)}; bound Σ|r||λ|dt ${f(bound, 3)}`);
  }
  const set = [target, ...partners];
  const sum = (b: Float32Array) => set.reduce((a, i) => { const st = state(b, i); return { ke: a.ke + st.ke, pe: a.pe + st.m * 9.81 * st.y }; }, { ke: 0, pe: 0 });
  const [e0, e1] = [sum(snaps[at - 1]), sum(snaps[at])];
  console.log(`\nenergy over step ${at}, bodies ${set.join(' ')}: KE ${f(e0.ke)} → ${f(e1.ke)} J, PE change ${f(e1.pe - e0.pe)} J, KE + PE change ${f(e1.ke - e0.ke + e1.pe - e0.pe)} J`);
  for (const i of set) {
    const a = state(snaps[at - 1], i), c = state(snaps[at], i);
    console.log(`  #${i}: m ${f(a.m)}, |v| ${f(len(a.v))} → ${f(len(c.v))}, |ω| ${f(len(a.w))} → ${f(len(c.w))}, KE ${f(a.ke)} → ${f(c.ke)} J, Δy ${f(c.y - a.y, 3)} m`);
  }
  main.world.destroy();
  if (ccd === 'on') {
    for (const off of [at, at - 1]) {
      const t = await make(count, seed, ccd, heights);
      for (let s = 1; s <= at; s++) {
        if (s === off) t.world.ccd = null;
        t.world.step();
        if (s >= readFrom) await t.world.read();
      }
      const st = state(await t.world.solver.readBodies(), target);
      await t.world.read();
      const hf2 = t.terrain.heightfield!.heightfield;
      let w = -Infinity;
      for (const p of partPoints(t.pile.find((p) => p.index === target)!)) { const g = groundY(hf2, p[0], p[2]); if (g !== null) w = Math.max(w, g - p[1]); }
      console.log(`twin, ccd off from step ${off}: after step ${at} body ${target} |ω| ${f(len(st.w))}, |v| ${f(len(st.v))}, deepest ${f(w, 3)} m`);
      t.world.destroy();
    }
  }
}

/**
 * A compound's lowest-point candidates at pose (p, q), as partPoints but tagged: its part, the point in the world, and
 * the point in the body frame (a box corner's is fixed; a capsule end's bottom is taken at this pose).
 */
function taggedPoints(body: Body, p: number[], q: number[]) {
  const add = (a: number[], b: number[]) => a.map((x, k) => x + b[k]);
  const out: { part: number; world: number[]; local: number[] }[] = [];
  body.compound!.shape.children.forEach((c, part) => {
    const [x, y, z] = c.size;
    if (c.shape === 'box') {
      for (let k = 0; k < 8; k++) {
        const local = add([...c.position], qrot([...c.rotation], [(k & 1 ? 0.5 : -0.5) * x, (k & 2 ? 0.5 : -0.5) * y, (k & 4 ? 0.5 : -0.5) * z]));
        out.push({ part, world: add(p, qrot(q, local)), local });
      }
      return;
    }
    const r = x / 2, h = Math.max(y / 2 - r, 0);
    for (const s of [-1, 1]) {
      const e = add(p, qrot(q, add([...c.position], qrot([...c.rotation], [0, s * h, 0]))));
      const world = [e[0], e[1] - r, e[2]];
      out.push({ part, world, local: qrot(qinv(q), world.map((v, k) => v - p[k])) });
    }
  });
  return out;
}

if (part === 'twin') {
  // trace's run and reads up to step at − 1, World.save; then step `at` in the original, in a default World restored from
  // the snapshot (the control: must give the original's step) and in a World with stepStartArms restored from it
  const [count, seed, ccd, target, at] = [Number(process.argv[3]), Number(process.argv[4]), process.argv[5], Number(process.argv[6]), Number(process.argv[7])];
  const readFrom = Number(process.argv[8] ?? Infinity);
  const main = await make(count, seed, ccd, heights);
  for (let s = 1; s <= at - 3; s++) {
    main.world.step();
    if (s >= readFrom) await main.world.read();
  }
  for (let s = at - 2; s <= at - 1; s++) {
    main.world.step();
    const b = await main.world.solver.readBodies();
    await main.world.read();
    await contactsOf(main.world, target, b);
  }
  const snapshot = await main.world.save();
  /** Step `at` in `w`: the target's spin, speed and deepest part point after it, and the energy over it of the target and the compounds it then touches. */
  const stepAt = async (w: Awaited<ReturnType<typeof make>>, label: string) => {
    const before = await w.world.solver.readBodies();
    w.world.step();
    const after = await w.world.solver.readBodies();
    await w.world.read();
    const set = [...new Set([target, ...(await contactsOf(w.world, target, after)).map((c) => c.other).filter((o) => o !== w.terrain.index)])];
    const sum = (b: Float32Array) => set.reduce((a, i) => { const st = state(b, i); return a + st.ke + st.m * 9.81 * st.y; }, 0);
    const hf = w.terrain.heightfield!.heightfield;
    let deepest = -Infinity;
    for (const p of partPoints(w.pile.find((p) => p.index === target)!)) { const g = groundY(hf, p[0], p[2]); if (g !== null) deepest = Math.max(deepest, g - p[1]); }
    const st = state(after, target);
    console.log(`${label}: after step ${at} body ${target} |ω| ${f(len(st.w))} rad/s, |v| ${f(len(st.v))}, deepest part point ${f(deepest, 3)} m; KE + PE change over the step of bodies ${set.join(' ')} ${f(sum(after) - sum(before))} J`);
    // The depth readout (definitions in the header): the deepest part point, its height at the step start, and the
    // step's terrain contacts on that part near it
    const pose = (b: Float32Array) => ({ p: [...b.subarray(target * BODY_FLOATS + B_POS, target * BODY_FLOATS + B_POS + 3)], q: [...b.subarray(target * BODY_FLOATS + B_ROT, target * BODY_FLOATS + B_ROT + 4)] });
    const body = w.pile.find((p) => p.index === target)!;
    const end = taggedPoints(body, pose(after).p, pose(after).q), start = taggedPoints(body, pose(before).p, pose(before).q);
    let i = -1, depth = -Infinity;
    end.forEach((t, k) => { const g = groundY(hf, t.world[0], t.world[2]); if (g !== null && g - t.world[1] > depth) { depth = g - t.world[1]; i = k; } });
    const g0 = groundY(hf, start[i].world[0], start[i].world[2])!;
    const h0 = start[i].world[1] - g0;
    if (!(w.terrain.index < target)) console.log('  (the terrain is not the lower index: the child bits read below are B\'s)');
    const near: string[] = [];
    let nearest = Infinity;
    const stiff = st.m / w.world.solver.params.dt ** 2;
    for (const c of await contactsOf(w.world, target, after)) {
      if (c.other !== w.terrain.index) continue;
      c.key.forEach((key, k) => {
        if (((key >>> 22) & 0xf) !== end[i].part) return;
        const d = len(c.local[k].map((x, a) => x - end[i].local[a]));
        nearest = Math.min(nearest, d);
        if (d <= 0.05) near.push(`at ${f(d, 3)} m: C0 ${f(c.c0[k], 3)}, λ n ${f(c.lam[k][0], 1)}, |λ t| ${f(Math.hypot(c.lam[k][1], c.lam[k][2]), 1)}, normal penalty ${f(c.pen[k][0], 0)} = ${f(c.pen[k][0] / stiff, 3)} m/dt²`);
      });
    }
    const kind = near.length ? (depth > 0.1 ? 'candidate 3, under-resolution' : 'a near contact, not more than 0.10 m deep') : h0 > 0.01 ? 'candidate 1, late first contact' : `candidate 3 variant, selection or truncation (${h0 <= 0 ? 'already in the ground' : 'within the margin'})`;
    const r = len(end[i].local);
    console.log(`  deepest point: part ${end[i].part} (${body.compound!.shape.children[end[i].part].shape}), body frame ${v3(end[i].local, 3)}, |r| ${f(r, 3)} m; height at the step start h0 ${f(h0, 3)} m, ${f(depth, 3)} m deep after: it fell ${f(h0 + depth, 3)} m in the step (ω r dt ${f(len(st.w) * r * w.world.solver.params.dt, 3)} m, indicative); terrain contacts on that part: ${nearest === Infinity ? 'none' : `nearest ${f(nearest, 3)} m`}${near.length ? `; near: ${near.join('; ')}` : ''} → ${kind}`);
  };
  await stepAt(main, 'original (saved after step ' + (at - 1) + ')');
  main.world.destroy();
  for (const arms of [false, true]) {
    const t = await make(count, seed, ccd, heights, arms);
    await t.world.restore(snapshot);
    await stepAt(t, arms ? 'restored into a World with stepStartArms' : 'restored into a default World (control)');
    t.world.destroy();
  }
}

if (part === 'margin') {
  // The pour's L-block tilted about z on flat ground: its bar's near bottom corners 5 mm in the ground, its far ones
  // held at +h; one World step from that pose; the step's ground contacts on the bar (part 0) near each far corner
  for (const ground of ['box', 'heightfield', 'columns'] as const) for (const h of [-0.002, 0.002, 0.006, 0.009, 0.012]) {
    const world = await World.create({ device: gpu, maxBodies: 4, ...(ground === 'columns' ? { solidHeightfields: 'columns' as const } : {}) });
    try {
      const n = 33;
      const floor = ground === 'box'
        ? world.addBox({ size: [10, 1, 10], position: [0, -0.5, 0], fixed: true, friction: PILE.friction })!
        : world.addHeightfield({ heights: new Float32Array(n * n), rows: n, columns: n, size: [10, 10], friction: PILE.friction })!;
      const th = Math.asin((h + 0.005) / 0.6);
      const y0 = -0.005 + 0.3 * Math.sin(th) + 0.1 * Math.cos(th);
      const body = world.addCompound({ parts: [...KINDS.lBlock], position: [0, y0, 0], rotation: [0, 0, Math.sin(th / 2), Math.cos(th / 2)], ...PILE })!;
      const p0 = [...body.position], q0 = [...body.rotation];
      const bar = taggedPoints(body, p0, q0).filter((t) => t.part === 0).sort((a, b) => a.world[1] - b.world[1]);
      // The bar's bottom face: its four lowest corners; the far ones the higher two
      const far = bar.slice(2, 4), near = bar.slice(0, 2);
      world.step();
      const b = await world.solver.readBodies();
      await world.read();
      const cs = (await contactsOf(world, body.index, b)).filter((c) => c.other === floor.index);
      const mine: { local: number[]; c0: number }[] = [];
      for (const c of cs) c.key.forEach((key, k) => { if (((key >>> 22) & 0xf) === 0) mine.push({ local: c.local[k], c0: c.c0[k] }); });
      const readout = (t: { local: number[]; world: number[] }) => {
        const d = mine.map((m) => ({ d: len(m.local.map((x, a) => x - t.local[a])), c0: m.c0 })).sort((x, y) => x.d - y.d)[0];
        return `y ${f(t.world[1], 4)}: ${d && d.d <= 0.05 ? `contact at ${f(d.d, 3)} m, C0 ${f(d.c0, 4)}` : `no contact within 0.05 m${d ? ` (nearest ${f(d.d, 3)} m)` : ''}`}`;
      };
      console.log(`${ground.padEnd(11)} far corners at +${f(h * 1e3, 0)} mm: ${far.map(readout).join('; ')} | near corners: ${near.map(readout).join('; ')} | bar contacts ${mine.length}`);
    } finally {
      world.destroy();
    }
  }
}

if (part === 'count') {
  const arms = process.argv[4] === 'arms';
  for (const seed of (process.argv[3] ?? '10000,10002').split(',').map(Number)) for (const ccd of ['off', 'on']) {
    const { world, terrain, pile } = await make(10000, seed, ccd, heights, arms);
    const hf = terrain.heightfield!.heightfield;
    const deep = (body: Body) => {
      let w = -Infinity;
      for (const p of partPoints(body)) {
        const g = groundY(hf, p[0], p[2]);
        if (g !== null) w = Math.max(w, g - p[1]);
      }
      return w;
    };
    const prevW = new Map<Body, number>(), prevDeep = new Map<Body, number>();
    const gained = new Map<Body, { step: number; from: number; to: number; before: number }>();
    const deepAfter = new Map<Body, number>();
    let pending: Body[] = [];
    try {
      for (let s = 1; s <= 300; s++) {
        world.step();
        await world.read();
        for (const body of pending) deepAfter.set(body, Math.max(deepAfter.get(body) ?? -Infinity, deep(body)));
        pending = [];
        for (const body of pile) {
          const w = Math.hypot(...body.angularVelocity), w0 = prevW.get(body) ?? 0;
          if (w - w0 > 10 && !gained.has(body)) {
            gained.set(body, { step: s, from: w0, to: w, before: prevDeep.get(body) ?? -Infinity });
            deepAfter.set(body, deep(body));
            pending.push(body);
          }
          prevW.set(body, w);
        }
        if (s >= 20) for (const body of pile) prevDeep.set(body, deep(body));
      }
      const deepOnes = [...gained.keys()].filter((body) => (deepAfter.get(body) ?? 0) > 0.1);
      const already = deepOnes.filter((body) => gained.get(body)!.before > 0.02).length;
      const steps = [...gained.values()].map((g) => g.step).sort((a, c) => a - c);
      console.log(`seed ${seed}, ccd ${ccd}${arms ? ', stepStartArms' : ''}: bodies gaining > 10 rad/s in a step ${gained.size} (steps ${steps[0]}-${steps.at(-1)}; the largest to ${f(Math.max(...[...gained.values()].map((g) => g.to)))} rad/s); of them > 0.10 m deep in that step or the next ${deepOnes.length}, of which already > 0.02 m deep the step before ${already}; the deepest ${f(Math.max(0, ...deepOnes.map((body) => deepAfter.get(body)!)), 3)} m; for example ${deepOnes.slice(0, 6).map((body) => `#${body.index} step ${gained.get(body)!.step} ${f(gained.get(body)!.from)} → ${f(gained.get(body)!.to)} rad/s, ${f(gained.get(body)!.before, 3)} → ${f(deepAfter.get(body)!, 3)} m`).join('; ')}`);
    } finally {
      world.destroy();
    }
  }
}
process.exit(0);
