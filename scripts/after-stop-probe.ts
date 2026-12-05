// STE-3765: four unexplained default behaviours recorded while building releaseSlidingAnchors (STE-3764; docs/FINDINGS.md
// entries of #351, #354, #355). Measurement only: no solver change, every run is the default solver. Headless Dawn on
// the M4 Max only; poses, velocities and contact records, no timings.
//
//   node --experimental-transform-types --no-warnings scripts/after-stop-probe.ts [drift] [depth] [settle] [gap] [heavy] [pile]
//
// Each part's candidate mechanisms and what each predicts for its readout were written in this header before that part
// first ran (the commit that adds a part precedes its run); results and misses are in docs/FINDINGS.md 2026-12-05
// "After a stop and in settled piles".
//
// drift (item 4): a box resting on 20° moves 5.4 mm over steps 60-600 in the reference-built GPU path
//   (scripts/release-sliding-anchors.ts `still`, REST_20: z up, the box at the ramp's centre) and 0.01 mm through World
//   (tests-gpu/release-sliding-anchors.gpu.test.ts onPlane: y up, the box 5 m down the ramp from its centre). Both: a
//   0.3 m box of density 1, μ 0.5, on a fixed 30 × 1 (thick) × 4 box turned 20°, its faces flush with the ramp's top
//   (centre 0.65 m from the ramp's centre along the normal), dt 1/60, 10 iterations, g 9.81, sleep off.
//   Readout: the solver parameters of both paths side by side; for six scenes, the box's move along the slope and along
//   the normal from its step-60 pose every 60 steps to 600, the along-slope velocity, and over steps 60-600 its contacts'
//   key changes, steps with any stick bit clear, and the largest |λ_t|/(μ|λ_n|):
//     GPU from the reference at the ramp's centre (R0, the recorded 5.4 mm) and 5 m down it (R5);
//     World at 5 m down (W5, the recorded 0.01 mm) and at the centre (W0);
//     the CPU reference at the centre (C0) and 5 m down (C5).
//   Candidates and their predictions (stated before the run):
//     config: the two paths run different solver parameters or flags. Predicts the parameter dump differs; then the
//       drift follows the path, not the placement.
//     placement: something at the ramp's centre (the box over the centre of the ramp's face) makes it creep. Predicts
//       R0, W0 (and C0, if the reference shares it) drift by millimetres; R5, W5 (C5) by about 0.01 mm.
//     path: the reference-built GPU path differs from World by something not in the parameters (its up axis, z; the
//       ramp at the origin against World's at y 10). Predicts R0 and R5 drift, W0 and W5 do not.
//     upstream: whatever drifts on the GPU drifts in the CPU reference in the same placement (the GPU follows the
//       reference's rules). Predicts C equal to R within a millimetre where both exist.
//   And the signature: a creep (contacts sliding: stick bits clear, |λ_t| at μ|λ_n|, the velocity steady through step
//   600) against a settle (most of the move before step 120, stick bits set, the ratio inside the cone after it).
//   My guess before the run: placement, by key changes at the ramp's centre (a near-tie between which box's face is the
//   reference face, as in #351's pile), each refreshing the anchors.
//
// depth (item 4, added 2026-12-05 after drift's first run, which showed every path, World included, moving 0.01 mm
//   along the slope and about 5.45 mm along the normal into the ramp over steps 60-600): the same six scenes, the box's
//   depth below its flush starting pose along the normal at steps 1, 30, 60, 120, 300 and 600.
//   Candidate (stated before this run): margin: the contact row's C0 carries +contactMargin (0.01 m; the reference's
//   COLLISION_MARGIN), so a box placed flush starts with C0 = +10 mm and the α-stabilised row (C0·(1 − α) + J·Δx ≥ 0)
//   lets it sink (1 − α) = 1% of the remaining gap to 10 mm a step. Predicts depth(k) = 10 × (1 − 0.99^k) mm: 0.10,
//   2.60, 4.53, 7.01, 9.51, 9.98 at those steps in every scene, so 5.45 mm between 60 and 600. Missed if any scene is
//   off by more than 0.5 mm at a step. (The CPU reference at the ramp's centre moved 4.09 mm over 60-600, not 5.45: the
//   margin candidate does not predict that; it predicts the reference was deeper at step 60, 5.9 mm.)
//
// settle (item 1): after a pushed box stops, its centre moves 3.7-4.6 mm along the normal on a box floor (#351), 0.05 mm
//   at dt 1/30 and 3.1-3.8 mm at dt 1/60 on a mesh or heightfield (#354). Scenes, World (y up, g 9.81, sleep off): the
//   0.3 m box (density 1, μ 0.5) on a flat fixed 30 × 1 × 4 box floor (top at y 10.5), on a flat 64 × 64 m heightfield
//   (129² samples, solid) and on a flat static mesh of 0.5 m triangles (μ 0.5), placed flush, rested 60 steps, pushed
//   2 m/s along +x with its history kept; dt 1/30 and 1/60 × 10 and 40 iterations; and the CPU reference's box on a flat
//   [100, 100, 1] floor (z up), the same push. Readout: the depth of the box's lowest corner below the floor's top at
//   steps 1 and 60, at the stop (first velocity along +x ≤ 0) and 300 steps after it; the centre's move into the floor
//   over those 300 steps; the box's tilt (angle of its up axis from the normal) at the stop and 300 steps after.
//   Candidates (stated before the run):
//     margin (as depth above): from the stop, the depth goes to 10 mm at 1% a step: the centre moves (10 − d_stop) ×
//       (1 − 0.99^300) = 0.951 × (10 − d_stop) mm into the floor, and out of it where d_stop > 10 mm. A cell with 0.05
//       mm then had d_stop within 0.05 mm of 10 (the box already at the margin depth after its landing or slide).
//     tilt (my unverified reading in #351): the box tilts while it slides and settles flat after the stop: predicts a
//       tilt at the stop of order (settle / 0.15 m) rad, about 1.5°, falling to 0 as the centre moves.
//   My guess: margin, and the dt 1/30 cells of the mesh and heightfield are deeper at the stop than the box floor's.
//
// gap (item 1, added 2026-12-05 after settle's first run, where every flush-placed cell settled 3.77-4.57 mm and none
//   showed #354's 0.05 mm at dt 1/30): #354 placed its bodies 1 mm above the floor (tests-gpu/release-sliding-anchors-
//   geometry place: at(0.151)), #351 and settle flush. The same World cells with the box 1 mm above the floor's top.
//   Prediction (margin, stated before this run): the 1 mm fall lands the box deeper than a flush placement does, more
//   at dt 1/30 (a step's fall g·dt² is 10.9 mm) than at 1/60 (2.7 mm): at 1/30 the stop depth within 0.1 mm of 10 mm
//   and a settle under 0.1 mm (#354: 0.05); at 1/60 a stop depth of 6.3-6.7 mm and a settle of 3.1-3.5 mm, (10 − d_stop)
//   × 0.951 within 0.25 mm in every cell.
//
// heavy (item 2): the compounds page's L (examples/compounds-scene.ts KINDS.lBlock) at density 500, μ 0.6, on a floor of
//   μ 0.5, dt 1/60, 10 iterations, placed 1 mm above it, rested 60 steps, pushed 2 m/s along +x with its history kept,
//   moves 2.70 mm along the push after its stop (the first velocity along +x ≤ 0) on all three floors, with fresh
//   contacts (#354). Scenes: World on the flat heightfield (as #354) and on a flat box floor; the CPU reference on a
//   box floor with the same compound (World's shape, mass and moments; its pose turned +90° about x for z up); and the
//   L at density 1 on the heightfield for contrast (#354: stale anchors, 8.66 mm). Readout per step from 2 before the
//   stop to 30 after, then at +45, +60, +90, +120, +200, +300: the move along +x from the stop pose, the velocity along
//   +x, the angular velocity, the angle turned since the stop, the contacts and how many lack a stick bit, and each
//   contact's |λ_t|/(μ|λ_n|) (μ = √(0.6 × 0.5)).
//   Candidates (stated before the run):
//     rock: the stop is reached while the L is pitched by the braking friction at its base, and the pitch relaxes after
//       it, carrying the centre forward or back: predicts angular velocity about z after the stop, a turn since the stop
//       of order 2.70 mm / (the centre's height, about 0.13 m) ≈ 1.2°, and most of the 2.70 mm within about 30 steps.
//     slide-on: the first velocity ≤ 0 is a sign flip in a rocking or bouncing motion, not the end of the slide:
//       predicts contacts without stick bits at the cone (ratio ≈ 1) after the stop and the velocity changing sign
//       again within a few steps.
//     creep: a slow steady slide: predicts a steady velocity through +300 with contacts at the cone.
//     margin: the L sinks toward the 10 mm margin depth at 1% a step (item 1) and its uneven footprint (the upright on
//       one end) turns that sinking into motion along +x: predicts the move along +x accumulating as 1 − 0.99^k
//       (about 26% by +30, 70% by +120, 95% by +300), with stick bits set and ratios inside the cone.
//   My guess: rock. The CPU reference: the same, if the GPU follows its rules (upstream).

import type { GpuContact } from '../src/avbd3d/gpu/solver.ts';
import { BODY_FLOATS, B_POS, B_VEL } from '../src/avbd3d/gpu/layout.ts';
import { Rigid } from '../src/avbd3d/ref/body.ts';
import { Manifold } from '../src/avbd3d/ref/manifold.ts';
import { Solver } from '../src/avbd3d/ref/solver.ts';
import { type Body, type Quat, World } from '../src/lib/index.ts';
import { device, skip } from '../tests-gpu/device.ts';

const parts = process.argv.slice(2);
const want = (p: string) => parts.length === 0 || parts.includes(p);
if (!device) {
  console.log(`skipped: ${skip}`);
  process.exit(0);
}
const gpu = device;
{
  const info = gpu.adapterInfo;
  const adapter = [info?.vendor, info?.architecture, info?.description].filter(Boolean).join(' · ') || 'unknown';
  console.log(`adapter: ${adapter}`);
  if (/swiftshader|llvmpipe|softpipe|software|cpu/i.test(adapter)) {
    console.log('STOP: a software adapter');
    process.exit(1);
  }
}

const G = 9.81, MU = 0.5, SIDE = 0.3;
type V = number[];
const dot = (a: ArrayLike<number>, b: ArrayLike<number>) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
const sub = (a: ArrayLike<number>, b: ArrayLike<number>) => [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
const mm = (x: number, d = 2) => (x * 1000).toFixed(d);
const ratio = (lam: ArrayLike<number>) => Math.hypot(lam[1], lam[2]) / (MU * Math.abs(lam[0]) || 1);

/** One sample of a resting run: the box's position and velocity, and its contacts (key, stick, |λ_t|/(μ|λ_n|)). */
type Sample = { p: V; v: V; contacts: { key: string; stick: boolean; ratio: number }[] };

/** Steps 1-600, a sample after every step. */
type Run = Sample[];

/** The readout of a run: moves from the step-60 pose every 60 steps, the along velocity at those steps, and the contact counts over steps 61-600. */
function report(name: string, run: Run, along: V, normal: V) {
  const p60 = run[59].p;
  const at = [120, 180, 240, 300, 360, 420, 480, 540, 600].map((k) => `${k}: ${mm(dot(sub(run[k - 1].p, p60), along))}/${mm(dot(sub(run[k - 1].p, p60), normal))}`);
  const vs = [61, 120, 300, 600].map((k) => `${k}: ${(dot(run[k - 1].v, along) * 1000).toFixed(3)}`);
  let changes = 0, clear = 0, worst = 0;
  for (let k = 60; k < 600; k++) {
    const a = run[k - 1].contacts.map((c) => c.key).sort().join(), b = run[k].contacts.map((c) => c.key).sort().join();
    if (a !== b) changes++;
    if (run[k].contacts.some((c) => !c.stick)) clear++;
    for (const c of run[k].contacts) worst = Math.max(worst, c.ratio);
  }
  const keys = [...new Set(run.slice(59).flatMap((s) => s.contacts.map((c) => c.key)))];
  console.log(`${name}: from step 60, along/normal (mm) ${at.join(', ')}; along velocity (mm/s) ${vs.join(', ')}; steps 61-600: contact sets changed in ${changes}, a stick bit clear in ${clear}, largest |λ_t|/(μ|λ_n|) ${worst.toFixed(3)}; keys ${keys.join(' ')} (${run[599].contacts.length} contacts at 600)`);
}

// ---- drift (item 4) ----------------------------------------------------------------------------------------------------

const TH = (20 * Math.PI) / 180;
/** The reference scene, z up: the ramp at the origin turned about y, the box `back` m down it, flush. */
function refScene(s: Solver, back: number) {
  const q = [0, -Math.sin(TH / 2), 0, Math.cos(TH / 2)];
  const along = [Math.cos(TH), 0, Math.sin(TH)], normal = [-Math.sin(TH), 0, Math.cos(TH)];
  const ramp = new Rigid(s, [30, 4, 1], 0, MU, [0, 0, 0]);
  ramp.positionAng.set(q);
  const box = new Rigid(s, [SIDE, SIDE, SIDE], 1, MU, [0, 1, 2].map((i) => -back * along[i] + (0.5 + SIDE / 2) * normal[i]));
  box.positionAng.set(q);
  return { box, along, normal };
}
function refSolver() {
  const s = new Solver();
  s.dt = 1 / 60;
  s.gravity = -G;
  s.iterations = 10;
  return s;
}

async function gpuFromRef(back: number): Promise<{ run: Run; along: V; normal: V; params: Record<string, unknown> }> {
  const { GpuSolver3D } = await import('../src/avbd3d/gpu/solver.ts');
  const s = refSolver();
  const { box, along, normal } = refScene(s, back);
  const g = new GpuSolver3D(gpu, s);
  try {
    const slot = g.gpuIndex(s.bodies.indexOf(box));
    const run: Run = [];
    for (let k = 1; k <= 600; k++) {
      g.step();
      const r = await g.readBodies();
      const cs = await g.readContactList();
      run.push({ p: [0, 1, 2].map((i) => r[slot * BODY_FLOATS + B_POS + i]), v: [0, 1, 2].map((i) => r[slot * BODY_FLOATS + B_VEL + i]), contacts: cs.filter((c: GpuContact) => c.a === slot || c.b === slot).map((c) => ({ key: c.feature.toString(16), stick: c.stick, ratio: ratio(c.lam) })) });
    }
    return { run, along, normal, params: { ...g.params } };
  } finally {
    g.destroy();
  }
}

async function world(back: number): Promise<{ run: Run; along: V; normal: V; params: Record<string, unknown> }> {
  const w = await World.create({ device: gpu, maxBodies: 8, sleep: false, dt: 1 / 60, iterations: 10, gravity: [0, -G, 0] });
  try {
    const q: Quat = [0, 0, Math.sin(TH / 2), Math.cos(TH / 2)];
    const along = [Math.cos(TH), Math.sin(TH), 0], normal = [-Math.sin(TH), Math.cos(TH), 0];
    const centre = [0, 10, 0];
    w.addBox({ size: [30, 1, 4], position: centre as [number, number, number], rotation: q, fixed: true, friction: MU });
    const box: Body = w.addBox({ size: [SIDE, SIDE, SIDE], position: centre.map((c, i) => c - back * along[i] + (0.5 + SIDE / 2) * normal[i]) as [number, number, number], rotation: q, friction: MU })!;
    const slot = (box as unknown as { index: number }).index;
    const run: Run = [];
    for (let k = 1; k <= 600; k++) {
      w.step();
      await w.read();
      const cs = await w.solver.readContactList();
      run.push({ p: [...box.position], v: [...box.velocity], contacts: cs.filter((c) => c.a === slot || c.b === slot).map((c) => ({ key: c.feature.toString(16), stick: c.stick, ratio: ratio(c.lam) })) });
    }
    return { run, along, normal, params: { ...w.solver.params } };
  } finally {
    w.destroy();
  }
}

function cpu(back: number): { run: Run; along: V; normal: V } {
  const s = refSolver();
  const { box, along, normal } = refScene(s, back);
  const run: Run = [];
  for (let k = 1; k <= 600; k++) {
    s.step();
    const ms = s.forces.filter((f): f is Manifold => f instanceof Manifold && (f.bodyA === box || f.bodyB === box));
    run.push({ p: [...box.positionLin], v: [...box.velocityLin], contacts: ms.flatMap((m) => m.contacts.map((c) => ({ key: c.feature.toString(16), stick: c.stick, ratio: ratio(c.lambda) }))) });
  }
  return { run, along, normal };
}

if (want('drift')) {
  const r0 = await gpuFromRef(0), r5 = await gpuFromRef(5), w5 = await world(5), w0 = await world(0);
  const keys = [...new Set([...Object.keys(r0.params), ...Object.keys(w5.params)])].sort();
  const differ = keys.filter((k) => JSON.stringify(r0.params[k]) !== JSON.stringify(w5.params[k]));
  console.log(`drift: parameters differing between the reference-built path and World: ${differ.map((k) => `${k} ${JSON.stringify(r0.params[k])} against ${JSON.stringify(w5.params[k])}`).join('; ') || 'none'}`);
  report('R0 GPU from the reference, ramp centre', r0.run, r0.along, r0.normal);
  report('R5 GPU from the reference, 5 m down', r5.run, r5.along, r5.normal);
  report('W5 World, 5 m down', w5.run, w5.along, w5.normal);
  report('W0 World, ramp centre', w0.run, w0.along, w0.normal);
  const c0 = cpu(0), c5 = cpu(5);
  report('C0 CPU reference, ramp centre', c0.run, c0.along, c0.normal);
  report('C5 CPU reference, 5 m down', c5.run, c5.along, c5.normal);
}

// ---- depth (item 4, after the first run) --------------------------------------------------------------------------------

if (want('depth')) {
  const at = [1, 30, 60, 120, 300, 600];
  const show = (name: string, r: { run: Run; normal: V }, flush: V) => console.log(`${name}: depth below flush (mm) at steps ${at.join(', ')}: ${at.map((k) => mm(-dot(sub(r.run[k - 1].p, flush), r.normal))).join(', ')}; predicted ${at.map((k) => (10 * (1 - 0.99 ** k)).toFixed(2)).join(', ')}`);
  const refFlush = (back: number) => [...refScene(refSolver(), back).box.positionLin];
  const worldFlush = (back: number) => {
    const along = [Math.cos(TH), Math.sin(TH), 0], normal = [-Math.sin(TH), Math.cos(TH), 0];
    return [0, 10, 0].map((c, i) => c - back * along[i] + (0.5 + SIDE / 2) * normal[i]);
  };
  show('R0 GPU from the reference, ramp centre', await gpuFromRef(0), refFlush(0));
  show('R5 GPU from the reference, 5 m down', await gpuFromRef(5), refFlush(5));
  show('W5 World, 5 m down', await world(5), worldFlush(5));
  show('W0 World, ramp centre', await world(0), worldFlush(0));
  show('C0 CPU reference, ramp centre', cpu(0), refFlush(0));
  show('C5 CPU reference, 5 m down', cpu(5), refFlush(5));
}

// ---- settle (item 1) --------------------------------------------------------------------------------------------------

type Floor = 'box floor' | 'heightfield' | 'mesh';
/** A size × size grid of `cell` triangles in the xz plane, wound to face +y (tests-gpu/release-sliding-anchors-geometry). */
function gridMesh(size: number, cell: number) {
  const n = Math.round(size / cell), positions: number[] = [], indices: number[] = [];
  for (let i = 0; i <= n; i++) for (let j = 0; j <= n; j++) positions.push(-size / 2 + j * cell, 0, -size / 2 + i * cell);
  for (let i = 0; i < n; i++) for (let j = 0; j < n; j++) {
    const a = i * (n + 1) + j, b = a + 1, c = a + n + 1, d = c + 1;
    indices.push(a, c, b, b, c, d);
  }
  return { positions, indices };
}
/** The lowest of the box's corners along axis `up`, and its tilt (rad): the angle of its local `up` axis from the world's. */
function corners(p: ArrayLike<number>, q: ArrayLike<number>, half: number, up: number) {
  const rot = (v: V) => {
    const [x, y, z, w] = [q[0], q[1], q[2], q[3]], tx = 2 * (y * v[2] - z * v[1]), ty = 2 * (z * v[0] - x * v[2]), tz = 2 * (x * v[1] - y * v[0]);
    return [v[0] + w * tx + (y * tz - z * ty), v[1] + w * ty + (z * tx - x * tz), v[2] + w * tz + (x * ty - y * tx)];
  };
  let low = Infinity;
  for (let k = 0; k < 8; k++) low = Math.min(low, p[up] + rot([(k & 1 ? 1 : -1) * half, (k & 2 ? 1 : -1) * half, (k & 4 ? 1 : -1) * half])[up]);
  const axis = [0, 0, 0];
  axis[up] = 1;
  return { low, tilt: Math.acos(Math.min(1, Math.abs(rot(axis)[up]))) };
}
type Settle = { d1: number; d60: number; dStop: number; dAfter: number; normal: number; tiltStop: number; tiltAfter: number; stop: number };
const deg = (r: number) => ((r * 180) / Math.PI).toFixed(3);
const showSettle = (name: string, r: Settle) => `${name}: depth (mm) step 1 ${mm(r.d1)}, step 60 ${mm(r.d60)}, stop (step ${r.stop}) ${mm(r.dStop)}, 300 after ${mm(r.dAfter)}; centre into the floor over those 300 ${mm(r.normal)} (margin predicts ${(0.951 * (10 - r.dStop * 1000)).toFixed(2)}); tilt ${deg(r.tiltStop)}° at the stop, ${deg(r.tiltAfter)}° after`;

async function settleWorld(floor: Floor, dt: number, iterations: number, gap = 0): Promise<Settle> {
  const w = await World.create({ device: gpu, maxBodies: 8, sleep: false, dt, iterations, gravity: [0, -G, 0] });
  try {
    let top = 0;
    if (floor === 'box floor') { w.addBox({ size: [30, 1, 4], position: [0, 10, 0], fixed: true, friction: MU }); top = 10.5; }
    else if (floor === 'heightfield') w.addHeightfield({ heights: new Float32Array(129 * 129), rows: 129, columns: 129, size: [64, 64], friction: MU });
    else w.addStaticMesh(gridMesh(32, 0.5), { friction: MU });
    const box = w.addBox({ size: [SIDE, SIDE, SIDE], position: [-5, top + SIDE / 2 + gap, 0.13], friction: MU })!;
    const depth = () => { const c = corners(box.position, box.rotation, SIDE / 2, 1); return { d: top - c.low, tilt: c.tilt }; };
    const out: Settle = { d1: 0, d60: 0, dStop: 0, dAfter: 0, normal: 0, tiltStop: 0, tiltAfter: 0, stop: 0 };
    for (let k = 1; k <= 60; k++) {
      w.step();
      if (k === 1 || k === 60) { await w.read(); if (k === 1) out.d1 = depth().d; else out.d60 = depth().d; }
    }
    const raw = box as unknown as { index: number; state: { velocity: number[] } };
    raw.state = { ...raw.state, velocity: [2, 0, 0] };
    const rigid = (w as unknown as { rigid(b: Body): Rigid }).rigid(box);
    w.solver.patchBody(raw.index, new Set(['velocity']) as never, rigid, { freshContacts: false });
    let y0 = 0;
    for (let k = 1; k <= 200 && !out.stop; k++) {
      w.step();
      await w.read();
      if (box.velocity[0] <= 0) { out.stop = k; const d = depth(); out.dStop = d.d; out.tiltStop = d.tilt; y0 = box.position[1]; }
    }
    for (let k = 1; k <= 300; k++) w.step();
    await w.read();
    const d = depth();
    out.dAfter = d.d; out.tiltAfter = d.tilt; out.normal = y0 - box.position[1];
    return out;
  } finally {
    w.destroy();
  }
}

function settleRef(dt: number, iterations: number): Settle {
  const s = refSolver();
  s.dt = dt;
  s.iterations = iterations;
  new Rigid(s, [100, 100, 1], 0, MU, [0, 0, 0]);
  const box = new Rigid(s, [SIDE, SIDE, SIDE], 1, MU, [-5, 0.13, 0.5 + SIDE / 2]);
  const depth = () => { const c = corners(box.positionLin, box.positionAng, SIDE / 2, 2); return { d: 0.5 - c.low, tilt: c.tilt }; };
  const out: Settle = { d1: 0, d60: 0, dStop: 0, dAfter: 0, normal: 0, tiltStop: 0, tiltAfter: 0, stop: 0 };
  for (let k = 1; k <= 60; k++) { s.step(); if (k === 1) out.d1 = depth().d; }
  out.d60 = depth().d;
  box.velocityLin.set([2, 0, 0]);
  let z0 = 0;
  for (let k = 1; k <= 200 && !out.stop; k++) {
    s.step();
    if (box.velocityLin[0] <= 0) { out.stop = k; const d = depth(); out.dStop = d.d; out.tiltStop = d.tilt; z0 = box.positionLin[2]; }
  }
  for (let k = 1; k <= 300; k++) s.step();
  const d = depth();
  out.dAfter = d.d; out.tiltAfter = d.tilt; out.normal = z0 - box.positionLin[2];
  return out;
}

if (want('settle')) {
  for (const [dt, it] of [[1 / 30, 10], [1 / 30, 40], [1 / 60, 10], [1 / 60, 40]]) {
    const cell = `dt 1/${Math.round(1 / dt)}, ${it} it`;
    for (const floor of ['box floor', 'heightfield', 'mesh'] as Floor[]) console.log(showSettle(`settle, World ${floor}, ${cell}`, await settleWorld(floor, dt, it)));
    console.log(showSettle(`settle, CPU reference box floor, ${cell}`, settleRef(dt, it)));
  }
}

if (want('gap')) {
  for (const [dt, it] of [[1 / 30, 10], [1 / 30, 40], [1 / 60, 10], [1 / 60, 40]]) {
    for (const floor of ['box floor', 'heightfield', 'mesh'] as Floor[]) console.log(showSettle(`gap, World ${floor} 1 mm above, dt 1/${Math.round(1 / dt)}, ${it} it`, await settleWorld(floor, dt, it, 0.001)));
  }
}

// ---- heavy (item 2) ---------------------------------------------------------------------------------------------------

/** One sample after a step: position, velocity, angular velocity, rotation, and the body's contacts. */
type LSample = { p: V; v: V; w: V; q: V; contacts: { stick: boolean; ratio: number; n: number }[] };
const qAngle = (a: V, b: V) => (2 * Math.acos(Math.min(1, Math.abs(a[0] * b[0] + a[1] * b[1] + a[2] * b[2] + a[3] * b[3]))) * 180) / Math.PI;
const MU_L = Math.sqrt(0.6 * MU);

function showL(name: string, run: LSample[], stop: number, along: V) {
  const s0 = run[stop - 1];
  const row = (k: number) => {
    const s = run[k - 1];
    const clear = s.contacts.filter((c) => !c.stick).length;
    return `  ${k - stop >= 0 ? '+' : ''}${k - stop}: along ${mm(dot(sub(s.p, s0.p), along))} mm, v ${(dot(s.v, along) * 1000).toFixed(2)} mm/s, ω (${s.w.map((x) => x.toFixed(4)).join(', ')}), turned ${qAngle(s.q, s0.q).toFixed(4)}° from the stop, contacts ${s.contacts.length} (${clear} without stick), |λ_t|/(μ|λ_n|) ${s.contacts.map((c) => c.ratio.toFixed(2)).join(' ')}`;
  };
  const ks = [...Array.from({ length: 33 }, (_, i) => stop - 2 + i), stop + 45, stop + 60, stop + 90, stop + 120, stop + 200, stop + 300].filter((k) => k >= 1 && k <= run.length);
  console.log(`${name} (stop at step ${stop} of the push):\n${ks.map(row).join('\n')}`);
}

async function heavyWorld(floor: 'heightfield' | 'box floor', density: number) {
  const w = await World.create({ device: gpu, maxBodies: 8, sleep: false, dt: 1 / 60, iterations: 10, gravity: [0, -G, 0] });
  try {
    let top = 0;
    if (floor === 'box floor') { w.addBox({ size: [30, 1, 4], position: [0, -0.5, 0], fixed: true, friction: MU }); top = 0; }
    else w.addHeightfield({ heights: new Float32Array(129 * 129), rows: 129, columns: 129, size: [64, 64], friction: MU });
    const { KINDS } = await import('../examples/compounds-scene.ts');
    const L = w.addCompound({ parts: [...KINDS.lBlock], position: [-5, top + 0.101, 0.13], density, friction: 0.6 })!;
    const slot = (L as unknown as { index: number }).index;
    const shape = { shape: L.compound!.shape, mass: (L as unknown as { compound: { mass: number; moments: V } }).compound.mass, moments: (L as unknown as { compound: { mass: number; moments: V } }).compound.moments, p: [...(L as unknown as { state: { position: V } }).state.position], q: [...(L as unknown as { state: { rotation: V } }).state.rotation] };
    for (let k = 0; k < 60; k++) w.step();
    await w.read();
    const raw = L as unknown as { index: number; state: { velocity: number[] } };
    raw.state = { ...raw.state, velocity: [2, 0, 0] };
    const rigid = (w as unknown as { rigid(b: Body): Rigid }).rigid(L);
    w.solver.patchBody(raw.index, new Set(['velocity']) as never, rigid, { freshContacts: false });
    const run: LSample[] = [];
    let stop = 0;
    for (let k = 1; k <= 400 && !(stop && k > stop + 300); k++) {
      w.step();
      await w.read();
      const cs = (await w.solver.readContactList()).filter((c) => c.a === slot || c.b === slot);
      run.push({ p: [...L.position], v: [...L.velocity], w: [...L.angularVelocity], q: [...L.rotation], contacts: cs.map((c) => ({ stick: c.stick, ratio: Math.hypot(c.lam[1], c.lam[2]) / (MU_L * Math.abs(c.lam[0]) || 1), n: c.lam[0] })) });
      if (!stop && L.velocity[0] <= 0) stop = k;
    }
    return { run, stop, shape };
  } finally {
    w.destroy();
  }
}

/** The same L in the CPU reference, z up, on a [100, 100, 1] box floor (top at z 0.5): World's pose turned +90° about x. */
async function heavyRef(shape: Awaited<ReturnType<typeof heavyWorld>>['shape']) {
  const { Compound } = await import('../src/avbd3d/ref/compound.ts');
  const s = refSolver();
  new Rigid(s, [100, 100, 1], 0, MU, [0, 0, 0]);
  const h = Math.SQRT1_2, qx = [h, 0, 0, h];
  const mul = (a: V, b: V) => [a[3] * b[0] + a[0] * b[3] + a[1] * b[2] - a[2] * b[1], a[3] * b[1] - a[0] * b[2] + a[1] * b[3] + a[2] * b[0], a[3] * b[2] + a[0] * b[1] - a[1] * b[0] + a[2] * b[3], a[3] * b[3] - a[0] * b[0] - a[1] * b[1] - a[2] * b[2]];
  const L = new Compound(s, shape.shape, shape.mass, shape.moments, 0.6, [shape.p[0], -shape.p[2], shape.p[1] + 0.5], mul(qx, shape.q));
  for (let k = 0; k < 60; k++) s.step();
  L.velocityLin.set([2, 0, 0]);
  const run: LSample[] = [];
  let stop = 0;
  for (let k = 1; k <= 400 && !(stop && k > stop + 300); k++) {
    s.step();
    const ms = s.forces.filter((f): f is Manifold => f instanceof Manifold && (f.bodyA === L || f.bodyB === L));
    run.push({ p: [...L.positionLin], v: [...L.velocityLin], w: [...L.velocityAng], q: [...L.positionAng], contacts: ms.flatMap((m) => m.contacts.map((c) => ({ stick: c.stick, ratio: Math.hypot(c.lambda[1], c.lambda[2]) / (MU_L * Math.abs(c.lambda[0]) || 1), n: c.lambda[0] }))) });
    if (!stop && L.velocityLin[0] <= 0) stop = k;
  }
  return { run, stop };
}

if (want('heavy')) {
  for (const [floor, density] of [['heightfield', 500], ['box floor', 500], ['heightfield', 1]] as const) {
    const r = await heavyWorld(floor, density);
    showL(`heavy, World ${floor}, L density ${density}`, r.run, r.stop, [1, 0, 0]);
    if (floor === 'box floor') {
      const c = await heavyRef(r.shape);
      showL(`heavy, CPU reference box floor, L density ${density}`, c.run, c.stop, [1, 0, 0]);
    }
  }
}

process.exit(0);
