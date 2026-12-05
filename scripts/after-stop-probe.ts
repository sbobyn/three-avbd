// STE-3765: four unexplained default behaviours recorded while building releaseSlidingAnchors (STE-3764; docs/FINDINGS.md
// entries of #351, #354, #355). Measurement only: no solver change, every run is the default solver. Headless Dawn on
// the M4 Max only; poses, velocities and contact records, no timings.
//
//   node --experimental-transform-types --no-warnings scripts/after-stop-probe.ts [drift] [settle] [heavy] [pile]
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

process.exit(0);
