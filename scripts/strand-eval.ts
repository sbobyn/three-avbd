// The per-strand kernel against arm A (STE-3657, docs/RODS_DESIGN.md §8.12): the hair evaluation's scene (§8.3,
// examples/hair-eval-scene.ts: the same groom, roots, head timeline, proxies, material and drawn-strand weights) run by
// the standalone Stable Cosserat Rods kernel (src/hair/) and by arm A (guide strands on World), at two settings:
// - scored: dt 1/120, 10 iterations (§8.3); the kernel runs 1 substep of 10 iterations a 1/120 s frame;
// - paper: h = 1/960 s (Hsu et al. 2025 use 1.0 ms), 8 iterations; the kernel runs 8 substeps a 1/120 s frame in one
//   dispatch, arm A steps its World at dt 1/960 with 8 iterations.
// Headless Dawn on the M4 Max only: nothing here is a claim for the M1 or the GTX 1080. Every GPU run is meant to be made
// under the GPU quiet lock (the caller takes it; see §8.12).
//
// Modes (--json <file> writes the result):
// - quality <kernel|A> <scored|paper>: one 10 s run read every 1/24 s: peak stretch, hold stretch (largest over 7–10 s),
//   settle speed (fastest vertex at 10 s), naive sag at 3 s (M4), drawn-strand drift at 10 s against 3 s (M5), sim-vertex
//   and drawn penetration (M6), layer inversions (M7), and for the kernel | |q| − 1 |.
// - stability <kernel|A> <scored|paper>: M3 as §8.4 (36,000 frames, the timeline 30 times, read every 1 s; at the paper
//   setting arm A steps 288,000 times).
// - timing <kernel|A> <scored|paper> [--strands n] [--verts 25|32|64] [--runs r]: frames (steps for A) 361–720 of the
//   timeline (3–6 s, the shake) timed in batches of 10 with onSubmittedWorkDone (M1's method), r runs from new solvers;
//   the kernel's pass also by timestamp queries (when the device has them), and the CPU time of each frame's encode and
//   submit. Kernel strands above 2,000 are the 2,000-strand groom repeated (identical strands: a cost measurement); 32 and
//   64 vertices use a plain groom of the same length (out along the normal two segments, then down).
// Options: --damped (APPROVED_DAMPING, 2 /s, on every vertex in both); --guess inertial|adaptive (the kernel's initial guess,
// default inertial; arm A's World particleGuess, default adaptive); --substeps n, --iterations n (a convergence reference:
// the setting's substeps a 1/120 s frame and iterations replaced).
//
// Run: node --experimental-transform-types --no-warnings scripts/strand-eval.ts <mode> <kernel|A> <scored|paper> [options]
import { writeFileSync } from 'node:fs';
import { loadavg } from 'node:os';
import { J_ROD_Q, JOINT_FLOATS } from '../src/avbd3d/gpu/layout.ts';
import { StrandSolver, strandBuffers, tileStrandBuffers, type StrandBuffers, type StrandCollider } from '../src/hair/strand-solver.ts';
import { World } from '../src/lib/index.ts';
import { add, APPROVED_DAMPING, type Built, buildHairEval, CONTACT, dot, EI, GA, HEAD, headRotation, L, MASS, NECK, norm, normalAt, PIVOT, R, rootAt, rotate, round, SAMPLES, scale, scoredSpec, SEGMENTS, SHOULDER, sub, type V3, V, VERTS } from '../examples/hair-eval-scene.ts';
import { device, skip } from '../tests-gpu/device.ts';

if (!device) {
  console.log(`skipped: ${skip}`);
  process.exit(0);
}
const gpu: GPUDevice = device;
// Any validation error fails the run (tests-gpu/device.ts only collects uncaptured errors for the tests)
gpu.pushErrorScope('validation');
const args = process.argv.slice(2);
const take = (flag: string) => { const at = args.indexOf(flag); return at >= 0 ? args.splice(at, 2)[1] : undefined; };
const flag = (name: string) => { const at = args.indexOf(name); if (at >= 0) args.splice(at, 1); return at >= 0; };
const jsonPath = take('--json') ?? null;
const strandsArg = Number(take('--strands') ?? 2000);
const vertsArg = Number(take('--verts') ?? VERTS);
const runs = Number(take('--runs') ?? 5);
const damping = flag('--damped') ? APPROVED_DAMPING : 0;
// A convergence reference (kernel and arm A alike): --substeps n and --iterations n override the setting's
const subArg = take('--substeps'), itArg = take('--iterations');
// The initial guess: the kernel's StrandSolverOptions.initialGuess, 'inertial' (default) or 'adaptive' (VBD's, as
// AVBD's warm start); arm A's World particleGuess (2026-12-11, §8.13), 'adaptive' (default, the library's) or 'inertial'
const guessArg = take('--guess') as 'inertial' | 'adaptive' | undefined;
const [mode, solver, setting] = args as ['quality' | 'stability' | 'timing', 'kernel' | 'A', 'scored' | 'paper'];
const guess = guessArg ?? (solver === 'A' ? 'adaptive' : 'inertial');
if (!['quality', 'stability', 'timing'].includes(mode) || !['kernel', 'A'].includes(solver) || !['scored', 'paper'].includes(setting)) throw new Error('usage: strand-eval.ts <quality|stability|timing> <kernel|A> <scored|paper>');

const FRAME = 1 / 120;
/** Substeps a 1/120 s frame and iterations (the kernel); arm A steps at FRAME / substeps with the same iterations. */
const SET = setting === 'scored' ? { substeps: 1, iterations: 10 } : { substeps: 8, iterations: 8 };
if (subArg) SET.substeps = Number(subArg);
if (itArg) SET.iterations = Number(itArg);
const H = FRAME / SET.substeps;
const percentile = (xs: number[], p: number) => { if (!xs.length) return 0; const s = [...xs].sort((a, b) => a - b); return s[Math.min(s.length - 1, Math.floor(p * s.length))]; };
const result: Record<string, unknown> = { mode, solver, setting, ...SET, ...(solver === 'kernel' || guess === 'inertial' ? { initialGuess: guess } : {}), h: round(H, 6), damping, date: new Date().toISOString().slice(0, 10), adapter: gpu.adapterInfo?.description ?? 'unknown', loadBefore: loadavg().map((l) => round(l, 3)) };

// ---- the scene's arm A (its groom, weights and pairs serve the kernel too) ----
const spec = { ...scoredSpec('A', 'small'), damping };
const buildA = () => buildHairEval((options) => World.create({ device: gpu, ...options, dt: H, iterations: SET.iterations, ...(solver === 'A' && guess === 'inertial' ? { particleGuess: 'inertial' as const } : {}) }), spec);
const COLLIDERS: StrandCollider[] = [
  { a: sub(HEAD, PIVOT), b: sub(HEAD, PIVOT), radius: R, attached: true },
  { a: sub(NECK.a, PIVOT), b: sub(NECK.b, PIVOT), radius: NECK.r, attached: true },
  { a: SHOULDER.a, b: SHOULDER.b, radius: SHOULDER.r, attached: false },
];
const kernelOptions = { device: gpu, frameDt: FRAME, ...SET, damping, initialGuess: guess, contactRadius: CONTACT, friction: 0.5, colliders: COLLIDERS };
/** Arm A's per-guide material and mass at the small size (§8.3, every scale 1): n = V / 2,000 drawn hairs a guide. */
const nGuide = V / 2000;
const groomOf = (b: Built) => ({ verts: VERTS, positions: b.set.positions.slice(), masses: new Float32Array(b.curves * VERTS).fill((MASS * (nGuide / V)) / SEGMENTS), stretchShear: nGuide * GA * spec.tune.shear, bendTwist: nGuide * EI * spec.tune.bend, head: { position: PIVOT, rotation: [0, 0, 0, 1] as [number, number, number, number] } });

/** A plain groom of `verts` vertices a strand over length L (timing at 32 and 64 vertices only). */
function plainBuffers(strands: number, verts: number): StrandBuffers {
  const positions = new Float32Array(strands * verts * 3), seg = L / (verts - 1);
  for (let s = 0; s < strands; s++) {
    const [theta, psi] = rootAt(s, strands), n = normalAt(theta, psi);
    let p = add(HEAD, scale(n, R));
    for (let k = 0; k < verts; k++) { positions.set(p, 3 * (s * verts + k)); p = add(p, scale(k < 2 ? n : [0, -1, 0], seg)); }
  }
  return strandBuffers({ verts, positions, masses: new Float32Array(strands * verts).fill((MASS * (nGuide / V)) / SEGMENTS), stretchShear: nGuide * GA, bendTwist: nGuide * EI, head: { position: PIVOT, rotation: [0, 0, 0, 1] } });
}

/** One side of the comparison, stepped a frame (1/120 s) at a time, read as arm A's flat layout. */
interface Runner { frame(f: number): void; read(): Promise<{ x: Float32Array; v: Float32Array; q: number[]; qerr: number }>; destroy(): void }
async function runner(): Promise<{ run: Runner; built: Built }> {
  const built = await buildA();
  if (solver === 'A') {
    return {
      built,
      run: {
        frame(f) { for (let s = 1; s <= SET.substeps; s++) { built.target.set({ position: PIVOT, rotation: headRotation(((f - 1) * SET.substeps + s) * H) }); built.world.step(); } },
        async read() {
          await built.world.read();
          if (built.world.error) throw built.world.error;
          const joints = await built.world.solver.readJoints();
          let qerr = 0;
          // Slots are placed at the first step, so they are asked for here
          for (const slot of built.rodSlots()) { const o = slot * JOINT_FLOATS + J_ROD_Q; qerr = Math.max(qerr, Math.abs(Math.hypot(joints[o], joints[o + 1], joints[o + 2], joints[o + 3]) - 1)); }
          return { x: built.set.positions.slice(), v: built.set.velocities.slice(), q: Array.from(built.head.rotation), qerr };
        },
        destroy() { built.world.destroy(); },
      },
    };
  }
  const g = groomOf(built);
  const s = new StrandSolver({ ...kernelOptions, timestamps: false }, g);
  let lastQ = [0, 0, 0, 1];
  return {
    built,
    run: {
      frame(f) { const rot = headRotation(f * FRAME); lastQ = rot; s.step({ position: PIVOT, rotation: rot }); },
      async read() {
        const { pos, vel, quat } = await s.read();
        const n = pos.length / 4, x = new Float32Array(3 * n), v = new Float32Array(3 * n);
        for (let i = 0; i < n; i++) { x.set(pos.subarray(4 * i, 4 * i + 3), 3 * i); v.set(vel.subarray(4 * i, 4 * i + 3), 3 * i); }
        let qerr = 0;
        for (let i = 0; i < n; i++) if ((i + 1) % VERTS) qerr = Math.max(qerr, Math.abs(Math.hypot(quat[4 * i], quat[4 * i + 1], quat[4 * i + 2], quat[4 * i + 3]) - 1));
        return { x, v, q: lastQ, qerr };
      },
      destroy() { s.destroy(); },
    },
  };
}

/** Depth of p inside the proxies (radii plus `margin`) at head rotation q (as scripts/hair-eval.ts). */
function depth(p: ArrayLike<number>, q: ArrayLike<number>, margin: number): number {
  const head = add(PIVOT, rotate(q, sub(HEAD, PIVOT)));
  const seg = (a: V3, b: V3) => { const ab = sub(b, a); const t = Math.max(0, Math.min(1, dot(sub(p, a), ab) / dot(ab, ab))); return norm(sub(p, add(a, scale(ab, t)))); };
  const na = add(PIVOT, rotate(q, sub(NECK.a, PIVOT))), nb = add(PIVOT, rotate(q, sub(NECK.b, PIVOT)));
  return Math.max(0, R + margin - norm(sub(p, head)), NECK.r + margin - seg(na, nb), SHOULDER.r + margin - seg(SHOULDER.a, SHOULDER.b));
}
function stretchOf(b: Built, x: Float32Array, rest: number[]): number {
  let worst = 0;
  for (let c = 0, m = 0; c < b.curves; c++) for (let k = 0; k < SEGMENTS; k++, m++) { const o = 3 * (c * VERTS + k); worst = Math.max(worst, norm(sub(x.subarray(o + 3, o + 6), x.subarray(o, o + 3))) / rest[m] - 1); }
  return worst;
}
function fastest(v: Float32Array): number { let f = 0; for (let i = 0; i < v.length; i += 3) f = Math.max(f, Math.hypot(v[i], v[i + 1], v[i + 2])); return f; }
/** The speeds at a reading: fastest, which vertex along its strand, its velocity, and the RMS over non-root vertices. */
function speeds(v: Float32Array) {
  let f = 0, at = 0, sum = 0, n = 0;
  for (let i = 0; i < v.length / 3; i++) { if (i % VERTS === 0) continue; const s = Math.hypot(v[3 * i], v[3 * i + 1], v[3 * i + 2]); sum += s * s; n++; if (s > f) { f = s; at = i; } }
  return { fastestMs: round(f), fastestVertex: at % VERTS, fastestV: Array.from(v.subarray(3 * at, 3 * at + 3), (c) => round(c)), rmsMs: round(Math.sqrt(sum / n)) };
}
function inversions(b: Built, x: Float32Array, ref: Float32Array) {
  let inv = 0, n = 0;
  for (const [c, o] of b.pairs) for (let k = 1; k < VERTS; k++) {
    const a = 3 * (c * VERTS + k), d = 3 * (o * VERTS + k);
    if (dot(sub(x.subarray(a, a + 3), x.subarray(d, d + 3)), sub(ref.subarray(a, a + 3), ref.subarray(d, d + 3))) < 0) inv++;
    n++;
  }
  return inv / n;
}

if (mode === 'quality') {
  const { run, built } = await runner();
  const authored = built.set.positions.slice();
  const rest: number[] = [];
  for (let c = 0; c < built.curves; c++) for (let k = 0; k < SEGMENTS; k++) { const o = 3 * (c * VERTS + k); rest.push(norm(sub(authored.subarray(o + 3, o + 6), authored.subarray(o, o + 3)))); }
  let peak = 0, hold = 0, qerr = 0, finite = true;
  let at3: Float32Array | null = null, drawn3: Float32Array | null = null;
  const depthsSim: number[] = [], depthsDrawn: number[] = [];
  const t0 = performance.now();
  for (let f = 1; f <= 1200; f++) {
    run.frame(f);
    if (f % 5) continue;
    const { x, v, q, qerr: e } = await run.read();
    finite &&= x.every(Number.isFinite);
    qerr = Math.max(qerr, e);
    const s = stretchOf(built, x, rest);
    peak = Math.max(peak, s);
    if (f >= 7 * 120) hold = Math.max(hold, s);
    for (let i = 0; i < x.length / 3; i++) if (i % VERTS) depthsSim.push(depth(x.subarray(3 * i, 3 * i + 3), q, CONTACT));
    const d = built.draw(x, q).slice();
    for (let sIdx = 0; sIdx < SAMPLES; sIdx++) for (let k = 4; k < VERTS; k += 4) depthsDrawn.push(depth(d.subarray(3 * (sIdx * VERTS + k), 3 * (sIdx * VERTS + k) + 3), q, 0));
    if (f === 360) {
      at3 = x; drawn3 = d;
      let sum = 0, max = 0, n = 0, drop = 0;
      for (let i = 0; i < x.length / 3; i++) if (i % VERTS) { const dd = norm(sub(x.subarray(3 * i, 3 * i + 3), authored.subarray(3 * i, 3 * i + 3))); sum += dd; max = Math.max(max, dd); n++; }
      for (let c = 0; c < built.curves; c++) drop += authored[3 * (c * VERTS + SEGMENTS) + 1] - x[3 * (c * VERTS + SEGMENTS) + 1];
      result.M4_naive = { meanMm: round((1000 * sum) / n), maxMm: round(1000 * max), tipDropMeanMm: round((1000 * drop) / built.curves) };
    }
    if (f === 600) result.M7_inversions5s = round(inversions(built, x, at3!));
    if (f === 1200) {
      result.M7_inversions10s = round(inversions(built, x, at3!));
      let sum = 0, max = 0, cnt = 0, simSum = 0, simMax = 0, simN = 0;
      for (let sIdx = 0; sIdx < SAMPLES; sIdx++) for (let k = 4; k < VERTS; k += 4) { const o = 3 * (sIdx * VERTS + k); const dd = Math.hypot(d[o] - drawn3![o], d[o + 1] - drawn3![o + 1], d[o + 2] - drawn3![o + 2]); sum += dd * dd; max = Math.max(max, dd); cnt++; }
      for (let i = 0; i < x.length / 3; i++) if (i % VERTS) { const dd = norm(sub(x.subarray(3 * i, 3 * i + 3), at3!.subarray(3 * i, 3 * i + 3))); simSum += dd * dd; simMax = Math.max(simMax, dd); simN++; }
      result.M5 = { drawnRmsMm: round(1000 * Math.sqrt(sum / cnt)), drawnMaxMm: round(1000 * max), drawnRmsPctL: round((100 * Math.sqrt(sum / cnt)) / L), simRmsMm: round(1000 * Math.sqrt(simSum / simN)), simMaxMm: round(1000 * simMax) };
      result.settleEndMs = round(fastest(v));
      result.speedsEnd = speeds(v);
    }
  }
  result.stretch = { peakPct: round(100 * peak), holdPct: round(100 * hold) };
  result.M6 = { simP99Mm: round(1000 * percentile(depthsSim, 0.99)), simMaxMm: round(1000 * depthsSim.reduce((a, b) => Math.max(a, b), 0)), drawnP99Mm: round(1000 * percentile(depthsDrawn, 0.99)), drawnMaxMm: round(1000 * depthsDrawn.reduce((a, b) => Math.max(a, b), 0)) };
  Object.assign(result, { finite, qNormErr: round(qerr), wallS: round((performance.now() - t0) / 1000) });
  run.destroy();
}

if (mode === 'stability') {
  const { run, built } = await runner();
  const x0 = built.set.positions.slice();
  const rest: number[] = [];
  for (let c = 0; c < built.curves; c++) for (let k = 0; k < SEGMENTS; k++) { const o = 3 * (c * VERTS + k); rest.push(norm(sub(x0.subarray(o + 3, o + 6), x0.subarray(o, o + 3)))); }
  let finite = true, farthest = 0, stretch = 0, qerr = 0;
  let lastV: Float32Array = new Float32Array(0);
  for (let sec = 1; sec <= 300; sec++) {
    for (let f = (sec - 1) * 120 + 1; f <= sec * 120; f++) run.frame(f);
    const { x, v, q, qerr: e } = await run.read();
    const head = add(PIVOT, rotate(q, sub(HEAD, PIVOT)));
    finite &&= x.every(Number.isFinite);
    for (let i = 0; i < x.length / 3; i++) farthest = Math.max(farthest, norm(sub(x.subarray(3 * i, 3 * i + 3), head)));
    stretch = Math.max(stretch, stretchOf(built, x, rest));
    qerr = Math.max(qerr, e);
    lastV = v;
    if (!finite) break;
  }
  const end = fastest(lastV);
  result.M3 = { pass: finite && farthest <= 1 && stretch <= 0.02 && qerr <= 1e-4 && end < 0.05, finite, farthestM: round(farthest), stretchPct: round(100 * stretch), qNormErr: round(qerr), fastestEndMs: round(end) };
  run.destroy();
}

if (mode === 'timing') {
  const samples: number[] = [], gpuFrames: number[] = [], encode: number[] = [], runMedians: number[] = [];
  let strands = 0, gpuBytes = 0, timestamped = false;
  for (let r = 0; r < runs; r++) {
    let step: (f: number) => void, done: () => void, times: () => Promise<number[]> = async () => [];
    if (solver === 'A') {
      if (strandsArg !== 2000 || vertsArg !== VERTS) throw new Error('timing A: the scene\'s 2,000 guides of 25 vertices only');
      const { run, built } = await runner();
      strands = built.curves;
      step = (f) => run.frame(f);
      done = () => run.destroy();
    } else {
      let buffers: StrandBuffers;
      if (vertsArg === VERTS) {
        const built = await buildA();
        buffers = strandBuffers(groomOf(built));
        built.world.destroy();
        if (strandsArg !== 2000) buffers = tileStrandBuffers(buffers, VERTS, strandsArg);
      } else buffers = plainBuffers(strandsArg, vertsArg);
      const s = new StrandSolver(kernelOptions, { verts: vertsArg, buffers, head: { position: PIVOT, rotation: [0, 0, 0, 1] } });
      strands = s.strands; gpuBytes = s.gpuBytes; timestamped = s.timestamped;
      step = (f) => s.step({ position: PIVOT, rotation: headRotation(f * FRAME) });
      times = () => s.gpuTimes();
      done = () => s.destroy();
    }
    for (let f = 1; f <= 360; f++) { step(f); if (f % 10 === 0) await gpu.queue.onSubmittedWorkDone(); }
    await gpu.queue.onSubmittedWorkDone();
    await times();
    const mine: number[] = [];
    for (let f = 361; f <= 720; f += 10) {
      const t0 = performance.now();
      for (let k = 0; k < 10; k++) { const e0 = performance.now(); step(f + k); encode.push(performance.now() - e0); }
      await gpu.queue.onSubmittedWorkDone();
      mine.push((performance.now() - t0) / 10);
    }
    gpuFrames.push(...(await times()));
    samples.push(...mine);
    runMedians.push(round(percentile(mine, 0.5)));
    done();
  }
  const frameMs = percentile(samples, 0.5);
  const vertexSubsteps = strands * vertsArg * SET.substeps;
  result.timing = {
    strands, verts: vertsArg, runs,
    wallMsPerFrame: { median: round(frameMs), p95: round(percentile(samples, 0.95)), runMedians },
    wallMsPerSimSecond: round(frameMs * 120),
    gpuMsPerFrame: timestamped && gpuFrames.length ? { median: round(percentile(gpuFrames, 0.5)), p95: round(percentile(gpuFrames, 0.95)), frames: gpuFrames.length } : null,
    gpuMsPerSimSecond: timestamped && gpuFrames.length ? round(percentile(gpuFrames, 0.5) * 120) : null,
    cpuEncodeMsPerFrame: { median: round(percentile(encode, 0.5)), p95: round(percentile(encode, 0.95)) },
    vertexSubstepsPerSecond: round((vertexSubsteps / ((timestamped && gpuFrames.length ? percentile(gpuFrames, 0.5) : frameMs) / 1000))),
    vertexSubstepsPerSecondWall: round(vertexSubsteps / (frameMs / 1000)),
    gpuBytes,
  };
}

const failed = await gpu.popErrorScope();
if (failed) throw new Error(`strand-eval: GPU validation error: ${failed.message}`);
result.loadAfter = loadavg().map((l) => round(l, 3));
console.log(JSON.stringify(result));
if (jsonPath) writeFileSync(jsonPath, JSON.stringify(result, null, 2) + '\n');
process.exit(0);
