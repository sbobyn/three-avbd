// Hair evaluation (STE-3657, docs/RODS_DESIGN.md §8): the shared head-shake scene (§8.3), built for arm A (guide
// strands) or arm B (a hair mesh's columns, as read from Yuksel and Youksell 2026 and Wu and Yuksel 2016; a
// measurement script only, §8.7: the hair-mesh method carries a patent notice the owner rules on), and the metrics
// of §8.4 read from readbacks. Headless Dawn, M4 Max only: nothing here is a claim for the M1 or the GTX 1080.
//
// Modes (each writes its JSON with --json):
// - quality: one 10 s run: M4 (naive sag, and the settled-start creep from a second World), M5, M6, M7.
// - stability: M3, 36,000 steps (the timeline 30 times), read every 1 s.
// - timing: M1, 5 runs from new Worlds, steps 360–719 in samples of 10, under the GPU quiet lock with no other node
//   GPU process running (waits for both); also M2 (bytes of every live GPU buffer after the first step).
// - memory: M2 alone (one World, one step; no timing, so no lock).
//
// The scene itself (§8.3, the arms' builders, the timeline) is examples/hair-eval-scene.ts, shared with the viewer page
// examples/hair-eval.html, so the page shows what this script measures.
//
// Diagnostics used once (2026-12-08), not metrics: DEBUG=1 prints the deepest vertex every 0.5 s of a quality run,
// NO_RODS=1 builds the strands without rod elements, GUIDES=n overrides arm A's guide count.
//
// Run: node --experimental-transform-types --no-warnings scripts/hair-eval.ts <A|B|H> <small|large> <quality|stability|timing|memory>
//        [--bend s] [--shear s] [--lateral s] [--volume s] [--rest-start rigid|default] [--margin fraction|default] [--damped | --damping rate] [--json <file>]
import { execSync } from 'node:child_process';
import { existsSync, unlinkSync, writeFileSync } from 'node:fs';
import { loadavg, tmpdir } from 'node:os';
import { join } from 'node:path';
import { J_ROD_Q, JOINT_FLOATS } from '../src/avbd3d/gpu/layout.ts';
import { World } from '../src/lib/index.ts';
import { add, APPROVED_DAMPING, type Built, buildHairEval, CONTACT, cross, dot, HEAD, HZ, L, NECK, norm, PIVOT, R, rotate, round, SAMPLES, SEGMENTS, SHOULDER, scale, stepTo, sub, type HairEvalSpec, type V3, VERTS } from '../examples/hair-eval-scene.ts';
import { device, skip } from '../tests-gpu/device.ts';

if (!device) {
  console.log(`skipped: ${skip}`);
  process.exit(0);
}
const gpu: GPUDevice = device;
const args = process.argv.slice(2);
const take = (flag: string) => { const at = args.indexOf(flag); return at >= 0 ? args.splice(at, 2)[1] : undefined; };
const jsonPath = take('--json') ?? null;
// The rest start (World startAtRest): §8.3 left it unset. Its default holds a released soft body up (docs/FINDINGS.md
// 2026-12-06), which would hide M4's sag, so both arms run with 'rigid' (particles never started at rest) unless
// --rest-start default is given.
const restStart = (take('--rest-start') ?? 'rigid') as 'rigid' | 'default';
// The particle–body contact margin (World particleMarginFraction): §8.3 left it unset too. At the World's default a
// contact rests 1 cm deep (the method's COLLISION_MARGIN), so every resting vertex would read 10 mm against G3's 3 mm
// whatever the arm; both arms run with contacts resting at most this fraction of the 3 mm radius deep ('default': the margin).
const marginArg = take('--margin') ?? '0.25';
const margin = marginArg === 'default' ? null : Number(marginArg);
// Particle damping (ParticleOptions.damping, 1/s), the scene's damping (examples/hair-eval-scene.ts): §8.3 and the scored runs
// had none (0, still the default here, so the committed results reproduce). --damped is the approved value (APPROVED_DAMPING,
// 2 /s; approved 2026-12-10, rerun pending review); --damping <rate> any other, held equal between arms.
const damped = args.indexOf('--damped');
if (damped >= 0) args.splice(damped, 1);
const dampingArg = take('--damping');
if (damped >= 0 && dampingArg !== undefined) throw new Error('hair-eval: give --damped or --damping <rate>, not both');
const damping = damped >= 0 ? APPROVED_DAMPING : Number(dampingArg ?? 0);
const tune = { bend: Number(take('--bend') ?? 1), shear: Number(take('--shear') ?? 1), lateral: Number(take('--lateral') ?? 1), volume: Number(take('--volume') ?? 1) };
const [arm, size, mode] = args as ['A' | 'B' | 'H', 'small' | 'large', 'quality' | 'stability' | 'timing' | 'memory'];
if (!['A', 'B', 'H'].includes(arm) || !['small', 'large'].includes(size) || !['quality', 'stability', 'timing', 'memory'].includes(mode)) throw new Error('usage: hair-eval.ts <A|B|H> <small|large> <quality|stability|timing>');

const percentile = (xs: number[], p: number) => { if (!xs.length) return 0; const s = [...xs].sort((a, b) => a - b); return s[Math.min(s.length - 1, Math.floor(p * s.length))]; };

const SPEC: HairEvalSpec = { arm, size, tune, restStart, margin, damping, ...(process.env.GUIDES ? { guides: Number(process.env.GUIDES) } : {}), ...(process.env.NO_RODS ? { rods: false } : {}) };
/** Build the arm in a new World on the test device; `start` replaces the authored groom (the settled start). */
const build = (start: Float32Array | null = null): Promise<Built> => buildHairEval((options) => World.create({ device: gpu, ...options }), SPEC, start);

/** Depth of a point inside the proxies (their radii plus `margin`), at the head's rotation q. */
function depth(p: ArrayLike<number>, q: ArrayLike<number>, margin: number): number {
  const head = add(PIVOT, rotate(q, sub(HEAD, PIVOT)));
  const seg = (a: V3, b: V3) => { const ab = sub(b, a); const t = Math.max(0, Math.min(1, dot(sub(p, a), ab) / dot(ab, ab))); return norm(sub(p, add(a, scale(ab, t)))); };
  const na = add(PIVOT, rotate(q, sub(NECK.a, PIVOT))), nb = add(PIVOT, rotate(q, sub(NECK.b, PIVOT)));
  return Math.max(0, R + margin - norm(sub(p, head)), NECK.r + margin - seg(na, nb), SHOULDER.r + margin - seg(SHOULDER.a, SHOULDER.b));
}

/** Read positions (and the head's rotation as the World holds it). */
async function snapshot(b: Built) {
  await b.world.read();
  if (b.world.error) throw b.world.error;
  return { x: b.set.positions.slice(), v: b.set.velocities.slice(), q: b.head.rotation };
}

function displacement(a: Float32Array, b: Float32Array, skipRoots = true) {
  let sum = 0, max = 0, n = 0;
  for (let i = 0; i < a.length / 3; i++) {
    if (skipRoots && i % VERTS === 0) continue;
    const d = Math.hypot(a[3 * i] - b[3 * i], a[3 * i + 1] - b[3 * i + 1], a[3 * i + 2] - b[3 * i + 2]);
    sum += d * d; max = Math.max(max, d); n++;
  }
  return { rms: Math.sqrt(sum / n), max, mean: 0 };
}
function meanDisplacement(a: Float32Array, b: Float32Array) {
  let sum = 0, max = 0, n = 0;
  for (let i = 0; i < a.length / 3; i++) {
    if (i % VERTS === 0) continue;
    const d = Math.hypot(a[3 * i] - b[3 * i], a[3 * i + 1] - b[3 * i + 1], a[3 * i + 2] - b[3 * i + 2]);
    sum += d; max = Math.max(max, d); n++;
  }
  return { mean: sum / n, max };
}

/** M7: the fraction of (pair, vertex) whose separation turned past 90° from its value in `ref`. */
function inversions(b: Built, x: Float32Array, ref: Float32Array) {
  let inv = 0, n = 0;
  for (const [c, o] of b.pairs) for (let k = 1; k < VERTS; k++) {
    const a = 3 * (c * VERTS + k), d = 3 * (o * VERTS + k);
    const now = sub(x.subarray(a, a + 3), x.subarray(d, d + 3)), then = sub(ref.subarray(a, a + 3), ref.subarray(d, d + 3));
    if (dot(now, then) < 0) inv++;
    n++;
  }
  return inv / n;
}
function invertedTets(b: Built, x: Float32Array) {
  let n = 0;
  for (let t = 0; t < b.tetList.length; t += 4) {
    const p = (m: number) => x.subarray(3 * b.tetList[t + m], 3 * b.tetList[t + m] + 3);
    if (dot(sub(p(1), p(0)), cross(sub(p(2), p(0)), sub(p(3), p(0)))) < 0) n++;
  }
  return n;
}

const result: Record<string, unknown> = { arm, size, mode, tune, restStart, margin: marginArg, damping, date: new Date().toISOString().slice(0, 10), adapter: gpu.adapterInfo?.description ?? 'unknown' };

if (mode === 'quality') {
  const b = await build();
  result.params = b.params;
  const authored = (await snapshot(b)).x;
  const depthsSim: number[] = [], depthsDrawn: number[] = [];
  let at3: Float32Array | null = null, drawn3: Float32Array | null = null;
  const m7: Record<string, number> = {};
  for (let n = 1; n <= 10 * HZ; n++) {
    stepTo(b, n);
    if (n % 5 === 0) {
      const { x, q } = await snapshot(b);
      // M6 (roots excluded: pinned on the scalp by construction)
      for (let i = 0; i < x.length / 3; i++) if (i % VERTS) depthsSim.push(depth(x.subarray(3 * i, 3 * i + 3), q, CONTACT));
      if (process.env.DEBUG && n % 60 === 0) {
        const worst = { d: 0, i: -1 };
        for (let i = 0; i < x.length / 3; i++) if (i % VERTS) { const d = depth(x.subarray(3 * i, 3 * i + 3), q, CONTACT); if (d > worst.d) { worst.d = d; worst.i = i; } }
        const p = x.subarray(3 * worst.i, 3 * worst.i + 3);
        console.log(n / HZ, 'worst', round(1000 * worst.d), 'mm at vertex', worst.i % VERTS, 'of curve', Math.floor(worst.i / VERTS), Array.from(p).map((v) => round(v)), 'head q', q.map((v) => round(v)), 'head body', b.head.position.map((v) => round(v)));
      }
      const d = b.draw(x, q);
      for (let s = 0; s < SAMPLES; s++) for (let k = 4; k < VERTS; k += 4) depthsDrawn.push(depth(d.subarray(3 * (s * VERTS + k), 3 * (s * VERTS + k) + 3), q, 0));
      if (n === 3 * HZ) {
        at3 = x;
        drawn3 = d.slice();
        const sag = meanDisplacement(x, authored);
        let drop = 0;
        for (let c = 0; c < b.curves; c++) drop += authored[3 * (c * VERTS + SEGMENTS) + 1] - x[3 * (c * VERTS + SEGMENTS) + 1];
        result.M4_naive = { meanMm: round(1000 * sag.mean), maxMm: round(1000 * sag.max), tipDropMeanMm: round((1000 * drop) / b.curves) };
      }
      if (n === 5 * HZ || n === 10 * HZ) {
        m7[`inversions${n / HZ}s`] = round(inversions(b, x, at3!));
        if (b.tets) m7[`invertedTets${n / HZ}s`] = invertedTets(b, x);
      }
      if (n === 10 * HZ) {
        const sim = displacement(x, at3!);
        let sum = 0, max = 0, cnt = 0;
        for (let s = 0; s < SAMPLES; s++) for (let k = 4; k < VERTS; k += 4) {
          const o = 3 * (s * VERTS + k);
          const dd = Math.hypot(d[o] - drawn3![o], d[o + 1] - drawn3![o + 1], d[o + 2] - drawn3![o + 2]);
          sum += dd * dd; max = Math.max(max, dd); cnt++;
        }
        result.M5 = { simRmsMm: round(1000 * sim.rms), simMaxMm: round(1000 * sim.max), drawnRmsMm: round(1000 * Math.sqrt(sum / cnt)), drawnMaxMm: round(1000 * max), drawnRmsPctL: round((100 * Math.sqrt(sum / cnt)) / L) };
      }
    }
  }
  result.M6 = { simMaxMm: round(1000 * depthsSim.reduce((a, b) => Math.max(a, b), 0)), simP99Mm: round(1000 * percentile(depthsSim, 0.99)), drawnMaxMm: round(1000 * depthsDrawn.reduce((a, b) => Math.max(a, b), 0)), drawnP99Mm: round(1000 * percentile(depthsDrawn, 0.99)) };
  result.M7 = m7;
  const counters = await b.world.solver.readCounters();
  result.counters = { overflowSteps: counters.overflowSteps, heldSteps: counters.heldSteps };
  b.world.destroy();
  // M4's settled start: the 3 s state as the start (rest shapes made there), then 3 s still
  const s = await build(at3!);
  const start = (await snapshot(s)).x;
  for (let n = 1; n <= 3 * HZ; n++) { s.target.set({ position: PIVOT, rotation: [0, 0, 0, 1] }); s.world.step(); }
  const creep = meanDisplacement((await snapshot(s)).x, start);
  result.M4_settled = { creepMeanMm: round(1000 * creep.mean), creepMaxMm: round(1000 * creep.max) };
  s.world.destroy();
}

if (mode === 'stability') {
  const b = await build();
  result.params = b.params;
  const { x: x0 } = await snapshot(b);
  const restLen: number[] = [];
  for (let c = 0; c < b.curves; c++) for (let k = 0; k < SEGMENTS; k++) { const o = 3 * (c * VERTS + k); restLen.push(norm(sub(x0.subarray(o + 3, o + 6), x0.subarray(o, o + 3)))); }
  let finite = true, farthest = 0, stretch = 0, qerr = 0;
  const stretchByK = new Array(SEGMENTS).fill(0);
  const slots = b.rodSlots();
  for (let sec = 1; sec <= 300; sec++) {
    for (let n = (sec - 1) * HZ + 1; n <= sec * HZ; n++) stepTo(b, n);
    const { x, q } = await snapshot(b);
    const head = add(PIVOT, rotate(q, sub(HEAD, PIVOT)));
    finite &&= x.every(Number.isFinite);
    for (let i = 0; i < x.length / 3; i++) farthest = Math.max(farthest, norm(sub(x.subarray(3 * i, 3 * i + 3), head)));
    for (let c = 0, m = 0; c < b.curves; c++) for (let k = 0; k < SEGMENTS; k++, m++) { const o = 3 * (c * VERTS + k); const e = norm(sub(x.subarray(o + 3, o + 6), x.subarray(o, o + 3))) / restLen[m] - 1; stretch = Math.max(stretch, e); stretchByK[k] = Math.max(stretchByK[k], e); }
    const joints = await b.world.solver.readJoints();
    for (const slot of slots) { const o = slot * JOINT_FLOATS + J_ROD_Q; qerr = Math.max(qerr, Math.abs(Math.hypot(joints[o], joints[o + 1], joints[o + 2], joints[o + 3]) - 1)); }
    if (!finite) break;
  }
  const { v } = await snapshot(b);
  let fastest = 0, fastestK = -1;
  for (let i = 0; i < v.length; i += 3) { const sp = Math.hypot(v[i], v[i + 1], v[i + 2]); if (sp > fastest) { fastest = sp; fastestK = (i / 3) % VERTS; } }
  const pass = finite && farthest <= 1 && stretch <= 0.02 && qerr <= 1e-4 && fastest < 0.05;
  result.M3 = { pass, finite, farthestM: round(farthest), stretchPct: round(100 * stretch), qNormErr: round(qerr), fastestEndMs: round(fastest), fastestVertex: fastestK, stretchPctBySegment: stretchByK.map((e) => round(100 * e, 3)) };
  b.world.destroy();
}

if (mode === 'memory') {
  let live = 0;
  const sizes = new WeakMap<GPUBuffer, number>();
  const create = gpu.createBuffer.bind(gpu);
  gpu.createBuffer = (descriptor: GPUBufferDescriptor) => {
    const buffer = create(descriptor);
    sizes.set(buffer, descriptor.size);
    live += descriptor.size;
    const destroy = buffer.destroy.bind(buffer);
    buffer.destroy = () => { if (sizes.has(buffer)) { live -= sizes.get(buffer)!; sizes.delete(buffer); } destroy(); };
    return buffer;
  };
  const b = await build();
  result.params = b.params;
  stepTo(b, 1);
  await gpu.queue.onSubmittedWorkDone();
  result.M2 = { gpuBytes: live, drawBytes: b.drawBytes, totalBytes: live + b.drawBytes };
  b.world.destroy();
}

if (mode === 'timing') {
  // The GPU quiet lock (shared by workers on this machine) and no other node GPU process
  const LOCK = join(tmpdir(), 'three-avbd-gpu-quiet.lock');
  const others = () => execSync('ps -axo pid=,command=').toString().split('\n').filter((l) => /\bnode\b/.test(l) && /(tests-gpu|scripts\/|vitest|playwright)/.test(l) && !l.trim().startsWith(String(process.pid))).length;
  const sleep = (ms: number) => new Promise((r) => setTimeout(r, ms));
  for (;;) {
    while (existsSync(LOCK) || others() > 0) await sleep(5000);
    try {
      writeFileSync(LOCK, `STE-3657 hair-eval ${arm} ${size} timing, pid ${process.pid}, taken ${new Date().toTimeString().slice(0, 8)}; about 5 minutes\n`, { flag: 'wx' });
      break;
    } catch (error) {
      if ((error as NodeJS.ErrnoException).code !== 'EEXIST') throw error;
      // Someone took it first: wait again
    }
  }
  const release = () => { try { unlinkSync(LOCK); } catch { /* gone */ } };
  process.on('exit', release);
  try {
    result.loadBefore = loadavg().map((l) => round(l, 3));
    // M2: live GPU buffer bytes (createBuffer minus destroy), after the first step
    let live = 0;
    const sizes = new WeakMap<GPUBuffer, number>();
    const create = gpu.createBuffer.bind(gpu);
    gpu.createBuffer = (descriptor: GPUBufferDescriptor) => {
      const buffer = create(descriptor);
      sizes.set(buffer, descriptor.size);
      live += descriptor.size;
      const destroy = buffer.destroy.bind(buffer);
      buffer.destroy = () => { if (sizes.has(buffer)) { live -= sizes.get(buffer)!; sizes.delete(buffer); } destroy(); };
      return buffer;
    };
    const samples: number[] = [];
    const runMedians: number[] = [];
    for (let run = 0; run < 5; run++) {
      const before = live;
      const b = await build();
      result.params = b.params;
      stepTo(b, 1);
      await gpu.queue.onSubmittedWorkDone();
      if (run === 0) result.M2 = { gpuBytes: live - before, drawBytes: b.drawBytes, totalBytes: live - before + b.drawBytes };
      for (let n = 2; n < 360; n++) { stepTo(b, n); if (n % 10 === 0) await gpu.queue.onSubmittedWorkDone(); }
      await gpu.queue.onSubmittedWorkDone();
      const mine: number[] = [];
      for (let n = 360; n < 720; n += 10) {
        const t0 = performance.now();
        for (let s = 0; s < 10; s++) stepTo(b, n + s);
        await gpu.queue.onSubmittedWorkDone();
        mine.push((performance.now() - t0) / 10);
      }
      samples.push(...mine);
      runMedians.push(round(percentile(mine, 0.5)));
      b.world.destroy();
    }
    result.M1 = { medianMs: round(percentile(samples, 0.5)), p95Ms: round(percentile(samples, 0.95)), runMedians, samples: samples.length };
    result.loadAfter = loadavg().map((l) => round(l, 3));
  } finally {
    release();
  }
}

console.log(JSON.stringify(result));
if (jsonPath) writeFileSync(jsonPath, JSON.stringify(result, null, 2) + '\n');
process.exit(0);
