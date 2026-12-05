// Particle self-collision C1's measurements on this machine (STE-3653 D3-7, docs/CLOTH_DESIGN.md §4.3,
// "D3-7 progress note"). Every scene is near the origin (STE-3701 investigates f32 precision away
// from it). Bounds and expected results were written here before any run:
//
//   crosswise  D3-7's acceptance: two 1 × 0.5 m sheets (21 × 11 at 5 cm, radius 'auto' = 2.5 cm, 0.2 kg/m²,
//              2e4 N/m edges) dropped crosswise from 0.3 and 0.45 m onto a fixed table, 8 s, at 10, 20 and
//              40 iterations, 60 Hz, contact margin 1 cm. Bound: no non-excluded pair (any two particles not
//              joined by an element, within a sheet or across) closer than r − margin − 1 mm (14 mm, the
//              design's words) at any sample (every 0.25 s); reported against the sphere-contact distance
//              2r − margin − 1 mm (39 mm) at rest too. Control: the same without selfCollision
//              interpenetrates (closest pair under 10 mm).
//   creep      resting friction creep: the crosswise pair at rest at 20 iterations, the top sheet's centroid
//              against the bottom one's from 4 to 8 s, on the flat table and on one tilted 15° (friction 0.5).
//              Recorded, not bounded (a sphere contact keeps no sticking anchor: §4.3 expects slow creep).
//   fold       one 1 m sheet (21 × 21) dropped edge-on from 2 cm onto the table, folding onto itself, 6 s, 20
//              iterations: closest non-excluded pair against the same bounds; the control without. (Added after
//              the first run, whose GPU test at 10 iterations fell to 6.2 mm: also at 10 and 40; then, since its
//              top row lands at about 4.4 m/s, 73 mm a 60 Hz step, past the option's 2 × thickness (50 mm) a
//              step, also at 120 Hz (37 mm a step) at 10, 20 and 40, with the same bound. Those runs found the
//              closest pairs were a hinge's two opposite vertices, which §4.3 excludes but the first version
//              excluded only with `bending`: fixed, and every row here is from the fixed code.)
//   pile       demo 4's case: S sheets of 32 × 32 (1 m, 3.2 cm spacing) dropped in a column onto a fixed sphere
//              and box, S = 16, 32, 64, 10 s, 20 iterations: no non-finite value, no overflow, closest
//              non-excluded pair at the end against r − margin − 1 mm, pile height recorded beside S × (2r −
//              margin), KE recorded; the largest S that holds is stated.
//   cost       step time with and without selfCollision (interleaved, src/avbd2d/gpu/timing.ts; GPU time and
//              dispatches of one step): a hanging sheet (top row pinned, 5 cm, 10 iterations; self-contacts
//              only from the broadphase's tests) and the same sheet crumpled on a floor (dropped edge-on,
//              measured from 3 s), of 2.5k, 10k and 40k particles. Expected (design §4.3, not a gate): the same
//              dispatch count; the hanging sheet within 10%; the crumpled one dearer by its contacts.
//
// Wall times are tracking numbers on the M4 Max only (nothing here is a claim for an M1 or a GTX 1080),
// taken while other agents may use the GPU: the script records any bench or GPU-test process it sees.
//
// Run: node --experimental-transform-types --no-warnings scripts/cloth-self-collision.ts [crosswise,creep,fold,pile,cost] [--json <file>]
import { execSync } from 'node:child_process';
import { writeFileSync } from 'node:fs';
import * as THREE from 'three/webgpu';
import { compare } from '../src/avbd2d/gpu/timing.ts';
import { type StepProfile } from '../src/avbd3d/gpu/solver.ts';
import { dispatchCounter } from '../src/avbd3d/dispatch-count.ts';
import { type Cloth } from '../src/lib/cloth.ts';
import { World } from '../src/lib/world.ts';
import { device, skip } from '../tests-gpu/device.ts';
import { assertFewHeld } from './held-guard.ts';

if (!device) {
  console.log(`skipped: ${skip}`);
  process.exit(0);
}
const gpu: GPUDevice = device;
const args = process.argv.slice(2);
const jsonAt = args.indexOf('--json');
const jsonPath = jsonAt >= 0 ? args.splice(jsonAt, 2)[1] : null;
const parts = (args[0] ?? 'crosswise,creep,fold,pile,cost').split(',');
const info = gpu.adapterInfo;
const adapter = [info?.vendor, info?.architecture, info?.description].filter(Boolean).join(' · ') || 'unknown';
console.log(`adapter: ${adapter}`);

/** Other GPU work on the machine (benches, GPU tests), as pgrep sees it; file names only. */
function otherGpuWork(): string[] {
  try {
    return execSync('pgrep -fl "bench3d|bench2d|gpu.test|dispatch-isolation|direct-primal-bench|cloth-|scaling|sleep-"', { encoding: 'utf8' })
      .split('\n').filter((l) => l && !l.startsWith(`${process.pid} `) && /^\d+ \S*node /.test(l))
      .map((l) => l.replace(/\S*\/(\S+)/g, '$1').slice(0, 160));
  } catch {
    return [];
  }
}
const seen = new Set<string>();
const note = () => otherGpuWork().forEach((l) => seen.add(l));
const out: Record<string, unknown> = { script: 'scripts/cloth-self-collision.ts', started: new Date().toISOString(), adapter };
const MARGIN = 0.01; // GpuParams3D.contactMargin's default, which these Worlds keep

/** Mean ½|v|² over the cloths' particles (J/kg for equal masses). */
function specificKE(cloths: Cloth[]): number {
  let s = 0;
  let n = 0;
  for (const c of cloths) {
    const v = c.set.velocities;
    for (let k = 0; k < v.length; k += 3) s += 0.5 * (v[k] ** 2 + v[k + 1] ** 2 + v[k + 2] ** 2);
    n += v.length / 3;
  }
  return s / n;
}

/**
 * The closest pair of particles over the cloths that no element joins (edges, and the two vertices
 * opposite each interior edge: §4.3's "bending pairs", excluded whether or not the cloth bends), by a hash grid of cell `reach`; pairs farther than `reach` are
 * not looked at (Infinity if none is within it). Also how many are closer than `below`.
 */
function closest(cloths: Cloth[], reach: number, below: number): { min: number; under: number; finite: boolean } {
  const pos: number[] = [];
  const base: number[] = [];
  const joined = new Set<number>();
  let total = 0;
  for (const c of cloths) base.push(total), (total += c.set.count);
  const key = (i: number, j: number) => Math.min(i, j) * total + Math.max(i, j);
  cloths.forEach((c, k) => {
    const t = c.topology;
    for (let e = 0; e < t.edges.length; e += 2) joined.add(key(base[k] + t.edges[e], base[k] + t.edges[e + 1]));
    for (let e = 0; e < t.bendPairs.length; e += 2) joined.add(key(base[k] + t.bendPairs[e], base[k] + t.bendPairs[e + 1]));
    pos.push(...c.set.positions);
  });
  let finite = true;
  const grid = new Map<string, number[]>();
  const cell = (i: number) => [Math.floor(pos[3 * i] / reach), Math.floor(pos[3 * i + 1] / reach), Math.floor(pos[3 * i + 2] / reach)];
  for (let i = 0; i < total; i++) {
    if (![pos[3 * i], pos[3 * i + 1], pos[3 * i + 2]].every(Number.isFinite)) {
      finite = false;
      continue;
    }
    const k = cell(i).join(',');
    const list = grid.get(k);
    if (list) list.push(i);
    else grid.set(k, [i]);
  }
  let min = Infinity;
  let under = 0;
  for (let i = 0; i < total; i++) {
    if (![pos[3 * i], pos[3 * i + 1], pos[3 * i + 2]].every(Number.isFinite)) continue;
    const [x, y, z] = cell(i);
    for (let dx = -1; dx <= 1; dx++) for (let dy = -1; dy <= 1; dy++) for (let dz = -1; dz <= 1; dz++) {
      for (const j of grid.get(`${x + dx},${y + dy},${z + dz}`) ?? []) {
        if (j <= i || joined.has(key(i, j))) continue;
        const d = Math.hypot(pos[3 * i] - pos[3 * j], pos[3 * i + 1] - pos[3 * j + 1], pos[3 * i + 2] - pos[3 * j + 2]);
        if (d < min) min = d;
        if (d < below) under++;
      }
    }
  }
  return { min, under, finite };
}

/** A PlaneGeometry (x–y) laid flat (into x–z), turned about the vertical by `turn`, at height h. */
const flat = (h: number, turn = 0, x = 0, z = 0) =>
  new THREE.Matrix4().makeTranslation(x, h, z).multiply(new THREE.Matrix4().makeRotationY(turn)).multiply(new THREE.Matrix4().makeRotationX(-Math.PI / 2));

const centroid = (c: Cloth) => {
  const p = c.set.positions;
  const m = [0, 0, 0];
  for (let i = 0; i < p.length; i += 3) for (let k = 0; k < 3; k++) m[k] += p[i + k];
  return m.map((v) => v / (p.length / 3));
};

// ---------------------------------------------------------------- crosswise and creep

async function crosswise(iterations: number, self: boolean, tilt = 0, seconds = 8) {
  const world = await World.create({ device: gpu, maxBodies: 8, maxParticles: 2 * 231, dt: 1 / 60, iterations });
  const tilted = new THREE.Quaternion().setFromAxisAngle(new THREE.Vector3(0, 0, 1), tilt);
  world.addBox({ size: [3, 0.2, 3], position: [0, -0.1, 0], rotation: [tilted.x, tilted.y, tilted.z, tilted.w], fixed: true, friction: 0.5 });
  const turn = new THREE.Matrix4().makeRotationZ(tilt);
  const sheets = [0.3, 0.45].map((h, k) => world.addCloth(new THREE.PlaneGeometry(1, 0.5, 20, 10), { matrix: turn.clone().multiply(flat(h, (k * Math.PI) / 2)), density: 0.2, friction: 0.5, selfCollision: self })!);
  const r = sheets[0].set.radius;
  const samples: { t: number; min: number; under: number }[] = [];
  const drift: number[][] = [];
  let finite = true;
  for (let f = 1; f <= seconds * 60; f++) {
    world.update(1 / 60);
    if (f % 15) continue;
    await world.read();
    const c = closest(sheets, 2 * r, r - MARGIN - 1e-3);
    finite &&= c.finite;
    samples.push({ t: f / 60, min: c.min, under: c.under });
    if (f === 240 || f === seconds * 60) {
      const [a, b] = sheets.map(centroid);
      drift.push([b[0] - a[0], b[1] - a[1], b[2] - a[2]]);
    }
  }
  const counters = await world.solver.readCounters();
  const ke = specificKE(sheets);
  world.destroy();
  return { r, samples, drift, finite, ke, overflow: counters.overflow, contacts: counters.contacts };
}

if (parts.includes('crosswise')) {
  const rows = [];
  for (const iterations of [10, 20, 40]) {
    for (const self of [true, false]) {
      if (!self && iterations !== 20) continue;
      note();
      const run = await crosswise(iterations, self);
      const worst = Math.min(...run.samples.map((s) => s.min));
      const end = run.samples[run.samples.length - 1].min;
      const rest = Math.min(...run.samples.filter((s) => s.t >= 6).map((s) => s.min));
      const under = run.samples.reduce((n, s) => n + s.under, 0);
      rows.push({ iterations, self, r: run.r, worstMin: worst, restMin: rest, endMin: end, samplesUnderBound: under, ke: run.ke, finite: run.finite, overflow: run.overflow, contacts: run.contacts, minEvery025s: run.samples.map((s) => s.min) });
      const bound = run.r - MARGIN - 1e-3;
      const sphere = 2 * run.r - MARGIN - 1e-3;
      console.log(`crosswise it ${String(iterations).padStart(2)} ${self ? 'self   ' : 'control'} closest non-excluded pair: worst ${(1e3 * worst).toFixed(1)} mm (bound ${(1e3 * bound).toFixed(0)} mm: ${worst >= bound ? 'held' : 'MISSED'}), at rest (6–8 s) ${(1e3 * rest).toFixed(1)} mm (sphere contact ${(1e3 * sphere).toFixed(0)} mm: ${rest >= sphere ? 'held' : 'below'}); ${run.contacts} contacts, KE ${run.ke.toExponential(1)} J/kg${run.finite ? '' : ' NON-FINITE'}${run.overflow ? ` overflow ${run.overflow}` : ''}`);
    }
  }
  out.crosswise = rows;
}

if (parts.includes('creep')) {
  const rows = [];
  for (const tilt of [0, (15 * Math.PI) / 180]) {
    note();
    const run = await crosswise(20, true, tilt);
    const [a, b] = run.drift;
    const moved = Math.hypot(b[0] - a[0], b[1] - a[1], b[2] - a[2]);
    rows.push({ tiltDeg: Math.round((tilt * 180) / Math.PI), topAgainstBottom4s: a, topAgainstBottom8s: b, relativeDrift: moved, ke: run.ke, finite: run.finite });
    console.log(`creep tilt ${Math.round((tilt * 180) / Math.PI).toString().padStart(2)}°: top sheet against bottom moved ${(1e3 * moved).toFixed(3)} mm from 4 to 8 s (${(1e3 * moved / 4).toFixed(3)} mm/s), KE ${run.ke.toExponential(1)} J/kg${run.finite ? '' : ' NON-FINITE'}`);
  }
  out.creep = rows;
}

// ---------------------------------------------------------------- fold

if (parts.includes('fold')) {
  const rows = [];
  for (const [self, iterations, hz] of [[true, 10, 60], [true, 20, 60], [true, 40, 60], [false, 20, 60], [true, 10, 120], [true, 20, 120], [true, 40, 120], [false, 10, 120]] as const) {
    note();
    const world = await World.create({ device: gpu, maxBodies: 4, maxParticles: 441, dt: 1 / hz, iterations });
    world.addBox({ size: [3, 0.2, 3], position: [0, -0.1, 0], fixed: true, friction: 0.5 });
    // Edge-on: the sheet stands in the x–y plane, its lowest row 2 cm up, tipped 5° so it falls one way
    const m = new THREE.Matrix4().makeTranslation(0, 0.52, 0).multiply(new THREE.Matrix4().makeRotationX((5 * Math.PI) / 180));
    const sheet = world.addCloth(new THREE.PlaneGeometry(1, 1, 20, 20), { matrix: m, density: 0.2, friction: 0.5, selfCollision: self })!;
    const r = sheet.set.radius;
    let worst = Infinity;
    let finite = true;
    let last = { min: Infinity, under: 0, finite: true };
    for (let f = 1; f <= 360; f++) {
      world.update(1 / 60);
      if (f % 15) continue;
      await world.read();
      last = closest([sheet], 2 * r, r - MARGIN - 1e-3);
      worst = Math.min(worst, last.min);
      finite &&= last.finite;
    }
    let top = -Infinity;
    for (let i = 1; i < sheet.set.positions.length; i += 3) top = Math.max(top, sheet.set.positions[i]);
    const counters = await world.solver.readCounters();
    const ke = specificKE([sheet]);
    world.destroy();
    rows.push({ self, iterations, hz, r, worstMin: worst, endMin: last.min, top, ke, finite, overflow: counters.overflow, contacts: counters.contacts });
    console.log(`fold ${hz} Hz it ${String(iterations).padStart(2)} ${self ? 'self   ' : 'control'} closest non-excluded pair: worst ${(1e3 * worst).toFixed(1)} mm, at 6 s ${(1e3 * last.min).toFixed(1)} mm (bound ${(1e3 * (r - MARGIN - 1e-3)).toFixed(0)} mm: ${worst >= r - MARGIN - 1e-3 ? 'held' : 'MISSED'}); top ${(1e3 * top).toFixed(0)} mm, ${counters.contacts} contacts, KE ${ke.toExponential(1)} J/kg${finite ? '' : ' NON-FINITE'}${counters.overflow ? ` overflow ${counters.overflow}` : ''}`);
  }
  out.fold = rows;
}

// ---------------------------------------------------------------- pile

if (parts.includes('pile')) {
  const rows = [];
  for (const S of [16, 32, 64]) {
    note();
    const world = await World.create({ device: gpu, maxBodies: 8, maxParticles: S * 1024, dt: 1 / 60, iterations: 20 });
    world.addBox({ size: [4, 0.2, 4], position: [0, -0.1, 0], fixed: true, friction: 0.5 });
    world.addSphere({ radius: 0.3, position: [-0.35, 0.3, 0], fixed: true, friction: 0.5 });
    world.addBox({ size: [0.5, 0.5, 0.5], position: [0.4, 0.25, 0], fixed: true, friction: 0.5 });
    const sheets: Cloth[] = [];
    for (let k = 0; k < S; k++) {
      const jitter = 0.05 * Math.sin(1.7 * k);
      sheets.push(world.addCloth(new THREE.PlaneGeometry(1, 1, 31, 31), { matrix: flat(0.75 + 0.07 * k, 0.65 * k, jitter, -jitter), density: 0.2, friction: 0.5, selfCollision: true })!);
    }
    const r = sheets[0].set.radius;
    const t0 = performance.now();
    let finite = true;
    const seconds = 10;
    for (let f = 1; f <= seconds * 60; f++) {
      world.update(1 / 60);
      if (f % 60 === 0) {
        await world.read();
        finite &&= sheets.every((c) => c.set.positions.every(Number.isFinite));
      } else if (f % 10 === 0) {
        // The counters readback (every 10 steps) lands, so contact storage grows (STE-3746, 2026-12-04: with a read
        // only every 60 frames, 852 of the three piles' 1,800 steps were held waiting for it)
        await gpu.queue.onSubmittedWorkDone();
      }
    }
    await world.read();
    const wallMs = (performance.now() - t0) / (seconds * 60);
    const c = closest(sheets, 2 * r, r - MARGIN - 1e-3);
    let top = -Infinity;
    for (const s of sheets) for (let i = 1; i < s.set.positions.length; i += 3) top = Math.max(top, s.set.positions[i]);
    const counters = await world.solver.readCounters();
    // Held steps: more than 15% fails the run (stated 2026-12-04 before this check's first run; the piles held 5.5-9.3%
    // while their storage grew, waiting every 10 steps, and 35-54% when they never waited, STE-3746)
    const heldSteps = (await assertFewHeld(world, { share: 0.15, label: `pile ${S} sheets` })).held;
    const ke = specificKE(sheets);
    world.destroy();
    const held = finite && c.finite && !counters.overflow && c.min >= r - MARGIN - 1e-3;
    rows.push({ sheets: S, particles: S * 1024, r, endMin: c.min, under: c.under, top, stacked: S * (2 * r - MARGIN), ke, finite: finite && c.finite, overflow: counters.overflow, contacts: counters.contacts, colors: counters.colors, wallMsPerStep: wallMs, heldSteps, held });
    console.log(`pile ${String(S).padStart(2)} sheets (${S * 1024} particles): closest non-excluded pair ${(1e3 * c.min).toFixed(1)} mm (${c.under} under ${(1e3 * (r - MARGIN - 1e-3)).toFixed(1)} mm), top ${(1e3 * top).toFixed(0)} mm (S × (2r − margin) ${(1e3 * S * (2 * r - MARGIN)).toFixed(0)} mm), ${counters.contacts} contacts, ${counters.colors} colours, KE ${ke.toExponential(1)} J/kg, ${wallMs.toFixed(2)} ms/step (wall, with reads), ${heldSteps} of ${seconds * 60} steps held${finite && c.finite ? '' : ' NON-FINITE'}${counters.overflow ? ` overflow ${counters.overflow}` : ''}: ${held ? 'held' : 'NOT HELD'}`);
  }
  out.pile = rows;
}

// ---------------------------------------------------------------- cost

if (parts.includes('cost')) {
  const rows = [];
  for (const [label, n] of [['2.5k', 50], ['10k', 100], ['40k', 200]] as const) {
    for (const scene of ['hanging', 'crumpled'] as const) {
      const before = otherGpuWork();
      const worlds: World[] = [];
      for (const self of [false, true]) {
        const world = await World.create({ device: gpu, maxBodies: 4, maxParticles: n * n, dt: 1 / 60, iterations: 10 });
        const size = 0.05 * (n - 1);
        if (scene === 'hanging') {
          // In the x–y plane, top row pinned (PlaneGeometry's first row is its top)
          world.addCloth(new THREE.PlaneGeometry(size, size, n - 1, n - 1), { matrix: new THREE.Matrix4().makeTranslation(0, size / 2 + 0.1, 0), density: 0.2, pins: Array.from({ length: n }, (_, v) => v), selfCollision: self });
        } else {
          world.addBox({ size: [size + 4, 0.2, size + 4], position: [0, -0.1, 0], fixed: true, friction: 0.5 });
          const m = new THREE.Matrix4().makeTranslation(0, size / 2 + 0.02, 0).multiply(new THREE.Matrix4().makeRotationX((5 * Math.PI) / 180));
          world.addCloth(new THREE.PlaneGeometry(size, size, n - 1, n - 1), { matrix: m, density: 0.2, friction: 0.5, selfCollision: self });
        }
        worlds.push(world);
      }
      try {
        // Settle (the crumpled sheet from 3 s), letting readbacks adapt colours and storage
        const settle = scene === 'crumpled' ? 180 : 60;
        for (let i = 0; i < settle; i++) {
          for (const w of worlds) w.update(1 / 60);
          if (i % 20 === 19) await Promise.all(worlds.map((w) => w.read()));
        }
        let which = 0;
        const step = () => worlds[which].step();
        const wallMs = await compare(gpu, step, [{ name: 'without', apply: () => (which = 0) }, { name: 'self', apply: () => (which = 1) }], { rounds: 5, batches: 5, perBatch: 10, warmup: 0 });
        await gpu.queue.onSubmittedWorkDone();
        const gpuMs: Record<string, number> = {};
        for (const [k, name] of ['without', 'self'].entries()) {
          const profiles: StepProfile[] = [];
          for (let i = 0; i < 10; i++) {
            worlds[k].solver.profileNextStep((p) => profiles.push(p));
            worlds[k].step();
            await gpu.queue.onSubmittedWorkDone();
            await new Promise((r) => setTimeout(r, 2));
          }
          gpuMs[name] = profiles.map((p) => p.total).sort((a, b) => a - b)[profiles.length >> 1];
        }
        const dispatches: Record<string, number> = {};
        const counter = dispatchCounter(gpu);
        try {
          for (const [k, name] of ['without', 'self'].entries()) {
            counter.arm();
            worlds[k].step();
            dispatches[name] = (await counter.collect()).dispatches;
          }
        } finally {
          counter.restore();
        }
        const counters = await Promise.all(worlds.map((w) => w.solver.readCounters()));
        const after = otherGpuWork();
        const row = { sheet: label, scene, particles: n * n, iterations: 10, wallMs, gpuMs, dispatches, contacts: counters.map((c) => c.contacts), pairs: counters.map((c) => c.pairs), colors: counters.map((c) => c.colors), overflow: counters.map((c) => c.overflow), otherGpuWork: { before, after } };
        rows.push(row);
        const dirty = before.length || after.length ? ` [OTHER GPU WORK: ${before.length} before, ${after.length} after]` : '';
        console.log(`cost ${label.padEnd(4)} ${scene.padEnd(8)} without ${wallMs.without.toFixed(2)} ms (GPU ${gpuMs.without.toFixed(2)}) [${dispatches.without} dispatches, ${counters[0].contacts} contacts, ${counters[0].colors} colours] | self ${wallMs.self.toFixed(2)} ms (GPU ${gpuMs.self.toFixed(2)}) [${dispatches.self} dispatches, ${counters[1].contacts} contacts, ${counters[1].colors} colours]: ${(wallMs.self / wallMs.without).toFixed(2)}× wall, ${(gpuMs.self / gpuMs.without).toFixed(2)}× GPU${dirty}`);
      } finally {
        for (const w of worlds) w.destroy();
      }
    }
  }
  out.cost = rows;
}

note();
out.otherGpuWork = [...seen];
console.log(seen.size ? `other GPU work seen during the run (${seen.size} processes): ${[...seen].join('; ')}` : 'no other GPU work seen');
if (jsonPath) {
  writeFileSync(jsonPath, `${JSON.stringify(out, null, 2)}\n`);
  console.log(`wrote ${jsonPath}`);
}
process.exit(0);
