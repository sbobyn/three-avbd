// The compounds page's scene (examples/compounds-scene.ts) measured headless on Dawn (STE-3343 WC-10 slice 4):
//
//   pour     every compound added at once, then stepped with World.step, waiting for the GPU every 10 steps (as a
//            page's frames do, so the World's own counter readback, every 10 steps, lands and storage grows): ms a
//            step over each block of 10, and at every read (World.read every 60 steps) the bodies lost (a non-finite
//            pose, off the terrain, or a part more than 0.2 m under the ground) and the deepest part in the ground
//   settled then blocks of 10 steps encoded without waiting, timed to the queue's completion: median ms a step
//   truncation at the reads listed in TRUNCATION_AT, every pair of compounds whose bounding spheres overlap is collided
//            part pair by part pair with the reference narrowphase (src/avbd3d/ref/compound.ts collideChildren, the
//            GPU's own algorithm in f64) in the GPU's order (the higher-slotted body's parts outer, the other's
//            inner: wgsl-compound.ts compoundContacts). The GPU stages the GEOMETRY_SLOTS (4) deepest touching part
//            pairs a body pair (since WC-10 slice 5; the first 4 in that order before) and drops the rest (reported
//            only as the STAGED_SLOTS bit, for the whole step). Per read: pairs with more than 4, the part pairs
//            dropped, and how deep the dropped and the kept part pairs are (the deepest point of each, from the read
//            poses, past the 1 cm collision margin contacts rest at: 0 is resting, positive is in further), how many
//            touching part pairs the pairs over 4 have, and, on the same poses, what keeping the first 4 (the old
//            rule) or the 8 deepest would drop. The GPU's STAGED_SLOTS bit is sampled too; the bodies lost at the
//            end are listed.
//
// Wall time on a shared GPU: run alone (pgrep -fl "bench3d|bench2d|gpu.test" first). M4 Max numbers only.
//
//   node --experimental-transform-types --no-warnings scripts/compound-gallery.ts [count,...] [seconds] [rounds]
//   default: 1000,10000 10 20

import { buildCompounds, groundHeights, pileLayout, TERRAIN, worldOptions, type Kind } from '../examples/compounds-scene.ts';
import { COLLISION_MARGIN } from '../src/avbd3d/ref/body.ts';
import { Compound, collideChildren } from '../src/avbd3d/ref/compound.ts';
import { mat3, transform, vec3 } from '../src/avbd3d/ref/math.ts';
import type { Solver } from '../src/avbd3d/ref/solver.ts';
import { GEOMETRY_SLOTS } from '../src/avbd3d/gpu/wgsl-geometry.ts';
import { heightfieldCorners, type Heightfield } from '../src/queries/heightfield.ts';
import { type Body, World } from '../src/lib/index.ts';
import { device, skip } from '../tests-gpu/device.ts';

if (skip || !device) {
  console.log(`skipped: ${skip}`);
  process.exit(0);
}
const gpu = device;
const counts = (process.argv[2] ?? '1000,10000').split(',').map(Number);
const seconds = Number(process.argv[3] ?? 10);
const rounds = Number(process.argv[4] ?? 20);
const BLOCK = 10;
const READ = 60;
/** Reads (in steps) at which truncation is analysed. */
const TRUNCATION_AT = new Set([120, 300, Math.round(seconds * 60)]);

/** World y of the ground under (x, z) (the heightfield at the origin, unturned), or null off the grid. */
export function groundY(hf: Heightfield, x: number, z: number): number | null {
  const u = (x - hf.xs[0]) / hf.cell[0], v = (z - hf.zs[0]) / hf.cell[1];
  if (!(u >= 0 && v >= 0 && u <= hf.columns - 1 && v <= hf.rows - 1)) return null;
  const j = Math.min(Math.floor(u), hf.columns - 2), i = Math.min(Math.floor(v), hf.rows - 2);
  const t = 2 * (i * (hf.columns - 1) + j) + (u - j >= v - i ? 0 : 1);
  const [a, b, c] = heightfieldCorners(hf, t).map(([r, s]) => [hf.xs[s], hf.local[r * hf.columns + s], hf.zs[r]]);
  const e1 = [b[0] - a[0], b[1] - a[1], b[2] - a[2]], e2 = [c[0] - a[0], c[1] - a[1], c[2] - a[2]];
  const n = [e1[1] * e2[2] - e1[2] * e2[1], e1[2] * e2[0] - e1[0] * e2[2], e1[0] * e2[1] - e1[1] * e2[0]];
  return a[1] - (n[0] * (x - a[0]) + n[2] * (z - a[2])) / n[1] + hf.center[1];
}

/** Sample points of a compound's parts in the world (box corners; the lowest point of each sphere and capsule end). */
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

const scratch = { bodies: [] } as unknown as Solver;

interface Truncation {
  /** Compound pairs with at least one touching part pair, and with more than GEOMETRY_SLOTS. */
  touching: number;
  over: number;
  /** Part pairs kept and dropped, and each one's deepest point (m; negative: apart). */
  kept: number[];
  dropped: number[];
  /** Dropped part pairs by kind pair. */
  byKinds: Map<string, number>;
  /** Touching part pairs of each compound pair with more than GEOMETRY_SLOTS. */
  sizes: number[];
  /** On the same poses, the part pairs the first GEOMETRY_SLOTS would drop (the rule before slice 5), and the 8 deepest. */
  droppedIfFirst: number[];
  droppedIf8: number[];
}

/** Every compound pair the bounding spheres say may touch, collided part pair by part pair in the GPU's order. */
function truncation(pile: Body[], kinds: Kind[]): Truncation {
  const refs = pile.map((b) => new Compound(scratch, b.compound!.shape, b.compound!.mass, b.compound!.moments, b.friction, b.position, b.rotation));
  const cell = 2;
  const grid = new Map<string, number[]>();
  const key = (x: number, y: number, z: number) => `${x},${y},${z}`;
  pile.forEach((b, k) => {
    const c = b.position.map((v) => Math.floor(v / cell));
    const list = grid.get(key(c[0], c[1], c[2])) ?? [];
    list.push(k);
    grid.set(key(c[0], c[1], c[2]), list);
  });
  const out: Truncation = { touching: 0, over: 0, kept: [], dropped: [], byKinds: new Map(), sizes: [], droppedIfFirst: [], droppedIf8: [] };
  const basis = mat3();
  const pA = vec3(), pB = vec3();
  for (let p = 0; p < pile.length; p++) {
    const c = pile[p].position.map((v) => Math.floor(v / cell));
    for (let dx = -1; dx <= 1; dx++) for (let dy = -1; dy <= 1; dy++) for (let dz = -1; dz <= 1; dz++) {
      for (const q of grid.get(key(c[0] + dx, c[1] + dy, c[2] + dz)) ?? []) {
        if (q <= p) continue;
        const ra = pile[p].compound!.shape.radius, rb = pile[q].compound!.shape.radius;
        const d = Math.hypot(pile[p].position[0] - pile[q].position[0], pile[p].position[1] - pile[q].position[1], pile[p].position[2] - pile[q].position[2]);
        if (d > ra + rb) continue;
        // The GPU's a is the higher slot; its parts are the outer loop
        const [a, b] = pile[p].index > pile[q].index ? [p, q] : [q, p];
        const A = refs[a], B = refs[b];
        const depths: number[] = [];
        for (let i = 0; i < A.shape.children.length; i++) {
          for (let j = 0; j < B.shape.children.length; j++) {
            const raw = collideChildren(A, i, B, j, basis);
            if (!raw.length) continue;
            let deepest = -Infinity;
            for (const r of raw) {
              transform(pA, A.positionLin, A.positionAng, r.rA);
              transform(pB, B.positionLin, B.positionAng, r.rB);
              // Rows of the basis: the normal from B to A first; apart is positive
              const gap = basis[0] * (pA[0] - pB[0]) + basis[1] * (pA[1] - pB[1]) + basis[2] * (pA[2] - pB[2]);
              // Past the collision margin (contacts rest COLLISION_MARGIN deep)
              deepest = Math.max(deepest, -gap - COLLISION_MARGIN);
            }
            depths.push(deepest);
          }
        }
        if (!depths.length) continue;
        out.touching++;
        if (depths.length > GEOMETRY_SLOTS) {
          out.over++;
          const name = [kinds[a], kinds[b]].sort().join('-');
          out.byKinds.set(name, (out.byKinds.get(name) ?? 0) + depths.length - GEOMETRY_SLOTS);
          out.sizes.push(depths.length);
          out.droppedIfFirst.push(...depths.slice(GEOMETRY_SLOTS));
        }
        // The GPU keeps the deepest (ties: the earlier, as its strict comparison does)
        const deepestFirst = depths.map((d, k) => [d, k]).sort((x, y) => y[0] - x[0] || x[1] - y[1]).map(([d]) => d);
        out.kept.push(...deepestFirst.slice(0, GEOMETRY_SLOTS));
        out.dropped.push(...deepestFirst.slice(GEOMETRY_SLOTS));
        out.droppedIf8.push(...deepestFirst.slice(8));
      }
    }
  }
  return out;
}

const quantile = (values: number[], q: number) => {
  if (!values.length) return NaN;
  const s = [...values].sort((x, y) => x - y);
  return s[Math.min(s.length - 1, Math.floor(q * (s.length - 1) + 0.5))];
};
const mm = (v: number) => (Number.isFinite(v) ? `${(v * 1000).toFixed(1)} mm` : 'n/a');
const median = (values: number[]) => quantile(values, 0.5);

function otherGpuWork(): string {
  try {
    const { execSync } = process.getBuiltinModule('node:child_process');
    return execSync('pgrep -fl "[b]ench3d|[b]ench2d|[g]pu.test" || true').toString().split('\n').filter((l) => l && !l.includes(String(process.pid))).map((l) => l.slice(0, 90)).join('; ');
  } catch {
    return '';
  }
}

const heights = groundHeights();
for (const count of counts) {
  const before = otherGpuWork();
  const world = await World.create({ device: gpu, ...worldOptions(pileLayout(count)) });
  try {
    const scene = buildCompounds(world, count, heights);
    scene.fill();
    if (scene.pile.length !== count) throw new Error(`only ${scene.pile.length} of ${count} added`);
    const hf = scene.terrain.heightfield!.heightfield;
    const steps = Math.round(seconds * 60);
    const blockMs: number[] = [];
    const reads: string[] = [];
    let lost = 0;
    let deepestEver = 0;
    let slotsBitReads = 0;
    let capBitReads = 0;
    let readsTaken = 0;
    const truncations: { at: number; t: Truncation }[] = [];
    await gpu.queue.onSubmittedWorkDone();
    for (let step = 1; step <= steps; step++) {
      if ((step - 1) % BLOCK === 0) blockMs.push(-performance.now());
      world.step();
      if (step % BLOCK === 0) {
        await gpu.queue.onSubmittedWorkDone();
        blockMs[blockMs.length - 1] = (blockMs[blockMs.length - 1] + performance.now()) / BLOCK;
      }
      if (step % READ === 0) {
        await world.read();
        const counters = await world.solver.readCounters();
        readsTaken++;
        const bits = counters.geometryTruncated ?? 0;
        if (bits & 2) slotsBitReads++;
        if (bits & 1) capBitReads++;
        let gone = 0;
        let deepest = 0;
        const why: string[] = [];
        scene.pile.forEach((b, k) => {
          const pts = partPoints(b);
          let bad = pts.every((p) => p.every(Number.isFinite)) ? '' : 'non-finite';
          for (const p of pts) {
            if (bad) break;
            const g = groundY(hf, p[0], p[2]);
            if (g === null) bad = 'off the grid';
            else if (p[1] < g - 0.2) bad = `${mm(g - p[1])} under`;
            else deepest = Math.max(deepest, g - p[1]);
          }
          if (bad) {
            gone++;
            if (step === steps) why.push(`${scene.kinds[k]} #${k} ${bad} at (${b.position.map((v) => v.toFixed(2)).join(', ')}) speed ${Math.hypot(...b.velocity).toFixed(2)} m/s`);
          }
        });
        if (why.length) console.log(`lost at the end: ${why.join('; ')}`);
        lost = Math.max(lost, gone);
        deepestEver = Math.max(deepestEver, deepest);
        if (TRUNCATION_AT.has(step)) truncations.push({ at: step, t: truncation(scene.pile, scene.kinds) });
        reads.push(`${(step / 60).toFixed(0)}s lost ${gone} deepest ${mm(deepest)} bits ${bits}`);
      }
    }
    const storage = world.contactStorage;
    // Settled: blocks of 10 without waiting between steps
    const settled: number[] = [];
    for (let r = 0; r < rounds; r++) {
      await gpu.queue.onSubmittedWorkDone();
      const t = performance.now();
      for (let k = 0; k < BLOCK; k++) world.step();
      await gpu.queue.onSubmittedWorkDone();
      settled.push((performance.now() - t) / BLOCK);
    }
    const after = otherGpuWork();
    const pour = blockMs.slice(1); // the first block builds pipelines
    console.log(`\n== ${count.toLocaleString('en-US')} compounds (${scene.kinds.filter((k) => k === 'chair').length} chairs, ${scene.kinds.filter((k) => k === 'table').length} tables, ${scene.kinds.filter((k) => k === 'jack').length} jacks, ${scene.kinds.filter((k) => k === 'lBlock').length} L-blocks) on ${TERRAIN.samples}² for ${seconds} s, M4 Max`);
    console.log(`pour ms/step (wait every ${BLOCK}): mean ${(pour.reduce((s, v) => s + v, 0) / pour.length).toFixed(2)}, median ${median(pour).toFixed(2)}, max ${Math.max(...pour).toFixed(2)} (after the first block, ${blockMs[0].toFixed(1)})`);
    console.log(`settled ms/step (blocks of ${BLOCK}, no wait): median ${median(settled).toFixed(2)}, min ${Math.min(...settled).toFixed(2)}, max ${Math.max(...settled).toFixed(2)} over ${rounds}`);
    console.log(`lost (worst read) ${lost}, deepest part in the ground ${mm(deepestEver)}; held ${storage.heldSteps} of ${storage.overflowSteps} overflowing steps; capacity ${JSON.stringify(storage.capacity)}`);
    console.log(`GPU STAGED_SLOTS bit at ${slotsBitReads} of ${readsTaken} reads; triangle-cap bit at ${capBitReads}`);
    for (const { at, t } of truncations) {
      const byKinds = [...t.byKinds].sort((x, y) => y[1] - x[1]).map(([k, v]) => `${k} ${v}`).join(', ');
      console.log(`truncation at ${(at / 60).toFixed(0)} s: ${t.over} of ${t.touching} touching compound pairs have more than ${GEOMETRY_SLOTS} touching part pairs (${((100 * t.over) / Math.max(t.touching, 1)).toFixed(1)}%); ${t.dropped.length} part pairs dropped [${byKinds}]`);
      console.log(`  dropped depth: median ${mm(quantile(t.dropped, 0.5))}, 90th ${mm(quantile(t.dropped, 0.9))}, deepest ${mm(Math.max(...t.dropped, -Infinity))}, over 5 mm ${t.dropped.filter((d) => d > 0.005).length}, over 2 cm ${t.dropped.filter((d) => d > 0.02).length}`);
      console.log(`  kept depth:    median ${mm(quantile(t.kept, 0.5))}, 90th ${mm(quantile(t.kept, 0.9))}, deepest ${mm(Math.max(...t.kept, -Infinity))}`);
      const sizes = [5, 6, 7, 8].map((n) => `${n}: ${t.sizes.filter((v) => v === n).length}`).join(', ');
      console.log(`  part pairs of the pairs over ${GEOMETRY_SLOTS}: ${sizes}, more than 8: ${t.sizes.filter((v) => v > 8).length} (most ${Math.max(...t.sizes, 0)})`);
      for (const [label, d] of [[`the first ${GEOMETRY_SLOTS}`, t.droppedIfFirst], ['the 8 deepest', t.droppedIf8]] as const) {
        console.log(`  had ${label} been kept on these poses, dropped depth: median ${mm(quantile(d, 0.5))}, 90th ${mm(quantile(d, 0.9))}, deepest ${mm(Math.max(...d, -Infinity))}, over 5 mm ${d.filter((v) => v > 0.005).length}, over 2 cm ${d.filter((v) => v > 0.02).length}`);
      }
    }
    console.log(`reads: ${reads.join(' | ')}`);
    console.log(`other GPU work before: ${before || 'none'}; after: ${after || 'none'}`);
  } finally {
    world.destroy();
  }
}
