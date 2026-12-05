// STE-3747 measurement: deep compound parts on a heightfield get no contact at the buried end (2026-12-04), headless on
// Dawn, M4 Max numbers only. Diagnostics, no assertions. A table's leg (a box 0.08 x 0.47 x 0.08, examples/
// compounds-scene.ts) as a body of its own, or in a table (`--table`: the leg is part 2 of the compound).
//
//   fall  gap 1: the leg upright, falling at a constant speed (no gravity) onto a flat heightfield or a fixed box: per
//         case the step whose detection first finds a contact, the foot's height when that step starts, the first
//         contact's c0, and the deepest the foot gets in 30 steps.
//   pose  gap 2: legs at rest (no gravity) at a tilt from upright, a yaw, a depth D of their deepest foot corner under
//         a flat heightfield and an offset of the foot within a 0.5 m cell; one step. Per (tilt, D): the legs whose
//         foot (the 2 cm at its end) has no contact point, and of those the slots (manifolds) the leg has, the
//         features of its points (key bits 0-4: 1-15 a shape vertex on the triangle's face, 16-29 a clipped point,
//         30 an edge pair), their normals (up or not) and the deepest point's depth against the foot's. Then the
//         split: partly buried legs (some of the leg over the surface) whose foot has no point, and wholly buried ones
//         (588 of the 2,450) with no contact at all and with no point at the foot.
//         `--solid true|false|columns`: the World's solidHeightfields (default: the World's default). `--shape capsule`
//         or `sphere`: the leg as a capsule of the same length and 4 cm radius, or a sphere of 4 cm radius (its whole
//         surface the foot), a body of its own (not with --table). `--chair`: the capsule leg as part 3 of a chair
//         (radius 4 cm, half length 0.19, examples/compounds-scene.ts), a wholly buried leg then paired through the
//         chair's other parts (the pour's 5923). With a capsule, also the consistency of its foot end's points: each
//         one's c0 against the end's height less the radius (flat ground: the face contact's depth convention), and
//         points of one manifold sharing a key (a triangle's feature given twice); with a sphere, every point's c0
//         against its centre's height less the radius, and the same keys.
//   pour  the compounds page's pour (scripts/deep-contacts.ts pour: a part point 0.2 m under the ground at a read every
//         60 steps is lost) of `count` (10,000) for `steps` (180), without CCD, `--solid` as above. Every step it also
//         reads the poses: per lost body, each step from its first part 5 cm under the ground, the deepest part, its
//         shape, its lowest point's depth and whether all of the part is under the surface (wholly buried) or not.
//         The overflow and truncation counters are read every step (`--flags <file>`: written there, a line a step).
//         Triangle visits per part-heightfield walk, a CPU estimate at steps 55-95 (wholly buried parts are about then)
//         and 120 and 180: the triangles of the cells under the part's world box (5 mm pad) whose box meets it (the
//         walk's under `true`) and those meeting it raised to the heightfield's top (`'columns'`), over every part and
//         over the wholly buried ones.
//
// STE-3747 opt-in `solidHeightfields: 'columns'`, bounds stated 2026-12-04 before its first run (lead-set): on this
// grid, 0 partly buried legs whose foot has no point and every wholly buried leg with a contact (box alone and in a
// table, faceBias on and off); 10,000 compounds poured without CCD lose 0; no step overflows the default does not.
// PR 2 (the deeper heightfield box and a sphere's column, stated 2026-12-04 before running, lead-approved): every
// wholly buried pose within the depth (heightfieldColumnsDepth, 2 m here) gets a contact, box, table, capsule, chair
// and sphere (0 without a point of the 588 / 196 / 588 / 0 / 1,470 the rule left); a sphere's points keep the face
// contact's depth convention (c0 against the centre's height less the radius, the 1 cm margin) and no key twice.
//
//   node --experimental-transform-types --no-warnings scripts/heightfield-gaps.ts fall
//   node --experimental-transform-types --no-warnings scripts/heightfield-gaps.ts pose [--table | --chair] [--no-bias] [--solid columns] [--shape capsule | sphere]
//   node --experimental-transform-types --no-warnings scripts/heightfield-gaps.ts pour [count] [steps] [--solid columns]

import { writeFileSync } from 'node:fs';
import { addedPairs, countAddedPairs, poses, showAddedPairs } from './heightfield-pairs.ts';
import { buildCompounds, groundHeights, KINDS, PILE, pileLayout, worldOptions } from '../examples/compounds-scene.ts';
import { heightfieldCorners, type Heightfield } from '../src/queries/heightfield.ts';
import { CONTACT_WORDS, MANIFOLD_WORDS } from '../src/avbd3d/gpu/layout.ts';
import { transform, vec3 } from '../src/avbd3d/ref/math.ts';
import { type Body, type Quat, type Vec3, World } from '../src/lib/index.ts';
import { device, skip } from '../tests-gpu/device.ts';

if (skip || !device) {
  console.log(`skipped: ${skip}`);
  process.exit(0);
}
const gpu = device;
const flag = (k: string) => process.argv.includes(k);
const option = (k: string) => (process.argv.includes(k) ? process.argv[process.argv.indexOf(k) + 1] : undefined);
const solidArg = option('--solid');
const SOLID = solidArg === undefined ? {} : { solidHeightfields: solidArg === 'columns' ? ('columns' as const) : solidArg === 'true' };
if (solidArg !== undefined && !['true', 'false', 'columns'].includes(solidArg)) throw new Error(`--solid ${solidArg}: true, false or columns`);
const SHAPE = option('--shape') ?? 'box';
if (!['box', 'capsule', 'sphere'].includes(SHAPE)) throw new Error(`--shape ${SHAPE}: box, capsule or sphere`);
const RADIUS = 0.04;
const LEG: Vec3 = [0.08, 0.47, 0.08];
const HALF = LEG[1] / 2;
const SAMPLES = 129, CELL = 0.5, SIZE = (SAMPLES - 1) * CELL;

const qmul = (a: number[], b: number[]): Quat => [
  a[3] * b[0] + a[0] * b[3] + a[1] * b[2] - a[2] * b[1],
  a[3] * b[1] - a[0] * b[2] + a[1] * b[3] + a[2] * b[0],
  a[3] * b[2] + a[0] * b[1] - a[1] * b[0] + a[2] * b[3],
  a[3] * b[3] - a[0] * b[0] - a[1] * b[1] - a[2] * b[2],
];
const axisAngle = (ax: Vec3, t: number): Quat => [ax[0] * Math.sin(t / 2), ax[1] * Math.sin(t / 2), ax[2] * Math.sin(t / 2), Math.cos(t / 2)];

/** Every manifold of the last step, by body (internals: a diagnostic). */
async function manifoldsByBody(world: World) {
  const sv = world.solver as any;
  const counters = await world.solver.readCounters();
  const pairs = Math.min(counters.manifolds, sv.manifoldCapacity), points = Math.min(counters.contacts, sv.contactCapacity);
  const last = 1 - sv.storage.parity;
  const [mw, cw] = await Promise.all([sv.read(sv.storage.manifoldBuffers[last], pairs * MANIFOLD_WORDS * 4), sv.read(sv.storage.contactBuffers[last], points * CONTACT_WORDS * 4)]);
  const mu = new Uint32Array(mw), mf = new Float32Array(mw), cu = new Uint32Array(cw), cf = new Float32Array(cw);
  const out = new Map<number, { normal: number[]; points: { key: number; c0: number; r: number[] }[] }[]>();
  for (let m = 0; m < pairs; m++) {
    const o = m * MANIFOLD_WORDS;
    for (const [self, isA] of [[mu[o], true], [mu[o + 1], false]] as [number, boolean][]) {
      const pts = [];
      for (let c = mu[o + 2]; c < mu[o + 2] + (mu[o + 3] & 15); c++) {
        const k = c * CONTACT_WORDS;
        pts.push({ key: cu[k + 3] >>> 0, c0: cf[k + 7], r: isA ? [cf[k], cf[k + 1], cf[k + 2]] : [cf[k + 4], cf[k + 5], cf[k + 6]] });
      }
      const n = [...mf.subarray(o + 4, o + 7)].map((x) => (isA ? -x : x));
      out.set(self, [...(out.get(self) ?? []), { normal: n, points: pts }]);
    }
  }
  return { out, truncated: counters.geometryTruncated ?? 0, overflow: counters.overflow };
}

async function fall() {
  console.log('gap 1: a leg (0.08 x 0.47 x 0.08) upright, falling at constant speed, no gravity; M4 Max');
  console.log('| floor | speed (m/s) | ccd | first contact: step, foot height at its start (mm), c0 (mm) | deepest foot (mm) |\n|---|---|---|---|---|');
  for (const floor of ['heightfield', 'box'] as const) {
    for (const [speed, ccd] of [[1, false], [3, false], [4.5, false], [6, false], [6, true], [9, true]] as [number, boolean][]) {
      const world = await World.create({ device: gpu, maxBodies: 4, gravity: [0, 0, 0], ...(ccd ? { ccd: true as const } : {}) });
      if (floor === 'heightfield') world.addHeightfield({ heights: new Float32Array(17 * 17), rows: 17, columns: 17, size: [8, 8] });
      else world.addBox({ size: [8, 1, 8], position: [0, -0.5, 0], fixed: true });
      // The foot starts 0.37 of a step's travel above 0.1 m, so no step starts with it exactly on the plane
      const start = 0.1 + 0.37 * speed / 60;
      const leg = world.addBox({ size: LEG, position: [0.13, start + HALF, 0.21], density: PILE.density, velocity: [0, -speed, 0] })!;
      let first = '', deepest = Infinity, before = start;
      for (let step = 1; step <= 30; step++) {
        world.step();
        await world.read();
        const { out } = await manifoldsByBody(world);
        const ms = out.get(leg.index) ?? [];
        const c0 = Math.min(...ms.flatMap((m) => m.points.map((p) => p.c0)));
        if (!first && ms.some((m) => m.points.length > 0)) first = `${step}, ${(1000 * before).toFixed(1)}, ${(1000 * c0).toFixed(1)}`;
        const foot = leg.position[1] - HALF;
        deepest = Math.min(deepest, foot);
        before = foot;
      }
      console.log(`| ${floor} | ${speed} | ${ccd ? 'on' : 'off'} | ${first || 'none'} | ${(-1000 * deepest).toFixed(1)} |`);
      world.destroy();
    }
  }
}

interface Pose { tilt: number; yaw: number; D: number; u: number; v: number }

async function pose() {
  const table = flag('--table');
  if (table && SHAPE !== 'box') throw new Error('--table takes the box leg only');
  const chair = flag('--chair');
  if (chair && SHAPE !== 'capsule') throw new Error('--chair takes --shape capsule');
  // The capsule's half length: a chair's leg's, or the box leg's length
  const capHalf = chair ? 0.19 : HALF - RADIUS;
  const tilts = [0, 20, 45, 70, 85], depths = [0.03, 0.08, 0.15, 0.25, 0.4], yaws = [0, 37];
  const offsets = [0.07, 0.21, 0.36, 0.5, 0.64, 0.79, 0.93];
  const poses: Pose[] = [];
  for (const tilt of tilts) for (const D of depths) for (const yaw of yaws) for (const u of offsets) for (const v of offsets) poses.push({ tilt, yaw, D, u, v });
  const per = 900, side = 30, spacing = 2;
  type Result = Pose & { missing: boolean; buried: boolean; slots: number; features: string; up: boolean; deepestPoint: number };
  const results: Result[] = [];
  let truncatedAny = 0;
  const residual = { n: 0, min: Infinity, max: -Infinity }, doubled = { n: 0 };
  let dumped = 0;
  for (let first = 0; first < poses.length; first += per) {
    const batch = poses.slice(first, first + per);
    const world = await World.create({ device: gpu, maxBodies: per + 1, gravity: [0, 0, 0], ...SOLID, storage: { growth: 'adaptive' as const, perBody: { pairs: 16, manifolds: 16, contacts: 64, staged: 16 } } });
    if (flag('--no-bias')) world.solver.params.faceBias = false;
    world.addHeightfield({ heights: new Float32Array(SAMPLES * SAMPLES), rows: SAMPLES, columns: SAMPLES, size: [SIZE, SIZE] });
    const bodies: { body: Body; legAt: Vec3; legRot: Quat; buried: boolean; at: Vec3; rot: Quat }[] = [];
    batch.forEach((p, k) => {
      // The leg's frame: upright, tilted about x by `tilt`, turned about y by `yaw`; its foot centre over the cell's (u, v)
      const legRot = qmul(axisAngle([0, 1, 0], (p.yaw * Math.PI) / 180), axisAngle([1, 0, 0], (p.tilt * Math.PI) / 180));
      const cx = (k % side) * spacing - SIZE / 2 + 2 + p.u * CELL, cz = Math.floor(k / side) * spacing - SIZE / 2 + 2 + p.v * CELL;
      const foot = transform(vec3(), [0, 0, 0], legRot, [0, -HALF, 0]);
      // The lowest and highest points of the leg (its corners; a capsule's segment ends less or more its radius)
      let low = Infinity, high = -Infinity;
      if (SHAPE === 'box') {
        for (const sx of [-1, 1]) for (const sy of [-1, 1]) for (const sz of [-1, 1]) {
          const y = transform(vec3(), [0, 0, 0], legRot, [sx * LEG[0] / 2, sy * HALF, sz * LEG[2] / 2])[1];
          if (sy < 0) low = Math.min(low, y);
          high = Math.max(high, y);
        }
      } else if (SHAPE === 'capsule') {
        for (const sy of [-1, 1]) {
          const y = transform(vec3(), [0, 0, 0], legRot, [0, sy * capHalf, 0])[1];
          low = Math.min(low, y - RADIUS);
          high = Math.max(high, y + RADIUS);
        }
      } else {
        low = foot[1] - RADIUS;
        high = foot[1] + RADIUS;
      }
      const legAt: Vec3 = [cx - foot[0], -p.D - low, cz - foot[2]];
      const buried = high - low < p.D;
      let body: Body;
      if (chair) {
        // The chair placed so its part 3 (a capsule leg, compound frame [0.18, 0.23, -0.18]) is at legAt, turned as legRot
        const off = transform(vec3(), [0, 0, 0], legRot, KINDS.chair[3].position! as never);
        body = world.addCompound({ parts: [...KINDS.chair], position: [legAt[0] - off[0], legAt[1] - off[1], legAt[2] - off[2]], rotation: legRot, density: PILE.density })!;
      } else if (SHAPE === 'capsule') body = world.addCapsule({ radius: RADIUS, halfLength: capHalf, position: legAt, rotation: legRot, density: PILE.density })!;
      else if (SHAPE === 'sphere') body = world.addSphere({ radius: RADIUS, position: [legAt[0] + foot[0], legAt[1] + foot[1], legAt[2] + foot[2]], density: PILE.density })!;
      else if (!table) body = world.addBox({ size: LEG, position: legAt, rotation: legRot, density: PILE.density })!;
      else {
        // The table placed so its part 2 (a leg, compound frame [0.45, 0.235, -0.25]) is at legAt, turned as legRot
        const part = KINDS.table[2].position!;
        const off = transform(vec3(), [0, 0, 0], legRot, part as never);
        body = world.addCompound({ parts: [...KINDS.table], position: [legAt[0] - off[0], legAt[1] - off[1], legAt[2] - off[2]], rotation: legRot, density: PILE.density })!;
      }
      // The body's pose before the step: the contacts' anchors and c0 are the detection's, at the step's start
      bodies.push({ body, legAt, legRot, buried, at: [...body.position] as Vec3, rot: [...body.rotation] as Quat });
    });
    world.step();
    await world.read();
    const { out, truncated, overflow } = await manifoldsByBody(world);
    truncatedAny |= truncated;
    if (overflow) throw new Error(`overflow ${overflow}: the batch's storage is too small`);
    batch.forEach((p, k) => {
      const { body, legAt, legRot, buried, at, rot } = bodies[k];
      // Each point's anchor into the leg's frame: world = body pose * r; leg frame = legRot^-1 (world - legAt)
      const inv: Quat = [-legRot[0], -legRot[1], -legRot[2], legRot[3]];
      const ms = out.get(body.index) ?? [];
      let missing = true, deepestPoint = 0;
      const features = new Set<string>();
      let up = true;
      const dump: string[] = [];
      // The foot end's centre (capsules): its height over the flat ground at y = 0
      const endY = transform(vec3(), legAt, legRot, [0, -capHalf, 0])[1];
      for (const m of ms) {
        if (m.normal[1] < 0.9) up = false;
        const keys = m.points.map((pt) => pt.key);
        if (new Set(keys).size !== keys.length) doubled.n++;
        for (const pt of m.points) {
          const w = transform(vec3(), at, rot, pt.r as never);
          const l = transform(vec3(), [0, 0, 0], inv, [w[0] - legAt[0], w[1] - legAt[1], w[2] - legAt[2]]);
          if (Math.abs(l[0]) > LEG[0] / 2 + 0.01 || Math.abs(l[2]) > LEG[2] / 2 + 0.01 || l[1] > HALF + 0.01) continue;
          dump.push(`leg-frame [${[...l].map((x) => x.toFixed(3))}] c0 ${(1000 * pt.c0).toFixed(0)} key ${(pt.key & 31)} n [${m.normal.map((x) => x.toFixed(2))}]`);
          if (SHAPE === 'sphere' || l[1] < (SHAPE === 'capsule' ? -capHalf : -HALF) + 0.02) {
            missing = false;
            // A point at the end itself: its anchor the end's centre less the radius along the normal (up)
            // (A sphere's: every point with an up normal, against its centre's height less the radius)
            const sphereUp = SHAPE === 'sphere' && Math.abs(m.normal[1]) > 0.999;
            if (sphereUp || (SHAPE === 'capsule' && Math.abs(m.normal[1]) > 0.999 && Math.hypot(l[0], l[1] + capHalf, l[2]) < RADIUS + 1e-3 && Math.abs(w[1] - (endY - RADIUS)) < 1e-3)) {
              const e = pt.c0 - ((sphereUp ? at[1] : endY) - RADIUS);
              residual.n++;
              residual.min = Math.min(residual.min, e);
              residual.max = Math.max(residual.max, e);
            }
          }
          deepestPoint = Math.min(deepestPoint, pt.c0);
          const f = pt.key & 31;
          features.add(f === 30 ? 'edge' : f >= 16 ? 'clip' : 'vertex');
        }
      }
      if (missing && !(deepestPoint === 0 && dump.length === 0) && flag('--dump') && dumped++ < 4) console.log(`DUMP ${JSON.stringify(p)} foot corners at depth ${p.D}: ${dump.join(' | ') || 'no points'}`);
      results.push({ ...p, missing, buried, slots: ms.length, features: [...features].sort().join('+') || 'none', up, deepestPoint });
    });
    world.destroy();
  }
  console.log(`gap 2: a ${SHAPE === 'box' ? 'leg' : `${SHAPE} leg`} ${table ? 'as part 2 of a table' : chair ? 'as part 3 of a chair' : 'alone'} at rest on a flat heightfield (0.5 m cells), one step, faceBias ${flag('--no-bias') ? 'off' : 'on'}, solidHeightfields ${solidArg ?? 'default'}; truncation flags ${truncatedAny}; M4 Max`);
  console.log(`legs whose foot has no point, of ${offsets.length ** 2 * yaws.length} poses per cell (offsets x yaws):`);
  console.log(`| tilt \\ D | ${depths.map((d) => `${d * 1000} mm`).join(' | ')} |\n|---|${depths.map(() => '---').join('|')}|`);
  for (const tilt of tilts) console.log(`| ${tilt}° | ${depths.map((D) => results.filter((r) => r.tilt === tilt && r.D === D && r.missing).length).join(' | ')} |`);
  const missing = results.filter((r) => r.missing);
  const tally = (f: (r: Result) => string) => {
    const t = new Map<string, number>();
    for (const r of missing) t.set(f(r), (t.get(f(r)) ?? 0) + 1);
    return [...t].sort((a, b) => b[1] - a[1]).map(([k, n]) => `${k} ${n}`).join(', ');
  };
  console.log(`missing ${missing.length} of ${results.length}: slots ${tally((r) => String(r.slots))}; features ${tally((r) => r.features)}; normals ${tally((r) => (r.up ? 'all up' : 'some not up'))}`);
  if (SHAPE === 'sphere') console.log(`sphere points with an up normal: ${residual.n}, c0 - (centre height - radius) in [${(1000 * residual.min).toFixed(3)}, ${(1000 * residual.max).toFixed(3)}] mm; manifolds with a key twice: ${doubled.n}`);
  if (SHAPE === 'capsule') console.log(`capsule foot points with an up normal: ${residual.n}, c0 - (end height - radius) in [${(1000 * residual.min).toFixed(3)}, ${(1000 * residual.max).toFixed(3)}] mm; manifolds with a key twice: ${doubled.n}`);
  const buried = results.filter((r) => r.buried);
  console.log(`partly buried with no point at the foot: ${results.filter((r) => !r.buried && r.missing).length} of ${results.length - buried.length}; wholly buried with no contact: ${buried.filter((r) => r.slots === 0).length} of ${buried.length}, with no point at the foot: ${buried.filter((r) => r.missing).length}`);
  console.log(`their deepest point against the foot's depth: ${tally((r) => (r.deepestPoint === 0 ? 'no point' : `${Math.round((100 * -r.deepestPoint) / r.D / 10) * 10}%`))}`);
}

/** The ground's height under (x, z) (the triangle's plane), or null off the grid (scripts/deep-contacts.ts). */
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

/** A compound's parts as point sets: a box's corners, a capsule's or sphere's centres with their radius. */
function partPoints(body: Body): { shape: string; pts: { p: number[]; r: number }[] }[] {
  return body.compound!.shape.children.map((c) => {
    const at = (p: Vec3) => [...transform(vec3(), body.position, body.rotation, [...transform(vec3(), c.position, c.rotation, p)] as Vec3)];
    const [x, y, z] = c.size;
    if (c.shape === 'box') return { shape: 'box', pts: Array.from({ length: 8 }, (_, k) => ({ p: at([(k & 1 ? 0.5 : -0.5) * x, (k & 2 ? 0.5 : -0.5) * y, (k & 4 ? 0.5 : -0.5) * z]), r: 0 })) };
    return { shape: c.shape, pts: [-1, 1].map((s) => ({ p: at([0, s * Math.max(y / 2 - x / 2, 0), 0]), r: x / 2 })) };
  });
}

async function pourRun() {
  const numbers = process.argv.slice(3).filter((a, i, all) => /^\d+$/.test(a) && !all[i - 1]?.startsWith('--'));
  const count = Number(numbers[0] ?? 10000), steps = Number(numbers[1] ?? 180);
  const world = await World.create({ device: gpu, ...worldOptions(pileLayout(count)), ...SOLID });
  const scene = buildCompounds(world, count, groundHeights());
  scene.fill();
  const hf = scene.terrain.heightfield!.heightfield;
  const lost = new Set<number>();
  const trace = new Map<number, string[]>();
  let overflow = 0, staged = 0;
  const top = hf.local.reduce((a, x) => Math.max(a, x), -Infinity) + hf.center[1], bottom = hf.local.reduce((a, x) => Math.min(a, x), Infinity) + hf.center[1];
  const tally = () => ({ walks: 0, base: 0, raised: 0, maxBase: 0, maxRaised: 0 });
  const visits = tally(), buriedVisits = tally();
  const flagLines: string[] = [];
  const hy = (i: number, j: number) => hf.local[i * hf.columns + j] + hf.center[1];
  const pairs = addedPairs();
  for (let k = 1; k <= steps; k++) {
    const before = poses(world);
    world.step();
    await world.read();
    if (solidArg === 'columns') await countAddedPairs(world, scene.terrain, before, pairs);
    for (const b of scene.pile) {
      let worst = 0, line = '';
      partPoints(b).forEach((part, i) => {
        let low = -Infinity, wholly = true;
        if (part.pts.length === 0) return;
        for (const { p, r } of part.pts) {
          const g = p.every(Number.isFinite) ? groundY(hf, p[0], p[2]) : null;
          if (g === null) return;
          low = Math.max(low, g - (p[1] - r));
          if (p[1] + r > g) wholly = false;
        }
        if (low > worst) { worst = low; line = `step ${k}: part ${i} (${part.shape}) ${(1000 * low).toFixed(0)} mm, ${wholly ? 'wholly' : 'partly'} buried`; }
      });
      if (worst > 0.05 || trace.has(b.index)) {
        if (!trace.has(b.index)) trace.set(b.index, []);
        trace.get(b.index)!.push(line || `step ${k}: above`);
      }
      if (k % 60 === 0 && worst > 0.2) lost.add(b.index);
    }
    const c = await world.solver.readCounters();
    overflow |= c.overflow ?? 0;
    staged |= c.geometryTruncated ?? 0;
    flagLines.push(`${k} ${c.overflow ?? 0} ${c.geometryTruncated ?? 0}`);
    if ((k >= 55 && k <= 95) || k % 60 === 0) for (const b of scene.pile) for (const part of partPoints(b)) {
      const lo = [Infinity, Infinity, Infinity], hi = [-Infinity, -Infinity, -Infinity];
      for (const { p, r } of part.pts) for (let a = 0; a < 3; a++) { lo[a] = Math.min(lo[a], p[a] - r - 0.005); hi[a] = Math.max(hi[a], p[a] + r + 0.005); }
      if (!lo.every(Number.isFinite) || hi[1] < bottom || lo[1] > top) continue;
      const j0 = Math.max(0, Math.floor((lo[0] - hf.xs[0]) / hf.cell[0])), j1 = Math.min(hf.columns - 2, Math.floor((hi[0] - hf.xs[0]) / hf.cell[0]));
      const i0 = Math.max(0, Math.floor((lo[2] - hf.zs[0]) / hf.cell[1])), i1 = Math.min(hf.rows - 2, Math.floor((hi[2] - hf.zs[0]) / hf.cell[1]));
      if (j0 > j1 || i0 > i1) continue;
      let base = 0, raised = 0;
      for (let i = i0; i <= i1; i++) for (let j = j0; j <= j1; j++) for (const half of [0, 1]) {
        const ys = [hy(i, j), half === 0 ? hy(i, j + 1) : hy(i + 1, j), hy(i + 1, j + 1)];
        const ylo = Math.min(...ys), yhi = Math.max(...ys);
        if (yhi >= lo[1] && ylo <= hi[1]) base++;
        if (yhi >= lo[1] && ylo <= Math.max(hi[1], top)) raised++;
      }
      const wholly = part.pts.every(({ p, r }) => { const g = groundY(hf, p[0], p[2]); return g !== null && p[1] + r < g; });
      for (const v of wholly ? [visits, buriedVisits] : [visits]) {
        v.walks++; v.base += base; v.raised += raised;
        v.maxBase = Math.max(v.maxBase, base); v.maxRaised = Math.max(v.maxRaised, raised);
      }
    }
  }
  console.log(`the compounds page's pour of ${count} for ${steps} steps, no CCD, solidHeightfields ${solidArg ?? 'default'}: lost ${lost.size} [${[...lost].join(' ')}]; overflow flags ${overflow}, staged flags ${staged}; M4 Max`);
  const show = (v: ReturnType<typeof tally>) => `${v.walks} walks: \`true\` mean ${(v.base / v.walks).toFixed(3)}, max ${v.maxBase}; raised to the top mean ${(v.raised / v.walks).toFixed(3)}, max ${v.maxRaised}`;
  console.log(`triangle visits per part walk (CPU estimate, steps 55-95, 120, 180), every part: ${show(visits)}; wholly buried parts: ${show(buriedVisits)}`);
  if (solidArg === 'columns') console.log(`pairs the deeper heightfield box adds (CPU estimate, scripts/heightfield-pairs.ts; box ${scene.terrain.size[1].toFixed(3)} m tall): ${showAddedPairs(pairs)}`);
  console.log(`steps with an overflow flag: ${flagLines.filter((l) => l.split(' ')[1] !== '0').length}; with a truncation flag: ${flagLines.filter((l) => l.split(' ')[2] !== '0').length}`);
  const flagsFile = option('--flags');
  if (flagsFile) writeFileSync(flagsFile, flagLines.join('\n') + '\n');
  for (const i of lost) {
    const t = trace.get(i)!;
    console.log(`body ${i} (${scene.pile.find((b) => b.index === i)!.compound!.shape.children.length} parts):\n  ${t.filter((l, n) => n < 3 || /[1-9][0-9]{2} mm/.test(l) || n % 5 === 0).join('\n  ')}`);
  }
  world.destroy();
}

if (process.argv[2] === 'fall') await fall();
else if (process.argv[2] === 'pour') await pourRun();
else await pose();
process.exit(0);
