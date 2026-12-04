// Why the three-destruction collapse building needs 11 iterations (STE-3664, measurement only; docs/FINDINGS.md
// 2026-12-04): the building left standing with no impulses (by default its first second, before the first
// impulse at step 60), read every step. Bodies and joints are made as scripts/collapse-bench.ts makes them.
// Prints which joints break, when, by storey and by the kinds of bodies they join; every joint's end-of-step
// load |λ_lin| / fracture and anchor gap; and each storey's settling. Run from the repo root:
//   node --experimental-transform-types --no-warnings scripts/collapse-probe.ts <collapse-building.json>
//     [--iterations N] [--steps N] [--scale S] [--opt-out] [--alpha A] [--load-penalty S]
//     [--initial-penalty P] [--gamma G] [--beta-lin B] [--margin M] [--courses] [--json out.json]
// --scale: every joint's breakForce is S times the file's fracture (Infinity: unbreakable, the loads still
// read; the run is the scale-1 run until that run's first break, so its peak load is the margin).
// --opt-out: { stability: { updateGuard: false }, hullVertexContacts: false }, the defaults before 43bcb63.
// --alpha, --load-penalty: the opt-in joint tuning (STE-3697); --initial-penalty: joints.initialPenalty
// (STE-3664). --gamma, --beta-lin, --margin: the step's penalty decay, linear ramp (joints and contacts) and
// contact margin (World.solver.params, set after creation). --courses: the drop of each wall course, column and slab of the lowest two storeys.
// Numbers are this machine's (the M4 Max's) only.
import { readFileSync, writeFileSync } from 'node:fs';
import { type Body, type Joint, World } from '../src/lib/index.ts';
import type { HullShape } from '../src/avbd3d/hull.ts';
import { sceneWorldOptions } from '../src/scene/world3d.ts';
import { type SceneSpec3D, validateSceneSpec } from '../src/scene/spec.ts';
import { device, skip } from '../tests-gpu/device.ts';

if (!device) {
  console.log(`skipped: ${skip}`);
  process.exit(0);
}
const gpu: GPUDevice = device;
const args = process.argv.slice(2);
const option = (name: string): string | null => {
  const at = args.indexOf(name);
  return at >= 0 ? args.splice(at, 2)[1] : null;
};
const flag = (name: string): boolean => {
  const at = args.indexOf(name);
  if (at >= 0) args.splice(at, 1);
  return at >= 0;
};
const iterations = Number(option('--iterations') ?? 10);
const steps = Number(option('--steps') ?? 60);
const scale = Number(option('--scale') ?? 1);
const optOut = flag('--opt-out');
const alpha = option('--alpha');
const loadPenalty = option('--load-penalty');
const gamma = option('--gamma');
const betaLin = option('--beta-lin');
const margin = option('--margin');
const courses = flag('--courses');
const initialPenalty = option('--initial-penalty');
const jsonPath = option('--json');
const path = args[0];
if (!path) throw new Error('usage: collapse-probe.ts <collapse-building.json> [--iterations N] [--steps N] [--scale S] [--opt-out] [--alpha A] [--load-penalty S] [--gamma G] [--beta-lin B] [--margin M] [--courses] [--json out.json]');

type Vec3 = [number, number, number];
interface Sidecar { steps: number; dt: number; impulses: { step: number; body: number; impulse: Vec3; point: Vec3 }[] }
const file = JSON.parse(readFileSync(path, 'utf8')) as SceneSpec3D & { destruction: Sidecar };
const { destruction, ...rest } = file;
const spec = validateSceneSpec(rest) as SceneSpec3D;
// No impulses are applied: past step 60 (the first impulse) it is the building left standing

const tuning = alpha || loadPenalty || initialPenalty ? { joints: { ...(alpha ? { alpha: Number(alpha) } : {}), ...(loadPenalty ? { loadPenalty: Number(loadPenalty) } : {}), ...(initialPenalty ? { initialPenalty: Number(initialPenalty) } : {}) } } : {};
const world = await World.create({
  device: gpu, ...sceneWorldOptions(spec), requireHulls: true, iterations, ...tuning,
  ...(optOut ? { stability: { updateGuard: false }, hullVertexContacts: false } : {}),
});
world.dt = destruction.dt;
if (gamma) world.solver.params.gamma = Number(gamma);
if (betaLin) world.solver.params.betaLin = Number(betaLin);
if (margin) world.solver.params.contactMargin = Number(margin);

const shapes = spec.hulls.map((h): HullShape => ({
  vertices: Float32Array.from(h.vertices),
  faces: h.faces.map((f) => ({ normal: [...f.normal], d: f.d, verts: [...f.verts] })),
  edges: h.edges.map((e) => [...e]),
  volume: h.volume, moments: [...h.moments], size: [...h.size], radius: h.radius, center: [0, 0, 0], rotation: [0, 0, 0, 1],
}));
const bodies = spec.bodies.map((b): Body => {
  const options = {
    position: b.position, rotation: b.rotation, velocity: b.velocity, angularVelocity: b.angularVelocity, friction: b.friction,
    ...(b.mass > 0 ? { massProperties: { mass: b.mass, moments: b.inertia } } : { fixed: true }),
  };
  return (b.shape === 'hull' ? world.addHull({ ...options, shape: shapes[b.hull!] }) : world.addBox({ ...options, size: b.size }))!;
});
const specJoints = spec.constraints.map((c) => {
  if (c.type !== 'joint' || c.stiffnessAng !== 0 || c.a === null || c.fracture === null || !c.fractureLinear) throw new Error('only breakable ball joints between bodies are mapped here');
  return c;
});
const joints = specJoints.map((c): Joint => world.addJoint(bodies[c.a!], bodies[c.b], {
  type: 'ball', anchorA: c.anchorA, anchorB: c.anchorB, ...(scale < Infinity ? { breakForce: scale * c.fracture!, breakOnPull: true } : {}),
}));
world.flushCommands();
await gpu.queue.onSubmittedWorkDone();

// The file's boxes are turned 90° about x (their y is up); crates are the loose 0.5 m boxes (not jointed); a storey is 3.19 m (the ground slab's top at 0)
const storey = (z: number): number => Math.max(0, Math.floor(z / 3.19));
const kind = (i: number): string => {
  const b = spec.bodies[i];
  if (b.mass === 0) return 'ground';
  if (b.shape === 'hull') return 'cornice';
  if (b.size[0] === 4 && b.size[2] === 4) return 'slab';
  if (b.size[1] > 2) return 'column';
  if (Math.max(...b.size) < 0.6) return 'crate';
  return b.size[0] > 1 ? 'wall x' : 'wall y';
};
const pair = (c: (typeof specJoints)[number]): string => [kind(c.a!), kind(c.b)].sort().join('–');
const startZ = spec.bodies.map((b) => b.position[2]);

const brokeAt = joints.map(() => -1);
const peak = joints.map(() => 0);
const peakAt = joints.map(() => -1);
const perStep: { step: number; broken: number; maxRatio: number; over90: number; roof: number; columnDrop: number }[] = [];
const roofZ = Math.max(...spec.bodies.filter((_, i) => kind(i) === 'slab').map((b) => b.position[2]));
const roof = spec.bodies.flatMap((b, i) => (kind(i) === 'slab' && Math.abs(b.position[2] - roofZ) < 1e-6 ? [i] : []));
const columns = spec.bodies.flatMap((_, i) => (kind(i) === 'column' ? [i] : []));
for (let s = 0; s < steps; s++) {
  world.step();
  await world.read();
  if (scale === Infinity) await world.readJoints();
  let maxRatio = 0;
  let over90 = 0;
  joints.forEach((j, k) => {
    if (j.broken) {
      if (brokeAt[k] < 0) brokeAt[k] = s;
      return;
    }
    const r = j.force.linear / specJoints[k].fracture!;
    if (r > peak[k]) { peak[k] = r; peakAt[k] = s; }
    maxRatio = Math.max(maxRatio, r);
    if (r > 0.9) over90++;
  });
  const z = bodies.map((b) => b.position[2]);
  const drops = columns.map((i) => startZ[i] - z[i]).sort((a, b) => a - b);
  perStep.push({ step: s, broken: brokeAt.filter((v) => v >= 0).length, maxRatio, over90, roof: roof.reduce((t, i) => t + z[i], 0) / roof.length, columnDrop: drops[drops.length >> 1] });
}
// Each storey's median drop by kind at the end (cm): settling a body shares with those it is joined to loads no joint
const endZ = bodies.map((b) => b.position[2]);
const drops = new Map<string, number[]>();
spec.bodies.forEach((b, i) => {
  if (b.mass === 0) return;
  const key = `${storey(startZ[i])} ${kind(i)}`;
  drops.set(key, [...(drops.get(key) ?? []), startZ[i] - endZ[i]]);
});
// Each joint's anchor gap at the end (m): how far its hard pull row is from holding
const rot = (q: readonly number[], v: readonly number[]): number[] => {
  const [x, y, z, w] = q;
  const t = [2 * (y * v[2] - z * v[1]), 2 * (z * v[0] - x * v[2]), 2 * (x * v[1] - y * v[0])];
  return [v[0] + w * t[0] + y * t[2] - z * t[1], v[1] + w * t[1] + z * t[0] - x * t[2], v[2] + w * t[2] + x * t[1] - y * t[0]];
};
const anchor = (i: number, local: readonly number[]) => rot(bodies[i].rotation, local).map((v, d) => v + bodies[i].position[d]);
const gap = specJoints.map((c) => {
  const pa = anchor(c.a!, c.anchorA), pb = anchor(c.b, c.anchorB);
  return Math.hypot(pa[0] - pb[0], pa[1] - pb[1], pa[2] - pb[2]);
});
if (courses) {
  for (const k of ['wall x', 'wall y', 'column', 'slab']) {
    const byZ = new Map<string, number[]>();
    spec.bodies.forEach((_, i) => {
      if (kind(i) !== k || startZ[i] > 7) return;
      const key = startZ[i].toFixed(2);
      byZ.set(key, [...(byZ.get(key) ?? []), startZ[i] - bodies[i].position[2]]);
    });
    console.log(`  ${k} drop by start height (cm, median / max, count): ${[...byZ].sort((x, y) => Number(x[0]) - Number(y[0])).map(([z, d]) => `${z}: ${(100 * [...d].sort((x, y) => x - y)[d.length >> 1]).toFixed(2)} / ${(100 * Math.max(...d)).toFixed(1)} (${d.length})`).join(', ')}`);
  }
}
world.destroy();

const settings = `iterations ${iterations}, scale ${scale}${optOut ? ', opt-out' : ''}${alpha ? `, alpha ${alpha}` : ''}${loadPenalty ? `, loadPenalty ${loadPenalty}` : ''}${gamma ? `, gamma ${gamma}` : ''}${betaLin ? `, betaLin ${betaLin}` : ''}${initialPenalty ? `, initialPenalty ${initialPenalty}` : ''}${margin ? `, contactMargin ${margin}` : ''}`;
const broken = brokeAt.flatMap((v, k) => (v >= 0 ? [k] : []));
const group = (keys: number[], by: (k: number) => string) => {
  const m = new Map<string, number>();
  for (const k of keys) m.set(by(k), (m.get(by(k)) ?? 0) + 1);
  return Object.fromEntries([...m].sort());
};
const jointStorey = (k: number) => `storey ${storey(Math.min(startZ[specJoints[k].a!], startZ[specJoints[k].b]))}`;
console.log(`${settings}: ${broken.length} joints broken in ${steps} steps`);
if (broken.length) {
  console.log(`  first at step ${Math.min(...broken.map((k) => brokeAt[k]))}, last at ${Math.max(...broken.map((k) => brokeAt[k]))}; by step ${JSON.stringify(group(broken, (k) => String(brokeAt[k]).padStart(2, '0')))}`);
  console.log(`  by storey ${JSON.stringify(group(broken, jointStorey))}; by pair ${JSON.stringify(group(broken, (k) => pair(specJoints[k])))}`);
}
// The intact joints' end-of-step load: the most loaded, where and when
const intact = joints.flatMap((_, k) => (brokeAt[k] < 0 ? [k] : [])).sort((x, y) => peak[y] - peak[x]);
const pct = (q: number) => peak[intact[Math.floor(q * (intact.length - 1))]];
console.log(`  intact joints' peak |λ_lin| / fracture: max ${pct(0).toFixed(3)}, 99th pct ${pct(0.01).toFixed(3)}, median ${pct(0.5).toFixed(3)}; above 0.9: ${intact.filter((k) => peak[k] > 0.9).length}, above 0.5: ${intact.filter((k) => peak[k] > 0.5).length}`);
const top = intact.slice(0, 40);
console.log(`  the 40 most loaded: by storey ${JSON.stringify(group(top, jointStorey))}, by pair ${JSON.stringify(group(top, (k) => pair(specJoints[k])))}, by peak step ${JSON.stringify(group(top, (k) => String(peakAt[k]).padStart(2, '0')))}`);
for (const r of perStep.filter((r) => r.step < 3 || (r.step + 1) % (steps > 60 ? 60 : 10) === 0)) console.log(`  step ${String(r.step).padStart(2)}: broken ${r.broken}, max load ${r.maxRatio.toFixed(3)}, above 0.9 ${r.over90}, roof ${r.roof.toFixed(3)} m, column median drop ${(100 * r.columnDrop).toFixed(2)} cm`);
const gaps = new Map<string, number[]>();
joints.forEach((_, k) => {
  if (brokeAt[k] >= 0) return;
  const key = `${pair(specJoints[k])} ${jointStorey(k)}`;
  gaps.set(key, [...(gaps.get(key) ?? []), gap[k]]);
});
console.log(`  intact joints' anchor gap at the end (mm, median / max): ${[...gaps].sort().filter(([key]) => /column|storey [01]/.test(key)).map(([key, g]) => `${key} ${(1000 * [...g].sort((x, y) => x - y)[g.length >> 1]).toFixed(1)} / ${(1000 * Math.max(...g)).toFixed(1)}`).join('; ')}`);
const kinds = ['column', 'slab', 'wall x', 'wall y', 'cornice'];
console.log(`  median drop at the end (cm), storey: ${kinds.join(' / ')}`);
for (let st = 0; st < 7; st++) {
  const row = kinds.map((k) => drops.get(`${st} ${k}`)).map((d) => (d ? (100 * [...d].sort((x, y) => x - y)[d.length >> 1]).toFixed(2) : '-'));
  if (row.some((v) => v !== '-')) console.log(`    ${st}: ${row.join(' / ')}`);
}
if (jsonPath) {
  writeFileSync(jsonPath, `${JSON.stringify({
    settings, steps, perStep,
    joints: specJoints.map((c, k) => ({ a: c.a, b: c.b, pair: pair(c), storey: storey(Math.min(startZ[c.a!], startZ[c.b])), fracture: c.fracture, brokeAt: brokeAt[k], peak: peak[k], peakAt: peakAt[k] })),
  })}\n`);
}
