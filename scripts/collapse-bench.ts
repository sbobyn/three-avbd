// The three-destruction collapse bench on our World (STE-3664): their `bench/collapse-building.json`
// (a scene spec, version 1, z up, with a `destruction` sidecar: run length and timed impulses; read
// it in place, it is not copied here). Loads it into a World through the public calls in the scene
// loader's order (src/scene/world3d.ts), runs it headless and prints, each second: joints broken,
// bodies fallen 0.5 m or more, the roof slabs' mean height; then step time (each step waited for:
// median and worst; and the 600 steps pipelined, waited for every 10). Run from the repo root:
//   node --experimental-transform-types --no-warnings scripts/collapse-bench.ts <collapse-building.json>
//     [--iterations N] [--alpha A] [--load-penalty S] [--initial-penalty P] [--steps N] [--json out.json]
// (--alpha and --load-penalty: the opt-in joint tuning, World.create({ joints }), STE-3697; --initial-penalty:
// joints.initialPenalty, STE-3664; --steps: stop early)
// What is mapped and how (docs/FINDINGS.md 2026-12-04, STE-3664):
// - bodies: boxes as boxes, hulls as native hulls (`requireHulls`: a box fallback is refused), each
//   with the file's mass and principal inertia; a hull's points are already in its principal frame,
//   so its shape is placed with no centre or rotation offset. The World loader refuses hulls, so the
//   script makes the bodies itself, in spec order, as the loader does, after checking with
//   `worldUnsupported` that nothing else in the file would be refused.
// - joints: `fracture` (N) is `breakForce` and `fractureLinear` is `breakOnPull`, as the loader maps
//   them; ball joints (`stiffnessAng: 0`), hard (`stiffnessLin: null`). `torqueArm` is ignored (the
//   World works out its own; a ball joint's angular break does not apply).
// - impulses: `applyImpulse(impulse, point)` (N·s at a world point) before step `step`.
// Numbers are this machine's (the M4 Max's) only.
import { readFileSync, writeFileSync } from 'node:fs';
import { type Body, type Joint, World } from '../src/lib/index.ts';
import type { HullShape } from '../src/avbd3d/hull.ts';
import { sceneWorldOptions, worldUnsupported } from '../src/scene/world3d.ts';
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
const iterations = option('--iterations');
const alpha = option('--alpha');
const loadPenalty = option('--load-penalty');
const initialPenalty = option('--initial-penalty');
const stepsArg = option('--steps');
const jsonPath = option('--json');
const tuning = alpha || loadPenalty || initialPenalty ? { joints: { ...(alpha ? { alpha: Number(alpha) } : {}), ...(loadPenalty ? { loadPenalty: Number(loadPenalty) } : {}), ...(initialPenalty ? { initialPenalty: Number(initialPenalty) } : {}) } } : {};
const settings = { requireHulls: true, ...(iterations ? { iterations: Number(iterations) } : {}), ...tuning };
const path = args[0];
if (!path) throw new Error('usage: collapse-bench.ts <collapse-building.json> [--iterations N] [--alpha A] [--load-penalty S] [--initial-penalty P] [--steps N] [--json out.json]');

type Vec3 = [number, number, number];
interface Sidecar { steps: number; dt: number; breakForce: number[]; impulses: { step: number; body: number; impulse: Vec3; point: Vec3 }[] }
const file = JSON.parse(readFileSync(path, 'utf8')) as SceneSpec3D & { destruction: Sidecar };
const { destruction, ...rest } = file;
const spec = validateSceneSpec(rest) as SceneSpec3D;
// Nothing but the hulls would be refused by the World loader
const unsupported = worldUnsupported({ ...spec, bodies: spec.bodies.map((b) => (b.shape === 'hull' ? { ...b, shape: 'box' as const, hull: undefined } : b)) });
if (unsupported) throw new Error(`the World loader would refuse ${unsupported.at}: ${unsupported.why}`);

const info = gpu.adapterInfo;
const adapter = [info?.vendor, info?.architecture, info?.description].filter(Boolean).join(' · ') || 'unknown';
console.log(`adapter: ${adapter}`);
const hullCount = spec.bodies.filter((b) => b.shape === 'hull').length;
console.log(`${spec.name}: ${spec.bodies.length} bodies (${spec.bodies.filter((b) => b.mass === 0).length} fixed, ${hullCount} hulls in ${spec.hulls.length} shapes), ${spec.constraints.length} joints, ${destruction.impulses.length} impulses, ${destruction.steps} steps of ${destruction.dt.toFixed(5)} s`);

const world = await World.create({ device: gpu, ...sceneWorldOptions(spec), ...settings });
const steps = stepsArg ? Number(stepsArg) : destruction.steps;
world.dt = destruction.dt;
console.log(`World: iterations ${world.solver.params.iterations}, dt ${world.dt.toFixed(5)}, hull collisions ${world.capabilities.hullCollisions}, joint tuning ${JSON.stringify(tuning.joints ?? 'none')}`);

// Each spec hull once, in its own principal frame (the file's poses are the principal frames)
const shapes = spec.hulls.map((h): HullShape => ({
  vertices: Float32Array.from(h.vertices),
  faces: h.faces.map((f) => ({ normal: [...f.normal], d: f.d, verts: [...f.verts] })),
  edges: h.edges.map((e) => [...e]),
  volume: h.volume, moments: [...h.moments], size: [...h.size], radius: h.radius, center: [0, 0, 0], rotation: [0, 0, 0, 1],
}));
const bodies = spec.bodies.map((b, i): Body => {
  const options = {
    position: b.position, rotation: b.rotation, velocity: b.velocity, angularVelocity: b.angularVelocity, friction: b.friction,
    ...(b.mass > 0 ? { massProperties: { mass: b.mass, moments: b.inertia } } : { fixed: true }),
  };
  const body = b.shape === 'hull' ? world.addHull({ ...options, shape: shapes[b.hull!] }) : world.addBox({ ...options, size: b.size });
  if (!body) throw new Error(`bodies[${i}]: no free slot`);
  return body;
});
const joints = spec.constraints.map((c, i): Joint => {
  if (c.type !== 'joint' || c.stiffnessAng !== 0 || c.a === null) throw new Error(`constraints[${i}]: only ball joints between bodies are mapped here`);
  return world.addJoint(bodies[c.a], bodies[c.b], { type: 'ball', anchorA: c.anchorA, anchorB: c.anchorB, ...(c.fracture !== null ? { breakForce: c.fracture } : {}), ...(c.fractureLinear ? { breakOnPull: true } : {}) });
});
world.flushCommands();
await gpu.queue.onSubmittedWorkDone();

const start = spec.bodies.map((b) => b.position[2]);
const slab = (b: SceneSpec3D['bodies'][number]) => b.shape === 'box' && b.mass > 0 && b.size[0] === 4 && b.size[2] === 4;
const roofZ = Math.max(...spec.bodies.filter(slab).map((b) => b.position[2]));
const kind = (b: SceneSpec3D['bodies'][number]) => b.mass === 0 ? 'ground' : b.shape === 'hull' ? 'cornice' : slab(b) ? 'slab' : b.size[1] > 2 ? 'column' : b.size[0] > 1 ? 'wall' : 'crate';
const roof = spec.bodies.flatMap((b, i) => (slab(b) && Math.abs(b.position[2] - roofZ) < 1e-6 ? [i] : []));
const byStep = new Map<number, Sidecar['impulses']>();
for (const p of destruction.impulses) byStep.set(p.step, [...(byStep.get(p.step) ?? []), p]);

interface Row { second: number; broken: number; fallen: number; byKind: Record<string, number>; sag: Record<string, number>; roof: number; finite: boolean }
const rows: Row[] = [];
const report = async (second: number) => {
  await world.read();
  const z = bodies.map((b) => b.position[2]);
  const row = {
    second,
    broken: joints.filter((j) => j.broken).length,
    fallen: z.filter((v, i) => spec.bodies[i].mass > 0 && start[i] - v >= 0.5).length,
    byKind: {} as Record<string, number>,
    sag: {} as Record<string, number>,
    roof: roof.reduce((t, i) => t + z[i], 0) / roof.length,
    finite: bodies.every((b) => [...b.position, ...b.velocity].every(Number.isFinite)),
  };
  // Fallen bodies by kind, and each kind's median drop (m)
  const drops = new Map<string, number[]>();
  z.forEach((v, i) => {
    const k = kind(spec.bodies[i]);
    if (k === 'ground') return;
    if (start[i] - v >= 0.5) row.byKind[k] = (row.byKind[k] ?? 0) + 1;
    drops.set(k, [...(drops.get(k) ?? []), start[i] - v]);
  });
  for (const [k, d] of drops) row.sag[k] = d.sort((a, b) => a - b)[d.length >> 1];
  rows.push(row);
  console.log(`${second} s: ${row.broken} joints broken, ${row.fallen} bodies fallen 0.5 m+ (${Object.entries(row.byKind).map(([k, n]) => `${k} ${n}`).join(', ') || 'none'}), median drop ${Object.entries(row.sag).map(([k, d]) => `${k} ${(100 * d).toFixed(1)} cm`).join(', ')}, roof slabs at ${row.roof.toFixed(3)} m (from ${roofZ.toFixed(3)})${row.finite ? '' : ', NON-FINITE'}`);
};

// Run 1: each step waited for (the per-step time), reading every second (not timed)
const per: number[] = [];
const perSecond = Math.round(1 / destruction.dt);
for (let s = 0; s < steps; s++) {
  for (const p of byStep.get(s) ?? []) bodies[p.body].applyImpulse(p.impulse, p.point);
  const t0 = performance.now();
  world.step();
  await gpu.queue.onSubmittedWorkDone();
  per.push(performance.now() - t0);
  if ((s + 1) % perSecond === 0) await report((s + 1) / perSecond);
}
const sorted = [...per].sort((a, b) => a - b);
const median = sorted[Math.floor(sorted.length / 2)];
const worst = sorted[sorted.length - 1];
const worstAt = per.indexOf(worst);
console.log(`step, each waited for: median ${median.toFixed(2)} ms, worst ${worst.toFixed(2)} ms (step ${worstAt}), p95 ${sorted[Math.floor(0.95 * sorted.length)].toFixed(2)} ms; first second ${[...per.slice(0, perSecond)].sort((a, b) => a - b)[perSecond >> 1].toFixed(2)} ms median`);
const storage = world.contactStorage;
world.destroy();

// Run 2: a fresh World, the same 600 steps pipelined (waited for every 10), no reads
if (steps < destruction.steps) process.exit(0);
const again = await World.create({ device: gpu, ...sceneWorldOptions(spec), ...settings });
again.dt = destruction.dt;
const bodies2 = spec.bodies.map((b) => {
  const options = { position: b.position, rotation: b.rotation, velocity: b.velocity, angularVelocity: b.angularVelocity, friction: b.friction, ...(b.mass > 0 ? { massProperties: { mass: b.mass, moments: b.inertia } } : { fixed: true }) };
  return (b.shape === 'hull' ? again.addHull({ ...options, shape: shapes[b.hull!] }) : again.addBox({ ...options, size: b.size }))!;
});
for (const c of spec.constraints) if (c.type === 'joint' && c.a !== null) again.addJoint(bodies2[c.a], bodies2[c.b], { type: 'ball', anchorA: c.anchorA, anchorB: c.anchorB, ...(c.fracture !== null ? { breakForce: c.fracture } : {}), ...(c.fractureLinear ? { breakOnPull: true } : {}) });
again.flushCommands();
await gpu.queue.onSubmittedWorkDone();
const t1 = performance.now();
for (let s = 0; s < destruction.steps; s++) {
  for (const p of byStep.get(s) ?? []) bodies2[p.body].applyImpulse(p.impulse, p.point);
  again.step();
  if ((s + 1) % 10 === 0) await gpu.queue.onSubmittedWorkDone();
}
await gpu.queue.onSubmittedWorkDone();
const pipelined = (performance.now() - t1) / destruction.steps;
again.destroy();
console.log(`step, pipelined over ${destruction.steps}: ${pipelined.toFixed(2)} ms mean`);

if (jsonPath) {
  writeFileSync(jsonPath, `${JSON.stringify({
    scene: spec.name, adapter, iterations: iterations ? Number(iterations) : 'default', tuning: tuning.joints ?? null, dt: destruction.dt, rows,
    stepMs: { median, worst, worstAt, p95: sorted[Math.floor(0.95 * sorted.length)], pipelinedMean: pipelined }, contactStorage: storage,
  }, null, 2)}\n`);
}
