// CCD bullets: contact events and rebound (STE-3732; FINDINGS 2026-12-04 "CCD bullets: the begin's impulse misses
// the stopping step, the rebound is the impact's warm start, and dense bullets at 100-200 m/s can pass"). Shots of a
// 10 cm box, a 5 cm sphere and a 10 cm hull cube, reporting contacts, at 50, 100 and 200 m/s and density 1 and 1000,
// into a 2 cm fixed box wall and a static mesh wall (one-sided), with `ccd: true` and the World's gravity. Per shot,
// over 12 steps:
//
//   hit       the first step the shot's speed is under 10% of its own, its centre not past the wall
//   passed    its centre more than 1 cm past the wall's plane at any step
//   begins    begin events for it (a hit should have exactly one)
//   begin     the begin's impulse over m·v (since STE-3732 with CCD's pending pushes: the steps before it included)
//   before    the pair's contacts' Σ|λ|·dt over m·v in the steps before the begin (all speculative, open), of which
//             the begin now holds all (before STE-3732 the two summed to the stop; that sum column is gone)
//   rebound   the most the shot moves back out after the hit (m/s)
//
// Exact on the GPU given a device; run alone for repeatable numbers (other GPU work changes nothing here but time).
//
//   node --experimental-transform-types --no-warnings scripts/ccd-bullets.ts [densities] [speeds]

import { type Body, type ContactEvent, type Quat, type Vec3, World } from '../src/lib/index.ts';
import { device, skip } from '../tests-gpu/device.ts';
import { gridMesh } from '../tests/helpers/meshes.ts';

if (skip || !device) {
  console.log(`skipped: ${skip}`);
  process.exit(0);
}
const gpu = device;
const densities = (process.argv[2] ?? '1,1000').split(',').map(Number);
const speeds = (process.argv[3] ?? '50,100,200').split(',').map(Number);
const R = 0.05, S = Math.SQRT1_2, DT = 1 / 60;
const CUBE: number[] = [];
for (let k = 0; k < 8; k++) CUBE.push(k & 1 ? R : -R, k & 2 ? R : -R, k & 4 ? R : -R);
type Kind = 'box' | 'sphere' | 'hull';

async function shot(wall: 'box' | 'mesh', kind: Kind, speed: number, density: number) {
  const world = await World.create({ device: gpu, maxBodies: 8, ccd: true });
  try {
    world.addBox({ size: [40, 1, 40], position: [0, -0.5, 0], fixed: true });
    if (wall === 'box') world.addBox({ size: [0.02, 4, 4], position: [0, 2, 0], fixed: true });
    else world.addStaticMesh(gridMesh(4, 4, 1), { position: [0, 2, 0], rotation: [0, 0, -S, S] as Quat });
    const common = { position: [2 + 0.5 * speed * DT, 2, 0] as Vec3, velocity: [-speed, 0, 0] as Vec3, density, reportContacts: true };
    const b: Body = kind === 'box' ? world.addBox({ size: [2 * R, 2 * R, 2 * R], ...common })! : kind === 'sphere' ? world.addSphere({ radius: R, ...common })! : world.addHull({ points: CUBE, ...common })!;
    const mv = density * (kind === 'sphere' ? (4 / 3) * Math.PI * R ** 3 : (2 * R) ** 3) * speed;
    const events: ContactEvent[] = [];
    world.onContact((e) => events.push(e));
    let hit = -1, passed = false, rebound = 0;
    const pushes: number[] = [0];
    for (let s = 1; s <= 12; s++) {
      world.step();
      await world.read();
      const contacts = (await world.solver.readContactList()).filter((c) => c.a === b.index || c.b === b.index);
      pushes.push(contacts.reduce((t, c) => t + Math.abs(c.lam[0]), 0) * DT);
      if (b.position[0] < -0.01) passed = true;
      if (hit < 0 && !passed && Math.abs(b.velocity[0]) < 0.1 * speed) hit = s;
      if (hit > 0) rebound = Math.max(rebound, b.velocity[0]);
    }
    const begins = events.filter((e) => e.type === 'begin');
    const first = begins[0];
    const before = first ? pushes.slice(1, first.step).reduce((t, p) => t + p, 0) : Number.NaN;
    return { hit, passed, begins: begins.length, begin: first ? first.impulse / mv : Number.NaN, before: before / mv, rebound };
  } finally {
    world.destroy();
  }
}

const f = (x: number) => (Number.isNaN(x) ? '-' : x.toFixed(3));
console.log('| density | wall | shot | m/s | hit | passed | begins | begin / m·v | before / m·v | rebound m/s |');
console.log('|---|---|---|---|---|---|---|---|---|---|');
let hits = 0, reported = 0, passes = 0;
for (const density of densities) for (const wall of ['box', 'mesh'] as const) for (const kind of ['box', 'sphere', 'hull'] as Kind[]) for (const speed of speeds) {
  const r = await shot(wall, kind, speed, density);
  if (r.hit > 0) { hits++; if (r.begins === 1) reported++; }
  if (r.passed) passes++;
  console.log(`| ${density} | ${wall} | ${kind} | ${speed} | ${r.hit > 0 ? r.hit : '-'} | ${r.passed ? 'yes' : ''} | ${r.begins} | ${f(r.begin)} | ${f(r.before)} | ${r.hit > 0 ? r.rebound.toFixed(3) : '-'} |`);
}
console.log(`\nhits ${hits}, of them with exactly one begin ${reported}; shots past the wall ${passes}`);
