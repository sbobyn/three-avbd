// The start-at-rest rule and particles (STE-3773, 2026-12-06; docs/FINDINGS.md 2026-12-06 "Start at rest holds a soft
// body up"), measured through the public World API with World `startAtRest` true (the default: rigid bodies and
// particles), 'rigid' (rigid bodies only) and false (nothing). Recorded, not bounded: the bounds are
// tests-gpu/rest-start.gpu.test.ts'. Each scene is its page's own module and settings.
//
//   fall    Released from rest with nothing near: a jelly-pour cube (E 1e5 Pa), the same cube at 1e7 Pa, a cloth-pile
//           sheet (addCloth's defaults) and a tablecloth-stiff sheet (2e4 N/m, strain limit 2%). The centre's drop at
//           0.25, 0.5 and 1 s over ½gt².
//   beam    The NeDO cantilever at 100:1 (examples/nedo-beams-scene.ts): tip deflection over 5 to 6 s.
//   pile    The cloth pile, 8 sheets, 6 s: every sheet's mean height at 0.5, 1, 2 and 6 s, the mean and fastest
//           particle speed over the last second, the closest pair.
//   table   One laid table: 2 s still (the cloth's mean and lowest height, its border row's mean height, the fastest
//           particle and prop over the last half second), then the fast pull to 4 s (the props' largest and mean
//           horizontal travel).
//   flag    Four flags: 4 s without wind (the free edge's mean drop below where it started at 0.5, 1, 2 and 4 s, and
//           the fastest particle at 4 s), then in the page's wind for 4 s (mean particle speed over the last second);
//           and as the page starts them, in the wind from the first step (the same, and a corner's sideways move).
//   jelly   The jelly pour, 64 cubes, each wave as the page pours it, to 4 s after the last: the heap's top, the mean
//           and fastest particle speed over the last second, the cubes' mean height.
//
// M4 Max, headless Dawn only (nothing here is a claim for the M1 or the GTX 1080).
//
// Run: node --experimental-transform-types --no-warnings scripts/rest-start.ts [fall,beam,pile,table,flag,jelly] [--json <file>]
import { writeFileSync } from 'node:fs';
import * as THREE from 'three';
import { buildClothPile, closestPair, worldOptions as pileOptions } from '../examples/cloth-pile-scene.ts';
import { buildFlagField, FLAG, FLAG_PARTICLES, vertexAt as flagVertex, WIND, worldOptions as flagOptions } from '../examples/flag-field-scene.ts';
import { JELLY, JellyPour, LATTICE, POUR, RADIUS, worldOptions as jellyOptions } from '../examples/jelly-pour-scene.ts';
import { buildNedoBeams, deflectionOf, REFERENCE, worldOptions as beamOptions } from '../examples/nedo-beams-scene.ts';
import { buildTablecloth, CLOTH, CLOTH_Y, PULL, vertexAt as tableVertex, worldOptions as tableOptions } from '../examples/tablecloth-scene.ts';
import { type ParticleSet, World } from '../src/lib/index.ts';
import { device, skip } from '../tests-gpu/device.ts';

if (!device) {
  console.log(`skipped: ${skip}`);
  process.exit(0);
}
const gpu: GPUDevice = device;
const args = process.argv.slice(2);
const jsonAt = args.indexOf('--json');
const jsonPath = jsonAt >= 0 ? args.splice(jsonAt, 2)[1] : null;
const parts = (args[0] ?? 'fall,beam,pile,table,flag,jelly').split(',');
const info = gpu.adapterInfo;
console.log(`adapter: ${[info?.vendor, info?.architecture, info?.description].filter(Boolean).join(' · ') || 'unknown'}`);

type Mode = true | 'rigid' | false;
const MODES: readonly Mode[] = [true, 'rigid', false];
const rows: Record<string, unknown>[] = [];
const note = (row: Record<string, unknown>) => { rows.push(row); console.log(JSON.stringify(row)); };
const round = (v: number, digits = 4) => Number(v.toFixed(digits));

/** Mean height, lowest height, mean and fastest speed, and finiteness of `sets`' particles as last read. */
function stats(sets: readonly ParticleSet[]) {
  let y = 0, low = Infinity, speed = 0, fastest = 0, n = 0, finite = true;
  for (const set of sets) {
    const p = set.positions, v = set.velocities;
    for (let i = 0; i < p.length; i += 3) {
      if (!Number.isFinite(p[i] + p[i + 1] + p[i + 2])) finite = false;
      const s = Math.hypot(v[i], v[i + 1], v[i + 2]);
      y += p[i + 1]; low = Math.min(low, p[i + 1]); speed += s; fastest = Math.max(fastest, s); n++;
    }
  }
  return { y: y / n, low, speed: speed / n, fastest, finite };
}
async function steps(world: World, n: number, before?: (k: number) => void) {
  for (let k = 0; k < n; k++) { before?.(k); world.step(); }
  await world.read();
  if (world.error) throw world.error;
}

async function fall(mode: Mode) {
  const g = 9.81;
  const cases: [string, (world: World) => ParticleSet][] = [
    ['jelly cube 1e5 Pa', (world) => cube(world, 1e5)],
    ['jelly cube 1e7 Pa', (world) => cube(world, 1e7)],
    ['cloth sheet, defaults', (world) => world.addCloth(new THREE.PlaneGeometry(1, 1, 31, 31), { matrix: new THREE.Matrix4().makeRotationX(-Math.PI / 2).setPosition(0, 20, 0), density: 0.2 })!.set],
    ['cloth sheet, 2e4 N/m', (world) => world.addCloth(new THREE.PlaneGeometry(1, 1, 31, 31), { matrix: new THREE.Matrix4().makeRotationX(-Math.PI / 2).setPosition(0, 20, 0), density: CLOTH.density, stretch: CLOTH.stretch, bending: CLOTH.bending, strainLimit: CLOTH.strainLimit })!.set],
  ];
  function cube(world: World, youngs: number) {
    const positions = Float64Array.from(LATTICE.positions, (v, q) => v + (q % 3 === 1 ? 20 : 0));
    const masses = new Float64Array(positions.length / 3).fill((JELLY.density * JELLY.side ** 3) / (positions.length / 3));
    const set = world.addParticles({ positions, masses, radius: RADIUS })!;
    world.addTets(set, LATTICE.tets, { youngs, poisson: JELLY.poisson });
    return set;
  }
  for (const [name, make] of cases) {
    const world = await World.create({ device: gpu, maxBodies: 2, maxParticles: 1024, dt: 1 / 120, iterations: 10, startAtRest: mode });
    try {
      const set = make(world);
      const start = (await world.read(), stats([set]).y);
      const ratios: number[] = [];
      let done = 0;
      for (const t of [0.25, 0.5, 1]) {
        await steps(world, Math.round(t * 120) - done);
        done = Math.round(t * 120);
        ratios.push(round((start - stats([set]).y) / (0.5 * g * t * t)));
      }
      note({ part: 'fall', mode, body: name, 'drop over ½gt² at 0.25, 0.5, 1 s': ratios, finite: stats([set]).finite });
    } finally { world.destroy(); }
  }
}

async function beam(mode: Mode) {
  const world = await World.create({ device: gpu, ...beamOptions(1, { startAtRest: mode }) });
  try {
    const { stiffness } = buildNedoBeams(world, 1, 100).pairs[0];
    const per = Math.round(0.25 / world.dt);
    let late = 0, deepest = 0, at2 = 0;
    for (let read = 1; read <= 24; read++) {
      await steps(world, per);
      const d = deflectionOf(stiffness);
      deepest = Math.max(deepest, d);
      if (read === 8) at2 = d;
      if (read > 20) late += d / 4;
    }
    note({ part: 'beam', mode, 'tip mm over 5–6 s': round(1e3 * late, 1), 'reference mm': round(1e3 * REFERENCE.stiffness[100], 1), 'deepest mm': round(1e3 * deepest, 1), 'at 2 s mm': round(1e3 * at2, 1) });
  } finally { world.destroy(); }
}

async function pile(mode: Mode) {
  const world = await World.create({ device: gpu, ...pileOptions(8), startAtRest: mode });
  try {
    const scene = buildClothPile(world, 8);
    const sets = scene.sheets.map((s) => s.set);
    const heights: number[] = [];
    let done = 0, speed = 0, fastest = 0, reads = 0, finite = true;
    for (const t of [0.5, 1, 2, 5]) {
      await steps(world, Math.round(t * 120) - done);
      done = Math.round(t * 120);
      heights.push(round(stats(sets).y));
    }
    for (let k = 0; k < 12; k++) {
      await steps(world, 10);
      const s = stats(sets);
      speed += s.speed; fastest = Math.max(fastest, s.fastest); reads++; finite &&= s.finite;
    }
    heights.push(round(stats(sets).y));
    const close = closestPair(scene.sheets, 4 * scene.radius, 2 * scene.radius);
    note({ part: 'pile', mode, sheets: 8, 'mean height m at 0.5, 1, 2, 5, 6 s': heights, 'mean speed m/s over 5–6 s': round(speed / reads, 5), 'fastest m/s over 5–6 s': round(fastest), 'closest pair over 2r': round(close.min / (2 * scene.radius), 3), 'pairs under 2r': close.under, finite });
  } finally { world.destroy(); }
}

async function table(mode: Mode) {
  const world = await World.create({ device: gpu, ...tableOptions(1), startAtRest: mode });
  try {
    const scene = buildTablecloth(world, 1);
    const map = scene.cloth.topology.renderToParticle;
    const border = Array.from({ length: CLOTH.n }, (_, j) => map[tableVertex(0, CLOTH.n - 1, j)]);
    const borderY = () => border.reduce((sum, i) => sum + scene.cloth.set.positions[3 * i + 1], 0) / border.length;
    await steps(world, 180, (k) => scene.frame(k / 120, null));
    let fastest = 0, fastestProp = 0;
    for (let k = 0; k < 6; k++) {
      await steps(world, 10, (s) => scene.frame((180 + 10 * k + s) / 120, null));
      fastest = Math.max(fastest, stats([scene.cloth.set]).fastest);
      for (const prop of scene.props) fastestProp = Math.max(fastestProp, Math.hypot(...prop.velocity));
    }
    const still = stats([scene.cloth.set]);
    const row = { 'cloth mean height − rest mm': round(1e3 * (still.y - CLOTH_Y), 3), 'lowest − rest mm': round(1e3 * (still.low - CLOTH_Y), 3), 'far border row − rest mm': round(1e3 * (borderY() - CLOTH_Y), 3), 'fastest particle m/s over 1.5–2 s': round(fastest), 'fastest prop m/s': round(fastestProp) };
    const from = scene.props.map((prop) => [...prop.position]);
    const pull = { start: 2, speed: PULL.fast };
    await steps(world, 240, (k) => scene.frame((240 + k) / 120, pull));
    const travel = scene.props.map((prop, i) => Math.hypot(prop.position[0] - from[i][0], prop.position[2] - from[i][2]));
    note({ part: 'table', mode, ...row, 'fast pull: props\' largest travel m': round(Math.max(...travel)), 'mean travel m': round(travel.reduce((a, b) => a + b, 0) / travel.length), 'props moved over 5 cm': travel.filter((d) => d > 0.05).length, finite: stats([scene.cloth.set]).finite });
  } finally { world.destroy(); }
}

async function flag(mode: Mode) {
  const world = await World.create({ device: gpu, ...flagOptions(4), startAtRest: mode });
  try {
    const scene = buildFlagField(world, 4, 0);
    const set = scene.cloth.set;
    const map = scene.cloth.topology.renderToParticle;
    const edge: number[] = [];
    for (let f = 0; f < 4; f++) for (let j = 0; j < FLAG.ny; j++) edge.push(map[flagVertex(f, FLAG.nx - 1, j)]);
    await world.read();
    const edgeY = () => edge.reduce((sum, i) => sum + set.positions[3 * i + 1], 0) / edge.length;
    const start = edgeY();
    const drops: number[] = [];
    let done = 0;
    for (const t of [0.5, 1, 2, 4]) {
      await steps(world, Math.round(t * 120) - done);
      done = Math.round(t * 120);
      drops.push(round(start - edgeY()));
    }
    const calm = stats([set]);
    scene.setWind(WIND.speed);
    await steps(world, 360);
    let speed = 0, reads = 0;
    for (let k = 0; k < 12; k++) { await steps(world, 10); speed += stats([set]).speed; reads++; }
    // The page's own start: the wind on from the first step
    const page = await World.create({ device: gpu, ...flagOptions(4), startAtRest: mode });
    let pageSpeed = 0, sway = 0;
    try {
      const windy = buildFlagField(page, 4);
      const pageMap = windy.cloth.topology.renderToParticle;
      const tip = pageMap[flagVertex(0, FLAG.nx - 1, 0)];
      await page.read();
      const z0 = windy.cloth.set.positions[3 * tip + 2];
      await steps(page, 360);
      for (let k = 0; k < 12; k++) {
        await steps(page, 10);
        pageSpeed += stats([windy.cloth.set]).speed / 12;
        sway = Math.max(sway, Math.abs(windy.cloth.set.positions[3 * tip + 2] - z0));
      }
    } finally { page.destroy(); }
    note({ part: 'flag', mode, 'wind 9 m/s from the first step: mean speed m/s over 3–4 s': round(pageSpeed), 'first flag\'s top corner, largest sideways move m over 3–4 s': round(sway), flags: 4, particles: 4 * FLAG_PARTICLES, 'no wind: free edge drop m at 0.5, 1, 2, 4 s': drops, 'fastest m/s at 4 s': round(calm.fastest), 'wind 9 m/s: mean speed m/s over 3–4 s': round(speed / reads), finite: stats([set]).finite });
  } finally { world.destroy(); }
}

async function jelly(mode: Mode) {
  const count = 64;
  const world = await World.create({ device: gpu, ...jellyOptions(count), startAtRest: mode });
  try {
    const pour = new JellyPour(world, count);
    const per = Math.round(POUR.every * 120);
    let above = 0;
    while (pour.remaining > 0) {
      pour.pourWave(above);
      await steps(world, per);
      above = pour.top();
    }
    const sets = () => pour.cubes.map((c) => c.set);
    await steps(world, 360);
    let speed = 0, fastest = 0, reads = 0, finite = true;
    for (let k = 0; k < 12; k++) {
      await steps(world, 10);
      const s = stats(sets());
      speed += s.speed; fastest = Math.max(fastest, s.fastest); reads++; finite &&= s.finite;
    }
    const end = stats(sets());
    note({ part: 'jelly', mode, cubes: count, 'heap top m': round(pour.top()), 'mean height m': round(end.y), 'lowest centre m': round(end.low), 'mean speed m/s over the last second': round(speed / reads, 5), 'fastest m/s': round(fastest), finite });
  } finally { world.destroy(); }
}

const all: Record<string, (mode: Mode) => Promise<void>> = { fall, beam, pile, table, flag, jelly };
for (const part of parts) {
  if (!all[part]) throw new Error(`unknown part ${part}`);
  for (const mode of MODES) await all[part](mode);
}
if (jsonPath) writeFileSync(jsonPath, JSON.stringify({ date: new Date().toISOString().slice(0, 10), adapter: info?.description ?? 'unknown', note: 'headless Dawn, M4 Max; other GPU work on the machine not controlled', rows }, null, 2) + '\n');
process.exit(0);
