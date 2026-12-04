// Cloth tethers on the GPU (2026-12-04, STE-3653; World.addCloth `tethers`, src/lib/cloth-tethers.ts;
// docs/FINDINGS.md "Cloth tethers"), read after every step. Bounds are the measured values
// (scripts/cloth-tethers.ts, docs/measurements/cloth-tethers-2026-12-04.json, M4 Max) plus about 10%:
//
//   pull     scripts/cloth-pull.ts' strip (64 particles, 2e4 N/m, limit 2%, 10 iterations, no gravity)
//            pulled at 6 m/s for 0.5 s by its first particle: without tethers the far end peaks at
//            2.07 times the grip's speed (51.8% strain); with the library's tethers 1.028 times
//            (2.24%), bounds 1.13 and 2.5%. Its 64 × 64 sheet (addCloth, the grip column as anchors):
//            1.195 times and 18.9% (bounds 1.31 and 20.8%; 2.09 times and 73.9% without).
//   flag     tests-gpu/aero.gpu.test.ts' flag (20 iterations, limit 2%, hoist corners pinned, 12 m/s)
//            with tethers from its two pins: the release (first 1 s) peaks at 2.25% (3.83% without;
//            bound 2.5%).
//   garment  The garment crowd (16 figures walking, 2 s, posed every step, 10 iterations) with tethers
//            from every collar and waistband: capes 2.10% and skirts 1.81% in the first second,
//            capes 2.12% and skirts 2.32% after (bounds 2.3%, 2.0%, 2.35%, 2.55%; the crowd without:
//            2.44%, 1.81%, 2.25%, 2.33%, tests-gpu/garment-crowd.gpu.test.ts); pins within 1e-6 m of
//            the skin, nothing inside a proxy, the deepest within 5 mm of resting contact.

import assert from 'node:assert/strict';
import * as THREE from 'three/webgpu';
import { buildGarmentCrowd, worldOptions } from '../examples/garment-crowd-scene.ts';
import { CLOTH, clothGeometry, tableLayout } from '../examples/tablecloth-scene.ts';
import { type ParticleSet, World } from '../src/lib/index.ts';
import { TETHER_STIFFNESS } from '../src/lib/cloth.ts';
import { clothTethers } from '../src/lib/cloth-tethers.ts';
import { gpuTest } from './device.ts';
import { check, pinLocals, worstStart } from './garment-crowd-check.ts';

const DT = 1 / 120;
const PULL = { speed: 6, ramp: 0.05, seconds: 0.5 } as const;
const gripX = (t: number) => (t < PULL.ramp ? -(0.5 * PULL.speed * t * t) / PULL.ramp : -(0.5 * PULL.speed * PULL.ramp + PULL.speed * (t - PULL.ramp)));

function strainOf(p: ArrayLike<number>, edges: ArrayLike<number>, rest: ArrayLike<number>): number {
  let worst = 0;
  for (let e = 0; e < edges.length; e += 2) {
    const [a, b] = [3 * edges[e], 3 * edges[e + 1]];
    worst = Math.max(worst, Math.hypot(p[a] - p[b], p[a + 1] - p[b + 1], p[a + 2] - p[b + 2]) / rest[e / 2] - 1);
  }
  return worst;
}
const restOf = (p: ArrayLike<number>, edges: ArrayLike<number>) => Float64Array.from({ length: edges.length / 2 }, (_, e) => {
  const [a, b] = [3 * edges[2 * e], 3 * edges[2 * e + 1]];
  return Math.hypot(p[a] - p[b], p[a + 1] - p[b + 1], p[a + 2] - p[b + 2]);
});

/** Pull `set` by the particles `grip` (one a row; `far` the far end's) at 6 m/s for 0.5 s: the far end's peak speed over the grip's, and the largest strain. */
async function pull(world: World, set: ParticleSet, grip: number[], far: number[], edges: ArrayLike<number>) {
  const target = world.addTargets(1, new Float32Array([0, 0, 0, 0, 0, 0, 1]))!;
  world.attach(set, grip, target.target(0), { stiffness: 'pin' });
  const rest = restOf(set.positions, edges);
  let overshoot = 0;
  let strain = 0;
  for (let k = 1; k <= PULL.seconds / DT; k++) {
    target.setPoses(new Float32Array([gripX(k * DT), 0, 0, 0, 0, 0, 1]));
    world.step();
    await world.read();
    let mean = 0;
    for (const i of far) mean += set.velocities[3 * i];
    overshoot = Math.max(overshoot, -mean / far.length / PULL.speed);
    strain = Math.max(strain, strainOf(set.positions, edges, rest));
    assert.ok(set.positions.every(Number.isFinite), `finite at step ${k}`);
  }
  assert.equal(world.error, null);
  return { overshoot, strain };
}

gpuTest('tethers: a pulled strip and sheet follow the grip instead of overshooting it (read every step)', async (device) => {
  const strip = async (tethers: boolean) => {
    const world = await World.create({ device, maxBodies: 1, maxParticles: 64, maxTargets: 1, dt: DT, iterations: 10, gravity: [0, 0, 0] });
    try {
      const positions = new Float32Array(3 * 64);
      for (let i = 0; i < 64; i++) positions[3 * i] = 0.02 * i;
      const set = world.addParticles({ positions, mass: 7.75e-5, radius: 0.01 })!;
      const edges: number[] = [];
      for (let i = 0; i < 63; i++) edges.push(i, i + 1);
      world.addDistanceConstraints(set, edges, { stiffness: 2e4, strainLimit: 0.02 });
      if (tethers) {
        // A strip has no triangles for addCloth: the same generator and constraints addCloth makes
        const t = clothTethers(64, edges, set.initial.positions, [0], { rest: 'geodesic', perParticle: 1 });
        world.addDistanceConstraints(set, t.pairs, { stiffness: TETHER_STIFFNESS, rest: t.rest, strainLimit: 0.02 });
      }
      return await pull(world, set, [0], [63], edges);
    } finally {
      world.destroy();
    }
  };
  const without = await strip(false);
  const withTethers = await strip(true);
  const world = await World.create({ device, maxBodies: 1, maxParticles: CLOTH.n * CLOTH.n, maxTargets: 1, dt: DT, iterations: 10, gravity: [0, 0, 0] });
  let sheet: { overshoot: number; strain: number };
  try {
    const grip = Array.from({ length: CLOTH.n }, (_, j) => j * CLOTH.n);
    const cloth = world.addCloth(clothGeometry(tableLayout(1)).geometry, { density: CLOTH.density, stretch: 2e4, bending: CLOTH.bending, strainLimit: 0.02, tethers: { anchors: grip } })!;
    assert.equal(cloth.tethers!.count, CLOTH.n * (CLOTH.n - 1), 'one a particle, from its row\'s grip particle');
    const map = cloth.topology.renderToParticle;
    sheet = await pull(world, cloth.set, grip.map((v) => map[v]), grip.map((v) => map[v + CLOTH.n - 1]), cloth.topology.edges);
  } finally {
    world.destroy();
  }
  const f = (r: { overshoot: number; strain: number }) => `far end ${r.overshoot.toFixed(3)}× the grip, strain ${(100 * r.strain).toFixed(2)}%`;
  console.log(`pulled strip: without tethers ${f(without)}; with ${f(withTethers)}. Sheet with tethers: ${f(sheet)}`);
  assert.ok(without.overshoot > 1.9, 'without tethers the strip overshoots (the case the tethers are for)');
  assert.ok(withTethers.overshoot <= 1.13, `strip with tethers: ${withTethers.overshoot}`);
  assert.ok(withTethers.strain <= 0.025, `strip with tethers: strain ${withTethers.strain}`);
  assert.ok(sheet.overshoot <= 1.31, `sheet with tethers: ${sheet.overshoot}`);
  assert.ok(sheet.strain <= 0.208, `sheet with tethers: strain ${sheet.strain}`);
});

gpuTest('tethers: the aero flag released into a 12 m/s wind stays within 2.5% strain (read every step)', async (device) => {
  const world = await World.create({ device, maxBodies: 4, maxParticles: 1024, dt: DT, iterations: 20 });
  try {
    world.wind = { velocity: [12, 0, 1.5], gust: 0.4 };
    const cloth = world.addCloth(new THREE.PlaneGeometry(1.2, 0.8, 24, 16), {
      matrix: new THREE.Matrix4().makeTranslation(0.6, 1.6, 0), density: 0.15, stretch: 2e4, bending: 1e-4, pins: [0, 16 * 25], aero: true, strainLimit: 0.02, tethers: true,
    })!;
    assert.equal(cloth.tethers!.count, 25 * 17 - 2);
    const rest = restOf(cloth.topology.positions, cloth.topology.edges);
    let release = 0;
    for (let s = 1; s <= 120; s++) {
      world.step();
      await world.read();
      release = Math.max(release, strainOf(cloth.set.positions, cloth.topology.edges, rest));
    }
    assert.equal(world.error, null);
    assert.ok(cloth.set.positions.every(Number.isFinite));
    console.log(`aero flag with tethers: release strain ${(100 * release).toFixed(2)}% (3.83% without, tests-gpu/aero.gpu.test.ts)`);
    assert.ok(release <= 0.025, `release strain ${release}`);
  } finally {
    world.destroy();
  }
});

gpuTest('tethers: the garment crowd walking with tethers from its collars and waistbands holds its strain, pins and proxies (read every step)', async (device) => {
  const world = await World.create({ device, ...worldOptions(16) });
  try {
    const crowd = buildGarmentCrowd(world, 16, 'walk', { tethers: {} });
    assert.equal(crowd.cloth.tethers!.count, 12 * 150 + 4 * 140, 'every free particle of each garment, once');
    const pins = pinLocals(crowd);
    const worst = { first: worstStart(), after: worstStart() };
    for (let s = 1; s <= 240; s++) {
      crowd.frame(s / 120);
      world.update(1 / 120);
      await world.read();
      check(crowd, pins, s <= 120 ? worst.first : worst.after);
    }
    assert.equal(world.error, null);
    const line = (w: typeof worst.first) => `capes ${(100 * w.capeStrain).toFixed(2)}%, skirts ${(100 * w.skirtStrain).toFixed(2)}%, deepest ${(100 * w.depth).toFixed(2)} cm, inside ${w.inside}, pins ${w.pin.toExponential(2)} m`;
    console.log(`garment crowd walking with tethers: first second ${line(worst.first)}; after ${line(worst.after)}`);
    for (const [name, w, bounds] of [['first second', worst.first, [0.023, 0.02]], ['after', worst.after, [0.0235, 0.0255]]] as const) {
      assert.equal(w.bad, 0, `${name}: non-finite state`);
      assert.ok(w.capeStrain <= bounds[0], `${name}: cape strain ${w.capeStrain}`);
      assert.ok(w.skirtStrain <= bounds[1], `${name}: skirt strain ${w.skirtStrain}`);
      assert.ok(w.pin <= 1e-6, `${name}: pins ${w.pin} m off the skin`);
      assert.equal(w.inside, 0, `${name}: centres inside a proxy`);
      assert.ok(w.depth < 0.005, `${name}: ${w.depth} m past resting contact`);
    }
  } finally {
    world.destroy();
  }
});
