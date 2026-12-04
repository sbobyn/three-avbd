// The mass-ratio showcase's scene (examples/showcase-mass-ratio-scene.ts) through the public World API,
// headless on Dawn: 64 towers, each a heavy slab on 16 piers of small light blocks, the slab 10, 100,
// 1,000 or 10,000 times the mass of one block (the page's four ratios). Over several hundred steps every slab must stay where it was
// placed at rest, within a stated drift; pulling the supports out of one tower must bring its slab down
// without disturbing the others.
//
// The loop submits SAMPLE steps between readbacks without waiting for the GPU: the World sizes its
// contact storage from the field before the first step (STE-3695), so nothing overflows or is held,
// and it is asserted. With maxBodies at the body count.

import assert from 'node:assert/strict';
import { buildMassRatio, type MassRatioScene, RATIOS, worldOptions } from '../examples/showcase-mass-ratio-scene.ts';
import { World } from '../src/lib/index.ts';
import { gpuTest } from './device.ts';

const STEPS = 480; // 8 s
const PULL = 240; // the step at which a tower's supports are pulled
const SAMPLE = 20; // steps between readbacks of the slabs

interface Drift { sink: number; sideways: number; tilt: number; speed: number }
/** A slab's drift from where it was placed at rest, worst of the towers still standing, over a run (peak) and from step SETTLED on (settled). */
interface Drifts { peak: Drift; settled: Drift }
const SETTLED = 240; // steps (4 s) after which the field must be at rest

const zero = (): Drift => ({ sink: 0, sideways: 0, tilt: 0, speed: 0 });
const fold = (into: Drift, d: Drift) => { for (const k of ['sink', 'sideways', 'tilt', 'speed'] as const) into[k] = Math.max(into[k], d[k]); };

async function run(device: GPUDevice, ratio: number, pull: boolean): Promise<Drifts & { scene: MassRatioScene; pulledDrop: number; pulledReach: number }> {
  const world = await World.create({ device, ...worldOptions() });
  const scene = buildMassRatio(world, ratio);
  const target = pull ? scene.nearest(0, 0)! : null;
  const peak = zero();
  const settled = zero();
  for (let step = 1; step <= STEPS; step++) {
    if (target && step === PULL) assert.ok(scene.knock(target), 'the tower is pulled');
    world.step();
    if (step % SAMPLE) continue;
    await world.read(scene.slabs);
    for (const t of scene.towers) {
      const p = t.slab.position;
      assert.ok([...p, ...t.slab.rotation, ...t.slab.velocity].every(Number.isFinite), `slab finite at step ${step}`);
      if (t === target) continue;
      const d: Drift = { sink: t.home[1] - p[1], sideways: Math.hypot(p[0] - t.home[0], p[2] - t.home[2]), tilt: Math.hypot(t.slab.rotation[0], t.slab.rotation[2]), speed: Math.hypot(...t.slab.velocity) };
      fold(peak, d);
      if (step >= SETTLED) fold(settled, d);
    }
  }
  assert.equal(world.error, null);
  const storage = await world.readContactStorage();
  assert.equal(storage.overflowSteps, 0, `contact storage overflowed: ${JSON.stringify(storage)}`);
  assert.equal(world.maxBodies, scene.light.length + scene.slabs.length + 1, 'maxBodies is the body count');
  const pulledDrop = target ? target.home[1] - target.slab.position[1] : 0;
  const pulledReach = target ? Math.hypot(target.slab.position[0] - target.home[0], target.slab.position[2] - target.home[2]) : 0;
  world.destroy();
  return { peak, settled, scene, pulledDrop, pulledReach };
}

const mm = (v: number) => (v * 1000).toFixed(1);
const report = (name: string, r: Drifts) =>
  `showcase-mass-ratio ${name}, worst of the standing slabs: over the run sink ${mm(r.peak.sink)} mm, sideways ${mm(r.peak.sideways)} mm, tilt ${r.peak.tilt.toExponential(1)} rad, speed ${mm(r.peak.speed)} mm/s; ` +
  `from step ${SETTLED} sink ${mm(r.settled.sink)} mm, sideways ${mm(r.settled.sideways)} mm, tilt ${r.settled.tilt.toExponential(1)} rad, speed ${mm(r.settled.speed)} mm/s`;

// Measured on the M4 Max (2026-12-03), identical in three runs, worst of the 64 slabs. At 1,000:1: over
// the run sink 7.3 mm, sideways 1.9 mm, tilt 8.6e-4 rad; from step 240 sink 3.2 mm, sideways 1.1 mm,
// tilt 3.4e-4 rad, speed 4.3 mm/s. At 10,000:1: over the run sink 38.5 mm (a dip in the first second
// that recovers), sideways 6.2 mm, tilt 3.2e-3 rad; from step 240 sink 12.0 mm, sideways 6.2 mm, tilt
// 1.1e-3 rad, speed 11.4 mm/s (8.3 mm and 2.1 mm/s by step 480). The bounds are about three times
// those: a tower that gave way sinks and slides by hundreds of mm and tilts by tenths of a radian.
const PEAK = { sink: 0.12, sideways: 0.02, tilt: 0.01 } as const;
const SETTLED_BOUND = { sink: 0.04, sideways: 0.02, tilt: 0.005, speed: 0.04 } as const;

function holds(r: Drifts, what: string): void {
  assert.ok(r.peak.sink < PEAK.sink, `${what}: a slab sank ${r.peak.sink} m`);
  assert.ok(r.peak.sideways < PEAK.sideways, `${what}: a slab moved sideways ${r.peak.sideways} m`);
  assert.ok(r.peak.tilt < PEAK.tilt, `${what}: a slab tilted ${r.peak.tilt} rad`);
  assert.ok(r.settled.sink < SETTLED_BOUND.sink, `${what}: a slab is ${r.settled.sink} m down once settled`);
  assert.ok(r.settled.sideways < SETTLED_BOUND.sideways, `${what}: a slab is ${r.settled.sideways} m aside once settled`);
  assert.ok(r.settled.tilt < SETTLED_BOUND.tilt, `${what}: a slab is tilted ${r.settled.tilt} rad once settled`);
  assert.ok(r.settled.speed < SETTLED_BOUND.speed, `${what}: a slab still moves at ${r.settled.speed} m/s once settled`);
}

for (const ratio of RATIOS) {
  gpuTest(`showcase-mass-ratio: at ${ratio.toLocaleString('en-US')}:1, 64 slabs rest on their piers for ${STEPS} steps within the stated drift`, async (device) => {
    const r = await run(device, ratio, false);
    console.log(report(`${ratio}:1`, r) + `; ${r.scene.light.length} light blocks`);
    holds(r, `${ratio}:1`);
    assert.ok(r.scene.light.length >= 3000, 'thousands of light blocks');
  });
}

gpuTest('showcase-mass-ratio: pulling the supports out of one tower at 10,000:1 brings its slab down and leaves the other 63 within the drift', async (device) => {
  const r = await run(device, 10_000, true);
  console.log(report('10,000:1, one tower pulled at step ' + PULL, r) + `; the pulled slab dropped ${mm(r.pulledDrop)} mm and moved ${mm(r.pulledReach)} mm sideways`);
  assert.ok(r.pulledDrop > 0.3, `the pulled slab dropped only ${r.pulledDrop} m`);
  holds(r, 'the 63 towers left standing');
});
