// Cost of speculative particle contacts (STE-3655, D2-5, WorldOptions.particleContactDistance) on this
// machine: two copies of one World, one with the option and one without, stepped in lockstep with
// interleaved timing batches (wall time per step, queue drained per batch), then, still in lockstep,
// GPU time per phase (timestamp queries, median of 10 isolated steps each) and the pairs and contacts
// per step over one sweep cycle. The scene: a hanging sheet with a capsule swept back and forth through it at 3 m/s (moveTo,
// one step a frame); with --small, also a 1.5 cm fixed cube beside it, small enough to sit in the grid, so
// the cells take the pad. Tracking numbers, not a gate; the development machine is an M4 Max, so say
// nothing of an M1 or a GTX 1080 from these. Close other GPU work while it runs.
//
// Run: node --experimental-transform-types --no-warnings scripts/bench-speculative.ts [n] [s] [--small]
//   (n × n particles, default 50; s in m, default 0.05 = 3 m/s × 1/60)
import { World } from '../src/lib/world.ts';
import { device, skip } from '../tests-gpu/device.ts';

if (!device) {
  console.log(`skipped: ${skip}`);
  process.exit(0);
}
const small = process.argv.includes('--small');
const args = process.argv.slice(2).filter((a) => !a.startsWith('--'));
const n = Number(args[0] ?? 50);
const s = Number(args[1] ?? 0.05);
const info = device.adapterInfo;
console.log(`adapter: ${[info?.vendor, info?.architecture, info?.description].filter(Boolean).join(' · ') || 'unknown'}`);

const SPACING = 0.02;
const dt = 1 / 60;
const width = (n - 1) * SPACING;

async function scene(distance: number) {
  const world = await World.create({ device: device!, maxBodies: 8, maxParticles: n * n, maxTargets: 1, dt, particleContactDistance: distance });
  const positions: number[] = [];
  for (let j = 0; j < n; j++) for (let i = 0; i < n; i++) positions.push(-width / 2 + i * SPACING, 2 - j * SPACING, 0);
  const set = world.addParticles({ positions, mass: SPACING * SPACING, radius: 0.01, friction: 0.4 })!;
  const pairs: [number, number][] = [];
  for (let j = 0; j < n; j++) for (let i = 0; i < n; i++) {
    for (const [di, dj] of [[1, 0], [0, 1], [1, 1], [-1, 1], [2, 0], [0, 2]]) {
      const k = i + di;
      const l = j + dj;
      if (k >= 0 && k < n && l < n) pairs.push([j * n + i, l * n + k]);
    }
  }
  world.addDistanceConstraints(set, pairs, { stiffness: 2e4 });
  const hook = world.addTarget({ position: [0, 0, 0] })!;
  world.attach(set, Array.from({ length: n }, (_, i) => i), hook, { stiffness: 'pin' });
  const capsule = world.addCapsule({ radius: 0.04, halfLength: width / 2 + 0.1, position: [0, 2 - width / 2, -0.3], rotation: [0, 0, Math.SQRT1_2, Math.SQRT1_2], fixed: true })!;
  if (small) world.addBox({ size: [0.015, 0.015, 0.015], position: [width / 2 + 0.05, 2 - width / 4, 0.1], fixed: true });
  let frame = 0;
  const step = () => {
    // Back and forth through the sheet, ±0.3 m at 3 m/s
    const t = frame++ * dt;
    const phase = (t * 3) % 2.4;
    capsule.moveTo([0, 2 - width / 2, phase < 1.2 ? -0.3 + phase / 2 : 0.3 - (phase - 1.2) / 2]);
    world.update(dt);
  };
  return { world, step };
}

const runs = { off: await scene(0), on: await scene(s) };
for (let k = 0; k < 120; k++) for (const r of Object.values(runs)) r.step();
await device.queue.onSubmittedWorkDone();
const samples: Record<string, number[]> = { off: [], on: [] };
for (let round = 0; round < 6; round++) {
  for (const [name, r] of Object.entries(runs)) {
    for (let b = 0; b < 7; b++) {
      const t = performance.now();
      for (let k = 0; k < 15; k++) r.step();
      await device.queue.onSubmittedWorkDone();
      samples[name].push((performance.now() - t) / 15);
    }
  }
}
const median = (xs: number[]) => xs.slice().sort((a, b) => a - b)[xs.length >> 1];
const mean = (xs: number[]) => xs.reduce((a, b) => a + b, 0) / xs.length;
// GPU profile and counts in lockstep, so both Worlds are at the same point of the sweep
const profiles: Record<string, Record<string, number>[]> = { off: [], on: [] };
for (let k = 0; k < 10; k++) {
  for (const [name, r] of Object.entries(runs)) {
    r.world.solver.profileNextStep((p) => profiles[name].push(p));
    r.step();
    await device.queue.onSubmittedWorkDone();
    await new Promise((done) => setTimeout(done, 2));
  }
}
// One sweep cycle (0.8 s), counted each step
const pairs: Record<string, number[]> = { off: [], on: [] };
const contacts: Record<string, number[]> = { off: [], on: [] };
for (let k = 0; k < 48; k++) {
  for (const [name, r] of Object.entries(runs)) {
    r.step();
    const c = await r.world.solver.readCounters();
    pairs[name].push(c.pairs);
    contacts[name].push(c.contacts);
  }
}
for (const name of Object.keys(runs)) {
  const ps = profiles[name];
  const gpu = ps.length ? ['total', 'collision', 'solve'].map((k) => `${k} ${median(ps.map((p) => p[k])).toFixed(3)}`).join(', ') : 'no timestamps';
  console.log(`${name.padEnd(3)} (s ${name === 'on' ? s : 0}): wall ${median(samples[name]).toFixed(3)} ms/step median of ${samples[name].length} batches (min ${Math.min(...samples[name]).toFixed(3)}); GPU ms ${gpu}; pairs ${mean(pairs[name]).toFixed(0)} mean / ${Math.max(...pairs[name])} max, contacts ${mean(contacts[name]).toFixed(0)} / ${Math.max(...contacts[name])} a step`);
}
console.log(`wall change: ${((median(samples.on) / median(samples.off) - 1) * 100).toFixed(1)}% (${n * n} particles${small ? ', small fixed cube' : ''})`);
for (const r of Object.values(runs)) r.world.destroy();
process.exit(0);
