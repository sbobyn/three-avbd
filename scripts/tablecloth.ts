// The tablecloth pull (STE-3653 D3-10, docs/CLOTH_DESIGN.md §7 row 2; examples/tablecloth-scene.ts)
// measured on this machine through the public World API. Bounds, stated before the first run (§7 row 2,
// with the strict reading of its tabletop bound):
//
//   accept  One table and sixteen, dt 1/120, 10 iterations, read after every step. The scene settles for
//           PULL.settle s, the grip is pulled 2.2 m along −x, and the run goes on to `seconds`.
//           Fast pull (6 m/s): every prop's horizontal displacement from where it was when the pull began
//           to the end ≤ 5 cm. Slow pull (0.5 m/s): the props carried off with the cloth: at least 80% of
//           them moved 0.5 m or more along −x. Both: no cloth particle centre over a tabletop (inside its
//           footprint less a particle radius) more than 2 mm below resting contact on it (top + radius −
//           contact margin; §7 says "below the tabletop by more than margin + 2 mm", which is looser by
//           the radius, 1 cm: both are reported), nothing non-finite, no contact overflow. Also recorded:
//           the largest edge strain, props off their table, props tipped past 30°, props over the floor
//           whose centre is more than margin + 2 mm below its surface (a plate lying flat rests with its
//           centre 2.5 mm below it: half its 1.5 cm less the 1 cm margin), props flung past the floor's
//           edge, the fastest prop.
//           Expected: the fast bound is the uncertain one. Rigid friction is 25–47% weak (STE-3702, docs/
//           FINDINGS.md "Friction under massPenalty"), which helps a fast pull and could fail a slow one;
//           nothing here is tuned against that.
//   cost    Step time (wall, GPU waited every 10 steps) at 1, 4, 16 and 64 tables during a fast pull.
//   flung   (2026-12-04, after rigid CCD landed, #221) The fast pull at 1, 4 and 16 tables for 2 s, read every step,
//           with World ccd off and on ({ minSpeed: 10 }: 0.08 m a step at dt 1/120, docs/API.md "Continuous
//           collision"; and { minSpeed: 2 }, below that, since props land slower than 10 m/s): props over the floor whose centre is more than margin + 2 mm below its surface at any
//           read (sinking in), the deepest, and props ending with their centre more than 10 cm below it (through:
//           every prop is under 9 cm from its centre to its farthest point), props off the floor, the fastest prop.
//           Recorded, not bounded: the question is whether ccd stops flung props passing through the floor.
//   pccd    (2026-12-04, STE-3728) The fast pull at 16 tables for 2 s, read every 2nd step, with World particleCcd off
//           and on (speculative contacts for moving particle pairs: here the cloth against the props and tops), without
//           tethers (the page) and with tethers 0.02: the largest edge strain, the far end's overshoot (the peak, over
//           the reads, of the far row's mean speed along −x over the grip's; 1: none), props off their table and
//           through the floor, and particleCcd's two counts. Recorded against today's numbers, not bounded: the
//           question is whether the tethers and the strain limit fight a padded row on a cloth pulled fast.
//   scope   (2026-12-04, STE-3728) The pccd pull with the cloth's selfCollision off and on, and particleCcd off, true and
//           'particles' (pads for particle pairs only). Bound (stated before the first run): with 'particles', props
//           off their table within ±8 of off and the largest edge strain within ±2 points of off, at each tethers and
//           selfCollision setting.
//
// M4 Max numbers only (nothing here is a claim for the M1 or the GTX 1080); other GPU work seen on the
// machine is recorded with the results.
//
// Run: node --experimental-transform-types --no-warnings scripts/tablecloth.ts [accept,cost,flung,pccd,scope] [--json <file>]
import { execSync } from 'node:child_process';
import { writeFileSync } from 'node:fs';
import { buildTablecloth, CLOTH, CLOTH_RADIUS, PROPS_PER_TABLE, PULL, type Pull, TABLE, tableAt, type Tablecloth, vertexAt, worldOptions } from '../examples/tablecloth-scene.ts';
import { type Body, World } from '../src/lib/index.ts';
import { device, skip } from '../tests-gpu/device.ts';

if (!device) {
  console.log(`skipped: ${skip}`);
  process.exit(0);
}
const gpu: GPUDevice = device;
const args = process.argv.slice(2);
const jsonAt = args.indexOf('--json');
const jsonPath = jsonAt >= 0 ? args.splice(jsonAt, 2)[1] : null;
const parts = (args[0] ?? 'accept,cost').split(',');
const info = gpu.adapterInfo;
const adapter = [info?.vendor, info?.architecture, info?.description].filter(Boolean).join(' · ') || 'unknown';
console.log(`adapter: ${adapter}`);
const MARGIN = 0.01;

function otherGpuWork(): string[] {
  try {
    return execSync('ps -axo pid=,command=', { encoding: 'utf8' }).split('\n')
      .filter((l) => / node /.test(` ${l.trim().split(/\s+/).slice(1, 2).join(' ').replace(/.*\//, '')} `) && /gpu[.]test|bench[23]d|scripts\//.test(l) && !l.includes('scripts/tablecloth.ts'))
      .map((l) => l.trim().slice(0, 140));
  } catch {
    return [];
  }
}

export interface Measured {
  /** Largest depth of a cloth particle centre below resting contact on a tabletop (m; positive: below). */
  below: number;
  strain: number;
  bad: number;
  /** Per prop: horizontal displacement and its x component from the pull's start to the end; tipped; off its table. */
  moved: number[];
  alongX: number[];
  tipped: number;
  off: number;
  /** Props whose centre ended more than margin + 2 mm below the floor's surface (through it), and the fastest prop seen (m/s). */
  underFloor: number;
  offFloor: number;
  fastest: number;
}

/** The tabletop bound and strain at one readback. */
function sample(scene: Tablecloth, worst: { below: number; strain: number; bad: number }): void {
  const p = scene.cloth.set.positions;
  const v = scene.cloth.set.velocities;
  for (let i = 0; i < p.length; i++) if (!Number.isFinite(p[i]) || !Number.isFinite(v[i])) worst.bad++;
  const rest = TABLE.top + CLOTH_RADIUS - MARGIN;
  const hw = TABLE.width / 2 - CLOTH_RADIUS;
  const hd = TABLE.depth / 2 - CLOTH_RADIUS;
  const centres = scene.tables.map((_, k) => tableAt(scene.layout, k));
  const per = p.length / 3 / scene.layout.count;
  for (let i = 0; i < p.length / 3; i++) {
    const [cx, , cz] = centres[Math.floor(i / per)];
    if (Math.abs(p[3 * i] - cx) > hw || Math.abs(p[3 * i + 2] - cz) > hd) continue;
    // Only centres above the top's underside: one under the table (a hanging edge swung under) is not on it
    if (p[3 * i + 1] < TABLE.top - TABLE.thickness) continue;
    worst.below = Math.max(worst.below, rest - p[3 * i + 1]);
  }
  const e = scene.cloth.topology.edges;
  const r = scene.cloth.topology.positions;
  for (let k = 0; k < e.length; k += 2) {
    const [a, b] = [3 * e[k], 3 * e[k + 1]];
    const now = Math.hypot(p[a] - p[b], p[a + 1] - p[b + 1], p[a + 2] - p[b + 2]);
    const was = Math.hypot(r[a] - r[b], r[a + 1] - r[b + 1], r[a + 2] - r[b + 2]);
    worst.strain = Math.max(worst.strain, now / was - 1);
  }
}

async function pullRun(count: number, speed: number, seconds: number, every = 1, extra: { particleCcd?: boolean | 'particles'; tethers?: number; selfCollision?: boolean } = {}): Promise<Measured & { overflow: number | null; held: number | null; seconds: number; speed: number; count: number; overshoot: number; particleCcdReachCapped?: number; particleCcdCapped?: number }> {
  const world = await World.create({ device: gpu, ...worldOptions(count), ...(extra.particleCcd ? { particleCcd: extra.particleCcd } : {}) });
  try {
    const scene = buildTablecloth(world, count, { ...(extra.tethers ? { tethers: extra.tethers } : {}), ...(extra.selfCollision ? { selfCollision: true } : {}) });
    // The far row of each cloth (i = n − 1, opposite the grip), as particle indices
    const far: number[] = [];
    for (let t = 0; t < count; t++) for (let j = 0; j < CLOTH.n; j++) far.push(scene.cloth.topology.renderToParticle[vertexAt(t, CLOTH.n - 1, j)]);
    let overshoot = 0;
    const pull: Pull = { start: PULL.settle, speed };
    const worst = { below: -Infinity, strain: 0, bad: 0 };
    const steps = Math.round(seconds * 120);
    const startStep = Math.round(PULL.settle * 120);
    let start: number[][] = [];
    let turned: number[][] = [];
    let fastest = 0;
    for (let s = 1; s <= steps; s++) {
      scene.frame(s / 120, pull);
      world.step();
      if (s % every && s !== startStep && s !== steps) continue;
      await world.read();
      sample(scene, worst);
      for (const b of scene.props) fastest = Math.max(fastest, Math.hypot(...b.velocity));
      if (s > startStep) {
        const v = scene.cloth.set.velocities;
        overshoot = Math.max(overshoot, -far.reduce((a, i) => a + v[3 * i], 0) / far.length / speed);
      }
      if (s === startStep) {
        start = scene.props.map((b) => [...b.position]);
        turned = scene.props.map((b) => [...b.rotation]);
      }
    }
    const moved = scene.props.map((b, k) => Math.hypot(b.position[0] - start[k][0], b.position[2] - start[k][2]));
    const alongX = scene.props.map((b, k) => start[k][0] - b.position[0]);
    // Tipped: turned more than 30° about a horizontal axis since the pull began (the rotation since
    // then, q · q₀⁻¹, takes world up to a direction whose y component is 1 − 2(x² + z²))
    const tipped = scene.props.filter((b, k) => {
      const [ax, ay, az, aw] = b.rotation;
      const [bx, by, bz, bw] = turned[k];
      // q · conj(q₀)
      const x = aw * -bx + ax * bw + ay * -bz - az * -by;
      const z = aw * -bz + ax * -by - ay * -bx + az * bw;
      return 1 - 2 * (x * x + z * z) < Math.cos(Math.PI / 6);
    }).length;
    const off = scene.props.filter((b, k) => {
      const [cx, , cz] = tableAt(scene.layout, Math.floor(k / PROPS_PER_TABLE));
      return Math.abs(b.position[0] - cx) > TABLE.width / 2 || Math.abs(b.position[2] - cz) > TABLE.depth / 2 || b.position[1] < TABLE.top - 0.05;
    }).length;
    const onFloor = (b: Body) => Math.abs(b.position[0] - scene.floor.position[0]) <= scene.floor.size[0] / 2 && Math.abs(b.position[2] - scene.floor.position[2]) <= scene.floor.size[2] / 2;
    const underFloor = scene.props.filter((b) => onFloor(b) && b.position[1] < -(MARGIN + 0.002)).length;
    const offFloor = scene.props.filter((b) => !onFloor(b)).length;
    const { overflowSteps, heldSteps } = await world.readContactStorage();
    const counters = await world.solver.readCounters();
    if (world.error) throw world.error;
    return { count, speed, seconds, ...worst, moved, alongX, tipped, off, underFloor, offFloor, fastest, overshoot, overflow: overflowSteps, held: heldSteps, ...(extra.particleCcd ? { particleCcdReachCapped: counters.particleCcdReachCapped, particleCcdCapped: counters.particleCcdCapped } : {}) };
  } finally {
    world.destroy();
  }
}

/** The fast pull with ccd off or on, read every step: how deep props sink into the floor and whether any end through it. */
async function flungRun(count: number, ccd: { minSpeed: number } | null) {
  const world = await World.create({ device: gpu, ...worldOptions(count), ...(ccd ? { ccd } : {}) });
  try {
    const scene = buildTablecloth(world, count);
    const pull: Pull = { start: PULL.settle, speed: PULL.fast };
    const steps = Math.round(2 * 120);
    const onFloor = (b: Body) => Math.abs(b.position[0] - scene.floor.position[0]) <= scene.floor.size[0] / 2 && Math.abs(b.position[2] - scene.floor.position[2]) <= scene.floor.size[2] / 2;
    let sinking = 0;
    let deepest = -Infinity;
    let fastest = 0;
    let finite = true;
    for (let s = 1; s <= steps; s++) {
      scene.frame(s / 120, pull);
      world.step();
      await world.read();
      const under = scene.props.filter((b) => onFloor(b) && b.position[1] < -(MARGIN + 0.002));
      sinking = Math.max(sinking, under.length);
      for (const b of scene.props) {
        finite &&= b.position.every(Number.isFinite);
        fastest = Math.max(fastest, Math.hypot(...b.velocity));
        if (onFloor(b)) deepest = Math.max(deepest, -b.position[1]);
      }
    }
    const through = scene.props.filter((b) => onFloor(b) && b.position[1] < -0.1).length;
    const offFloor = scene.props.filter((b) => !onFloor(b)).length;
    const { overflowSteps } = await world.readContactStorage();
    if (world.error) throw world.error;
    return { count, ccd, sinking, deepest, through, offFloor, fastest, finite, overflow: overflowSteps };
  } finally {
    world.destroy();
  }
}

const record: Record<string, unknown> = { script: 'scripts/tablecloth.ts', started: new Date().toISOString(), adapter, otherGpuWork: otherGpuWork() };
const cm = (m: number) => `${(100 * m).toFixed(2)} cm`;
const mm = (m: number) => `${(1000 * m).toFixed(2)} mm`;

if (parts.includes('accept')) {
  const rows = [];
  for (const [count, speed, seconds] of [[1, PULL.fast, 2], [1, PULL.slow, 6], [16, PULL.fast, 2], [16, PULL.slow, 6]] as const) {
    const r = await pullRun(count, speed, seconds, count > 1 ? 2 : 1);
    const sorted = [...r.moved].sort((a, b) => a - b);
    const carried = r.alongX.filter((x) => x >= 0.5).length / r.alongX.length;
    rows.push({ ...r, carried, median: sorted[sorted.length >> 1], largest: sorted[sorted.length - 1] });
    console.log(`${count} table${count > 1 ? 's' : ''}, ${speed} m/s, ${seconds} s${count > 1 ? ' (read every 2nd step)' : ''}: props moved median ${cm(sorted[sorted.length >> 1])}, largest ${cm(sorted[sorted.length - 1])}, ≥ 0.5 m along −x ${(100 * carried).toFixed(0)}%; tipped ${r.tipped}, off the table ${r.off}, through the floor ${r.underFloor}, off its edge ${r.offFloor} of ${r.moved.length}; fastest prop ${r.fastest.toFixed(2)} m/s; deepest below resting contact on a top ${mm(r.below)} (below the top's surface ${mm(r.below - CLOTH_RADIUS + MARGIN)}); largest edge strain ${(100 * r.strain).toFixed(2)}%; non-finite ${r.bad}; overflow/held ${r.overflow}/${r.held}`);
  }
  record.accept = rows.map(({ moved, alongX, ...rest }) => ({ ...rest, moved: moved.map((m) => +m.toFixed(5)), alongX: alongX.map((m) => +m.toFixed(5)) }));
}

if (parts.includes('cost')) {
  const rows = [];
  for (const count of [1, 4, 16, 64]) {
    const world = await World.create({ device: gpu, ...worldOptions(count) });
    const scene = buildTablecloth(world, count);
    const pull: Pull = { start: 0.25, speed: PULL.fast };
    let timed = 0;
    for (let s = 1; s <= 120; s++) {
      if (s === 31) {
        await gpu.queue.onSubmittedWorkDone();
        timed = -performance.now();
      }
      scene.frame(s / 120, pull);
      world.step();
      if (s % 10 === 0) await gpu.queue.onSubmittedWorkDone();
    }
    await gpu.queue.onSubmittedWorkDone();
    timed += performance.now();
    const { overflowSteps } = await world.readContactStorage();
    world.destroy();
    rows.push({ count, particles: scene.counts.particles, bodies: scene.counts.bodies, ms: timed / 90, overflow: overflowSteps, other: otherGpuWork().length });
    console.log(`${count} tables (${scene.counts.particles.toLocaleString('en-US')} particles, ${scene.counts.bodies} bodies): ${(timed / 90).toFixed(2)} ms a step over 90 steps of a fast pull; overflow ${overflowSteps}; other GPU processes ${otherGpuWork().length}`);
  }
  record.cost = rows;
}
if (parts.includes('flung')) {
  const rows = [];
  for (const count of [1, 4, 16]) {
    for (const ccd of [null, { minSpeed: 10 }, { minSpeed: 2 }]) {
      const r = await flungRun(count, ccd);
      rows.push(r);
      console.log(`flung, ${count} table${count > 1 ? 's' : ''}, fast pull, ccd ${ccd ? `minSpeed ${ccd.minSpeed}` : 'off'}: most props sunk past margin + 2 mm at one read ${r.sinking}, deepest centre ${mm(r.deepest)} below the floor's top; ended through ${r.through}; off the floor ${r.offFloor}; fastest prop ${r.fastest.toFixed(2)} m/s; finite ${r.finite}; overflow ${r.overflow}`);
    }
  }
  record.flung = rows;
}
if (parts.includes('pccd')) {
  const rows = [];
  for (const tethers of [0, 0.02]) {
    for (const particleCcd of [false, true]) {
      const r = await pullRun(16, PULL.fast, 2, 2, { particleCcd, tethers });
      rows.push({ particleCcd, tethers, strain: r.strain, overshoot: r.overshoot, off: r.off, underFloor: r.underFloor, offFloor: r.offFloor, tipped: r.tipped, props: r.moved.length, below: r.below, bad: r.bad, fastest: r.fastest, overflow: r.overflow, held: r.held, particleCcdReachCapped: r.particleCcdReachCapped ?? null, particleCcdCapped: r.particleCcdCapped ?? null });
      console.log(`pccd, 16 tables, fast pull, tethers ${tethers || 'none'}, particleCcd ${particleCcd ? 'on' : 'off'}: largest edge strain ${(100 * r.strain).toFixed(2)}%; far end peak ${r.overshoot.toFixed(3)}× grip; props off their table ${r.off}, through the floor ${r.underFloor}, off its edge ${r.offFloor}, tipped ${r.tipped} of ${r.moved.length}; deepest below resting contact on a top ${mm(r.below)}; non-finite ${r.bad}; overflow/held ${r.overflow}/${r.held}${particleCcd ? `; particleCcd: sweeps cut short ${r.particleCcdReachCapped}, pairs capped ${r.particleCcdCapped}` : ''}`);
    }
  }
  record.pccd = rows;
}
if (parts.includes('scope')) {
  const rows = [];
  for (const tethers of [0, 0.02]) {
    for (const selfCollision of [false, true]) {
      for (const particleCcd of [false, true, 'particles'] as const) {
        const r = await pullRun(16, PULL.fast, 2, 2, { particleCcd, tethers, selfCollision });
        rows.push({ particleCcd, selfCollision, tethers, strain: r.strain, overshoot: r.overshoot, off: r.off, underFloor: r.underFloor, offFloor: r.offFloor, tipped: r.tipped, props: r.moved.length, below: r.below, bad: r.bad, fastest: r.fastest, overflow: r.overflow, held: r.held, particleCcdReachCapped: r.particleCcdReachCapped ?? null, particleCcdCapped: r.particleCcdCapped ?? null });
        console.log(`scope, 16 tables, fast pull, tethers ${tethers || 'none'}, selfCollision ${selfCollision ? 'on' : 'off'}, particleCcd ${particleCcd === 'particles' ? "'particles'" : particleCcd ? 'true' : 'off'}: largest edge strain ${(100 * r.strain).toFixed(2)}%; far end peak ${r.overshoot.toFixed(3)}× grip; props off their table ${r.off}, through the floor ${r.underFloor}, off its edge ${r.offFloor}, tipped ${r.tipped} of ${r.moved.length}; non-finite ${r.bad}; overflow/held ${r.overflow}/${r.held}${particleCcd ? `; particleCcd: sweeps cut short ${r.particleCcdReachCapped}, pairs capped ${r.particleCcdCapped}` : ''}`);
      }
    }
  }
  record.scope = rows;
}
if (jsonPath) writeFileSync(jsonPath, JSON.stringify(record, null, 1));
