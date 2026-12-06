// What makes a rope today, measured (STE-3657, docs/RODS_DESIGN.md §1): hanging and swinging ropes built on
// the public World API in the two representations it has, and how each stretches, holds an end weight, takes
// thin and long segments, and what a step costs per segment.
//
// - particles: a chain of particles (one pinned) joined by distance constraints: ramped at a stiffness
//   (`soft`), ramped with a 2% strain limit (`limit`), or hard (`hard`); optionally with a weak distance
//   constraint two particles apart, the only bending a chain of particles can be given (`+bend`).
// - capsules: rigid capsule segments joined end to end by ball joints, the first to a fixed rail.
//
// The `bar` sweep moves a fixed capsule through a field of ropes and counts what contact costs each build.
//
// Every rope is `segments` segments of `segment` m at `density` kg/m; an end weight is `weight` times one
// segment's mass (the last particle's mass, or a ball jointed to the last capsule). Stretch is the rope's
// path length over its rest length less 1: for particles the sum of its constraints' lengths, for capsules
// the sum of its joints' anchor gaps over the rest length (rigid segments do not stretch; their joints open).
//
// Stretch numbers depend on the GPU's colouring order only. Wall times are taken with other agents on the
// GPU (indicative), on the M4 Max through headless Dawn only: nothing here is a claim for an M1 or a GTX 1080.
//
// Run: node --experimental-transform-types --no-warnings scripts/rope-options.ts [--quick] [--only stretch,weight,thin,swing,cost,bar] [--cost-ropes 400,6400] [--json <file>]
import { writeFileSync } from 'node:fs';
import type { Body, ParticleSet, Vec3 } from '../src/lib/index.ts';
import { World } from '../src/lib/world.ts';
import { device, skip } from '../tests-gpu/device.ts';

if (!device) {
  console.log(`skipped: ${skip}`);
  process.exit(0);
}
const arg = (name: string): string | null => {
  const at = process.argv.indexOf(name);
  return at > 0 ? process.argv[at + 1] : null;
};
const quick = process.argv.includes('--quick');
const only = arg('--only')?.split(',') ?? null;
const jsonPath = arg('--json');
const costRopes = arg('--cost-ropes')?.split(',').map(Number) ?? null;
const info = device.adapterInfo;
console.log(`adapter: ${[info?.vendor, info?.architecture, info?.description].filter(Boolean).join(' · ') || 'unknown'}`);

type Rep = 'soft' | 'limit' | 'hard' | 'capsules';
interface Case {
  rep: Rep;
  ropes: number;
  segments: number;
  /** Segment length (m). */
  segment: number;
  /** Collision radius (m): a particle's, or the capsule's. */
  radius: number;
  /** kg per metre of rope. */
  density: number;
  /** End weight, in segment masses (0: none). */
  weight: number;
  /** Ramped stiffness of `soft` and `limit` (N/m). */
  stiffness: number;
  /** A distance constraint two particles apart at this stiffness (N/m; 0: none). Particles only. */
  bend: number;
  iterations: number;
  dt: number;
  seconds: number;
  /** Starting angle from straight down (rad): 0 hangs at rest, π/2 starts level and swings. */
  angle: number;
  /** Time `timed` further steps after the run. */
  timed: number;
  /** Metres between ropes. */
  spacing: number;
  /** A fixed capsule of this radius (m; 0: none) lying across the field at half the ropes' height, moved through them by moveTo at 1.5 m/s. */
  bar: number;
}
const BASE: Case = { rep: 'limit', ropes: 1, segments: 32, segment: 0.05, radius: 0.01, density: 0.05, weight: 0, stiffness: 2e4, bend: 0, iterations: 10, dt: 1 / 120, seconds: 5, angle: 0, timed: 0, spacing: 0.15, bar: 0 };

interface Result extends Case {
  label: string;
  finite: boolean;
  /** Largest stretch of any rope at any read, and at the end. */
  peak: number;
  end: number;
  /** Fastest particle or body at the end (m/s). */
  speed: number;
  colors: number;
  clashes: number;
  overflow: number;
  msPerStep: number | null;
  /** With a bar: the most contact pairs any read step found, and the deepest a particle or a capsule's centre went inside it (m; below 0: never inside). */
  manifolds?: number;
  depth?: number;
  error?: string;
}

const TOP = 0; // the ropes hang from y = 0: near the origin (f32 far from it is STE-3701's subject)

/** Rope r's pin, ropes in a near-square grid in x and z. */
function pinAt(c: Case, r: number): Vec3 {
  const side = Math.ceil(Math.sqrt(c.ropes));
  return [((r % side) - (side - 1) / 2) * c.spacing, TOP, (Math.floor(r / side) - (side - 1) / 2) * c.spacing];
}

const rotate = (q: ArrayLike<number>, v: Vec3): Vec3 => {
  const [x, y, z, w] = [q[0], q[1], q[2], q[3]];
  const tx = 2 * (y * v[2] - z * v[1]), ty = 2 * (z * v[0] - x * v[2]), tz = 2 * (x * v[1] - y * v[0]);
  return [v[0] + w * tx + y * tz - z * ty, v[1] + w * ty + z * tx - x * tz, v[2] + w * tz + x * ty - y * tx];
};

interface Built {
  /** Largest path stretch over ropes, the fastest speed and whether every number is finite, from the last readback. */
  measure(): { stretch: number; speed: number; finite: boolean };
  /** Every particle's or capsule's centre from the last readback, x, y, z each. */
  centres(): ArrayLike<number>;
}

function buildParticles(world: World, c: Case): Built {
  const per = c.segments + 1;
  const n = c.ropes * per;
  const positions = new Float32Array(3 * n);
  const masses = new Float32Array(n);
  const pairs: number[] = [];
  const bends: number[] = [];
  const m = c.density * c.segment;
  const dir: Vec3 = [Math.sin(c.angle), -Math.cos(c.angle), 0];
  for (let r = 0; r < c.ropes; r++) {
    const pin = pinAt(c, r);
    for (let i = 0; i < per; i++) {
      const p = r * per + i;
      positions.set([pin[0] + dir[0] * i * c.segment, pin[1] + dir[1] * i * c.segment, pin[2]], 3 * p);
      masses[p] = i === 0 ? 0 : i === c.segments && c.weight > 0 ? c.weight * m : m;
      if (i > 0) pairs.push(p - 1, p);
      if (i > 1 && c.bend > 0) bends.push(p - 2, p);
    }
  }
  const set: ParticleSet | null = world.addParticles({ positions, masses, radius: c.radius });
  if (!set) throw new Error('no room for the particles');
  world.addDistanceConstraints(set, pairs, c.rep === 'hard' ? { stiffness: 'hard', rest: c.segment } : { stiffness: c.stiffness, rest: c.segment, ...(c.rep === 'limit' ? { strainLimit: 0.02 } : {}) });
  if (bends.length) world.addDistanceConstraints(set, bends, { stiffness: c.bend, rest: 2 * c.segment });
  return {
    measure() {
      const p = set.positions;
      const v = set.velocities;
      let stretch = -Infinity, speed = 0, finite = true;
      for (let r = 0; r < c.ropes; r++) {
        let length = 0;
        for (let i = 1; i < per; i++) {
          const a = 3 * (r * per + i - 1), b = a + 3;
          length += Math.hypot(p[b] - p[a], p[b + 1] - p[a + 1], p[b + 2] - p[a + 2]);
          speed = Math.max(speed, Math.hypot(v[b], v[b + 1], v[b + 2]));
        }
        finite &&= Number.isFinite(length);
        stretch = Math.max(stretch, length / (c.segments * c.segment) - 1);
      }
      return { stretch, speed, finite };
    },
    centres: () => set.positions,
  };
}

function buildCapsules(world: World, c: Case): Built {
  const half = c.segment / 2;
  if (!(c.radius < half)) throw new RangeError('a capsule segment is longer than it is wide');
  const halfLength = half - c.radius;
  const volume = Math.PI * c.radius ** 2 * (2 * halfLength) + (4 / 3) * Math.PI * c.radius ** 3;
  const m = c.density * c.segment;
  // The capsule's axis is its local y: turned by `angle` about z, it points along the rope
  const q: [number, number, number, number] = [0, 0, Math.sin(c.angle / 2), Math.cos(c.angle / 2)];
  const dir: Vec3 = [Math.sin(c.angle), -Math.cos(c.angle), 0];
  const side = Math.ceil(Math.sqrt(c.ropes));
  const rail = world.addBox({ position: [0, TOP + 1, 0], size: [side * c.spacing + 1, 0.2, side * c.spacing + 1], fixed: true });
  if (!rail) throw new Error('no room for the rail');
  const ropes: { links: Body[]; ball: Body | null }[] = [];
  for (let r = 0; r < c.ropes; r++) {
    const pin = pinAt(c, r);
    const links: Body[] = [];
    let prev = rail;
    for (let i = 0; i < c.segments; i++) {
      const at = (i + 0.5) * c.segment;
      const link = world.addCapsule({ position: [pin[0] + dir[0] * at, pin[1] + dir[1] * at, pin[2]], rotation: q, radius: c.radius, halfLength, density: m / volume });
      if (!link) throw new Error('no room for the capsules');
      world.addJoint(prev, link, { type: 'ball', anchorA: i === 0 ? [pin[0], pin[1] - (TOP + 1), pin[2]] : [0, -half, 0], anchorB: [0, half, 0] });
      links.push(link);
      prev = link;
    }
    let ball: Body | null = null;
    if (c.weight > 0) {
      // A ball of the rope's material density would be tiny or huge: its size is fixed and its density follows
      const R = Math.max(2 * c.radius, 0.02);
      const end = c.segments * c.segment + R;
      ball = world.addSphere({ position: [pin[0] + dir[0] * end, pin[1] + dir[1] * end, pin[2]], radius: R, density: (c.weight * m) / ((4 / 3) * Math.PI * R ** 3) });
      if (!ball) throw new Error('no room for the weight');
      world.addJoint(prev, ball, { type: 'ball', anchorA: [0, -half, 0], anchorB: [-dir[0] * R, -dir[1] * R, 0] });
    }
    ropes.push({ links, ball });
  }
  return {
    measure() {
      let stretch = -Infinity, speed = 0, finite = true;
      ropes.forEach(({ links, ball }, r) => {
        const pin = pinAt(c, r);
        let gaps = 0;
        let above: Vec3 = pin;
        for (const link of links) {
          const p = link.position, rot = link.rotation, v = link.velocity;
          const up = rotate(rot, [0, half, 0]);
          gaps += Math.hypot(p[0] + up[0] - above[0], p[1] + up[1] - above[1], p[2] + up[2] - above[2]);
          above = [p[0] - up[0], p[1] - up[1], p[2] - up[2]];
          speed = Math.max(speed, Math.hypot(v[0], v[1], v[2]));
        }
        if (ball) {
          const p = ball.position;
          gaps += Math.abs(Math.hypot(p[0] - above[0], p[1] - above[1], p[2] - above[2]) - Math.max(2 * c.radius, 0.02));
        }
        finite &&= Number.isFinite(gaps);
        stretch = Math.max(stretch, gaps / (c.segments * c.segment));
      });
      return { stretch, speed, finite };
    },
    centres: () => ropes.flatMap(({ links }) => links.flatMap((link) => link.position)),
  };
}

const label = (c: Case): string =>
  `${c.rep}${c.bend > 0 ? '+bend' : ''} ${c.ropes}×${c.segments} seg ${c.segment * 100} cm r ${c.radius * 1000} mm${c.weight ? ` weight ×${c.weight}` : ''}${c.angle ? ' swing' : ''}${c.bar ? ` bar r ${c.bar * 100} cm, ropes ${c.spacing * 100} cm apart` : ''} it ${c.iterations} dt 1/${Math.round(1 / c.dt)}`;

async function run(c: Case): Promise<Result> {
  const base: Result = { ...c, label: label(c), finite: false, peak: NaN, end: NaN, speed: NaN, colors: 0, clashes: 0, overflow: 0, msPerStep: null };
  const total = c.ropes * c.segments;
  let world: World | null = null;
  try {
    world = await World.create(c.rep === 'capsules'
      ? { device: device!, maxBodies: total + c.ropes + 2, dt: c.dt, iterations: c.iterations }
      : { device: device!, maxBodies: 2, maxParticles: c.ropes * (c.segments + 1), dt: c.dt, iterations: c.iterations });
    const built = c.rep === 'capsules' ? buildCapsules(world, c) : buildParticles(world, c);
    const steps = Math.round(c.seconds / c.dt);
    const every = Math.max(1, Math.round(0.1 / c.dt));
    // The bar: along z through the middle of the ropes' height, from one side of the field to the other
    const side = Math.ceil(Math.sqrt(c.ropes));
    const reach = (side * c.spacing) / 2 + 0.5;
    const barY = TOP - (c.segments * c.segment) / 2;
    const barX = (t: number) => -reach + 1.5 * t;
    const turned: [number, number, number, number] = [Math.SQRT1_2, 0, 0, Math.SQRT1_2];
    const bar = c.bar > 0 ? world.addCapsule({ position: [barX(0), barY, 0], rotation: turned, radius: c.bar, halfLength: reach, fixed: true }) : null;
    let peak = 0, last = { stretch: NaN, speed: NaN, finite: false }, finite = true, manifolds = 0, depth = -Infinity;
    for (let step = 1; step <= steps; step++) {
      // A bare step takes a moveTo's whole move
      bar?.moveTo([barX(step * c.dt), barY, 0], turned);
      world.step();
      if (step % every === 0 || step === steps) {
        await world.read();
        last = built.measure();
        finite &&= last.finite;
        peak = Math.max(peak, Math.abs(last.stretch));
        if (bar) {
          manifolds = Math.max(manifolds, (await world.solver.readCounters()).manifolds);
          const p = built.centres();
          const x = barX(step * c.dt);
          for (let k = 0; k < p.length; k += 3) depth = Math.max(depth, c.bar - Math.hypot(p[k] - x, p[k + 1] - barY));
        }
      }
    }
    let ms: number | null = null;
    if (c.timed > 0) {
      await device!.queue.onSubmittedWorkDone();
      let t = -performance.now();
      for (let step = 1; step <= c.timed; step++) {
        world.step();
        if (step % 10 === 0) await device!.queue.onSubmittedWorkDone();
      }
      await device!.queue.onSubmittedWorkDone();
      t += performance.now();
      ms = t / c.timed;
    }
    const counters = await world.solver.readCounters();
    if (world.error) throw world.error;
    return { ...base, finite, peak, end: last.stretch, speed: last.speed, colors: counters.colors, clashes: counters.clashes, overflow: counters.overflow, msPerStep: ms, ...(bar ? { manifolds, depth } : {}) };
  } catch (e) {
    return { ...base, error: e instanceof Error ? e.message : String(e) };
  } finally {
    world?.destroy();
  }
}

const pct = (x: number) => (Number.isFinite(x) ? `${(100 * x).toFixed(x < 0.001 ? 4 : 2)}%` : String(x));
const results: Record<string, Result[]> = {};
async function sweep(name: string, title: string, cases: Case[]): Promise<void> {
  if (only && !only.includes(name)) return;
  console.log(`\n## ${title}`);
  results[name] = [];
  for (const c of cases) {
    const r = await run(c);
    results[name].push(r);
    console.log(r.error
      ? `${r.label}: ERROR ${r.error.slice(0, 200)}`
      : `${r.label}: finite ${r.finite}, stretch peak ${pct(r.peak)} end ${pct(r.end)}, end speed ${r.speed.toExponential(1)} m/s, colours ${r.colors}, clashes ${r.clashes}, overflow ${r.overflow}${r.manifolds === undefined ? '' : `, most contact pairs ${r.manifolds}, deepest in the bar ${(1000 * r.depth!).toFixed(1)} mm`}${r.msPerStep === null ? '' : `, ${r.msPerStep.toFixed(2)} ms/step (${((1e6 * r.msPerStep) / (r.ropes * r.segments)).toFixed(1)} ns/segment)`}`);
  }
}

const REPS: Rep[] = ['soft', 'limit', 'hard', 'capsules'];
const each = (patch: Partial<Case>[], reps: Rep[] = REPS): Case[] => patch.flatMap((p) => reps.map((rep) => ({ ...BASE, ...p, rep })));

// 1. Stretch under its own weight against length: hung at rest, 5 s
await sweep('stretch', 'Own weight against length (hung at rest, 5 s)', each((quick ? [16, 64] : [16, 64, 256]).map((segments) => ({ segments }))));
// ... and what more iterations or steps buy the longest
if (!quick) await sweep('stretch-effort', 'The 256-segment rope with more effort', each([{ segments: 256, iterations: 20 }, { segments: 256, iterations: 40 }, { segments: 256, dt: 1 / 240 }]));
// 2. An end weight, in segment masses (32 segments: the rope itself weighs 32)
await sweep('weight', 'End weight (32 segments, hung at rest, 5 s)', each((quick ? [100] : [10, 100, 1000]).map((weight) => ({ weight }))));
// 3. Thin and long segments: the capsule's inertia about its axis falls with r², a particle's radius is only its collision size
await sweep('thin', 'Thin and long segments (32 segments, released level, 5 s)', [
  ...each([{ radius: 0.02, angle: Math.PI / 2 }, { radius: 0.005, angle: Math.PI / 2 }, { radius: 0.001, angle: Math.PI / 2 }, { radius: 0.0002, angle: Math.PI / 2 }], ['capsules']),
  ...each([{ radius: 0.001, segment: 0.2, angle: Math.PI / 2 }, { radius: 0.001, segment: 0.01, angle: Math.PI / 2 }], ['capsules', 'limit']),
]);
// 4. Released level: the swing's peak stretch
await sweep('swing', 'Released level (5 s)', each((quick ? [32] : [32, 128]).map((segments) => ({ segments, angle: Math.PI / 2 }))));
// 5. Cost per segment: ropes of 32 released 30° off, 2 s, then 120 timed steps
await sweep('cost', 'Step cost against segment count (32-segment ropes released 30° off; 2 s, then 120 timed steps)', [
  ...(costRopes ?? (quick ? [400] : [400, 1600, 3200, 6400])).flatMap((ropes) => [
    ...each([{ ropes, angle: Math.PI / 6, seconds: 2, timed: 120 }], ['limit', 'hard', 'capsules']),
    { ...BASE, ropes, angle: Math.PI / 6, seconds: 2, timed: 120, bend: 50 },
  ]),
]);
// 6. A bar swept through a field: what contact costs each build, in pairs and colours (ropes 10 cm apart, as the rope field's)
await sweep('bar', 'A bar swept through 400 ropes of 32 (10 cm apart; 4 s)', each([{ ropes: 400, spacing: 0.1, bar: 0.08, seconds: 4 }], ['limit', 'hard', 'capsules']));

if (jsonPath) {
  writeFileSync(jsonPath, `${JSON.stringify({ adapter: info?.description ?? null, date: new Date().toISOString(), quick, results }, null, 1)}\n`);
  console.log(`\nwrote ${jsonPath}`);
}
process.exit(0);
