// Why a pulled cloth overshoots its grip (STE-3653, after the tablecloth pull: docs/FINDINGS.md "The
// tablecloth pull"). Smallest reproductions, no contact, no gravity: a strip of N particles along x
// (one row of the tablecloth: 2 cm apart, 7.75e-5 kg each, 2e4 N/m edges) whose first particle is a
// kinematic grip ramping to SPEED m/s over RAMP s, then holding that speed. Per step: the far end's
// velocity, the largest edge strain, the force on the edge at the grip and at the far end.
//
//   ref   The CPU reference (src/avbd3d/ref, f64, sequential Gauss-Seidel in body order). The grip is a
//         mass-0 particle placed at its end-of-step position before each step. Body order "near" (grip
//         first: one sweep carries the pull down the strip) and "far" (far end first: the pull moves one
//         edge an iteration, as a coloured GPU solve does).
//   converge  The reference strip ('near' order, 0.3 s) at 1,000, 3,000 and 10,000 iterations: hard, and
//         2e4 N/m with and without the penalty floored at the material stiffness.
//   gpu   The public World on Dawn (graph-coloured, the tablecloth's solve): the same strip (and a 64 × 64
//         sheet), its first column pinned to a target.
//   tablecloth, tablecloth-more, margin, overhang
//         The tablecloth scene (examples/tablecloth-scene.ts, one table) at 6 m/s (and 0.5), with its
//         opt-in measurement options: tethers, the cloth's friction (0.4; 0.05625, a combined 0.15 with
//         the props' 0.4; 0), the contact margin, a smaller step, and the cloth moved 4 cm toward the grip
//         so its far edge ends on the table instead of hanging 3 cm over it.
//
// Tethers (long-range attachments): from the grip to every particle, a 1 N/m element of their starting
// distance with a 2% strain limit (a one-sided pull past 1.02 times it), as the public API builds one.
// The overshoot is measured as the far end's peak velocity over the grip's (1: none) and the far end's
// lead over a rigid strip's position at the end (positive: ahead of the grip, compressed).
// Run: node --experimental-transform-types --no-warnings scripts/cloth-pull.ts [ref,converge,gpu,tablecloth,tablecloth-more,margin,overhang] [--json <file>]
// M4 Max numbers only; nothing here is timed.
import { writeFileSync } from 'node:fs';
import { Particle } from '../src/avbd3d/ref/body.ts';
import { DistanceConstraint } from '../src/avbd3d/ref/forces.ts';
import { Solver } from '../src/avbd3d/ref/solver.ts';
import { buildTablecloth, clothGeometry, CLOTH, PULL as TABLE_PULL, tableLayout, worldOptions } from '../examples/tablecloth-scene.ts';
import { type ParticleSet, World } from '../src/lib/index.ts';

const args = process.argv.slice(2);
const jsonAt = args.indexOf('--json');
const jsonPath = jsonAt >= 0 ? args.splice(jsonAt, 2)[1] : null;
const parts = (args[0] ?? 'ref').split(',');

export const STRIP = { n: 64, spacing: 0.02, mass: 7.75e-5, stiffness: 2e4 } as const;
export const PULL = { speed: 6, ramp: 0.05, seconds: 0.5 } as const;
const DT = 1 / 120;

/** The grip's x at time t (s): a linear ramp of velocity to PULL.speed over PULL.ramp, then constant. */
export function gripX(t: number, speed: number = PULL.speed, ramp: number = PULL.ramp): number {
  if (t <= 0) return 0;
  if (t < ramp) return -(0.5 * speed * t * t) / ramp;
  return -(0.5 * speed * ramp + speed * (t - ramp));
}

export interface RefCase {
  iterations: number;
  order: 'near' | 'far';
  /** 'hard': Infinity; a number: N/m. */
  stiffness: 'hard' | number;
  limit: number;
  damping: number;
  alpha?: number;
  gamma?: number;
  /** The penalty never below floor·k (1: the material stiffness from the start, a VBD spring; 0: the reference). */
  floor?: number;
  /**
   * Tethers (long-range attachments): from the grip to every particle, a 1 N/m element of the strip's
   * length to it with a strain limit of this ε: a one-sided pull past (1 + ε)·rest, as the public API
   * builds one (addDistanceConstraints with a strainLimit). 0: none.
   */
  tether?: number;
}

/**
 * An edge whose penalty is floored at floor·k, and (on the grip's edge) which moves the grip to its
 * end-of-step position only after its step-start error C0 is taken: the grip's motion is then the step's
 * new violation, not a pre-existing error that Eq. 18 keeps (α of it) on a hard row.
 */
class PullEdge extends DistanceConstraint {
  floor = 0;
  moveGrip: (() => void) | null = null;
  override initialize(): boolean {
    const ok = super.initialize();
    if (Number.isFinite(this.stiffness) && this.floor > 0) this.penalty = Math.max(this.penalty, this.floor * this.stiffness);
    this.moveGrip?.();
    return ok;
  }
}

export interface Trace {
  /** Peak far-end speed over the grip's; the far end's lead (m) over a rigid strip at the end; peak strain; final strain. */
  overshoot: number;
  lead: number;
  peakStrain: number;
  endStrain: number;
  /** Per step: far-end vx, largest strain, grip edge force, far edge force. */
  steps: { far: number; strain: number; fGrip: number; fFar: number }[];
}

export function runRef(c: RefCase, seconds: number = PULL.seconds): Trace {
  const s = new Solver();
  s.gravity = 0;
  s.dt = DT;
  s.iterations = c.iterations;
  if (c.alpha !== undefined) s.alpha = c.alpha;
  if (c.gamma !== undefined) s.gamma = c.gamma;
  const { n, spacing, mass } = STRIP;
  const order = Array.from({ length: n }, (_, i) => (c.order === 'near' ? i : n - 1 - i));
  const ps: Particle[] = new Array(n);
  for (const i of order) ps[i] = new Particle(s, i === 0 ? 0 : mass, spacing / 2, [i * spacing, 0, 0]);
  const edges: PullEdge[] = [];
  const eorder = Array.from({ length: n - 1 }, (_, i) => (c.order === 'near' ? i : n - 2 - i));
  const made: PullEdge[] = new Array(n - 1);
  for (const i of eorder) {
    const e = new PullEdge(s, ps[i], ps[i + 1], [0, 0, 0], [0, 0, 0], c.stiffness === 'hard' ? Infinity : c.stiffness);
    e.limit = c.limit;
    e.damping = c.damping;
    e.floor = c.floor ?? 0;
    made[i] = e;
  }
  edges.push(...made);
  if (c.tether) {
    for (let i = 2; i < n; i++) {
      const t = new DistanceConstraint(s, ps[0], ps[i], [0, 0, 0], [0, 0, 0], 1, i * spacing);
      t.limit = c.tether;
    }
  }
  const force = (e: DistanceConstraint) => {
    const a = e.bodyA!.positionLin;
    const b = e.bodyB.positionLin;
    const len = Math.hypot(a[0] - b[0], a[1] - b[1], a[2] - b[2]);
    const elastic = e.stiffness === Infinity ? e.lambda : e.penalty * (len - e.rest);
    const lim = e.limit > 0 ? Math.max(0, e.penaltyLimit * (len - e.rest * (1 + e.limit))) : 0;
    return elastic + lim;
  };
  const steps: Trace['steps'] = [];
  const total = Math.round(seconds / DT);
  let overshoot = 0;
  let peakStrain = 0;
  let strain = 0;
  let k = 0;
  made[0].moveGrip = () => { ps[0].positionLin[0] = gripX(k * DT); };
  for (k = 1; k <= total; k++) {
    s.step();
    strain = 0;
    for (const e of edges) {
      const a = e.bodyA!.positionLin;
      const b = e.bodyB.positionLin;
      strain = Math.max(strain, Math.hypot(a[0] - b[0], a[1] - b[1], a[2] - b[2]) / e.rest - 1);
    }
    peakStrain = Math.max(peakStrain, strain);
    const far = ps[n - 1].velocityLin[0];
    overshoot = Math.max(overshoot, -far / PULL.speed);
    steps.push({ far, strain, fGrip: force(edges[0]), fFar: force(edges[n - 2]) });
  }
  const lead = -((ps[n - 1].positionLin[0] - (n - 1) * spacing) - gripX(total * DT));
  return { overshoot, lead, peakStrain, endStrain: strain, steps };
}

const record: Record<string, unknown> = { script: 'scripts/cloth-pull.ts', started: new Date().toISOString(), strip: STRIP, pull: PULL, dt: DT };
const pct = (x: number) => `${(100 * x).toFixed(1)}%`;

if (parts.includes('ref')) {
  const rows = [];
  const cases: RefCase[] = [];
  for (const order of ['near', 'far'] as const) {
    for (const iterations of [10, 40, 200]) {
      cases.push({ iterations, order, stiffness: 'hard', limit: 0, damping: 0 });
      cases.push({ iterations, order, stiffness: STRIP.stiffness, limit: 0, damping: 0 });
      cases.push({ iterations, order, stiffness: STRIP.stiffness, limit: 0.02, damping: 0 });
      cases.push({ iterations, order, stiffness: STRIP.stiffness, limit: 0, damping: 0, floor: 1 });
      cases.push({ iterations, order, stiffness: STRIP.stiffness, limit: 0.02, damping: 0, floor: 1 });
      cases.push({ iterations, order, stiffness: 'hard', limit: 0, damping: 0, gamma: 0 });
      cases.push({ iterations, order, stiffness: STRIP.stiffness, limit: 0.02, damping: 0, tether: 0.02 });
    }
  }
  for (const c of cases) {
    const t = runRef(c);
    const label = `ref ${c.order.padEnd(4)} ${String(c.iterations).padStart(3)} it ${c.stiffness === 'hard' ? 'hard' : `${c.stiffness} N/m`}${c.limit ? ` limit ${c.limit}` : ''}${c.damping ? ` damping ${c.damping}` : ''}${c.floor ? ` floor ${c.floor}` : ''}${c.gamma !== undefined ? ` gamma ${c.gamma}` : ''}${c.tether ? ` tethers ${c.tether}` : ''}`;
    console.log(`${label.padEnd(40)} far peak ${t.overshoot.toFixed(3)}× grip, lead at ${PULL.seconds} s ${(100 * t.lead).toFixed(1)} cm, strain peak ${pct(t.peakStrain)} end ${pct(t.endStrain)}`);
    rows.push({ ...c, overshoot: t.overshoot, lead: t.lead, peakStrain: t.peakStrain, endStrain: t.endStrain, trace: t.steps.slice(0, 40).map((x) => ({ far: +x.far.toFixed(4), strain: +x.strain.toFixed(5), fGrip: +x.fGrip.toPrecision(4), fFar: +x.fFar.toPrecision(4) })) });
  }
  record.ref = rows;
}

if (parts.includes('converge')) {
  const rows = [];
  for (const iterations of [1000, 3000, 10000]) {
    for (const [stiffness, floor] of [['hard', 0], [STRIP.stiffness, 1], [STRIP.stiffness, 0]] as const) {
      const t = runRef({ iterations, order: 'near', stiffness, limit: 0, damping: 0, floor }, 0.3);
      console.log(`converge ${iterations} it ${stiffness === 'hard' ? 'hard' : `${stiffness} N/m`}${floor ? ' floor 1' : ''}: far peak ${t.overshoot.toFixed(3)}× grip, strain peak ${(100 * t.peakStrain).toFixed(2)}%`);
      rows.push({ iterations, stiffness, floor, seconds: 0.3, overshoot: t.overshoot, peakStrain: t.peakStrain });
    }
  }
  record.converge = rows;
}

export interface GpuCase {
  shape: 'strip' | 'sheet';
  iterations: number;
  stiffness: 'hard' | number;
  limit: number;
  tether: number;
}

/** The strip (or the tablecloth's 64 × 64 sheet, flat in free space) on the World, its first column pinned to a target. */
async function runGpu(device: GPUDevice, c: GpuCase, seconds: number = PULL.seconds) {
  const { n, spacing, mass } = STRIP;
  const count = c.shape === 'strip' ? n : CLOTH.n * CLOTH.n;
  const world = await World.create({ device, maxBodies: 1, maxParticles: count, maxTargets: 1, dt: DT, iterations: c.iterations, gravity: [0, 0, 0] });
  try {
    let set: ParticleSet;
    /** Particle at column i (along the pull, 0 the grip's) and row j. */
    let at: (i: number, j: number) => number;
    let rows: number;
    let edges: number[];
    if (c.shape === 'strip') {
      const positions = new Float32Array(3 * n);
      for (let i = 0; i < n; i++) positions[3 * i] = i * spacing;
      set = world.addParticles({ positions, mass, radius: spacing / 2 })!;
      const pairs: number[] = [];
      for (let i = 0; i + 1 < n; i++) pairs.push(i, i + 1);
      world.addDistanceConstraints(set, pairs, c.stiffness === 'hard' ? { stiffness: 'hard' } : { stiffness: c.stiffness, strainLimit: c.limit });
      at = (i) => i;
      rows = 1;
      edges = pairs;
    } else {
      const { geometry } = clothGeometry(tableLayout(1));
      const cloth = world.addCloth(geometry, { density: CLOTH.density, stretch: c.stiffness, bending: CLOTH.bending, ...(c.stiffness === 'hard' ? {} : { strainLimit: c.limit }) })!;
      set = cloth.set;
      const map = cloth.topology.renderToParticle;
      at = (i, j) => map[j * CLOTH.n + i];
      rows = CLOTH.n;
      edges = Array.from(cloth.topology.edges);
    }
    const cols = c.shape === 'strip' ? n : CLOTH.n;
    if (c.tether) {
      const pairs: number[] = [];
      const rest: number[] = [];
      const p0 = set.positions;
      for (let j = 0; j < rows; j++) {
        for (let i = 2; i < cols; i++) {
          const [a, b] = [at(0, j), at(i, j)];
          pairs.push(a, b);
          rest.push(Math.abs(p0[3 * b] - p0[3 * a]));
        }
      }
      world.addDistanceConstraints(set, pairs, { stiffness: 1, rest, strainLimit: c.tether });
    }
    const x0 = Array.from({ length: rows }, (_, j) => set.positions[3 * at(0, j)]);
    const grip = world.addTargets(1, new Float32Array([0, 0, 0, 0, 0, 0, 1]))!;
    world.attach(set, Array.from({ length: rows }, (_, j) => at(0, j)), grip.target(0), { stiffness: 'pin' });
    const r = Float64Array.from(edges.map((_, k) => k).filter((k) => k % 2 === 0), (k) => {
      const [a, b] = [3 * edges[k], 3 * edges[k + 1]];
      const p = set.positions;
      return Math.hypot(p[a] - p[b], p[a + 1] - p[b + 1], p[a + 2] - p[b + 2]);
    });
    const total = Math.round(seconds / DT);
    let overshoot = 0;
    let peakStrain = 0;
    let lag = 0;
    const far: number[] = [];
    for (let k = 1; k <= total; k++) {
      grip.setPoses(new Float32Array([gripX(k * DT), 0, 0, 0, 0, 0, 1]));
      world.step();
      await world.read();
      const p = set.positions;
      const v = set.velocities;
      let mean = 0;
      for (let j = 0; j < rows; j++) mean += v[3 * at(cols - 1, j)];
      mean /= rows;
      far.push(mean);
      overshoot = Math.max(overshoot, -mean / PULL.speed);
      // How far the grip column's particles are behind the target (m)
      for (let j = 0; j < rows; j++) lag = Math.max(lag, Math.abs(p[3 * at(0, j)] - x0[j] - gripX(k * DT)));
      for (let e = 0; e < edges.length; e += 2) {
        const [a, b] = [3 * edges[e], 3 * edges[e + 1]];
        peakStrain = Math.max(peakStrain, Math.hypot(p[a] - p[b], p[a + 1] - p[b + 1], p[a + 2] - p[b + 2]) / r[e / 2] - 1);
      }
    }
    if (world.error) throw world.error;
    return { overshoot, peakStrain, gripLag: lag, far: far.slice(0, 40).map((x) => +x.toFixed(3)) };
  } finally {
    world.destroy();
  }
}

if (parts.includes('gpu')) {
  const { device, skip } = await import('../tests-gpu/device.ts');
  if (!device) {
    console.log(`gpu skipped: ${skip}`);
  } else {
    const rows = [];
    for (const shape of ['strip', 'sheet'] as const) {
      for (const iterations of [10, 40]) {
        for (const [stiffness, limit, tether] of [['hard', 0, 0], [STRIP.stiffness, 0.02, 0], [STRIP.stiffness, 0.02, 0.02]] as const) {
          const c: GpuCase = { shape, iterations, stiffness, limit, tether };
          const t = await runGpu(device, c);
          console.log(`gpu ${shape} ${String(iterations).padStart(2)} it ${stiffness === 'hard' ? 'hard' : `${stiffness} N/m limit ${limit}`}${tether ? ` tethers ${tether}` : ''}: far peak ${t.overshoot.toFixed(3)}× grip, strain peak ${pct(t.peakStrain)}, grip column off its target by ${(1000 * t.gripLag).toFixed(2)} mm at most`);
          rows.push({ ...c, ...t });
        }
      }
    }
    record.gpu = rows;
  }
}

/** The tablecloth (examples/tablecloth-scene.ts), one table, pulled at `speed`: the props' horizontal displacement from the pull's start. */
async function runTablecloth(device: GPUDevice, speed: number, seconds: number, clothFriction: number, tethers: number, dt: number = DT, margin?: number, shift = 0) {
  const world = await World.create({ device, ...worldOptions(1), dt });
  if (margin !== undefined) world.solver.params.contactMargin = margin;
  try {
    const scene = buildTablecloth(world, 1, { clothFriction, tethers, shift });
    const startStep = Math.round(TABLE_PULL.settle / dt);
    let start: number[][] = [];
    let strain = 0;
    const e = scene.cloth.topology.edges;
    const r = scene.cloth.topology.positions;
    for (let k = 1; k <= Math.round(seconds / dt); k++) {
      scene.frame(k * dt, { start: TABLE_PULL.settle, speed });
      world.step();
      await world.read();
      if (k === startStep) start = scene.props.map((b) => [...b.position]);
      if (k <= startStep) continue;
      const p = scene.cloth.set.positions;
      for (let q = 0; q < e.length; q += 2) {
        const [a, b] = [3 * e[q], 3 * e[q + 1]];
        strain = Math.max(strain, Math.hypot(p[a] - p[b], p[a + 1] - p[b + 1], p[a + 2] - p[b + 2]) / Math.hypot(r[a] - r[b], r[a + 1] - r[b + 1], r[a + 2] - r[b + 2]) - 1);
      }
    }
    const moved = scene.props.map((b, k) => Math.hypot(b.position[0] - start[k][0], b.position[2] - start[k][2])).sort((a, b) => a - b);
    const carried = scene.props.filter((b, k) => start[k][0] - b.position[0] >= 0.5).length / scene.props.length;
    const { overflowSteps } = await world.readContactStorage();
    if (world.error) throw world.error;
    return { median: moved[moved.length >> 1], largest: moved[moved.length - 1], within5cm: moved.filter((m) => m <= 0.05).length, carried, strain, overflow: overflowSteps };
  } finally {
    world.destroy();
  }
}

if (parts.includes('tablecloth') || parts.includes('tablecloth-more')) {
  const { device, skip } = await import('../tests-gpu/device.ts');
  if (!device) {
    console.log(`tablecloth skipped: ${skip}`);
  } else {
    const rows = [];
    // Cloth friction 0.4 (combined with the props' 0.4: 0.4) and 0.05625 (combined 0.15, √(0.05625 · 0.4))
    for (const [speed, seconds] of parts.includes('tablecloth') ? [[TABLE_PULL.fast, 2], [TABLE_PULL.slow, 6]] as const : []) {
      for (const clothFriction of speed === TABLE_PULL.fast ? [0.4, 0.05625] : [0.4]) {
        for (const tethers of [0, 0.02]) {
          const t = await runTablecloth(device, speed, seconds, clothFriction, tethers);
          console.log(`tablecloth ${speed} m/s, combined friction ${Math.sqrt(clothFriction * 0.4).toFixed(2)}${tethers ? `, tethers ${tethers}` : ''}: props moved median ${(100 * t.median).toFixed(1)} cm, largest ${(100 * t.largest).toFixed(1)} cm, ${t.within5cm}/30 within 5 cm, ${(100 * t.carried).toFixed(0)}% ≥ 0.5 m along −x; cloth strain peak ${pct(t.strain)}; overflow ${t.overflow}`);
          rows.push({ speed, seconds, clothFriction, combined: Math.sqrt(clothFriction * 0.4), tethers, ...t });
        }
      }
    }
    // Friction 0 on the cloth with tethers; and the step halved and quartered (1/240, 1/480; 10 iterations)
    for (const [clothFriction, dt] of [[0, DT], [0.05625, 1 / 240], [0.05625, 1 / 480]] as const) {
      const t = await runTablecloth(device, TABLE_PULL.fast, 2, clothFriction, 0.02, dt);
      console.log(`tablecloth 6 m/s, combined friction ${Math.sqrt(clothFriction * 0.4).toFixed(2)}, tethers 0.02, dt 1/${Math.round(1 / dt)}: props moved median ${(100 * t.median).toFixed(1)} cm, largest ${(100 * t.largest).toFixed(1)} cm, ${t.within5cm}/30 within 5 cm, ${(100 * t.carried).toFixed(0)}% ≥ 0.5 m along −x; cloth strain peak ${pct(t.strain)}; overflow ${t.overflow}`);
      rows.push({ speed: TABLE_PULL.fast, seconds: 2, clothFriction, combined: Math.sqrt(clothFriction * 0.4), tethers: 0.02, dt, ...t });
    }
    record.tablecloth = rows;
  }
}

if (parts.includes('margin')) {
  const { device } = await import('../tests-gpu/device.ts');
  const rows = [];
  // The contact margin (World default 0.01, the cloth's particle radius) against the props' carry, with tethers
  for (const margin of [0.005, 0.002, 0.001]) {
    for (const clothFriction of [0, 0.05625, 0.4]) {
      const t = await runTablecloth(device!, TABLE_PULL.fast, 2, clothFriction, 0.02, DT, margin);
      console.log(`margin ${margin}: tablecloth 6 m/s, combined friction ${Math.sqrt(clothFriction * 0.4).toFixed(2)}, tethers 0.02: props moved median ${(100 * t.median).toFixed(1)} cm, largest ${(100 * t.largest).toFixed(1)} cm, ${t.within5cm}/30 within 5 cm, ${(100 * t.carried).toFixed(0)}% ≥ 0.5 m along −x; cloth strain peak ${pct(t.strain)}; overflow ${t.overflow}`);
      rows.push({ margin, clothFriction, combined: Math.sqrt(clothFriction * 0.4), tethers: 0.02, ...t });
    }
  }
  record.margin = rows;
}

if (parts.includes('overhang')) {
  const { device } = await import('../tests-gpu/device.ts');
  const rows = [];
  // The cloth moved 4 cm toward the grip: its far edge 1 cm inside the table's (3 cm over it, hanging, by default)
  for (const tethers of [0, 0.02]) {
    for (const clothFriction of [0, 0.05625, 0.4]) {
      const t = await runTablecloth(device!, TABLE_PULL.fast, 2, clothFriction, tethers, DT, undefined, -0.04);
      console.log(`far edge on the table: 6 m/s, combined friction ${Math.sqrt(clothFriction * 0.4).toFixed(2)}${tethers ? ', tethers 0.02' : ''}: props moved median ${(100 * t.median).toFixed(1)} cm, largest ${(100 * t.largest).toFixed(1)} cm, ${t.within5cm}/30 within 5 cm, ${(100 * t.carried).toFixed(0)}% ≥ 0.5 m along −x; cloth strain peak ${pct(t.strain)}; overflow ${t.overflow}`);
      rows.push({ shift: -0.04, clothFriction, combined: Math.sqrt(clothFriction * 0.4), tethers, ...t });
    }
  }
  record.overhang = rows;
}

if (jsonPath) writeFileSync(jsonPath, JSON.stringify(record, null, 1));
