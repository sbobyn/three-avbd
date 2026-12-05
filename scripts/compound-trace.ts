// A compound's contacts step by step (STE-3739 / STE-3740 / STE-3747, 2026-12-04; docs/FINDINGS.md "deepContacts as a
// default: what the six tests measure"), headless on Dawn, M4 Max numbers only. Diagnostics, no assertions. Two modes:
//
//   pour   the compounds page's pour (examples/compounds-scene.ts) of `count` for `steps`; for the traced body
//          (`--body`, its index), every step from `--from` to `--to`: its pose and part centres above the ground, and
//          each manifold it is in (the heightfield's, and a body's with a contact deeper than 3 cm): the header (the
//          point count | generation << 4), the normal, and per point the key (hex), c0 (mm), λ (kN) and penalty.
//          The compounds lost (a part point 0.2 m under the ground) are listed at the end with their depth history.
//   pose   one compound of a kind (`--kind`, default table) alone on the same heightfield at a pose (`--pose`, JSON:
//          position, rotation, velocity, angularVelocity; default: table 5607 after step 55 of the 10,000 pour with
//          ccd, STE-3740) for `--steps` (8): each step the deepest corner of part `--part` (2) and the body's
//          heightfield points (c0, body-local anchor, λ).
//
// Options: `--deep '{json}'` (deepContacts), `--ccd` (ccd: true), `--ccd-off-at N` (ccd off after step N),
// `--alone-at N` (every other compound disabled after step N: whether a pose found in the pile is found alone),
// `--anchors` (pour: each heightfield point's world anchor, the ground under it and its normal speed, and part
// `--part`'s corners), `--counters` (the step's geometry counters, truncation flags included), `--pose-out` (pour: the
// traced body's pose each step, as JSON for `pose`), `--all` (pour: every manifold of the body).
//
//   node --experimental-transform-types --no-warnings scripts/compound-trace.ts pour 10000 70 --body 5607 --from 50 --ccd
//   node --experimental-transform-types --no-warnings scripts/compound-trace.ts pose --ccd --steps 8

import { buildCompounds, groundHeights, KINDS, PILE, pileLayout, TERRAIN, WORLD, worldOptions } from '../examples/compounds-scene.ts';
import { transform, vec3 } from '../src/avbd3d/ref/math.ts';
import { CONTACT_WORDS, MANIFOLD_WORDS } from '../src/avbd3d/gpu/layout.ts';
import { heightfieldCorners, type Heightfield } from '../src/queries/heightfield.ts';
import { type Body, type DeepContacts, World } from '../src/lib/index.ts';
import { device, skip } from '../tests-gpu/device.ts';

if (skip || !device) {
  console.log(`skipped: ${skip}`);
  process.exit(0);
}
const gpu = device;
const option = (k: string) => { const i = process.argv.indexOf(k); return i > 0 ? process.argv[i + 1] : undefined; };
const flag = (k: string) => process.argv.includes(k);
const deep: DeepContacts | undefined = option('--deep') ? JSON.parse(option('--deep')!) : undefined;
const PART = Number(option('--part') ?? 2);
const UNDER = 0.2;

/** The ground's height under (x, z) on the heightfield's triangle there, or null off the grid. */
function groundY(hf: Heightfield, x: number, z: number): number | null {
  const u = (x - hf.xs[0]) / hf.cell[0], v = (z - hf.zs[0]) / hf.cell[1];
  if (!(u >= 0 && v >= 0 && u <= hf.columns - 1 && v <= hf.rows - 1)) return null;
  const j = Math.min(Math.floor(u), hf.columns - 2), i = Math.min(Math.floor(v), hf.rows - 2);
  const t = 2 * (i * (hf.columns - 1) + j) + (u - j >= v - i ? 0 : 1);
  const [a, b, c] = heightfieldCorners(hf, t).map(([r, s]) => [hf.xs[s], hf.local[r * hf.columns + s], hf.zs[r]]);
  const e1 = [b[0] - a[0], b[1] - a[1], b[2] - a[2]], e2 = [c[0] - a[0], c[1] - a[1], c[2] - a[2]];
  const n = [e1[1] * e2[2] - e1[2] * e2[1], e1[2] * e2[0] - e1[0] * e2[2], e1[0] * e2[1] - e1[1] * e2[0]];
  return a[1] - (n[0] * (x - a[0]) + n[2] * (z - a[2])) / n[1] + hf.center[1];
}

/** A part's corner points in the body's frame (a capsule's two end bottoms, its radius below). */
function partPoints(body: Body, ci: number): { local: number[]; drop: number }[] {
  const c = body.compound!.shape.children[ci];
  const [x, y, z] = c.size;
  if (c.shape === 'box') return Array.from({ length: 8 }, (_, k) => ({ local: [...transform(vec3(), c.position, c.rotation, [(k & 1 ? 0.5 : -0.5) * x, (k & 2 ? 0.5 : -0.5) * y, (k & 4 ? 0.5 : -0.5) * z])], drop: 0 }));
  const r = x / 2, h = Math.max(y / 2 - r, 0);
  return [-1, 1].map((s) => ({ local: [...transform(vec3(), c.position, c.rotation, [0, s * h, 0])], drop: r }));
}

/** The deepest part point under the ground: [depth (m), part index]. */
function deepest(hf: Heightfield, body: Body): [number, number] {
  let best: [number, number] = [-Infinity, -1];
  body.compound!.shape.children.forEach((_, ci) => {
    for (const { local, drop } of partPoints(body, ci)) {
      const p = transform(vec3(), body.position, body.rotation, local as never);
      const g = p.every(Number.isFinite) ? groundY(hf, p[0], p[2]) : null;
      const d = g === null ? Infinity : g - (p[1] - drop);
      if (d > best[0]) best = [d, ci];
    }
  });
  return best;
}

/** The manifolds `body` is in after the last step, read from the solver's buffers (internals: a diagnostic). */
async function manifolds(world: World, body: Body) {
  const sv = world.solver as any;
  const counters = await world.solver.readCounters();
  const pairs = Math.min(counters.manifolds, sv.manifoldCapacity), points = Math.min(counters.contacts, sv.contactCapacity);
  const last = 1 - sv.storage.parity;
  const [mw, cw] = await Promise.all([sv.read(sv.storage.manifoldBuffers[last], pairs * MANIFOLD_WORDS * 4), sv.read(sv.storage.contactBuffers[last], points * CONTACT_WORDS * 4)]);
  const mu = new Uint32Array(mw), mf = new Float32Array(mw), cu = new Uint32Array(cw), cf = new Float32Array(cw);
  const out: { other: number; isA: boolean; header: number; normal: number[]; points: { key: number; c0: number; lam: number; pen: number; rA: number[]; rB: number[] }[] }[] = [];
  for (let m = 0; m < pairs; m++) {
    const o = m * MANIFOLD_WORDS;
    if (mu[o] !== body.index && mu[o + 1] !== body.index) continue;
    const pts = [];
    for (let c = mu[o + 2]; c < mu[o + 2] + (mu[o + 3] & 15); c++) {
      const k = c * CONTACT_WORDS;
      pts.push({ key: cu[k + 3] >>> 0, c0: cf[k + 7], lam: cf[k + 12], pen: cf[k + 8], rA: [cf[k], cf[k + 1], cf[k + 2]], rB: [cf[k + 4], cf[k + 5], cf[k + 6]] });
    }
    out.push({ other: mu[o] === body.index ? mu[o + 1] : mu[o], isA: mu[o] === body.index, header: mu[o + 3] >>> 0, normal: [...mf.subarray(o + 4, o + 7)], points: pts });
  }
  return out;
}

const fixed = (v: ArrayLike<number>, d = 2) => `[${Array.from(v, (x) => x.toFixed(d)).join(', ')}]`;

async function counters(world: World) {
  const c = await world.solver.readCounters();
  return JSON.stringify({ geometryPairs: c.geometryPairs, staged: c.staged, truncated: c.geometryTruncated, overflow: c.overflow, manifolds: c.manifolds, contacts: c.contacts });
}

async function pour(count: number, steps: number) {
  const world = await World.create({ device: gpu, ...worldOptions(pileLayout(count)), ...(flag('--ccd') ? { ccd: true as const } : {}), ...(deep ? { deepContacts: deep } : {}) });
  try {
    const scene = buildCompounds(world, count, groundHeights());
    scene.fill();
    const hf = (scene.terrain as any).heightfield.heightfield as Heightfield;
    const traced = Number(option('--body') ?? -1), from = Number(option('--from') ?? 30), to = Number(option('--to') ?? steps);
    const offAt = option('--ccd-off-at'), aloneAt = option('--alone-at');
    const history = new Map<number, string[]>(), lostAt = new Map<number, number>();
    console.log(`pour of ${count} for ${steps} steps${flag('--ccd') ? ', ccd' : ''}${deep ? `, deepContacts ${JSON.stringify(deep)}` : ''}; M4 Max`);
    for (let step = 1; step <= steps; step++) {
      if (aloneAt && step === Number(aloneAt) + 1) {
        for (const b of scene.pile) if (b.index !== traced) b.setEnabled(false);
        console.log(`every compound but ${traced} disabled before step ${step}`);
      }
      if (offAt && step === Number(offAt) + 1) {
        world.ccd = null;
        console.log(`ccd off from step ${step}`);
      }
      world.step();
      await world.read();
      const tb = scene.pile.find((p) => p.index === traced);
      if (tb && step >= from && step <= to) {
        for (const m of await manifolds(world, tb)) {
          const onGround = m.other === scene.terrain.index;
          if (!flag('--all') && !onGround && !m.points.some((p) => p.c0 < -0.03)) continue;
          console.log(`   ${onGround ? 'heightfield' : `body ${m.other}`} header ${m.header.toString(16)} n ${fixed(m.normal)} ${m.points.map((p) => `${p.key.toString(16)}:${(1000 * p.c0).toFixed(0)}mm/${(-p.lam / 1000).toFixed(1)}kN/p${p.pen.toExponential(1)}`).join(' ')}`);
          if (onGround && flag('--anchors')) for (const p of m.points) {
            const r = m.isA ? p.rA : p.rB;
            const rw = transform(vec3(), [0, 0, 0], tb.rotation, r as never);
            const n = m.normal.map((x) => (m.isA ? x : -x)), w = tb.angularVelocity, v = tb.velocity;
            const pv = [v[0] + w[1] * rw[2] - w[2] * rw[1], v[1] + w[2] * rw[0] - w[0] * rw[2], v[2] + w[0] * rw[1] - w[1] * rw[0]];
            const at = [rw[0] + tb.position[0], rw[1] + tb.position[1], rw[2] + tb.position[2]];
            console.log(`      ${p.key.toString(16)} c0 ${(1000 * p.c0).toFixed(1)} mm body-local ${fixed(r, 3)} world ${fixed(at, 3)} ground ${groundY(hf, at[0], at[2])?.toFixed(3)} normal speed ${(pv[0] * n[0] + pv[1] * n[1] + pv[2] * n[2]).toFixed(2)} m/s`);
          }
        }
        if (flag('--anchors')) {
          const corners = partPoints(tb, PART).map(({ local, drop }) => {
            const w = transform(vec3(), tb.position, tb.rotation, local as never);
            return `${fixed(local)} ${(1000 * (groundY(hf, w[0], w[2])! - (w[1] - drop))).toFixed(0)}mm`;
          });
          console.log(`   part ${PART} corners (body-local, depth): ${corners.join(' ')}`);
        }
        if (flag('--counters')) console.log(`   counters ${await counters(world)}`);
        if (flag('--pose-out')) console.log(`POSE ${step} ${JSON.stringify({ position: [...tb.position], rotation: [...tb.rotation], velocity: [...tb.velocity], angularVelocity: [...tb.angularVelocity], kind: scene.kinds[scene.pile.indexOf(tb)] })}`);
        const parts = tb.compound!.shape.children.map((c) => { const p = transform(vec3(), tb.position, tb.rotation, c.position); return (p[1] - groundY(hf, p[0], p[2])!).toFixed(3); });
        const [d, p] = deepest(hf, tb);
        console.log(`step ${step}: v ${fixed(tb.velocity)} w ${fixed(tb.angularVelocity)} up ${fixed(transform(vec3(), [0, 0, 0], tb.rotation, [0, 1, 0]))} part centres above the ground [${parts}] deepest ${(1000 * d).toFixed(0)} mm (part ${p})`);
      }
      for (const b of scene.pile) {
        const [d, ci] = deepest(hf, b);
        if (d > 0.02 || history.has(b.index)) history.set(b.index, [...(history.get(b.index) ?? []), `${step}:${(1000 * d).toFixed(0)}mm p${ci} v${Math.hypot(...b.velocity).toFixed(2)}`]);
        if (d > UNDER && !lostAt.has(b.index)) lostAt.set(b.index, step);
      }
    }
    console.log(`\nlost ${lostAt.size}`);
    for (const [i, s] of lostAt) {
      const b = scene.pile.find((p) => p.index === i)!;
      console.log(`  body ${i} (${scene.kinds[scene.pile.indexOf(b)]}) at step ${s}: ${history.get(i)!.filter((e) => { const k = Number(e.split(':')[0]); return k >= s - 50 && k <= s + 15; }).join(' | ')}`);
    }
  } finally {
    world.destroy();
  }
}

async function pose(steps: number) {
  const P = JSON.parse(option('--pose') ?? '{"position":[-5.257778167724609,-0.5974981188774109,5.833612442016602],"rotation":[-0.3121112585067749,-0.6369551420211792,-0.5788173079490662,0.4022998511791229],"velocity":[-0.4766177833080292,-2.82108998298645,0.4714679419994354],"angularVelocity":[4.955446243286133,-0.5253736972808838,4.313318729400635]}');
  const kind = (option('--kind') ?? P.kind ?? 'table') as keyof typeof KINDS;
  const world = await World.create({ device: gpu, maxBodies: 4, ...WORLD, ...(flag('--ccd') ? { ccd: true as const } : {}), ...(deep ? { deepContacts: deep } : {}) });
  try {
    const n = TERRAIN.samples;
    const terrain = world.addHeightfield({ heights: groundHeights(), rows: n, columns: n, size: [TERRAIN.size, TERRAIN.size], friction: TERRAIN.friction })!;
    const hf = (terrain as any).heightfield.heightfield as Heightfield;
    const body = world.addCompound({ parts: [...KINDS[kind]], density: PILE.density, friction: PILE.friction, position: P.position, rotation: P.rotation, velocity: P.velocity, angularVelocity: P.angularVelocity })!;
    console.log(`${kind} alone at ${fixed(P.position, 3)}${flag('--ccd') ? ', ccd' : ''}${deep ? `, deepContacts ${JSON.stringify(deep)}` : ''}; M4 Max`);
    for (let step = 1; step <= steps; step++) {
      world.step();
      await world.read();
      let d = -Infinity, at = '';
      for (const { local, drop } of partPoints(body, PART)) {
        const w = transform(vec3(), body.position, body.rotation, local as never);
        const depth = groundY(hf, w[0], w[2])! - (w[1] - drop);
        if (depth > d) { d = depth; at = fixed(local); }
      }
      console.log(`step ${step}: part ${PART} deepest corner ${(1000 * d).toFixed(0)} mm at ${at}; v ${fixed(body.velocity)} |w| ${Math.hypot(...body.angularVelocity).toFixed(1)}${flag('--counters') ? `; ${await counters(world)}` : ''}`);
      for (const m of await manifolds(world, body)) {
        console.log(`   generation ${m.header >> 4}: ${m.points.map((p) => `${p.key.toString(16)} c0 ${(1000 * p.c0).toFixed(0)} mm at ${fixed(m.isA ? p.rA : p.rB)} λ ${(-p.lam).toFixed(0)}`).join('; ')}`);
      }
    }
  } finally {
    world.destroy();
  }
}

const mode = process.argv[2] ?? 'pose';
if (mode === 'pour') await pour(Number(process.argv[3] ?? 10000), Number(process.argv[4] ?? 70));
else await pose(Number(option('--steps') ?? 8));
process.exit(0);
