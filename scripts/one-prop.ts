// One prop on a pulled tablecloth at zero friction (STE-3653, §7 row 2; docs/FINDINGS.md "A pulled cloth
// overshoots its grip": with the far edge on the table the 30 props still moved a median 0.37 m at zero
// friction). Which of three candidates moves a prop when nothing should:
//
//   (a) particles sliding under the prop's base with a contact normal that points sideways (a particle's
//       sphere against the base's rim or side, the prop resting in the particles' 1 cm radius plus margin);
//   (b) the cloth's thickness and the contact margin lifting the prop, then dropping it as the cloth leaves;
//   (c) friction leaking through the prop's own friction basis (combined coefficient 0 should give none).
//
// The scene is examples/tablecloth-scene.ts' table and cloth (64 × 64, 2e4 N/m, limit 2%, bending, the far
// edge on the table: shift −0.04 m) with one prop at the table's centre, read every step. At zero friction
// the horizontal impulse on the prop can only come from contact normals (or a leak), so the prop's Δv_x is
// split by where the cloth's far edge is: still beyond the prop (the cloth sliding under it), under its
// footprint (the edge passing), or past it (the prop on the table). Varied: kind (plate, cup, bowl, box),
// speed (6 and 0.5 m/s), the prop's own friction (0.4 and 0), particle radius (1 cm, addCloth 'auto'; and
// 0.5 cm), the contact margin (0.01 and 0.002), and tethers (the library's at 1e-3 N/m, made here).
//
// Bound stated before running: if one prop at zero combined friction moves ≤ 5 cm at 6 m/s, the scene's 0.37 m
// median is a many-prop effect (props striking each other or the bunched cloth), not a contact defect.
//
// STE-3723 (World `particleMarginFraction`, a particle pair's margin capped at a fraction of the particle's radius):
// `fraction` sweeps it on the slow frictionless case (acceptance: carried at under 10% of the cloth's speed), and
// `fscene` re-measures the whole scene's medians at combined friction 0, 0.15 and 0.4, with and without the scene's
// tethers, off and at `--fraction f` (default 0.1).
//
// Run: node --experimental-transform-types --no-warnings scripts/one-prop.ts [cases,mechanism,step,slow0,sink,scene,fraction,fscene] [--fraction f] [--json <file>]
import { writeFileSync } from 'node:fs';
import * as THREE from 'three/webgpu';
import {
  BOWL, BOX, buildTablecloth, CLOTH, clothGeometry, CUP, PLATE, PULL, propShapes, type PropKind, pullDistance, TABLE, tableLayout, worldOptions,
} from '../examples/tablecloth-scene.ts';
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
const fractionAt = args.indexOf('--fraction');
const FRACTION = fractionAt >= 0 ? Number(args.splice(fractionAt, 2)[1]) : 0.1;
const info = gpu.adapterInfo;
const adapter = [info?.vendor, info?.architecture, info?.description].filter(Boolean).join(' · ') || 'unknown';
console.log(`adapter: ${adapter}`);

const STEP = 1 / 120;
const cm = (m: number) => `${(100 * m).toFixed(1)} cm`;
const SETTLE = 0.5;
const SHIFT = -0.04;
/** A prop's footprint radius (m) on the cloth, for when the far edge is "under" it. */
const FOOT: Record<PropKind, number> = { plate: PLATE.radius, cup: CUP.radius, bowl: BOWL.bottom, box: BOX.size / 2 };

interface Case {
  kind: PropKind;
  speed: number;
  propFriction: number;
  /** Particle radius (m) or 'auto' (1 cm). */
  thickness: number | 'auto';
  margin?: number;
  tethers: boolean;
  /** The prop's offset from the table's centre along z (m), off the cloth's middle row. */
  z?: number;
  /** The grip's ramp to full speed (s; default PULL.ramp, 0.05). */
  ramp?: number;
  /** Solver iterations (default 10). */
  iterations?: number;
  /** The prop's density times this (default 1). */
  heavier?: number;
  /** The step (s; default 1/120). */
  dt?: number;
  /** The table's friction (default TABLE.friction). */
  tableFriction?: number;
  /** World particleMarginFraction (STE-3723; default absent). */
  fraction?: number;
}

/** PULL's profile (pullDistance) with the ramp to speed set apart. */
function gripDistance(time: number, speed: number, ramp: number): number {
  if (ramp === PULL.ramp) return pullDistance(time, SETTLE, speed);
  const t = time - SETTLE;
  if (!(t > 0)) return 0;
  const cruise = Math.max(0, (PULL.distance - 0.5 * speed * ramp - 0.5 * speed * PULL.stop) / speed);
  if (t < ramp) return (0.5 * speed * t * t) / ramp;
  if (t < ramp + cruise) return 0.5 * speed * ramp + speed * (t - ramp);
  const s = Math.min(t - ramp - cruise, PULL.stop);
  return 0.5 * speed * ramp + speed * cruise + speed * s - (0.5 * speed * s * s) / PULL.stop;
}

async function run(c: Case) {
  const DT = c.dt ?? STEP;
  const world = await World.create({ device: gpu, maxBodies: 4, maxParticles: CLOTH.n * CLOTH.n, maxTargets: 1, dt: DT, iterations: c.iterations ?? 10, ...(c.fraction !== undefined ? { particleMarginFraction: c.fraction } : {}), storage: { growth: 'adaptive', perBody: { manifolds: 2 } } });
  if (c.margin !== undefined) world.solver.params.contactMargin = c.margin;
  try {
    world.addBox({ size: [8, 1, 8], position: [0, -0.5, 0], fixed: true, friction: 0.6 });
    world.addBox({ size: [TABLE.width, TABLE.thickness, TABLE.depth], position: [0, TABLE.top - TABLE.thickness / 2, 0], fixed: true, friction: c.tableFriction ?? TABLE.friction });
    const { geometry, grips } = clothGeometry(tableLayout(1), SHIFT);
    const radius = c.thickness === 'auto' ? CLOTH.size / (CLOTH.n - 1) / 2 : c.thickness;
    // A thinner cloth starts on the top at its own radius
    if (c.thickness !== 'auto') {
      const p = geometry.getAttribute('position');
      for (let v = 0; v < p.count; v++) p.setY(v, TABLE.top + radius);
    }
    const cloth = world.addCloth(geometry, { density: CLOTH.density, stretch: CLOTH.stretch, bending: CLOTH.bending, strainLimit: CLOTH.strainLimit, friction: 0, thickness: c.thickness })!;
    const map = cloth.topology.renderToParticle;
    const gripParticles = Array.from(grips[0], (v) => map[v]);
    const far = Array.from({ length: CLOTH.n }, (_, j) => map[j * CLOTH.n + CLOTH.n - 1]);
    const target = world.addTargets(1, new Float32Array([SHIFT - CLOTH.size / 2, TABLE.top + radius, 0, 0, 0, 0, 1]))!;
    world.attach(cloth.set, gripParticles, target.target(0), { stiffness: 'pin' });
    if (c.tethers) {
      // The library's tethers (addCloth `tethers`, STE-3653 #220) made by hand: each row's grip particle to the rest of its row, 1e-3 N/m, limit 2%
      const p = cloth.set.positions;
      const pairs: number[] = [];
      const rest: number[] = [];
      for (let j = 0; j < CLOTH.n; j++) for (let i = 1; i < CLOTH.n; i++) {
        const [a, b] = [map[j * CLOTH.n], map[j * CLOTH.n + i]];
        pairs.push(a, b);
        rest.push(Math.abs(p[3 * b] - p[3 * a]));
      }
      world.addDistanceConstraints(cloth.set, pairs, { stiffness: 1e-3, rest, strainLimit: 0.02 });
    }
    const y = TABLE.top + 2 * radius;
    const z = c.z ?? 0;
    const shapes = propShapes();
    const prop: Body = c.kind === 'box'
      ? world.addBox({ size: [BOX.size, BOX.size, BOX.size], position: [0, y + BOX.size / 2, z], density: BOX.density * (c.heavier ?? 1), friction: c.propFriction })!
      : world.addHull({ shape: shapes[c.kind], position: [0, y, z], density: (c.heavier ?? 1) * (c.kind === 'plate' ? PLATE.density : c.kind === 'cup' ? CUP.density : BOWL.density), friction: c.propFriction })!;
    const steps = Math.round((SETTLE + 2.2 / c.speed + (c.ramp ?? PULL.ramp) + 0.8) / DT);
    let dimple = { under: 0, around: 0, depth: 0, sink: 0 };
    const settle = Math.round(SETTLE / DT);
    let start: number[] = [];
    let lastV = 0;
    const phase = { beyond: 0, under: 0, past: 0 };
    const phaseAbs = { beyond: 0, under: 0, past: 0 };
    let carry = { prop: 0, cloth: 0, n: 0 };
    let lift = -Infinity;
    let drop = Infinity;
    let tilt = 0;
    let largestKick = { dv: 0, step: 0, edge: 0, vy: 0, gripSpeed: 0 };
    for (let k = 1; k <= steps; k++) {
      target.setPoses(new Float32Array([SHIFT - CLOTH.size / 2 - gripDistance(k * DT, c.speed, c.ramp ?? PULL.ramp), TABLE.top + radius, 0, 0, 0, 0, 1]));
      world.step();
      await world.read();
      const pos = prop.position;
      const vx = prop.velocity[0];
      if (k === settle) {
        // The dimple: particle centres under the footprint against those 10 to 30 cm from the prop
        const q = cloth.set.positions;
        let [su, nu, sa, na] = [0, 0, 0, 0];
        for (let i = 0; i < cloth.set.count; i++) {
          const d = Math.hypot(q[3 * i] - pos[0], q[3 * i + 2] - pos[2]);
          if (d < FOOT[c.kind] - radius) [su, nu] = [su + q[3 * i + 1], nu + 1];
          else if (d > 0.1 && d < 0.3) [sa, na] = [sa + q[3 * i + 1], na + 1];
        }
        // The base's lowest point (the shape's vertices in the world) against the particles' tops under it
        const local = c.kind === 'box' ? [-1, 1].flatMap((x) => [-1, 1].flatMap((y) => [-1, 1].flatMap((z) => [(x * BOX.size) / 2, (y * BOX.size) / 2, (z * BOX.size) / 2]))) : Array.from(shapes[c.kind].vertices);
        const rot = new THREE.Quaternion(...prop.rotation);
        const v3 = new THREE.Vector3();
        let lowest = Infinity;
        for (let j = 0; j < local.length; j += 3) lowest = Math.min(lowest, v3.set(local[j], local[j + 1], local[j + 2]).applyQuaternion(rot).y + pos[1]);
        dimple = { under: su / nu - TABLE.top, around: sa / na - TABLE.top, depth: sa / na - su / nu, sink: su / nu + radius - lowest };
        start = [...pos];
        lastV = vx;
        continue;
      }
      if (k < settle) continue;
      // The far edge's mean x against the prop's footprint
      let edge = 0;
      for (const q of far) edge += cloth.set.positions[3 * q];
      edge /= far.length;
      const where = edge > pos[0] + FOOT[c.kind] ? 'beyond' : edge > pos[0] - FOOT[c.kind] ? 'under' : 'past';
      const dv = vx - lastV;
      lastV = vx;
      if (where === 'beyond') {
        let under = 0;
        let nu = 0;
        const q = cloth.set.positions;
        const v = cloth.set.velocities;
        for (let i = 0; i < cloth.set.count; i++) if (Math.hypot(q[3 * i] - pos[0], q[3 * i + 2] - pos[2]) < FOOT[c.kind] - radius) [under, nu] = [under + v[3 * i], nu + 1];
        if (nu) carry = { prop: carry.prop + vx, cloth: carry.cloth + under / nu, n: carry.n + 1 };
      }
      phase[where] += dv;
      phaseAbs[where] += Math.abs(dv);
      if (Math.abs(dv) > Math.abs(largestKick.dv)) largestKick = { dv, step: k - settle, edge: edge - pos[0], vy: prop.velocity[1], gripSpeed: (gripDistance(k * DT, c.speed, c.ramp ?? PULL.ramp) - gripDistance((k - 1) * DT, c.speed, c.ramp ?? PULL.ramp)) / DT };
      lift = Math.max(lift, pos[1] - start[1]);
      drop = Math.min(drop, pos[1] - start[1]);
      const [qx, , qz] = prop.rotation;
      tilt = Math.max(tilt, 2 * Math.asin(Math.min(1, Math.hypot(qx, qz))));
    }
    const end = prop.position;
    const moved = { x: end[0] - start[0], z: end[2] - start[2], total: Math.hypot(end[0] - start[0], end[2] - start[2]) };
    if (world.error) throw world.error;
    return { moved, dimple, carry: { prop: carry.prop / carry.n, cloth: carry.cloth / carry.n, steps: carry.n }, phase, phaseAbs, largestKick, lift, drop, tiltDeg: (tilt * 180) / Math.PI, onTable: end[1] > TABLE.top - 0.01 };
  } finally {
    world.destroy();
  }
}

const parts = (args[0] ?? 'cases,mechanism,step,slow0,sink,scene').split(',');
const rows = [];
const base: Case = { kind: 'plate', speed: 6, propFriction: 0.4, thickness: 'auto', tethers: false };
const cases: Case[] = !parts.includes('cases') ? [] : [
  ...(['plate', 'cup', 'bowl', 'box'] as const).flatMap((kind) => [{ ...base, kind }, { ...base, kind, tethers: true }]),
  ...(['plate', 'cup', 'bowl', 'box'] as const).map((kind) => ({ ...base, kind, speed: 0.5 })),
  ...(['plate', 'box'] as const).flatMap((kind) => [
    { ...base, kind, propFriction: 0 },
    { ...base, kind, margin: 0.002 },
    { ...base, kind, thickness: 0.005 },
    { ...base, kind, thickness: 0.005, margin: 0.002 },
    { ...base, kind, z: 0.19 * 0.5 + 0.004 },
  ]),
];
// The mechanism: the dimple under each prop, and what changes the start-of-pull kick (ramp, iterations, mass), with tethers
if (parts.includes('mechanism')) {
  for (const kind of ['plate', 'box'] as const) {
    const t = { ...base, kind, tethers: true };
    cases.push(t, { ...t, ramp: 0.3 }, { ...t, iterations: 20 }, { ...t, iterations: 40 }, { ...t, heavier: 4 }, { ...t, heavier: 0.25 });
  }
}
// Per-step travel: the step halved and quartered, and slower pulls at 1/120
if (parts.includes('step')) {
  for (const kind of ['plate', 'box'] as const) {
    const t = { ...base, kind, tethers: true };
    cases.push({ ...t, dt: 1 / 240 }, { ...t, dt: 1 / 480 }, { ...t, speed: 3 }, { ...t, speed: 1.5 });
  }
}
// Every coefficient 0 (cloth, prop, table), slow: is the prop carried by a tangential force?
if (parts.includes('slow0')) {
  for (const kind of ['plate', 'cup', 'box'] as const) {
    cases.push({ ...base, kind, speed: 0.5, propFriction: 0, tableFriction: 0, tethers: true }, { ...base, kind, speed: 0.5, propFriction: 0, tableFriction: 0, tethers: true, iterations: 40 });
  }
}
// How deep each base sits in the particles, and whether a shallower bed (margin, radius) carries less, slow and frictionless
if (parts.includes('sink')) {
  const zero = { ...base, speed: 0.5, propFriction: 0, tableFriction: 0, tethers: true };
  for (const kind of ['plate', 'cup', 'bowl', 'box'] as const) cases.push({ ...zero, kind });
  for (const kind of ['plate', 'box'] as const) cases.push({ ...zero, kind, margin: 0.002 }, { ...zero, kind, thickness: 0.005, margin: 0.002 });
}
// The particle margin (STE-3723): the slow frictionless case at each fraction of the particle's radius
if (parts.includes('fraction')) {
  const zero = { ...base, speed: 0.5, propFriction: 0, tableFriction: 0, tethers: true };
  for (const fraction of [undefined, 0.5, 0.2, 0.1, 0.05, 0.02]) for (const kind of ['plate', 'cup', 'bowl', 'box'] as const) cases.push({ ...zero, kind, fraction });
}
// What carries the heavier props at a small fraction: iterations, mass and the step, at FRACTION
if (parts.includes('fmech')) {
  const zero = { ...base, speed: 0.5, propFriction: 0, tableFriction: 0, tethers: true, fraction: FRACTION };
  for (const kind of ['plate', 'cup', 'box'] as const) cases.push({ ...zero, kind, iterations: 40 }, { ...zero, kind, heavier: 0.25 }, { ...zero, kind, heavier: 4 }, { ...zero, kind, dt: 1 / 480 });
}
// The whole scene (30 props, far edge on the table, 6 m/s, 2 s) at the default margin and 0.002, combined friction 0 and 0.15
const scene: unknown[] = [];
if (parts.includes('scene')) {
  for (const margin of [0.01, 0.002]) {
    for (const clothFriction of [0, 0.05625]) {
      const world = await World.create({ device: gpu, ...worldOptions(1) });
      world.solver.params.contactMargin = margin;
      try {
        const t = buildTablecloth(world, 1, { clothFriction, shift: SHIFT });
        let start: number[][] = [];
        const settle = Math.round(SETTLE / STEP);
        for (let k = 1; k <= Math.round(2 / STEP); k++) {
          t.frame(k * STEP, { start: SETTLE, speed: 6 });
          world.step();
          await world.read();
          if (k === settle) start = t.props.map((b) => [...b.position]);
        }
        const moved = t.props.map((b, k) => Math.hypot(b.position[0] - start[k][0], b.position[2] - start[k][2])).sort((x, y) => x - y);
        const row = { margin, clothFriction, combined: Math.sqrt(clothFriction * 0.4), median: moved[15], largest: moved[29], within5cm: moved.filter((m) => m <= 0.05).length };
        scene.push(row);
        console.log(`scene margin ${margin}, combined ${row.combined.toFixed(2)}: props moved median ${cm(row.median)}, largest ${cm(row.largest)}, ${row.within5cm}/30 within 5 cm`);
        if (world.error) throw world.error;
      } finally {
        world.destroy();
      }
    }
  }
}
// The whole scene (30 props, far edge on the table, 6 m/s, 2 s) with the particle margin off and at FRACTION: combined
// friction 0, 0.15 and 0.4, without and with the scene's tethers (1 N/m, limit 2%)
if (parts.includes('fscene')) {
  for (const fraction of [undefined, FRACTION]) {
    for (const tethers of [0, 0.02]) {
      for (const clothFriction of [0, 0.05625, 0.4]) {
        const world = await World.create({ device: gpu, ...worldOptions(1), ...(fraction !== undefined ? { particleMarginFraction: fraction } : {}) });
        try {
          const t = buildTablecloth(world, 1, { clothFriction, shift: SHIFT, tethers });
          let start: number[][] = [];
          const settle = Math.round(SETTLE / STEP);
          let sink = 0;
          for (let k = 1; k <= Math.round(2 / STEP); k++) {
            t.frame(k * STEP, { start: SETTLE, speed: 6 });
            world.step();
            await world.read();
            if (k === settle) {
              start = t.props.map((b) => [...b.position]);
              // The cloth on the table: its particles' mean height above the top, against the radius
              const q = t.cloth.set.positions;
              let [sum, n] = [0, 0];
              for (let i = 0; i < t.cloth.set.count; i++) if (Math.abs(q[3 * i]) < 0.5 && Math.abs(q[3 * i + 2]) < 0.5) [sum, n] = [sum + q[3 * i + 1] - TABLE.top, n + 1];
              sink = CLOTH.size / (CLOTH.n - 1) / 2 - sum / n;
            }
          }
          const moved = t.props.map((b, k) => Math.hypot(b.position[0] - start[k][0], b.position[2] - start[k][2])).sort((x, y) => x - y);
          const row = { fraction: fraction ?? null, tethers, clothFriction, combined: Math.sqrt(clothFriction * 0.4), median: moved[15], largest: moved[29], within5cm: moved.filter((m) => m <= 0.05).length, clothIntoTable: sink };
          scene.push(row);
          console.log(`scene fraction ${fraction ?? 'off'}, tethers ${tethers}, combined ${row.combined.toFixed(2)}: props moved median ${cm(row.median)}, largest ${cm(row.largest)}, ${row.within5cm}/30 within 5 cm; cloth particles ${(1000 * sink).toFixed(2)} mm into the table at rest`);
          if (world.error) throw world.error;
        } finally {
          world.destroy();
        }
      }
    }
  }
}
for (const c of cases) {
  const r = await run(c);
  rows.push({ ...c, ...r });
  const label = `${c.kind.padEnd(5)} ${c.speed} m/s${c.propFriction ? '' : ' prop μ 0'}${c.thickness === 'auto' ? '' : ` r ${c.thickness}`}${c.margin !== undefined ? ` margin ${c.margin}` : ''}${c.tethers ? ' tethers' : ''}${c.z ? ` z ${c.z.toFixed(3)}` : ''}${c.ramp ? ` ramp ${c.ramp}` : ''}${c.iterations ? ` ${c.iterations} it` : ''}${c.heavier ? ` mass ×${c.heavier}` : ''}${c.dt ? ` dt 1/${Math.round(1 / c.dt)}` : ''}${c.tableFriction !== undefined ? ` table μ ${c.tableFriction}` : ''}${c.fraction !== undefined ? ` fraction ${c.fraction}` : ''}`;
  console.log(`${label}: base ${(1000 * r.dimple.sink).toFixed(1)} mm below the particles' tops, dimple ${(1000 * r.dimple.depth).toFixed(1)} mm (under ${(1000 * r.dimple.under).toFixed(1)}, around ${(1000 * r.dimple.around).toFixed(1)} mm above the top); while under: prop v_x ${r.carry.prop.toFixed(3)}, cloth under it ${r.carry.cloth.toFixed(3)} m/s (${r.carry.steps} steps); moved ${cm(r.moved.total)} (x ${cm(r.moved.x)}, z ${cm(r.moved.z)})${r.onTable ? '' : ' OFF THE TABLE'}; Δv_x net/abs beyond ${r.phase.beyond.toFixed(2)}/${r.phaseAbs.beyond.toFixed(2)}, under ${r.phase.under.toFixed(2)}/${r.phaseAbs.under.toFixed(2)}, past ${r.phase.past.toFixed(2)}/${r.phaseAbs.past.toFixed(2)} m/s; largest kick ${r.largestKick.dv.toFixed(2)} m/s at step ${r.largestKick.step} (grip ${r.largestKick.gripSpeed.toFixed(2)} m/s, far edge ${cm(r.largestKick.edge)} from the prop, v_y ${r.largestKick.vy.toFixed(2)}); lift ${cm(r.lift)}, drop ${cm(r.drop)}, tilt ${r.tiltDeg.toFixed(1)}°`);
}
if (jsonPath) writeFileSync(jsonPath, JSON.stringify({ script: 'scripts/one-prop.ts', parts, fraction: FRACTION, started: new Date().toISOString(), adapter, rows, scene }, null, 1));
