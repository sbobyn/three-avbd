// The cape crowd's and garment crowd's cloth against its figures' proxies from the first step
// (STE-3653). Read every step, the garment crowd's capes were found built across the forearms of
// figures whose random gait phase swung an arm back at t = 0 (2.42 cm past resting contact, 4
// particle centres inside a proxy before the first step), pushed out over three steps; their tests
// read every 5 frames and missed it. Measured before the fix (examples at d0d798d), as built: walking,
// up to 4.02 cm of overlap (forearms and thighs through capes), running 7.80 cm (thighs, forearms,
// and shins through skirts), in both crowds at every count. The garments are shaped on the rest pose,
// so the crowds now start standing and break into stride over START (examples/cape-crowd-scene.ts).
//
//   start  For each crowd, gait and count, as built (no step): the largest overlap of a free particle
//          (not a pinned collar or waistband) with a proxy of its own figure (proxy radius + particle
//          radius − distance; the contact margin is 0.01 m, so resting contact is 0.01), the particle
//          centres inside a proxy, and the bones of the proxies overlapped. Capes and skirts apart.
//   steps  The tests' scenes read after every step, posed every step (frame(s / 120), update(1 / 120):
//          the page on a 120 Hz display): the deepest free particle past resting contact, centres
//          inside a proxy, and the largest edge strain, in the first second (the start) and after.
//
// Run: node --experimental-transform-types --no-warnings scripts/crowd-start.ts [start,steps] [--json <file>]
import { writeFileSync } from 'node:fs';
import * as THREE from 'three/webgpu';
import { BONES, buildCrowd, CAPE, CAPE_PARTICLES, capeAt, type GaitName, PROXIES, worldOptions as capeOptions } from '../examples/cape-crowd-scene.ts';
import { buildGarmentCrowd, worldOptions as garmentOptions } from '../examples/garment-crowd-scene.ts';
import { type Body, World } from '../src/lib/index.ts';
import { device, skip } from '../tests-gpu/device.ts';
import { check, pinLocals, worstStart } from '../tests-gpu/garment-crowd-check.ts';

if (!device) {
  console.log(`skipped: ${skip}`);
  process.exit(0);
}
const gpu: GPUDevice = device;
const args = process.argv.slice(2);
const jsonAt = args.indexOf('--json');
const jsonPath = jsonAt >= 0 ? args.splice(jsonAt, 2)[1] : null;
const parts = (args[0] ?? 'start,steps').split(',');
const info = gpu.adapterInfo;
const adapter = [info?.vendor, info?.architecture, info?.description].filter(Boolean).join(' · ') || 'unknown';
console.log(`adapter: ${adapter}`);
const cm = (m: number) => `${(100 * m).toFixed(2)} cm`;
const pct = (x: number) => `${(100 * x).toFixed(2)}%`;
const record: Record<string, unknown> = { script: 'scripts/crowd-start.ts', started: new Date().toISOString(), adapter };

interface Shape { a: THREE.Vector3; b: THREE.Vector3; r: number; bone: string }
/** A figure's proxies in the world at its bones' current matrixWorld. */
function shapes(bones: readonly THREE.Bone[]): Shape[] {
  return PROXIES.map((p) => {
    const m = bones[BONES.indexOf(p.bone as (typeof BONES)[number])].matrixWorld;
    if ('capsule' in p && p.capsule) return { a: new THREE.Vector3(...p.capsule.from).applyMatrix4(m), b: new THREE.Vector3(...p.capsule.to).applyMatrix4(m), r: p.capsule.radius, bone: String(p.bone) };
    const s = (p as { sphere: { center: [number, number, number]; radius: number } }).sphere;
    const c = new THREE.Vector3(...s.center).applyMatrix4(m);
    return { a: c, b: c.clone(), r: s.radius, bone: String(p.bone) };
  });
}
/** A proxy as read back from its body. */
function shapeOf(body: Body): Shape {
  const p = new THREE.Vector3(...body.position);
  const r = body.size[0] / 2;
  if (body.shape === 'sphere') return { a: p, b: p.clone(), r, bone: '' };
  const axis = new THREE.Vector3(0, body.size[1] / 2 - r, 0).applyQuaternion(new THREE.Quaternion(...body.rotation));
  return { a: p.clone().sub(axis), b: p.clone().add(axis), r, bone: '' };
}
const line = new THREE.Line3();
const closest = new THREE.Vector3();
function distance(q: THREE.Vector3, s: Shape): number {
  line.set(s.a, s.b);
  return line.closestPointToPoint(q, true, closest).distanceTo(q);
}

interface Start { overlap: number; inside: number; figures: number; bones: Record<string, number> }
function measure(figures: { bones: THREE.Bone[]; positions: Float32Array; free: number[] }[]): Start {
  const out: Start = { overlap: -Infinity, inside: 0, figures: 0, bones: {} };
  const q = new THREE.Vector3();
  for (const f of figures) {
    let hit = false;
    for (const s of shapes(f.bones)) for (const i of f.free) {
      q.fromArray(f.positions, 3 * i);
      const d = distance(q, s);
      const overlap = s.r + CAPE.radius - d;
      out.overlap = Math.max(out.overlap, overlap);
      if (d < s.r) out.inside++;
      if (overlap > 0) {
        hit = true;
        out.bones[s.bone] = +Math.max(out.bones[s.bone] ?? 0, overlap).toFixed(4);
      }
    }
    if (hit) out.figures++;
  }
  return out;
}
const startLine = (s: Start) => `largest overlap ${cm(s.overlap)} (resting contact 1 cm), centres inside ${s.inside}, overlapping ${s.figures}${s.figures ? `; by bone ${JSON.stringify(s.bones)}` : ''}`;

if (parts.includes('start')) {
  const rows = [];
  for (const crowd of ['cape', 'garment'] as const) {
    for (const gait of ['walk', 'run'] as GaitName[]) {
      for (const count of [16, 64, 256, 640]) {
        const world = await World.create({ device: gpu, ...(crowd === 'cape' ? capeOptions(count, gait) : garmentOptions(count, gait)) });
        const freeOf = (first: number, pinned: number[]) => Array.from({ length: CAPE_PARTICLES }, (_, i) => first + i).filter((i) => !pinned.includes(i));
        let capes: Start;
        let skirts: Start | null = null;
        if (crowd === 'cape') {
          const c = buildCrowd(world, count, gait);
          capes = measure(c.figures.map((f) => ({ bones: f.bones, positions: f.cape.positions, free: freeOf(0, f.collar) })));
        } else {
          const c = buildGarmentCrowd(world, count, gait);
          const p = c.cloth.set.positions;
          capes = measure(c.figures.filter((f) => !f.skirt).map((f) => ({ bones: f.bones, positions: p, free: freeOf(f.first, f.pinned) })));
          skirts = measure(c.figures.filter((f) => f.skirt).map((f) => ({ bones: f.bones, positions: p, free: freeOf(f.first, f.pinned) })));
        }
        world.destroy();
        rows.push({ crowd, gait, count, capes, skirts });
        console.log(`${crowd} crowd, ${count} ${gait === 'run' ? 'running' : 'walking'}, as built: capes ${startLine(capes)}${skirts ? `; skirts ${startLine(skirts)}` : ''}`);
      }
    }
  }
  record.start = rows;
}

interface Part { depth: number; inside: number; capeStrain: number; skirtStrain: number; depthStep: number }
const part = (): Part => ({ depth: -Infinity, inside: 0, capeStrain: 0, skirtStrain: 0, depthStep: 0 });
function fold(into: Part, step: number, depth: number, inside: number, capeStrain: number, skirtStrain: number): void {
  if (depth > into.depth) Object.assign(into, { depth, depthStep: step });
  into.inside += inside;
  into.capeStrain = Math.max(into.capeStrain, capeStrain);
  into.skirtStrain = Math.max(into.skirtStrain, skirtStrain);
}
const partLine = (p: Part) => `deepest past resting contact ${cm(p.depth)} (step ${p.depthStep}), centre-in-proxy samples ${p.inside}, strain capes ${pct(p.capeStrain)}${p.skirtStrain ? `, skirts ${pct(p.skirtStrain)}` : ''}`;

if (parts.includes('steps')) {
  const rows = [];
  for (const [crowd, gait, count, seconds] of [['garment', 'walk', 16, 4], ['garment', 'run', 16, 2], ['cape', 'walk', 16, 4], ['cape', 'run', 16, 2]] as const) {
    const world = await World.create({ device: gpu, ...(crowd === 'cape' ? capeOptions(count, gait) : garmentOptions(count, gait)) });
    const parts = { first: part(), after: part() };
    let pin = 0;
    let bad = 0;
    let atBuild: number;
    const steps = Math.round(seconds * 120);
    if (crowd === 'garment') {
      const c = buildGarmentCrowd(world, count, gait);
      const pins = pinLocals(c);
      const w0 = worstStart();
      check(c, null, w0);
      atBuild = w0.depth;
      for (let s = 1; s <= steps; s++) {
        c.frame(s / 120);
        world.update(1 / 120);
        await world.read();
        const w = worstStart();
        check(c, pins, w);
        fold(s <= 120 ? parts.first : parts.after, s, w.depth, w.inside, w.capeStrain, w.skirtStrain);
        pin = Math.max(pin, w.pin);
        bad += w.bad;
      }
    } else {
      const c = buildCrowd(world, count, gait);
      const rest = CAPE.radius - 0.01;
      const q = new THREE.Vector3();
      const sample = (): { depth: number; inside: number; stretch: number } => {
        const all = c.figures.flatMap((f) => f.binding.proxies.map(shapeOf));
        let depth = -Infinity;
        let inside = 0;
        let stretch = 0;
        for (const f of c.figures) {
          const p = f.cape.positions;
          for (let i = 0; i < p.length; i++) if (!Number.isFinite(p[i])) bad++;
          for (let i = CAPE.nx; i < CAPE_PARTICLES; i++) {
            q.fromArray(p, 3 * i);
            for (const s of all) {
              if (Math.abs(q.x - s.a.x) > 1.2 || Math.abs(q.z - s.a.z) > 1.2) continue;
              const d = distance(q, s);
              depth = Math.max(depth, s.r + rest - d);
              if (d < s.r) inside++;
            }
          }
          for (let j = 0; j < CAPE.ny; j++) for (let i = 0; i < CAPE.nx; i++) for (const [k, l] of [[i + 1, j], [i, j + 1]]) {
            if (k >= CAPE.nx || l >= CAPE.ny) continue;
            const [a, b] = [3 * capeAt(i, j), 3 * capeAt(k, l)];
            stretch = Math.max(stretch, Math.hypot(p[a] - p[b], p[a + 1] - p[b + 1], p[a + 2] - p[b + 2]) / CAPE.spacing - 1);
          }
        }
        return { depth, inside, stretch };
      };
      atBuild = sample().depth;
      for (let s = 1; s <= steps; s++) {
        c.frame(s / 120);
        world.update(1 / 120);
        await world.read();
        const w = sample();
        fold(s <= 120 ? parts.first : parts.after, s, w.depth, w.inside, w.stretch, 0);
      }
    }
    const { overflowSteps, heldSteps } = await world.readContactStorage();
    world.destroy();
    rows.push({ crowd, gait, count, seconds, atBuild, ...parts, pin, bad, overflowSteps, heldSteps });
    console.log(`${crowd} crowd, ${count} ${gait === 'run' ? 'running' : 'walking'}, ${seconds} s, every step: as built ${cm(atBuild)} past resting contact; first second: ${partLine(parts.first)}; after: ${partLine(parts.after)}${crowd === 'garment' ? `; pins ${pin.toExponential(2)} m` : ''}; non-finite ${bad}; overflow/held ${overflowSteps}/${heldSteps}`);
  }
  record.steps = rows;
}
if (jsonPath) writeFileSync(jsonPath, JSON.stringify(record, null, 1));
