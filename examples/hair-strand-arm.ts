// Arm S of the hair viewer (STE-3657, docs/RODS_DESIGN.md §8.12 and §8.13): the per-strand Stable Cosserat Rods kernel
// (src/hair/strand-solver.ts) driving the scene's guides, as scripts/strand-eval.ts runs it: the same roots, groom,
// material, head timeline and collision proxies as arm A (examples/hair-eval-scene.ts), one dispatch a 1/120 s step.
// No World: the kernel's positions buffer is a three.js storage attribute's buffer, which the render-time hair
// (hair-look-strands.ts) reads directly, with no copy and no readback; the head's pose reaches it as two uniforms, and
// the head and the proxies are drawn as plain meshes posed on the CPU from the same timeline.
//
// Guides above 2,000 are the scene's groom at that count (rootAt(i, n), each guide its own path), each standing for
// V / n drawn hairs, so the total mass and stiffness are the small size's at every count. Its 6 nearest neighbours by
// root (the guide triangles' source) are found exactly through a grid, so at 2,000 guides they are arm A's pairs.

import { storage, uint, uniform } from 'three/tsl';
import * as THREE from 'three/webgpu';
import { releaseStorageAttribute } from '../src/lib/storage.ts';
import { StrandSolver, strandBuffers, type StrandBuffers, type StrandCollider, type StrandSettings } from '../src/hair/strand-solver.ts';
import { add, CONTACT, DT, EI, GA, HEAD, headRotation, MASS, NECK, normalAt, PIVOT, PSI, type Q, R, rootAt, rotate, SEGMENTS, SHOULDER, strand, sub, THETA, V, type V3, VERTS } from './hair-eval-scene.ts';
import type { HairInput } from './hair-look-strands.ts';

/** Substeps a 1/120 s step and iterations: the paper's setting (h = 1/960 s, 8 iterations; the page's default) and §8.3's. */
export const STRAND_SETTINGS = { paper: { substeps: 8, iterations: 8 }, scored: { substeps: 1, iterations: 10 } } as const;
/** The page's substeps × iterations choices. */
export const STRAND_CHOICES: readonly (readonly [number, number])[] = [[1, 10], [2, 8], [4, 8], [8, 8], [16, 8], [32, 8]];
/** The strand-count slider's range (guides). */
export const STRAND_GUIDES = { min: 2000, max: 100000, step: 1000 } as const;
/** Coulomb friction against the proxies (scripts/strand-eval.ts). */
const FRICTION = 0.5;
/** The head sphere and neck in the head frame (relative to PIVOT), the shoulders in the world: scripts/strand-eval.ts's. */
const COLLIDERS: StrandCollider[] = [
  { a: sub(HEAD, PIVOT), b: sub(HEAD, PIVOT), radius: R, attached: true },
  { a: sub(NECK.a, PIVOT), b: sub(NECK.b, PIVOT), radius: NECK.r, attached: true },
  { a: SHOULDER.a, b: SHOULDER.b, radius: SHOULDER.r, attached: false },
];

export interface StrandArmOptions {
  guides: number;
  substeps: number;
  iterations: number;
  /** Particle damping (1/s), as the World arms' (0: the scored scene). */
  damping: number;
  initialGuess: 'inertial' | 'adaptive';
}
export type StrandStage = 'groom' | 'neighbours' | 'records' | 'solver';

export interface StrandArm {
  readonly guides: number;
  readonly solver: StrandSolver;
  /** What the render-time hair reads. */
  readonly input: HairInput;
  /** Neighbouring guide pairs (6 nearest by root). */
  readonly pairs: [number, number][];
  /** Each segment's authored length, curve by curve (M3's stretch is read against them). */
  readonly rest: number[];
  /** The head's rotation at the last step. */
  readonly rotation: Q;
  /** Host time of the last step's encode and submit (ms). */
  readonly encodeMs: number;
  /** Advance to step n (time n·DT): one dispatch, the head moving from its last pose to the timeline's. */
  step(n: number): void;
  /** Change substeps, iterations or the initial guess from the next step on. */
  configure(change: StrandSettings): void;
  /** Every vertex's position and velocity, 3 a vertex. */
  read(): Promise<{ x: Float32Array; v: Float32Array }>;
  destroy(): void;
}

/** The head sphere's centre for head rotation q. */
export const headCentre = (q: ArrayLike<number>): V3 => add(PIVOT, rotate(q, sub(HEAD, PIVOT)));

/** The `k` nearest of `dirs` (unit vectors, 3 a guide) to each guide, as the scene's `nearest` orders them (distance, then index), found through a grid. */
export function nearestNeighbours(dirs: Float64Array, k: number): number[][] {
  const n = dirs.length / 3;
  // Cells about twice the mean spacing on the patch
  const area = (Math.cos(THETA[0]) - Math.cos(THETA[1])) * (PSI[1] - PSI[0]);
  const cell = 2 * Math.sqrt(area / n);
  const key = (x: number, y: number, z: number) => `${x},${y},${z}`;
  const grid = new Map<string, number[]>();
  const at = (i: number) => [Math.floor(dirs[3 * i] / cell), Math.floor(dirs[3 * i + 1] / cell), Math.floor(dirs[3 * i + 2] / cell)];
  for (let i = 0; i < n; i++) { const [x, y, z] = at(i); const id = key(x, y, z); const list = grid.get(id); if (list) list.push(i); else grid.set(id, [i]); }
  const out: number[][] = [];
  for (let c = 0; c < n; c++) {
    const [cx, cy, cz] = at(c);
    // Every point within r·cell lies in the cube of cells r around c's: grow r until the k-th nearest is that close
    for (let r = 1; ; r++) {
      const found: [number, number][] = [];
      for (let x = cx - r; x <= cx + r; x++) for (let y = cy - r; y <= cy + r; y++) for (let z = cz - r; z <= cz + r; z++) {
        for (const o of grid.get(key(x, y, z)) ?? []) {
          if (o === c) continue;
          // As the scene's norm(sub(a, b)), operation for operation, so ties order alike
          const dx = dirs[3 * o] - dirs[3 * c], dy = dirs[3 * o + 1] - dirs[3 * c + 1], dz = dirs[3 * o + 2] - dirs[3 * c + 2];
          found.push([o, Math.sqrt(dx * dx + dy * dy + dz * dz)]);
        }
      }
      found.sort((a, b) => a[1] - b[1] || a[0] - b[0]);
      if ((found.length >= k && found[k - 1][1] <= r * cell) || found.length >= n - 1) { out.push(found.slice(0, k).map(([o]) => o)); break; }
    }
  }
  return out;
}

/**
 * Build arm S for `renderer` (its device): the groom, the neighbours, the kernel's records and the solver. `stage` is
 * awaited before each stage and every few thousand guides of the long ones (a page yields there to draw its progress).
 */
export async function buildStrandArm(renderer: THREE.WebGPURenderer, options: StrandArmOptions, stage?: (name: StrandStage, detail?: string) => Promise<unknown> | unknown): Promise<StrandArm> {
  const guides = options.guides;
  if (!(Number.isInteger(guides) && guides >= 3)) throw new RangeError(`hair-strand-arm: at least 3 guides, not ${guides}`);
  const backend = renderer.backend as unknown as { device?: GPUDevice; createStorageAttribute(attribute: THREE.BufferAttribute): void; get(object: object): { buffer?: GPUBuffer } };
  const device = backend.device;
  if (!device) throw new Error('hair-strand-arm: the renderer has no WebGPU device');
  const CHUNK = 2000;
  const count = guides * VERTS;
  // ---- the groom: arm A's paths at this count, n = V / guides drawn hairs a guide ----
  await stage?.('groom');
  const positions = new Float32Array(3 * count);
  const dirs = new Float64Array(3 * guides);
  for (let c = 0; c < guides; c++) {
    if (c % CHUNK === 0 && c) await stage?.('groom', ` ${c.toLocaleString('en-US')} of ${guides.toLocaleString('en-US')}`);
    const [theta, psi] = rootAt(c, guides);
    dirs.set(normalAt(theta, psi), 3 * c);
    strand(theta, psi).forEach((p, k) => positions.set(p, 3 * (c * VERTS + k)));
  }
  await stage?.('neighbours');
  const seen = new Set<string>();
  const pairs: [number, number][] = [];
  nearestNeighbours(dirs, 6).forEach((list, c) => list.forEach((o) => { const key = c < o ? `${c},${o}` : `${o},${c}`; if (!seen.has(key)) { seen.add(key); pairs.push([Math.min(c, o), Math.max(c, o)]); } }));
  // ---- the kernel's records, a chunk of guides at a time (the rod element's own frames and rests) ----
  await stage?.('records');
  const nGuide = V / guides;
  const mass = (MASS * (nGuide / V)) / SEGMENTS;
  const head = { position: PIVOT, rotation: [0, 0, 0, 1] as Q };
  const records: StrandBuffers = { pos: new Float32Array(4 * count), vel: new Float32Array(4 * count), quat: new Float32Array(4 * count), restQ: new Float32Array(4 * count), seg: new Float32Array(4 * count), roots: new Float32Array(4 * guides) };
  for (let c = 0; c < guides; c += CHUNK) {
    if (c) await stage?.('records', ` ${c.toLocaleString('en-US')} of ${guides.toLocaleString('en-US')}`);
    const end = Math.min(guides, c + CHUNK);
    const part = strandBuffers({ verts: VERTS, positions: positions.subarray(3 * c * VERTS, 3 * end * VERTS), masses: new Float32Array((end - c) * VERTS).fill(mass), stretchShear: nGuide * GA, bendTwist: nGuide * EI, head });
    for (const name of ['pos', 'vel', 'quat', 'restQ', 'seg'] as const) records[name].set(part[name], 4 * c * VERTS);
    records.roots.set(part.roots, 4 * c);
  }
  const rest: number[] = [];
  for (let c = 0; c < guides; c++) for (let k = 0; k < SEGMENTS; k++) { const o = 3 * (c * VERTS + k); rest.push(Math.hypot(positions[o + 3] - positions[o], positions[o + 4] - positions[o + 1], positions[o + 5] - positions[o + 2])); }
  // ---- the solver, writing a three.js storage attribute's buffer ----
  await stage?.('solver');
  const attribute = new THREE.StorageInstancedBufferAttribute(new Float32Array(4 * count), 4);
  backend.createStorageAttribute(attribute);
  let solver: StrandSolver;
  try {
    const buffer = backend.get(attribute).buffer;
    if (!buffer) throw new Error('hair-strand-arm: Three.js made no GPU buffer for the strands');
    device.pushErrorScope('validation');
    solver = new StrandSolver({ device, frameDt: DT, substeps: options.substeps, iterations: options.iterations, damping: options.damping, initialGuess: options.initialGuess, contactRadius: CONTACT, friction: FRICTION, colliders: COLLIDERS, positions: buffer }, { verts: VERTS, buffers: records, head });
    const invalid = await device.popErrorScope();
    if (invalid) { solver.destroy(); throw new Error(`hair-strand-arm: the kernel failed validation: ${invalid.message}`); }
  } catch (error) {
    releaseStorageAttribute(renderer, attribute);
    throw error;
  }
  const points = storage(attribute, 'vec4', count).toReadOnly();
  const headPos = uniform(new THREE.Vector3(...HEAD));
  const headRot = uniform(new THREE.Vector4(0, 0, 0, 1));
  const input: HairInput = {
    curves: guides,
    rest: positions,
    pairs,
    point: (index) => points.element(uint(index)).xyz,
    headPos: () => headPos,
    headRot: () => headRot,
  };
  let rotation: Q = [0, 0, 0, 1];
  let encodeMs = 0;
  let destroyed = false;
  return {
    guides, solver, input, pairs, rest,
    get rotation() { return rotation; },
    get encodeMs() { return encodeMs; },
    step(n) {
      rotation = headRotation(n * DT);
      const t0 = performance.now();
      solver.step({ position: PIVOT, rotation });
      encodeMs = performance.now() - t0;
      headPos.value.set(...headCentre(rotation));
      headRot.value.set(...rotation);
    },
    configure(change) { solver.configure(change); },
    async read() {
      const { pos, vel } = await solver.read();
      const x = new Float32Array(3 * count), v = new Float32Array(3 * count);
      for (let i = 0; i < count; i++) { x.set(pos.subarray(4 * i, 4 * i + 3), 3 * i); v.set(vel.subarray(4 * i, 4 * i + 3), 3 * i); }
      return { x, v };
    },
    destroy() {
      if (destroyed) return;
      destroyed = true;
      solver.destroy();
      releaseStorageAttribute(renderer, attribute);
    },
  };
}

/** The head sphere, neck and shoulders as plain meshes (arm S has no World to draw them from), posed by `update(q)`. */
export function proxyMeshes(skin: THREE.Material, shoulderMaterial: THREE.Material) {
  const sphereGeometry = new THREE.SphereGeometry(R, 48, 32);
  const neckLength = NECK.b[1] - NECK.a[1];
  const neckGeometry = new THREE.CapsuleGeometry(NECK.r, neckLength, 8, 24);
  const shoulderGeometry = new THREE.CapsuleGeometry(SHOULDER.r, SHOULDER.b[0] - SHOULDER.a[0], 8, 24);
  const sphere = new THREE.Mesh(sphereGeometry, skin);
  const neck = new THREE.Mesh(neckGeometry, skin);
  const shoulders = new THREE.Mesh(shoulderGeometry, shoulderMaterial);
  shoulders.position.set(0, SHOULDER.a[1], 0);
  shoulders.rotation.z = Math.PI / 2;
  const neckCentre: V3 = [0, (NECK.a[1] + NECK.b[1]) / 2, 0];
  const update = (q: ArrayLike<number>) => {
    sphere.position.set(...headCentre(q));
    sphere.quaternion.set(q[0], q[1], q[2], q[3]);
    neck.position.set(...add(PIVOT, rotate(q, sub(neckCentre, PIVOT))));
    neck.quaternion.set(q[0], q[1], q[2], q[3]);
  };
  update([0, 0, 0, 1]);
  return { sphere, objects: [sphere, neck, shoulders], update, disposables: [sphereGeometry, neckGeometry, shoulderGeometry] };
}
