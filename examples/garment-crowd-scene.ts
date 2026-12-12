// The garment crowd's scene (STE-3653 D3-10, docs/CLOTH_DESIGN.md §7 row 3), apart from its drawing so
// the GPU tests run the same scene through World (tests-gpu/garment-crowd.gpu.test.ts): the cape
// crowd's figures (examples/cape-crowd-scene.ts: Three.js skeletons built in code, bound with
// `world.bindSkeleton`, capsule and sphere proxies, walk and run cycles, crates and balls on the
// rings) wearing garments made as triangle meshes. Every garment is one cloth (World.addCloth on one
// geometry of many separate pieces) with quadratic bending and a 1.5% strain limit: most figures wear a
// cape (the cape crowd's sheet, the same particles), every fourth a skirt (an open cone round the hips).
// A cape's collar and a skirt's waistband are pinned through skin weights. The World keeps positions
// compensated (World positionPrecision): the crowd reaches 22 m from the origin and bending is used
// (docs/FINDINGS.md "f32 position precision away from the origin"). Public API only.

import { alignStudio, type CrowdFits } from './studio-contact.ts';
import * as THREE from 'three/webgpu';
import type { Body, Cloth, SkeletonBinding, Vec3, World } from 'three-avbd';
import {
  BONES, CAPE, CAPE_PARTICLES, capeAt, capeLocal, collarSkin, contactDistanceFor, crowdLayout, type CrowdLayout,
  EXTRA_BODIES, type Gait, type GaitName, GAITS, makeSkeleton, type Path, poseSkeleton, PROPS, PROXIES, PROXY_FRICTION, START, WALL,
} from './cape-crowd-scene.ts';

export { GAITS, gaitAt, type GaitName } from './cape-crowd-scene.ts';

/**
 * The count control's range, presets and where the page starts: §7 row 3's 16 to 640 figures (the
 * cape crowd's 1 to 4,096 is for its cheaper capes), starting at the least (older GPUs).
 */
export const COUNTS = { min: 16, max: 640, start: 16 } as const;
export const PRESETS: readonly number[] = [16, 64, 160, 640];
/** The count slider runs 0 to SLIDER_STEPS along a log scale from COUNTS.min to COUNTS.max. */
export const SLIDER_STEPS = 64;
/** The count at a slider position, to two significant figures (16, 17, ... 640 at the end). */
export function countAt(position: number): number {
  const exact = COUNTS.min * (COUNTS.max / COUNTS.min) ** (Math.min(Math.max(position, 0), SLIDER_STEPS) / SLIDER_STEPS);
  const scale = 10 ** Math.max(0, Math.floor(Math.log10(exact)) - 1);
  return Math.min(COUNTS.max, Math.max(COUNTS.min, Math.round(exact / scale) * scale));
}
/** The slider position of a count (the inverse of countAt, rounded to a notch). */
export const positionOf = (count: number): number =>
  Math.round((SLIDER_STEPS * Math.log(Math.min(Math.max(count, COUNTS.min), COUNTS.max) / COUNTS.min)) / Math.log(COUNTS.max / COUNTS.min));

/**
 * The garments' cloth: the cape crowd's cape particle (2 g, radius 2.5 cm, friction 0.4) and edge
 * stiffness (2e4 N/m), with a 1.5% strain limit and quadratic bending (N·m) in place of its bend springs.
 */
export const GARMENT = { mass: CAPE.mass, thickness: CAPE.radius, friction: CAPE.friction, stretch: CAPE.stiffness, strainLimit: 0.015, bending: 1e-4 } as const;
/** A skirt: `around` × `rings` particles (as many as a cape), a cone from the waist (radius m, `drop` m under the hips bone) out to the hem. */
export const SKIRT = { around: 20, rings: 8, waist: 0.21, hem: 0.33, drop: 0.13, length: 0.34 } as const;
export const GARMENT_PARTICLES = CAPE_PARTICLES;
if (SKIRT.around * SKIRT.rings !== GARMENT_PARTICLES) throw new Error('garment-crowd-scene: a skirt has as many particles as a cape');
/** Every `SKIRT_EVERY`-th figure (the last of each run of this many) wears a skirt; the others a cape. */
export const SKIRT_EVERY = 4;
export const wearsSkirt = (figure: number): boolean => figure % SKIRT_EVERY === SKIRT_EVERY - 1;

/** Two steps a 60 Hz frame, ten iterations: the cape crowd's (docs/CLOTH_DESIGN.md §7 row 3: running at 1/120). */
export const WORLD = { dt: 1 / 120, iterations: 10 } as const;

export const bodiesFor = (count: number) => count * (PROXIES.length + 1) + EXTRA_BODIES;

/** The World options for `count` figures: the cape crowd's, with compensated positions. */
export const worldOptions = (count: number, gait: GaitName | Gait = 'walk', dt: number = WORLD.dt) => ({
  maxBodies: bodiesFor(count),
  maxParticles: count * GARMENT_PARTICLES,
  maxTargets: count * BONES.length,
  ...WORLD,
  dt,
  particleContactDistance: contactDistanceFor(typeof gait === 'string' ? GAITS[gait] : gait, dt),
  positionPrecision: 'compensated' as const,
});

/** Skirt particle (i round from the figure's front, j down from the waist)'s index in its garment. */
export const skirtAt = (i: number, j: number): number => j * SKIRT.around + (((i % SKIRT.around) + SKIRT.around) % SKIRT.around);

/** The skirt's particles in the figure's frame (rest pose), waistband first. */
export function skirtLocal(): Float64Array {
  const out = new Float64Array(3 * GARMENT_PARTICLES);
  const { around, rings, waist, hem, drop, length } = SKIRT;
  const hips = 0.95; // the hips bone's rest height (cape-crowd-scene's BONE_OFFSETS)
  for (let j = 0; j < rings; j++) for (let i = 0; i < around; i++) {
    const s = j / (rings - 1);
    const r = waist + s * (hem - waist);
    const a = (2 * Math.PI * i) / around;
    const k = 3 * skirtAt(i, j);
    out[k] = r * Math.sin(a);
    out[k + 1] = hips - drop - s * length;
    out[k + 2] = r * Math.cos(a);
  }
  return out;
}

/** The skirt's waistband skin: every particle on the hips bone alone (four bones and weights each). */
export function waistSkin(): { bones: number[]; weights: number[] } {
  const hips = BONES.indexOf('hips');
  return { bones: Array.from({ length: SKIRT.around }, () => [hips, 0, 0, 0]).flat(), weights: Array.from({ length: SKIRT.around }, () => [1, 0, 0, 0]).flat() };
}

/** A garment's triangles (indices within it, counter-clockwise seen from outside or behind). */
function garmentTriangles(skirt: boolean): number[] {
  const out: number[] = [];
  if (skirt) {
    for (let j = 0; j + 1 < SKIRT.rings; j++) for (let i = 0; i < SKIRT.around; i++) {
      const [a, b, c, d] = [skirtAt(i, j), skirtAt(i + 1, j), skirtAt(i, j + 1), skirtAt(i + 1, j + 1)];
      out.push(a, c, b, b, c, d);
    }
  } else {
    for (let j = 0; j + 1 < CAPE.ny; j++) for (let i = 0; i + 1 < CAPE.nx; i++) {
      const [a, b, c, d] = [capeAt(i, j), capeAt(i + 1, j), capeAt(i, j + 1), capeAt(i + 1, j + 1)];
      out.push(a, c, b, b, c, d);
    }
  }
  return out;
}
export const CAPE_TRIANGLES = 2 * (CAPE.nx - 1) * (CAPE.ny - 1);
export const SKIRT_TRIANGLES = 2 * SKIRT.around * (SKIRT.rings - 1);

export interface Figure {
  root: THREE.Object3D;
  bones: THREE.Bone[];
  skeleton: THREE.Skeleton;
  binding: SkeletonBinding;
  skirt: boolean;
  /** Its garment's particles in the cloth: GARMENT_PARTICLES from `first` (capeAt or skirtAt within). */
  first: number;
  /** The pinned particles (cloth particle indices: a cape's collar row, a skirt's waistband) and their skin. */
  pinned: number[];
  skin: { bones: number[]; weights: number[] };
  path: Path;
}

export interface GarmentCrowd {
  layout: CrowdLayout;
  figures: Figure[];
  /** Every garment, as one cloth: figure f's particles are f.first to f.first + GARMENT_PARTICLES. */
  cloth: Cloth;
  geometry: THREE.BufferGeometry;
  props: Body[];
  ground: Body;
  walls: Body[];
  gait: Gait;
  counts: { figures: number; capes: number; skirts: number; bodies: number; proxies: number; props: number; particles: number; edges: number; hinges: number; targets: number };
  /** Pose every skeleton at `time` (s) and hand the poses to the World: call before world.update. */
  frame(time: number): void;
  /** Pose every skeleton at `time` only. */
  pose(time: number): void;
}

/** Garment colours, one a figure in turn. */
export const COLORS: readonly number[] = [0xc8553d, 0x3d6fc8, 0xe0b44a, 0x6aa86b, 0x9b6bb5, 0xd9774a, 0x4aa8a0, 0xb8434f];

/** The cape crowd's deterministic generator (mulberry32), so a count lays out its figures and props as the cape crowd does. */
function random(seed: number): () => number {
  let a = seed >>> 0;
  return () => {
    a = (a + 0x6d2b79f5) >>> 0;
    let t = a;
    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

/**
 * Build `count` figures, their garments, the props, ground and walls in `world` (made with
 * worldOptions(count)): the cape crowd's figures, paths and props (cape-crowd-scene's buildCrowd,
 * the same layout and seed), with the garments added as one cloth after them. `cloth.bending`
 * overrides GARMENT.bending, and `cloth.tethers` adds tethers from every collar and waistband
 * (addCloth `tethers`, anchored on the pinned particles; measurements only, none by default). Throws
 * if the World runs out of room.
 */
export function buildGarmentCrowd(world: World, count: number, gaitOrName: GaitName | Gait = 'walk', cloth: { bending?: number; tethers?: { limit?: number; rest?: 'geodesic' | 'straight'; perParticle?: number } } = {}, fits?: CrowdFits): GarmentCrowd {
  const layout = crowdLayout(count);
  const gait: Gait = typeof gaitOrName === 'string' ? GAITS[gaitOrName] : gaitOrName;
  const { half } = layout;
  const ground = world.addBox({ size: [2 * half + 2 * WALL.thickness, 1, 2 * half + 2 * WALL.thickness], position: [0, -0.5, 0], fixed: true, friction: 0.6 });
  if (!ground) throw new Error('buildGarmentCrowd: no room for the ground');
  const walls: Body[] = [];
  for (const [sx, sz] of [[1, 0], [-1, 0], [0, 1], [0, -1]]) {
    const along = sx !== 0;
    const wall = world.addBox({
      size: [along ? WALL.thickness : 2 * half + 2 * WALL.thickness, WALL.height, along ? 2 * half + 2 * WALL.thickness : WALL.thickness],
      position: [sx * (half + WALL.thickness / 2), WALL.height / 2, sz * (half + WALL.thickness / 2)],
      fixed: true, friction: 0.6,
    });
    if (!wall) throw new Error('buildGarmentCrowd: no room for the walls');
    walls.push(wall);
  }
  const rand = random(count * 7919 + 17);
  const locals = { capes: fits ? fits.map(capeLocal) : [capeLocal()], skirt: skirtLocal() };
  const skins = { cape: collarSkin(), skirt: waistSkin() };
  const triangles = { cape: garmentTriangles(false), skirt: garmentTriangles(true) };
  const n = count * GARMENT_PARTICLES;
  const positions = new Float32Array(3 * n);
  const colors = new Float32Array(3 * n);
  const index: number[] = [];
  const color = new THREE.Color();
  const point = new THREE.Vector3();
  const figures: Figure[] = [];
  const props: Body[] = [];
  let k = 0;
  for (const [j, ring] of layout.rings.entries()) {
    for (let m = 0; m < ring.count; m++, k++) {
      const path: Path = { radius: ring.radius, angle: (2 * Math.PI * (m + 0.5 * (j % 2))) / ring.count, direction: ring.direction, phase: 2 * Math.PI * rand() };
      const { root, bones, skeleton } = makeSkeleton();
      const fit = fits?.[k % 2];
      if (fit) alignStudio(bones,fit);
      poseSkeleton(root, bones, path, gait, 0, START);
      const skirt = wearsSkirt(k);
      const local = skirt ? locals.skirt : locals.capes[k % locals.capes.length];
      const first = k * GARMENT_PARTICLES;
      color.setHex(COLORS[k % COLORS.length]);
      for (let i = 0; i < GARMENT_PARTICLES; i++) {
        point.set(local[3 * i], local[3 * i + 1], local[3 * i + 2]).applyMatrix4(root.matrixWorld);
        positions.set([point.x, point.y, point.z], 3 * (first + i));
        color.toArray(colors, 3 * (first + i));
      }
      for (const t of skirt ? triangles.skirt : triangles.cape) index.push(first + t);
      const binding = world.bindSkeleton({ skeleton, proxies: fit?.compact ?? PROXIES, friction: PROXY_FRICTION });
      if (!binding) throw new Error(`buildGarmentCrowd: the World has no room for figure ${k}`);
      const pinned = skirt ? Array.from({ length: SKIRT.around }, (_, i) => first + skirtAt(i, 0)) : Array.from({ length: CAPE.nx }, (_, i) => first + capeAt(i, 0));
      figures.push({ root, bones, skeleton, binding, skirt, first, pinned, skin: skirt ? skins.skirt : skins.cape, path });

      // A prop half way to the next figure along the ring, a crate or a ball in turn (the cape crowd's)
      const a = path.angle + (Math.PI / ring.count) * (ring.count > 1 ? 1 : 0.5) * ring.direction;
      const r = ring.radius + (rand() - 0.5) * 0.2;
      const position: Vec3 = [r * Math.cos(a), 0, r * Math.sin(a)];
      const prop = k % 2 === 0
        ? world.addBox({ size: [PROPS.crate, PROPS.crate, PROPS.crate], position: [position[0], PROPS.crate / 2, position[2]], rotation: [0, Math.sin(-a / 2), 0, Math.cos(-a / 2)], density: PROPS.density, friction: PROPS.friction })
        : world.addSphere({ radius: PROPS.ball, position: [position[0], PROPS.ball, position[2]], density: PROPS.density, friction: PROPS.friction });
      if (!prop) throw new Error(`buildGarmentCrowd: the World has no room for prop ${k}`);
      props.push(prop);
    }
  }
  const geometry = new THREE.BufferGeometry();
  geometry.setAttribute('position', new THREE.BufferAttribute(positions, 3));
  geometry.setAttribute('color', new THREE.BufferAttribute(colors, 3));
  geometry.setIndex(index);
  const garments = world.addCloth(geometry, {
    massPerVertex: GARMENT.mass, thickness: GARMENT.thickness, friction: GARMENT.friction,
    stretch: GARMENT.stretch, strainLimit: GARMENT.strainLimit, bending: cloth.bending ?? GARMENT.bending,
    ...(cloth.tethers ? { tethers: { ...cloth.tethers, anchors: figures.flatMap((f) => f.pinned) } } : {}),
  });
  if (!garments) throw new Error(`buildGarmentCrowd: the World has no room for ${count} garments`);
  if (garments.set.count !== n) throw new Error(`buildGarmentCrowd: ${garments.set.count} particles for ${n} garment vertices (garments must not weld)`);
  for (const f of figures) f.binding.pin(garments.set, f.pinned, f.skin);
  const skirts = figures.filter((f) => f.skirt).length;
  const proxies = count * PROXIES.length;
  return {
    layout, figures, cloth: garments, geometry, props, ground, walls, gait,
    counts: {
      figures: count, capes: count - skirts, skirts, bodies: proxies + props.length + EXTRA_BODIES, proxies, props: props.length,
      particles: n, edges: garments.topology.edges.length / 2, hinges: garments.topology.hinges.length / 4, targets: count * BONES.length,
    },
    pose(time) {
      for (const f of figures) poseSkeleton(f.root, f.bones, f.path, gait, time, START);
    },
    frame(time) {
      for (const f of figures) {
        poseSkeleton(f.root, f.bones, f.path, gait, time, START);
        f.binding.update();
      }
    },
  };
}
