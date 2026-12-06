// The cooked props page's scene, apart from its drawing so the GPU tests run the same scene through World
// (tests-gpu/cooked-props.gpu.test.ts): nine models made in code (no downloaded assets), each cooked once by
// three-avbd/cook into a box, a sphere, a capsule or a convex hull, and poured by the thousand as a loose lattice
// into a walled yard. One cooked shape serves every body of its model: hull bodies share one GPU record, and every
// body draws its model's render mesh through one instanced BodyMesh. Public API only (three-avbd and three-avbd/cook).
//
// Capsules and hulls cannot share a World (docs/API.md "Capsules"): `levelConflict` says so before anything is built.

import * as THREE from 'three';
import { mergeVertices } from 'three/addons/utils/BufferGeometryUtils.js';
import { addCollider, bodyPose, cookCollider, meshMassProperties, type CookedCollider, type CookLevel, type CookOptions } from '../src/lib/cook.ts';
import type { Body, Quat, Vec3, World } from '../src/lib/index.ts';
import { COUNTS, countAt, positionOf, PRESETS, SLIDER_STEPS, type PileLayout } from './compounds-scene.ts';

// The slider and presets are the compounds page's: 250 to 10,000, starting at 2,000
export { COUNTS, countAt, positionOf, PRESETS, SLIDER_STEPS, type PileLayout };

/**
 * Props in the lattice are this far apart (m), across and up: less the JITTER, more than twice the largest bounding
 * radius of any model's collider at any level (the bracket's capsule, 1.02 m about its centre), so none start
 * touching whatever the columns put side by side and whatever the levels.
 */
export const PITCH = 2.2;
/** Each prop's lattice cell is moved by up to half this (m) along x and z. */
export const JITTER = 0.1;
/** The lattice covers at most this square (m): 10,000 props are two layers deep. */
export const SPREAD = 160;

/** The lattice for `count` props: two layers as wide as they need, up to SPREAD, then more layers. */
export function pileLayout(count: number): PileLayout {
  if (!Number.isSafeInteger(count) || count < 1) throw new Error('pileLayout: count must be a positive integer');
  const columns = Math.max(2, Math.min(Math.floor(SPREAD / PITCH), Math.ceil(Math.sqrt(count / 2))));
  const layers = Math.ceil(count / (columns * columns));
  return { count, columns, layers, half: ((columns - 1) * PITCH) / 2 };
}

/** One step of 1/60 s at the World's default 10 iterations. */
export const WORLD = { dt: 1 / 60, iterations: 10 } as const;
/** Prop density (kg/m³) and friction; the yard's friction. */
export const PILE = { density: 500, friction: 0.6 } as const;
/** The yard: the floor reaches this far past the lattice (m), its walls are this high and thick, and the lowest layer starts this far above it. */
export const YARD = { margin: 4, wall: 4, slab: 1, drop: 1.2, friction: 0.6 } as const;
/** Bodies besides the props: the floor and four walls. */
export const EXTRA_BODIES = 5;

export const MODEL_NAMES = ['rock', 'bracket', 'ring', 'cup', 'crate', 'barrel', 'bottle', 'wedge', 'star'] as const;
export type ModelName = (typeof MODEL_NAMES)[number];
export const LEVELS: readonly CookLevel[] = ['box', 'sphere', 'capsule', 'hull'];
export type Levels = Record<ModelName, CookLevel>;

/** A model: a welded, closed, outward-wound triangle mesh in its own frame (metres, y up). */
export interface Model {
  name: ModelName;
  note: string;
  positions: Float32Array;
  indices: Uint32Array;
}

/** A welded, indexed, outward-wound mesh of a three.js geometry (flipped when the cook's mass integral says it is wound inward). */
function modelOf(name: ModelName, note: string, geometry: THREE.BufferGeometry): Model {
  const bare = new THREE.BufferGeometry();
  bare.setAttribute('position', geometry.getAttribute('position'));
  if (geometry.index) bare.setIndex(geometry.index);
  const welded = mergeVertices(bare, 1e-6);
  const positions = new Float32Array(welded.getAttribute('position').array);
  const kept: number[] = [];
  const index = welded.index!.array;
  for (let i = 0; i < index.length; i += 3) {
    const [a, b, c] = [index[i], index[i + 1], index[i + 2]];
    if (a !== b && b !== c && a !== c) kept.push(a, b, c);
  }
  const indices = new Uint32Array(kept);
  if (meshMassProperties({ positions, indices }).flipped) for (let i = 0; i < indices.length; i += 3) [indices[i + 1], indices[i + 2]] = [indices[i + 2], indices[i + 1]];
  geometry.dispose(); bare.dispose(); welded.dispose();
  return { name, note, positions, indices };
}

const lathe = (profile: [number, number][], segments: number) => new THREE.LatheGeometry(profile.map(([r, y]) => new THREE.Vector2(r, y)), segments);
const extrude = (outline: [number, number][], depth: number) => new THREE.ExtrudeGeometry(new THREE.Shape(outline.map(([x, y]) => new THREE.Vector2(x, y))), { depth, bevelEnabled: false });

/**
 * The nine models. The first four are the meshes docs/MESH_INGEST_DESIGN.md §2.3 measured (the same generators and
 * sizes), so the page's report can be read against that table; the rest are plainer props. Convex: crate, barrel,
 * wedge. Nearly convex: rock, bottle. Concave: bracket (an inside corner), ring (a hole), cup (a cavity), star.
 */
export function buildModels(): Model[] {
  const rock = new THREE.IcosahedronGeometry(0.5, 12);
  const p = rock.getAttribute('position');
  const v = new THREE.Vector3();
  for (let i = 0; i < p.count; i++) {
    v.fromBufferAttribute(p, i).normalize();
    const bump = 1 + 0.12 * Math.sin(5 * v.x + 1) * Math.cos(4 * v.y) + 0.08 * Math.sin(7 * v.z + 2 * v.x);
    p.setXYZ(i, v.x * 0.5 * bump, v.y * 0.35 * bump, v.z * 0.45 * bump);
  }
  const star: [number, number][] = [];
  for (let k = 0; k < 10; k++) {
    const a = (k * Math.PI) / 5, r = k % 2 ? 0.22 : 0.5;
    star.push([r * Math.sin(a), r * Math.cos(a)]);
  }
  return [
    modelOf('rock', 'a bumpy ellipsoid, nearly convex', rock),
    modelOf('bracket', 'an L extruded 0.4 deep: one inside corner', extrude([[0, 0], [1, 0], [1, 0.25], [0.25, 0.25], [0.25, 1], [0, 1]], 0.4)),
    modelOf('ring', 'a torus, R 0.5 r 0.18: a hole through it', new THREE.TorusGeometry(0.5, 0.18, 16, 48)),
    modelOf('cup', 'a lathed cup with a 4-5 cm wall: a cavity', lathe([[0, 0], [0.4, 0], [0.45, 0.9], [0.4, 0.9], [0.36, 0.08], [0, 0.08]], 48)),
    modelOf('crate', 'a box 0.8 × 0.6 × 0.7', new THREE.BoxGeometry(0.8, 0.6, 0.7)),
    modelOf('barrel', 'a lathed barrel, bulging in the middle', lathe([[0, -0.45], [0.3, -0.45], [0.36, -0.2], [0.38, 0], [0.36, 0.2], [0.3, 0.45], [0, 0.45]], 24)),
    modelOf('bottle', 'a lathed bottle: a body, a shoulder and a neck', lathe([[0, 0], [0.16, 0], [0.16, 0.45], [0.06, 0.62], [0.06, 0.8], [0, 0.8]], 24)),
    modelOf('wedge', 'a right-triangle prism, 0.9 × 0.5 × 0.6', extrude([[0, 0], [0.9, 0], [0, 0.5]], 0.6)),
    modelOf('star', 'a five-pointed star extruded 0.25 deep: five inside corners', extrude(star, 0.25)),
  ];
}

/** Every model at one level. */
export const uniformLevels = (level: CookLevel): Levels => Object.fromEntries(MODEL_NAMES.map((name) => [name, level])) as Levels;
/** The page's start: every model a hull. */
export const DEFAULT_LEVELS: Levels = uniformLevels('hull');

/**
 * Why these levels cannot share one World, or null when they can: a World with native hulls does not collide
 * capsules against hulls and refuses to hold both (World.addCapsule, World.addHull).
 */
export function levelConflict(levels: Levels): string | null {
  const capsules = MODEL_NAMES.filter((name) => levels[name] === 'capsule'), hulls = MODEL_NAMES.filter((name) => levels[name] === 'hull');
  if (!capsules.length || !hulls.length) return null;
  return `Capsules (${capsules.join(', ')}) and hulls (${hulls.join(', ')}) cannot share a World: capsule against hull is not collided. Pick one of the two, or boxes and spheres with either.`;
}

/** Each model cooked at its level (the mesh's own mass; options as given). */
export function cookModels(models: readonly Model[], levels: Levels, options: Omit<CookOptions, 'level'> = {}): Record<ModelName, CookedCollider> {
  return Object.fromEntries(models.map((m) => [m.name, cookCollider(m, { ...options, level: levels[m.name] })])) as Record<ModelName, CookedCollider>;
}

/** The World options for a layout: room for the pour and the yard, at the WORLD settings. */
export const worldOptions = (layout: PileLayout) => ({ maxBodies: layout.count + EXTRA_BODIES, ...WORLD }) as const;

/** A small deterministic generator (mulberry32), so a count always builds the same pour. */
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

export interface PropScene {
  layout: PileLayout;
  /** Half the yard's inside width (m): the walls' inner faces are at ± this. */
  half: number;
  floor: Body;
  walls: Body[];
  /** The pour's props so far, in the order they were added, and the model of each. */
  pile: Body[];
  models: ModelName[];
  /** Each model's bodies (the same array for the life of the scene: a BodyMesh over it follows the pour). */
  byModel: Record<ModelName, Body[]>;
  /** Props still to add. */
  readonly remaining: number;
  /** Add up to `n` more props of the pour (all of them by default); returns those added. */
  fill(n?: number): Body[];
  /** Put every prop back where it started, at rest (pour again). */
  restack(): void;
}

/**
 * The yard and, through fill(), the pour: prop k is model k mod 9, its mesh frame placed in lattice cell k with a
 * random turn, added by three-avbd/cook's addCollider from its model's cooked collider.
 */
export function buildProps(world: World, count: number, cooked: Record<ModelName, CookedCollider>): PropScene {
  const layout = pileLayout(count);
  const { columns } = layout;
  const half = layout.half + YARD.margin;
  const floor = world.addBox({ size: [2 * half + 2 * YARD.slab, YARD.slab, 2 * half + 2 * YARD.slab], position: [0, -YARD.slab / 2, 0], fixed: true, friction: YARD.friction });
  if (!floor) throw new Error('buildProps: the World refused the floor');
  const walls: Body[] = [];
  for (const [x, z] of [[1, 0], [-1, 0], [0, 1], [0, -1]]) {
    const wall = world.addBox({
      size: x ? [YARD.slab, YARD.wall, 2 * half + 2 * YARD.slab] : [2 * half + 2 * YARD.slab, YARD.wall, YARD.slab],
      position: [x * (half + YARD.slab / 2), YARD.wall / 2, z * (half + YARD.slab / 2)], fixed: true, friction: YARD.friction,
    });
    if (!wall) throw new Error('buildProps: the World refused a wall');
    walls.push(wall);
  }
  const rand = random(count);
  const pile: Body[] = [];
  const models: ModelName[] = [];
  const byModel = Object.fromEntries(MODEL_NAMES.map((name) => [name, [] as Body[]])) as Record<ModelName, Body[]>;
  const starts: { position: Vec3; rotation: Quat }[] = [];
  const place = (k: number): Body | null => {
    const per = columns * columns;
    const layer = Math.floor(k / per);
    const x = (k % columns) * PITCH - layout.half + (rand() - 0.5) * JITTER;
    const z = Math.floor((k % per) / columns) * PITCH - layout.half + (rand() - 0.5) * JITTER;
    const q = [rand() - 0.5, rand() - 0.5, rand() - 0.5, rand() - 0.5];
    const l = Math.hypot(...q) || 1;
    const rotation = q.map((c) => c / l) as Quat;
    const name = MODEL_NAMES[k % MODEL_NAMES.length];
    const c = cooked[name];
    // The lattice cell holds the collider's centre (so no two start touching); the mesh's frame is placed to put it there
    const centre: Vec3 = [x, YARD.drop + layer * PITCH, z];
    const offset = bodyPose(c, { rotation }).position;
    const position: Vec3 = [centre[0] - offset[0], centre[1] - offset[1], centre[2] - offset[2]];
    const body = addCollider(world, c, { position, rotation, ...PILE });
    if (body) {
      starts.push({ position: [...body.position] as Vec3, rotation: [...body.rotation] as Quat });
      models.push(name);
      byModel[name].push(body);
    }
    return body;
  };
  return {
    layout, half, floor, walls, pile, models, byModel,
    get remaining() { return count - pile.length; },
    fill(n = count) {
      const added: Body[] = [];
      for (let k = pile.length; k < count && added.length < n; k++) {
        const body = place(k);
        if (!body) break;
        pile.push(body);
        added.push(body);
      }
      return added;
    },
    restack() {
      pile.forEach((body, k) => body.reset({ position: starts[k].position, rotation: starts[k].rotation, velocity: [0, 0, 0], angularVelocity: [0, 0, 0] }));
    },
  };
}
