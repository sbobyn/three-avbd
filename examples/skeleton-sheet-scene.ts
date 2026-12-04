// The skeleton-sheet scene as a scene spec document (version 3; docs/SCENE_SPEC.md, D2-7 of
// docs/SKELETON_COUPLING_DESIGN.md), kept as data in examples/skeleton-sheet.scene.json.
// Radii and half lengths are binary fractions, so a capsule's size and the World's radius and half length agree exactly.
// One scene with every version 3 entity: a three-bone target group (root, neck, arm) with an 8-frame track
// (2 steps a frame, a teleport at frame 4), a single tracked target sweeping a club, capsule proxies driven
// by the bones, a dynamic capsule, a 5 × 5 particle sheet on distance elements (structural and shear)
// hung behind the root, its top row pinned (two corners to the root by plain pins, three particles by pins
// skinned on root and neck), a door on a hinge with limits and a velocity motor, a floor, and
// `particleContactDistance`. Z is up.
//
// Regenerate the document (the test checks that it is what this builds):
//   node --experimental-transform-types examples/skeleton-sheet-scene.ts --write

import { writeFileSync } from 'node:fs';
import { fileURLToPath } from 'node:url';
import { capsuleMassProperties } from '../src/avbd3d/ref/capsule.ts';
import { sceneSpecToJSON, validateSceneSpec, type BodySpec3D, type ElementSpec, type ParticleSpec, type Quat4, type SceneSpec3D, type TargetSpec, type Vec3 } from '../src/scene/spec.ts';

/** Steps a frame of the tracks (the World's `dt` is then 1/60 s over this). */
export const STEPS_PER_FRAME = 2;
const FRAMES = 8;
const S = Math.SQRT1_2;
/** Turns +y onto +z (a capsule's axis along the target's z), and onto -x. */
const X90: Quat4 = [S, 0, 0, S], Z90: Quat4 = [0, 0, S, S];
const IDENTITY: Quat4 = [0, 0, 0, 1];
const about = (axis: 0 | 1 | 2, angle: number): Quat4 => {
  const q: Quat4 = [0, 0, 0, Math.cos(angle / 2)];
  q[axis] = Math.sin(angle / 2);
  return q;
};
const sub = (a: Vec3, b: Vec3): Vec3 => [a[0] - b[0], a[1] - b[1], a[2] - b[2]];

function body(shape: BodySpec3D['shape'], size: Vec3, position: Vec3, mass: number, inertia: Vec3, radius: number, rotation: Quat4 = IDENTITY): BodySpec3D {
  return { shape, size, position, rotation, velocity: [0, 0, 0], angularVelocity: [0, 0, 0], mass, inertia, friction: 0.5, radius };
}
const fixedBox = (size: Vec3, position: Vec3): BodySpec3D => body('box', size, position, 0, [0, 0, 0], Math.hypot(...size) / 2);
const fixedCapsule = (r: number, h: number, position: Vec3, rotation: Quat4): BodySpec3D => body('capsule', [2 * r, 2 * (h + r), 2 * r], position, 0, [0, 0, 0], h + r, rotation);

export function skeletonSheetSpec(): SceneSpec3D {
  // Bones: root, neck, arm. Start poses and 8-frame tracks (a sway; the arm lifts)
  const start: Vec3[] = [[0, 0, 1.0], [0, 0, 1.4], [0.3, 0, 1.2]];
  const startRotation: Quat4[] = [IDENTITY, IDENTITY, IDENTITY];
  const track = (bone: number, teleport?: number[]): TargetSpec['track'] => {
    const poses: number[] = [];
    for (let f = 0; f < FRAMES; f++) {
      const position: Vec3 = bone === 0 ? [0.08 * Math.sin(0.9 * f), 0.06 * Math.sin(0.9 * f + 1), 1.0]
        : bone === 1 ? [0.08 * Math.sin(0.9 * f + 0.3), 0, 1.4 + 0.02 * Math.sin(f)]
          : [0.3, 0, 1.2 + 0.03 * f];
      const rotation = bone === 0 ? about(2, 0.15 * Math.sin(0.9 * f)) : bone === 1 ? about(1, 0.2 * Math.sin(0.7 * f)) : about(1, -0.1 * f);
      poses.push(...position, ...rotation);
    }
    return { stepsPerFrame: STEPS_PER_FRAME, poses, ...(teleport ? { teleport } : {}) };
  };
  const names = ['root', 'neck', 'arm'];
  const targets: TargetSpec[] = start.map((position, i) => ({ name: names[i], position, rotation: startRotation[i], track: track(i, [4]) }));
  // A single tracked target: a club sweeping +y through the cape
  const club: number[] = [];
  for (let f = 0; f < FRAMES; f++) club.push(0, -0.2 + 0.07 * f, 1.3, ...Z90);
  targets.push({ name: 'club', position: [0, -0.2, 1.3], rotation: Z90, track: { stepsPerFrame: STEPS_PER_FRAME, poses: club } });

  const doorMass = 2, [dx, dy, dz]: Vec3 = [0.6, 0.05, 0.8];
  const doorInertia: Vec3 = [doorMass * (dy * dy + dz * dz) / 12, doorMass * (dx * dx + dz * dz) / 12, doorMass * (dx * dx + dy * dy) / 12];
  const loose = capsuleMassProperties(0.0625, 0.125, 500);
  const bodies: BodySpec3D[] = [
    fixedBox([8, 8, 1], [0, 0, -0.5]), // 0 floor
    fixedCapsule(0.125, 0.375, start[0], X90), // 1 spine proxy, driven by the root
    fixedCapsule(0.0625, 0.1875, start[2], X90), // 2 arm proxy, driven by the arm
    fixedCapsule(0.0625, 0.3125, [0, -0.2, 1.3], Z90), // 3 club, driven by the club target
    fixedBox([0.1, 0.1, 1.0], [1.0, 0, 0.5]), // 4 door post
    body('box', [dx, dy, dz], [1.37, 0, 0.5], doorMass, doorInertia, Math.hypot(dx, dy, dz) / 2), // 5 door panel
    body('capsule', [0.125, 0.375, 0.125], [-1, 0, 0.4], loose.mass, loose.moments, 0.1875, about(0, 0.3)), // 6 a dynamic capsule dropped on the floor
  ];

  // The sheet: 5 × 5 hung from the top row, y = 0.13 behind the root, particle (col, row) = 5 row + col
  const n = 5, spacing = 0.1, y = 0.13;
  const particles: ParticleSpec[] = [];
  for (let row = 0; row < n; row++) {
    for (let col = 0; col < n; col++) particles.push({ position: [-0.2 + spacing * col, y, 1.5 - spacing * row], velocity: [0, 0, 0], mass: 0.01, radius: 0.02, friction: 0.4 });
  }
  const at = (col: number, row: number) => row * n + col;
  const elements: ElementSpec[] = [];
  const link = (a: number, b: number): void => { elements.push({ type: 'distance', blocks: [{ particle: a }, { particle: b }], stiffness: 2000 }); };
  for (let row = 0; row < n; row++) {
    for (let col = 0; col < n; col++) {
      if (col + 1 < n) link(at(col, row), at(col + 1, row));
      if (row + 1 < n) link(at(col, row), at(col, row + 1));
      if (col + 1 < n && row + 1 < n) {
        link(at(col, row), at(col + 1, row + 1));
        link(at(col + 1, row), at(col, row + 1));
      }
    }
  }
  // Collar: the corners pinned to the root (the point in the root's frame), the three between skinned on root and neck
  for (const col of [0, 4]) elements.push({ type: 'attachment', blocks: [null, { particle: at(col, 0) }], target: 0, anchors: [sub(particles[at(col, 0)].position, start[0]), [0, 0, 0]], stiffness: 'pin' });
  [[1, 0.25], [2, 0.5], [3, 0.75]].forEach(([col, neck]) => {
    const p = particles[at(col, 0)].position;
    elements.push({ type: 'attachment', blocks: [null, { particle: at(col, 0) }], skin: { targets: [0, 1], weights: [1 - neck, neck], anchors: [sub(p, start[0]), sub(p, start[1])] }, stiffness: 'pin' });
  });

  const spec: SceneSpec3D = {
    version: 3, dimension: '3d', name: 'skeleton sheet', seed: null, up: 'z', gravity: -9.81, hulls: [], bodies,
    constraints: [{
      type: 'hinge', a: 4, b: 5, anchorA: [0.06, 0, 0], anchorB: [-0.31, 0, 0], axisA: [0, 0, 1], rest: IDENTITY,
      limits: [-0.8, 0.8], motor: { type: 'velocity', speed: 0.5, maxTorque: 0.2 }, fracture: null, fractureLinear: false,
    }],
    particles, particleSets: [{ first: 0, count: particles.length }], elements,
    targets, targetGroups: [{ first: 0, count: 3 }],
    drives: [
      { target: 0, body: 1, offset: { position: [0, 0, 0], rotation: X90 } },
      { target: 2, body: 2, offset: { position: [0, 0, 0], rotation: X90 } },
      { target: 3, body: 3 },
    ],
    particleContactDistance: 0.05,
  };
  // Through JSON, as the document is read (it turns a computed -0 into 0)
  return validateSceneSpec(JSON.parse(JSON.stringify(spec))) as SceneSpec3D;
}

/** The document as saved: validated, one entry of each list per line. */
export function skeletonSheetJSON(): string {
  const spec = JSON.parse(sceneSpecToJSON(skeletonSheetSpec())) as Record<string, unknown>;
  const lines = Object.entries(spec).map(([key, value]) => (
    Array.isArray(value) && value.length > 1 && value.every((v) => typeof v === 'object')
      ? `  ${JSON.stringify(key)}: [\n${value.map((v) => `    ${JSON.stringify(v)}`).join(',\n')}\n  ]`
      : `  ${JSON.stringify(key)}: ${JSON.stringify(value)}`
  ));
  return `{\n${lines.join(',\n')}\n}\n`;
}

/** Where the saved document is. */
export const SKELETON_SHEET_PATH = fileURLToPath(new URL('./skeleton-sheet.scene.json', import.meta.url));

if (process.argv[1] === fileURLToPath(import.meta.url) && process.argv.includes('--write')) {
  writeFileSync(SKELETON_SHEET_PATH, skeletonSheetJSON());
  console.log(`wrote ${SKELETON_SHEET_PATH}`);
}
