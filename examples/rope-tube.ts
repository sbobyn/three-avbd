// The rope page's tube (STE-3785): the rope drawn as a round tube along a uniform Catmull-Rom curve through its
// particles, evaluated in the vertex shader from the solver's body buffer (three-avbd/advanced's body layout, as
// the rope field's ribbons read it): nothing is read back to draw. Each ring is turned about the rope to face the
// camera (its frame is the curve's tangent and the direction to the camera), so the tube never twists or pinches
// as the rope turns; it has no texture that would show which way a ring faces. Apart from the page so that a
// headless harness can compile its shader through three's WebGPURenderer on Dawn.

import { attribute, cameraPosition, cross, float, mix, normalize, storage, transformNormalToView, uint, varying, vec3 } from 'three/tsl';
import * as THREE from 'three/webgpu';
import type { World } from 'three-avbd';
import { B_POS, BODY_FLOATS } from 'three-avbd/advanced';
import { ROPE, type RopeScene } from './rope-scene.ts';

/** The tube: rings per segment and vertices per ring. */
const TUBE = { rings: 4, sides: 10 } as const;
const ROPE_COLOR = 0xc9a46a;
const END_COLOR = 0xc8553d;
/** Segments at the free end drawn in END_COLOR, to show where to grab. */
const END_SEGMENTS = 3;

/**
 * The rope as one tube mesh. Each vertex holds the four particle slots its segment's Catmull-Rom piece needs
 * (the ends repeated at the rope's ends), its place along the piece, its angle round the ring and whether it is
 * an end cap's tip (-1 or 1; 0 elsewhere). The vertex shader evaluates the curve and its tangent there and puts
 * the vertex ROPE.radius out from the curve, across the tangent, the ring's frame taken from the direction to
 * the camera.
 */
export function ropeTube(world: World, rope: RopeScene, material: THREE.MeshStandardNodeMaterial): THREE.Mesh {
  const segments = rope.segments;
  const rings = segments * TUBE.rings + 1;
  const sides = TUBE.sides;
  const n = rings * sides + 2; // the rings, then the two cap tips
  const slots = new Float32Array(4 * n); // exact as f32 below 2^24
  const params = new Float32Array(3 * n); // t along the piece, angle, cap (-1, 0, 1)
  const colors = new Float32Array(3 * n);
  const top = rope.set.slot(rope.set.count - 1);
  if (!(top < 2 ** 24)) throw new RangeError(`rope: slot ${top} does not fit a vertex attribute exactly`);
  const slot = (i: number) => rope.set.slot(Math.min(Math.max(i, 0), segments));
  const rope3 = new THREE.Color(ROPE_COLOR), end3 = new THREE.Color(END_COLOR);
  const ringAt = (k: number) => {
    const i = Math.min(Math.floor(k / TUBE.rings), segments - 1);
    return { i, t: k / TUBE.rings - i };
  };
  const put = (v: number, i: number, t: number, angle: number, cap: number) => {
    slots.set([slot(i - 1), slot(i), slot(i + 1), slot(i + 2)], 4 * v);
    params.set([t, angle, cap], 3 * v);
    (i + t >= segments - END_SEGMENTS ? end3 : rope3).toArray(colors, 3 * v);
  };
  for (let k = 0; k < rings; k++) {
    const { i, t } = ringAt(k);
    for (let j = 0; j < sides; j++) put(k * sides + j, i, t, (2 * Math.PI * j) / sides, 0);
  }
  const tipA = rings * sides, tipB = tipA + 1;
  put(tipA, 0, 0, 0, -1);
  put(tipB, segments - 1, 1, 0, 1);
  const index: number[] = [];
  for (let k = 0; k + 1 < rings; k++) {
    for (let j = 0; j < sides; j++) {
      const a = k * sides + j, b = k * sides + ((j + 1) % sides);
      index.push(a, b, a + sides, b, b + sides, a + sides);
    }
  }
  const last = (rings - 1) * sides;
  for (let j = 0; j < sides; j++) {
    index.push(tipA, (j + 1) % sides, j);
    index.push(tipB, last + j, last + ((j + 1) % sides));
  }
  const geometry = new THREE.BufferGeometry();
  geometry.setAttribute('position', new THREE.Float32BufferAttribute(new Float32Array(3 * n), 3));
  geometry.setAttribute('ropeSlots', new THREE.Float32BufferAttribute(slots, 4));
  geometry.setAttribute('ropeParams', new THREE.Float32BufferAttribute(params, 3));
  geometry.setAttribute('ropeColor', new THREE.Float32BufferAttribute(colors, 3));
  geometry.setIndex(index);

  const perBody = BODY_FLOATS / 4;
  const bodies = storage(world.bodyAttribute!, 'vec4', world.solver.bodyCapacity * perBody).toReadOnly();
  const at = (s: THREE.Node<'float'>) => bodies.element(uint(s).mul(perBody).add(B_POS / 4)).xyz;
  const s = attribute('ropeSlots', 'vec4');
  const q = attribute('ropeParams', 'vec3');
  const [p0, p1, p2, p3] = [at(s.x), at(s.y), at(s.z), at(s.w)];
  const t = q.x;
  // Uniform Catmull-Rom: P(t) = ½ (2 p1 + (p2 − p0) t + (2 p0 − 5 p1 + 4 p2 − p3) t² + (3 p1 − p0 − 3 p2 + p3) t³)
  const c1 = p2.sub(p0);
  const c2 = p0.mul(2).sub(p1.mul(5)).add(p2.mul(4)).sub(p3);
  const c3 = p1.mul(3).sub(p0).sub(p2.mul(3)).add(p3);
  const centre = p1.mul(2).add(c1.mul(t)).add(c2.mul(t.mul(t))).add(c3.mul(t.mul(t).mul(t))).mul(0.5);
  // The tangent; a tiny bias keeps it defined where two particles coincide
  const tangent = normalize(c1.add(c2.mul(t.mul(2))).add(c3.mul(t.mul(t).mul(3))).add(vec3(1e-7, 0, 0)));
  // The ring's frame: across the rope as seen, and the rope's side facing the camera. A rope pointing straight
  // at the camera has no "across"; the bias picks one (the ring is seen end on there)
  const across = normalize(cross(tangent, cameraPosition.sub(centre)).add(vec3(0, 1e-6, 0)));
  const facing = cross(across, tangent);
  const cap = q.z;
  const side = float(1).sub(cap.abs()); // 0 at a cap's tip, 1 on the rings
  const radial = across.mul(q.y.cos()).add(facing.mul(q.y.sin()));
  material.positionNode = centre.add(radial.mul(side.mul(ROPE.radius))).add(tangent.mul(cap.mul(0.8 * ROPE.radius)));
  material.normalNode = transformNormalToView(normalize(varying(mix(tangent.mul(cap), radial, side))));
  material.colorNode = attribute('ropeColor', 'vec3');
  const mesh = new THREE.Mesh(geometry, material);
  mesh.frustumCulled = false;
  return mesh;
}

