// Draws the yard and the pickup of examples/car.html from the solver's own buffer of body poses, so nothing on screen
// waits for a readback. The scene and its physics: car-scene.ts.
import { unzlibSync } from 'three/addons/libs/fflate.module.js';
import { abs, attribute, cross, float, Fn, fract, hash, instanceIndex, luminance, max, min, mix, mx_noise_float, mx_worley_noise_vec2, normalGeometry, normalize, positionGeometry, positionPrevious, positionWorld, select, smoothstep, storage, texture, transformNormalToView, uniform, varying, vec2, vec3 } from 'three/tsl';
import * as THREE from 'three/webgpu';
import type { World } from 'three-avbd';
import pickup from './car/pickup.bin?url';
import type { BlockSet, Car, RoadProfile, V3 } from './car-scene.ts';

type Vec3 = THREE.Node<'vec3'>;
type Vec4 = THREE.Node<'vec4'>;
type Float = THREE.Node<'float'>;

const rotate = (q: Vec4, v: Vec3): Vec3 => { const t = cross(q.xyz, v).mul(2); return v.add(t.mul(q.w)).add(cross(q.xyz, t)); };

/** The solver's body records as nodes: a body slot's position, rotation, and how it moves and turns (m/s, rad/s). */
export function poses(world: World) {
  const record = world.bodyAttribute!, stride = record.count / world.solver.bodyCapacity;
  const all = storage(record, 'vec4', record.count).toReadOnly();
  return (slot: Float) => { const base = slot.toUint().mul(stride); const at = (k: number) => all.element(base.add(k)); return { at: at(0).xyz as unknown as Vec3, turn: at(1) as unknown as Vec4, speed: at(8).xyz as unknown as Vec3, spin: at(9).xyz as unknown as Vec3 }; };
}
type Poses = ReturnType<typeof poses>;

/** How long the World ran since the last frame drawn (s). Anti-aliasing needs where each point was then. */
export const lapse = uniform(0);
/** A point of a body, given in the body's frame: where it is, and where it was in the last frame. */
const placed = (body: ReturnType<Poses>, point: Vec3) => Fn(() => {
  const arm = rotate(body.turn, point).toVar();
  positionPrevious.assign(arm.add(body.at).sub(body.speed.add(cross(body.spin, arm)).mul(lapse)));
  return arm.add(body.at);
})() as unknown as Vec3;

/** Fix a material's mesh to a body: its geometry's frame sits at `at`, turned by `turn`, in the body's. */
function ride(material: THREE.NodeMaterial, of: Poses, slot: number, at: V3, turn: readonly number[]): void {
  const body = of(uniform(slot) as unknown as Float), own = uniform(new THREE.Vector4(...turn as [number, number, number, number])) as unknown as Vec4;
  material.positionNode = placed(body, rotate(own, positionGeometry).add(uniform(new THREE.Vector3(...at)) as unknown as Vec3));
  material.normalNode = transformNormalToView(normalize(varying(rotate(body.turn, rotate(own, normalGeometry)))));
}

// The pickup's drawing: Three Destruction b799cdd2 (Steven Bobyn, MIT), apps/examples/src/crash/fleet/coachwork/pickup.bin,
// read as fleet/coachwork.ts does: a corner stream of positions, normals, a palette entry and a finish. y up, +z the nose.
// Without the rear window's heating wires: 2 mm wide, they flickered as dashes.
interface Drawing { vertices: number; indices: number; opaque: number; parts: { name: string }[] }
async function readPickup(paint: number) {
  const bytes = unzlibSync(new Uint8Array(await (await fetch(pickup)).arrayBuffer())), view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  let at = 4 + view.getUint32(0, true);
  const head = JSON.parse(new TextDecoder().decode(bytes.subarray(4, at))) as { enamel: number; palette: [number, number, number, number, number][]; shell: Drawing; hub: Drawing };
  const looks = head.palette.map(([hex, rough, metal, light, layer], i) => ({ color: new THREE.Color(i === head.enamel ? paint : hex), rough, metal, light, layer }));
  const read = ({ vertices, indices, opaque }: Drawing) => {
    const g = new THREE.BufferGeometry(), make = (name: string) => { const a = new THREE.BufferAttribute(new Float32Array(vertices * 3), 3); g.setAttribute(name, a); return a; };
    const p = make('position'), n = make('normal'), tint = make('tint'), surface = make('surface'), finish = make('finishUV');
    for (let i = 0; i < vertices; i++, at += 14) {
      p.setXYZ(i, view.getInt16(at, true) / 8192, view.getInt16(at + 2, true) / 8192, view.getInt16(at + 4, true) / 8192);
      n.setXYZ(i, view.getInt8(at + 6) / 127, view.getInt8(at + 7) / 127, view.getInt8(at + 8) / 127);
      const k = looks[view.getUint8(at + 9)];
      tint.setXYZ(i, k.color.r, k.color.g, k.color.b);
      surface.setXYZ(i, k.rough, k.metal, k.light);
      finish.setXYZ(i, view.getInt16(at + 10, true) / 2048, view.getInt16(at + 12, true) / 2048, k.layer);
    }
    const wide = vertices > 65535, index = wide ? new Uint32Array(indices) : new Uint16Array(indices);
    for (let i = 0; i < indices; i++, at += index.BYTES_PER_ELEMENT) index[i] = wide ? view.getUint32(at, true) : view.getUint16(at, true);
    g.setIndex(new THREE.BufferAttribute(index, 1));
    g.addGroup(0, opaque, 0);
    if (opaque !== indices) g.addGroup(opaque, indices - opaque, 1);
    return g;
  };
  return { shell: read(head.shell), hub: read(head.hub) };
}

export class CarView {
  readonly group = new THREE.Group();
  /** 0 off, 1 on: the brake lights. */
  readonly braking = uniform(0);

  static async create(world: World, car: Car, paint = 0xb8432a): Promise<CarView> {
    return new CarView(poses(world), car, await readPickup(paint));
  }

  private constructor(of: Poses, car: Car, { shell, hub }: Awaited<ReturnType<typeof readPickup>>) {
    const tint = attribute('tint', 'vec3') as unknown as Vec3, surface = attribute('surface', 'vec3') as unknown as Vec3;
    const body = () => {
      const m = new THREE.MeshPhysicalNodeMaterial({ clearcoatRoughness: 0.1 }), p = positionGeometry;
      // Road dust along the sills, and rubber where a palette light of 2 marks a tail lamp
      const grit = mx_noise_float(p.mul(38)).mul(0.5).add(0.5), low = smoothstep(0.2, 0.95, p.y.add(grit.sub(0.5).mul(0.25))).oneMinus().mul(grit).mul(0.45);
      m.colorNode = mix(tint, vec3(0.2, 0.17, 0.13), low) as unknown as THREE.Node<'color'>;
      m.roughnessNode = surface.x.add(low.mul(0.8));
      m.metalnessNode = surface.y;
      m.clearcoatNode = smoothstep(0.22, 0.5, surface.x).oneMinus().mul(low.oneMinus()).mul(0.9);
      const tail = smoothstep(0.05, 0, abs(surface.z.sub(2)));
      m.emissiveNode = tint.mul(mix(surface.z, mix(float(0.35), float(3.2), this.braking as unknown as Float), tail)) as unknown as THREE.Node<'color'>;
      return m;
    };
    const paint = body(), glass = new THREE.MeshPhysicalNodeMaterial({ transparent: true, depthWrite: false, forceSinglePass: true, roughness: 0.06, metalness: 0.1 });
    glass.colorNode = tint.mul(0.5) as unknown as THREE.Node<'color'>;
    glass.opacityNode = float(0.5);
    for (const m of [paint, glass]) ride(m, of, car.chassis.index, car.shellAt, car.shellTurn);
    // The glass is drawn over the cabin, so it keeps the cabin's normals: with its own, contact shading speckles
    for (const [k, { start, count }] of shell.groups.entries()) {
      const part = new THREE.BufferGeometry().setIndex(shell.index);
      part.setDrawRange(start, count);
      for (const [name, data] of Object.entries(shell.attributes)) part.setAttribute(name, data);
      const mesh = new THREE.Mesh(part, k ? glass : paint);
      mesh.userData.overlay = k > 0;
      this.add(mesh);
    }
    for (const c of car.corners) {
      const m = body();
      // The mesh faces +x. A cylinder's axle is local y, a sphere's is local x.
      const s = Math.SQRT1_2;
      const cylinder = c.wheel.shape === 'hull';
      ride(m, of, c.wheel.index, [0, 0, 0], cylinder
        ? (c.side > 0 ? [0, 0, s, s] : [-s, s, 0, 0])
        : (c.side > 0 ? [0, 0, 0, 1] : [0, 1, 0, 0]));
      this.add(new THREE.Mesh(hub, m));
    }
  }

  private add(mesh: THREE.Mesh): void {
    mesh.frustumCulled = false;
    mesh.castShadow = mesh.receiveShadow = true;
    this.group.add(mesh);
  }
}

/** A box of `size` with its edges cut by `bevel` metres, at unit size: the vertex stage scales it back. */
function blockGeometry([l, h, d]: V3, bevel: number): THREE.BufferGeometry {
  const half = [l / 2, h / 2, d / 2], position: number[] = [], normal: number[] = [];
  const v = (axis: number, s: number, i: number, a: number, j: number, b: number): number[] => { const p = [0, 0, 0]; p[axis] = s * half[axis]; p[i] = a; p[j] = b; return p; };
  const quad = (q: number[][], n: number[]) => { const e1 = q[1].map((x, k) => x - q[0][k]), e2 = q[2].map((x, k) => x - q[0][k]); const c = [e1[1] * e2[2] - e1[2] * e2[1], e1[2] * e2[0] - e1[0] * e2[2], e1[0] * e2[1] - e1[1] * e2[0]]; const flip = c[0] * n[0] + c[1] * n[1] + c[2] * n[2] < 0; for (const k of flip ? [0, 2, 1, 0, 3, 2].slice(0, q.length === 3 ? 3 : 6) : [0, 1, 2, 0, 2, 3].slice(0, q.length === 3 ? 3 : 6)) { position.push(q[k][0] / l, q[k][1] / h, q[k][2] / d); normal.push(...n); } };
  for (let axis = 0; axis < 3; axis++) {
    const i = (axis + 1) % 3, j = (axis + 2) % 3, a = half[i] - bevel, b = half[j] - bevel;
    for (const s of [-1, 1]) {
      const n = [0, 0, 0]; n[axis] = s;
      quad([v(axis, s, i, -a, j, -b), v(axis, s, i, a, j, -b), v(axis, s, i, a, j, b), v(axis, s, i, -a, j, b)], n);
      // The bevel between this face and the next axis's
      for (const t of [-1, 1]) { const m = [0, 0, 0]; m[axis] = s * Math.SQRT1_2; m[i] = t * Math.SQRT1_2; quad([v(axis, s, i, t * a, j, -b), v(axis, s, i, t * a, j, b), v(i, t, axis, s * (half[axis] - bevel), j, b), v(i, t, axis, s * (half[axis] - bevel), j, -b)], m); }
    }
  }
  for (const x of [-1, 1]) for (const y of [-1, 1]) for (const z of [-1, 1]) { const c = half.map((k) => k - bevel), s = 1 / Math.sqrt(3); quad([[x * half[0], y * c[1], z * c[2]], [x * c[0], y * half[1], z * c[2]], [x * c[0], y * c[1], z * half[2]]], [x * s, y * s, z * s]); }
  const g = new THREE.BufferGeometry();
  g.setAttribute('position', new THREE.Float32BufferAttribute(position, 3));
  g.setAttribute('normal', new THREE.Float32BufferAttribute(normal, 3));
  return g;
}

/** Scanned concrete, its colour and relief: the grain of every block and brick (examples/car/textures, credits there). */
export interface Skin { colour: THREE.Texture; relief: THREE.Texture }
export async function loadSkin(): Promise<Skin> {
  const load = async (url: string) => { const t = await new THREE.TextureLoader().loadAsync(url); t.wrapS = t.wrapT = THREE.RepeatWrapping; t.anisotropy = 8; return t; };
  const [colour, relief] = await Promise.all([load(new URL('./car/textures/concrete-color.jpg', import.meta.url).href), load(new URL('./car/textures/concrete-normal.jpg', import.meta.url).href)]);
  colour.colorSpace = THREE.SRGBColorSpace;
  return { colour, relief };
}

/** Every block of one set, instanced. */
export function blockMesh(of: Poses, set: BlockSet, skin: Skin): THREE.Mesh {
  const g = new THREE.InstancedBufferGeometry(), source = blockGeometry(set.size, set.kind === 'crate' ? 0.012 : 0.009);
  g.setAttribute('position', source.getAttribute('position'));
  g.setAttribute('normal', source.getAttribute('normal'));
  g.instanceCount = set.bodies.length;
  const slots = new THREE.StorageInstancedBufferAttribute(new Uint32Array(set.bodies.map((b) => b.index)), 1);
  const slot = storage(slots, 'uint', set.bodies.length).toReadOnly().element(instanceIndex) as unknown as Float, body = of(slot);
  const size = vec3(...set.size), local = varying(positionGeometry.mul(size)) as unknown as Vec3, n = varying(normalGeometry) as unknown as Vec3;
  // Each block its own patch of the material, and its own shade
  const seed = varying(hash(slot)) as unknown as Float, p = local.add(seed.mul(vec3(17, 31, 47)));
  const m = new THREE.MeshStandardNodeMaterial({ metalness: 0 });
  const fine = mx_noise_float(p.mul(90)).mul(0.5).add(0.5), broad = mx_noise_float(p.mul(9)).mul(0.5).add(0.5);
  // The scan laid on each face, with that face's own axes
  const onTop = abs(n.y).greaterThan(0.75), onEnd = abs(n.x).greaterThan(0.75), tile = set.kind === 'brick' ? 0.45 : 0.8;
  const face = select(onTop, p.xz, select(onEnd, p.zy, p.xy)).div(tile) as unknown as THREE.Node<'vec2'>;
  const scan = luminance(texture(skin.colour, face).rgb).div(0.42) as unknown as Float, dents = texture(skin.relief, face).xy.mul(2).sub(1);
  const across = select(onEnd.and(onTop.not()), vec3(0, 0, 1), vec3(1, 0, 0)), upward = select(onTop, vec3(0, 0, 1), vec3(0, 1, 0));
  let colour: Vec3, rough: Float = float(0.92), relief = 1;
  if (set.kind === 'crate') {
    // Boards along each face, a frame round it
    const across = mix(local.y, local.x, abs(n.y)) as unknown as Float, along = mix(local.x.add(local.z), local.z, abs(n.y)) as unknown as Float;
    const board = across.div(0.2).add(100), gap = smoothstep(0.03, 0.06, min(fract(board), fract(board).oneMinus()));
    const grain = mx_noise_float(vec3(along.mul(3), across.mul(60), board.floor().mul(7).add(seed.mul(40)))).mul(0.5).add(0.5);
    const far = vec3(...set.size).mul(0.5).sub(abs(local)).add(abs(n).mul(9)), frame = smoothstep(0.075, 0.082, min(far.x, min(far.y, far.z)));
    colour = mix(vec3(0.36, 0.23, 0.12), vec3(0.62, 0.44, 0.25), grain.mul(0.7).add(fract(board.floor().mul(0.37).add(seed)).mul(0.3))).mul(mix(float(0.35), float(1), max(gap, frame.oneMinus()))).mul(mix(float(0.78), float(1), frame)) as unknown as Vec3;
    rough = float(0.8);
    relief = 0;
  } else if (set.kind === 'brick') {
    const base = mix(vec3(0.34, 0.1, 0.06), vec3(0.56, 0.22, 0.13), seed) as unknown as Vec3;
    colour = mix(base.mul(mix(float(0.75), float(1.15), broad)).mul(scan.pow(1.6)), vec3(0.62, 0.55, 0.48), smoothstep(0.74, 0.9, fine.mul(0.5).add(broad.mul(0.5))).mul(0.6)) as unknown as Vec3;
  } else {
    // A few pores in the scan's grain, and pale scuffed edges
    const pore = (scale: number, shift: number) => smoothstep(0.74, 0.8, mx_noise_float(p.mul(scale).add(shift)).mul(0.5).add(0.5)) as unknown as Float;
    const half = vec3(...set.size).mul(0.5).sub(abs(local)).add(abs(n).mul(9)), edge = smoothstep(0.02, 0, min(half.x, min(half.y, half.z)).add(fine.mul(0.02)));
    colour = vec3(0.5, 0.49, 0.465).mul(mix(float(0.84), float(1.1), seed)).mul(mix(float(0.86), float(1.1), broad)).mul(scan.pow(1.7))
      .mul(mix(float(1), float(1.18), edge)).mul(mix(float(1), float(0.5), max(pore(130, 7), pore(260, 13)))) as unknown as Vec3;
    relief = 0.8;
  }
  m.colorNode = colour as unknown as THREE.Node<'color'>;
  m.roughnessNode = rough;
  m.positionNode = placed(body, positionGeometry.mul(size) as unknown as Vec3);
  const worn = n.add(across.mul(dents.x).add(upward.mul(dents.y)).mul(relief));
  m.normalNode = transformNormalToView(normalize(rotate(varying(body.turn), worn)));
  const mesh = new THREE.Mesh(g, m);
  mesh.frustumCulled = false;
  mesh.castShadow = mesh.receiveShadow = true;
  return mesh;
}

/** Half the runway's width (m). */
export const RUNWAY = 15;

/** An old runway along z: worn asphalt, a dashed centre line and edge lines, then gravel and dry grass. */
export function ground(reach: number, track?: RoadProfile): THREE.Mesh {
  const m = new THREE.MeshStandardNodeMaterial({ metalness: 0 }), p = positionWorld, flat = vec3(p.x, 0, p.z);
  const noise = (scale: number, shift = 0) => mx_noise_float(flat.mul(scale).add(shift)).mul(0.5).add(0.5) as unknown as Float;
  const broad = noise(0.12), patch = noise(0.55, 9), grain = noise(26), stone = noise(70, 3), x = abs(p.x) as unknown as Float;
  // Asphalt: stones showing through the binder, darker where it was patched, cracks
  const bent = flat.add(mx_noise_float(flat.mul(2.6)).mul(0.22)).add(mx_noise_float(flat.mul(9)).mul(0.05));
  // Slabs of about 3 m that have pulled apart, longer along the runway: the lines where two are equally near
  const slab = mx_worley_noise_vec2(vec2(bent.x.mul(0.42), bent.z.mul(0.27))) as unknown as THREE.Node<'vec2'>;
  const hair = smoothstep(0.004, 0.02, slab.y.sub(slab.x)) as unknown as Float;
  // Only where the ground has moved
  const crack = max(hair, smoothstep(0.6, 0.5, noise(0.16, 21))) as unknown as Float;
  const joint = smoothstep(0.012, 0.035, abs(fract(p.x.div(5).add(0.5)).sub(0.5)).mul(5)) as unknown as Float;
  const asphalt = mix(vec3(0.118, 0.12, 0.124), vec3(0.2, 0.196, 0.188), broad.mul(0.6).add(patch.mul(0.4))).mul(mix(float(0.72), float(1.3), stone)).mul(mix(float(0.6), float(1), crack)).mul(mix(float(0.62), float(1), joint));
  // Paint, worn through to the stones
  const dash = smoothstep(0.17, 0.155, x).mul(smoothstep(0.5, 0.496, abs(fract(p.z.div(9)).sub(0.5)).mul(2))), edge = smoothstep(0.17, 0.155, abs(x.sub(RUNWAY - 1)));
  const worn = smoothstep(0.32, 0.55, patch.mul(0.5).add(grain.mul(0.28)).add(stone.mul(0.22))) as unknown as Float, paint = max(dash, edge).mul(worn).mul(0.85) as unknown as Float;
  let road = mix(asphalt, vec3(0.62, 0.61, 0.57), paint);
  if (track) {
    // Worn yellow chevrons over the rises, visible from the chase camera.
    const band = abs(fract(p.z.add(x.mul(0.55)).div(1.7)).sub(0.5));
    const mark = smoothstep(0.12, 0.105, band).mul(smoothstep(0.025, 0.06, p.y)).mul(smoothstep(3.35, 3.3, x));
    road = mix(road, vec3(0.94, 0.53, 0.065), mark.mul(worn));
  }
  const verge = mix(vec3(0.3, 0.27, 0.22), vec3(0.42, 0.38, 0.31), grain).mul(mix(float(0.75), float(1.1), stone));
  const grass = mix(vec3(0.2, 0.2, 0.085), vec3(0.42, 0.37, 0.17), noise(0.3, 4).mul(0.6).add(grain.mul(0.4))).mul(mix(float(0.7), float(1.12), noise(7, 2)));
  const rag = noise(0.8, 5).sub(0.5).mul(1.6).add(grain.sub(0.5).mul(0.7));
  const off = smoothstep(RUNWAY - 0.15, RUNWAY + 0.15, x.add(rag.mul(0.25))) as unknown as Float, green = smoothstep(RUNWAY + 1, RUNWAY + 2.6, x.add(rag)) as unknown as Float;
  m.colorNode = mix(road, mix(verge, grass, green), off) as unknown as THREE.Node<'color'>;
  m.roughnessNode = mix(mix(float(0.93), float(0.7), smoothstep(0.62, 0.85, patch)), float(1), off);
  // The same rows as the collider, with two extra flat stretches to the horizon.
  const surface = new THREE.PlaneGeometry(reach * 2, reach * 2, 1, track ? track.profile.length + 1 : 1).rotateX(-Math.PI / 2);
  if (track) {
    const p = surface.getAttribute('position');
    for (let i = 0; i < track.profile.length; i++) for (let side = 0; side < 2; side++) {
      p.setXYZ(2 * (i + 1) + side, side ? reach : -reach, track.profile[i], track.first + i * track.step);
    }
    surface.computeVertexNormals();
  }
  const mesh = new THREE.Mesh(surface, m);
  mesh.receiveShadow = true;
  return mesh;
}

/** Wooded hills round the horizon: three rings, each farther and higher. */
export function hills(): THREE.Group {
  const group = new THREE.Group();
  [[340, 13, 0x4c5238], [470, 27, 0x55603f], [640, 52, 0x5d6b52]].forEach(([radius, height, colour], ring) => {
    const around = 1800, position: number[] = [], index: number[] = [];
    const wave = (a: number, k: number, s: number) => Math.sin(a * k + s) * 0.5 + 0.5;
    for (let i = 0; i <= around; i++) {
      const a = (i / around) * Math.PI * 2, s = ring * 2.3, x = Math.sin(a) * radius, z = Math.cos(a) * radius;
      // Long ridges, then the tops of trees
      const trees = 0.03 * wave(a, 97, s) + 0.022 * wave(a, 211, s * 5) + 0.016 * wave(a, 389, s * 7);
      const y = height * (0.3 + 0.34 * wave(a, 3, s) + 0.2 * wave(a, 7, s * 2) + 0.1 * wave(a, 17, s * 3) + 0.05 * wave(a, 41, s * 4) + trees);
      position.push(x, -2, z, x, y, z);
      if (i < around) { const k = i * 2; index.push(k, k + 1, k + 2, k + 1, k + 3, k + 2); }
    }
    const g = new THREE.BufferGeometry();
    g.setAttribute('position', new THREE.Float32BufferAttribute(position, 3));
    g.setIndex(index);
    g.computeVertexNormals();
    const m = new THREE.MeshStandardNodeMaterial({ color: colour, roughness: 1, side: THREE.DoubleSide });
    const mesh = new THREE.Mesh(g, m);
    mesh.frustumCulled = false;
    group.add(mesh);
  });
  return group;
}
