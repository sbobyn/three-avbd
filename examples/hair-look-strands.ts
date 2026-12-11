// Render-time hair for the hair viewer (STE-3657): strands generated in the vertex shader from the simulated particles,
// a light-space hair depth map and head shadow map, the hair-mesh cage as a wireframe, and the sculpted head. Written
// for this page from the published papers (Yuksel et al. 2009 "Hair Meshes"; Yuksel and Youksell 2026; Wu and Yuksel
// 2016; Yuksel and Keyser 2008 "Deep Opacity Maps"; Zinke et al. 2008, via hair-look-shading.ts). Nothing is read back
// and nothing per strand is stored or updated on the CPU: a frame's CPU work is the same for 1,000 strands or 50,000.
//
// One strand is one instance of a 32-point template (lines, or camera-facing ribbons of two vertices a point). Its
// instance number is hashed into everything else:
// - arm B (a hair mesh's columns): a root drawn evenly by area over the scored scalp patch, which picks the face of the
//   column grid it falls in and (u, v) in it; each point is the bilinear blend of the face's four columns, as Yuksel et
//   al. 2009 generate strands inside a bundle. Nothing is stored for it.
// - arm A (guide strands): a triangle of neighbouring guides (made once from the scene's neighbour pairs) and random
//   barycentric weights, plus the root's offset onto the scalp turned with the head, as the scored draw() offsets a
//   child. One triangle list is stored (a few thousand entries), not per-strand weights.
// Along the strand, the blended columns are a Catmull–Rom curve through the VERTS layers (16 particle reads a point).
// Styling (each with a root-to-tip profile, amount · t^exponent): clumping (towards a clump centre in the face, or the
// strongest guide), curl (a helix about the strand), frizz (a 3D noise texture made at startup) and length variation.
// What it reads is a HairInput (2026-12-11): a World arm's particles in the body buffer and its head body
// (worldHairInput), or the per-strand kernel's own positions buffer and the head's pose as uniforms (arm S,
// hair-strand-arm.ts).
// 2026-12-11, the hair gallery page (examples/hair.ts): a HairInput may give its curves' vertex count (`verts`, default
// the scene's VERTS) and a push-out (`collide`) applied to every drawn point, so drawn strands stay out of the head and
// body where only the guides collide. The hair mesh's strand blend (arm B) moved to hair-look-mesh.ts (meshSource), so a
// page that draws guides only does not bundle it. Without `verts` and `collide` the generated shaders are unchanged.

import { abs, acesFilmicToneMapping, acos, attribute, clamp, cos, cross, dot, float, floor, Fn, fract, hash, instanceIndex, max, mix, modelWorldMatrix, modelWorldMatrixInverse, cameraPosition, normalize, pow, select, sin, smoothstep, sqrt, storage, texture, texture3D, uint, uniform, varyingProperty, vec2, vec3, vec4 } from 'three/tsl';
import * as THREE from 'three/webgpu';
import { B_POS, B_ROT, BODY_FLOATS } from '../src/lib/advanced.ts';
import type { World } from '../src/lib/index.ts';
import { type Built, HEAD, R, THETA, VERTS as DEFAULT_VERTS } from './hair-eval-scene.ts';
import { headGeometry, SKIN } from './hair-look-head.ts';
import { hairUniforms, shadeHair } from './hair-look-shading.ts';

type F = THREE.Node<'float'>;
type V = THREE.Node<'vec3'>;
type V4 = THREE.Node<'vec4'>;

/** Points along a drawn strand. */
export const STRAND_POINTS = 32;
/** The most strands one arm draws (the slider's top). */
export const MAX_STRANDS = 50000;
/** Strands the light's hair depth map is drawn with: ribbons SHADOW_WIDTH wide (a 1 mm texel then sees few gaps), at most this many. */
const SHADOW_STRANDS = 6000, SHADOW_WIDTH = 0.0024;
/** The shadow maps' size (texels a side) and the light box's half depth (m). */
const MAP = 1024, LIGHT_DEPTH = 1.5;

/** Every look setting the page's controls drive, as uniforms shared by every arm's materials. */
export function lookUniforms() {
  return {
    /** Ribbon width at the root (m); tips taper to a third. */
    width: uniform(0.00025),
    clump: uniform(0.75), clumpExp: uniform(0.6), clumpCells: uniform(3), clumpShare: uniform(0.85),
    curl: uniform(0.004), curlExp: uniform(1.4), curlFreq: uniform(18),
    frizz: uniform(0.0025), frizzExp: uniform(2.5),
    lengthVar: uniform(0.18),
    /** Hairs a metre along the light (the shadow density), and one hair's coverage. */
    density: uniform(900), coverage: uniform(0.3),
    /** Light: direction to the light (world), its colour and the sky's. */
    toLight: uniform(new THREE.Vector3(0.45, 0.75, -0.48).normalize()),
    light: uniform(new THREE.Vector3(3.2, 3.05, 2.85)),
    sky: uniform(new THREE.Vector3(0.32, 0.36, 0.42)),
    /** 1: shade the hair; 0: its flat colour, root to tip (to see what shading adds). */
    shaded: uniform(1),
    hair: hairUniforms(),
  };
}
export type LookUniforms = ReturnType<typeof lookUniforms>;

/**
 * What the render-time hair reads: the simulated curves' vertices and the head's pose, as nodes, and the rest layout the
 * guide triangles and the cage are made from.
 */
export interface HairInput {
  curves: number;
  /** Vertices a curve (default the scene's VERTS). */
  verts?: number;
  /** Every simulated vertex's rest position, 3 a vertex, curve by curve (`verts` a curve). */
  rest: Float32Array;
  /** Neighbouring curve pairs: arm A's and S's guide triangles, arm B's cage edges. */
  pairs: readonly (readonly [number, number])[];
  /** Simulated vertex `index` (curve × VERTS + layer). */
  point(index: F): V;
  headPos(): V;
  headRot(): V4;
  /** A drawn point moved out of whatever it must not be drawn inside (the gallery page: the head and body), or none. */
  collide?(p: V): V;
}

/** A World arm's input: its particles in the body buffer (their slots in one run), and the head body's pose. */
export function worldHairInput(built: Pick<Built, 'world' | 'set' | 'head' | 'curves' | 'pairs'>, verts = DEFAULT_VERTS): HairInput {
  const body = bodyBuffer(built.world);
  const n = built.curves * verts, base = built.set.slot(0);
  for (let i = 0; i < n; i++) if (built.set.slot(i) !== base + i) throw new Error('hair-look: the particles do not hold one run of slots');
  if (!(base + n - 1 < 2 ** 24)) throw new RangeError('hair-look: a particle slot does not fit a float exactly');
  const head = built.head.index;
  return { curves: built.curves, ...(verts !== DEFAULT_VERTS ? { verts } : {}), rest: built.set.initial.positions, pairs: built.pairs, point: (index) => body.pos(float(base).add(index)), headPos: () => body.pos(float(head)), headRot: () => body.rot(head) };
}

/** The body buffer as a storage node: a slot's position or rotation (the hair-eval page's bodyBuffer). */
function bodyBuffer(world: World) {
  if (!world.bodyAttribute) throw new Error('hair-look: the World has no body attribute (made without a renderer?)');
  const perBody = BODY_FLOATS / 4;
  const bodies = storage(world.bodyAttribute, 'vec4', world.solver.bodyCapacity * perBody).toReadOnly();
  return {
    pos: (slot: F): V => bodies.element(uint(slot).mul(perBody).add(B_POS / 4)).xyz,
    rot: (slot: number): V4 => bodies.element(uint(slot * perBody + B_ROT / 4)),
  };
}
/** A read-only storage buffer of vec4s. */
const vec4Buffer = (data: Float32Array) => storage(new THREE.StorageBufferAttribute(data, 4), 'vec4', data.length / 4).toReadOnly();
/** v turned by the unit quaternion q = (u, w): v + 2w(u × v) + 2u × (u × v). */
const turn = (q: V4, v: V): V => { const t = cross(q.xyz, v).mul(2); return v.add(t.mul(q.w)).add(cross(q.xyz, t)); };
/** Amount at fraction t of the way to the tip: amount · t^exponent. */
const profile = (t: F, amount: F, exponent: F): F => amount.mul(pow(max(t, 1e-4), exponent));

/** A tileable 32³ value-noise texture (RGB, smooth), from a fixed seed: the frizz field. */
function noiseTexture(): THREE.Data3DTexture {
  const n = 32, lattice = 8;
  let seed = 0x2545f491;
  const rand = () => { seed ^= seed << 13; seed ^= seed >>> 17; seed ^= seed << 5; return (seed >>> 0) / 2 ** 32; };
  const grid = Array.from({ length: 3 }, () => Float32Array.from({ length: lattice ** 3 }, rand));
  const data = new Uint8Array(n ** 3 * 4);
  const s = (t: number) => t * t * (3 - 2 * t);
  for (let z = 0; z < n; z++) for (let y = 0; y < n; y++) for (let x = 0; x < n; x++) {
    const p = [x, y, z].map((c) => (c * lattice) / n);
    const i0 = p.map(Math.floor), f = p.map((c, a) => s(c - i0[a]));
    for (let ch = 0; ch < 3; ch++) {
      let v = 0;
      for (let corner = 0; corner < 8; corner++) {
        const o = [corner & 1, (corner >> 1) & 1, (corner >> 2) & 1];
        const idx = o.map((d, a) => (i0[a] + d) % lattice);
        const w = o.reduce((acc, d, a) => acc * (d ? f[a] : 1 - f[a]), 1);
        v += w * grid[ch][(idx[2] * lattice + idx[1]) * lattice + idx[0]];
      }
      data[4 * ((z * n + y) * n + x) + ch] = Math.round(255 * v);
    }
    data[4 * ((z * n + y) * n + x) + 3] = 255;
  }
  const texture = new THREE.Data3DTexture(data, n, n, n);
  texture.format = THREE.RGBAFormat;
  texture.type = THREE.UnsignedByteType;
  texture.minFilter = texture.magFilter = THREE.LinearFilter;
  texture.wrapS = texture.wrapT = texture.wrapR = THREE.RepeatWrapping;
  texture.needsUpdate = true;
  return texture;
}

/**
 * The light: a directional light's orthographic camera, and the two maps it renders each frame, the hair's depth
 * (the first hair the light meets) and the head's. `terms(world position)` reads them for a fragment.
 */
export class LightRig {
  readonly camera = new THREE.OrthographicCamera(-1, 1, 1, -1, 0.05, 2 * LIGHT_DEPTH);
  readonly hairMap: THREE.RenderTarget;
  readonly headMap: THREE.RenderTarget;
  readonly matrix = uniform(new THREE.Matrix4());
  readonly range = uniform(2 * LIGHT_DEPTH - 0.05);
  private readonly look: LookUniforms;
  constructor(look: LookUniforms) {
    this.look = look;
    const target = () => {
      const depth = new THREE.DepthTexture(MAP, MAP, THREE.FloatType);
      depth.minFilter = depth.magFilter = THREE.NearestFilter;
      return new THREE.RenderTarget(MAP, MAP, { depthTexture: depth, depthBuffer: true });
    };
    this.hairMap = target();
    this.headMap = target();
  }
  /** Fit the light box around `centre` (world) with half-width `half` (m), and draw both maps (layers 1 and 2). */
  render(renderer: THREE.WebGPURenderer, scene: THREE.Scene, centre: THREE.Vector3, half: number) {
    const cam = this.camera;
    cam.left = -half; cam.right = half; cam.top = half; cam.bottom = -half;
    cam.position.copy(centre).addScaledVector(this.look.toLight.value, LIGHT_DEPTH);
    cam.lookAt(centre);
    cam.updateMatrixWorld();
    cam.updateProjectionMatrix();
    const background = scene.background;
    scene.background = null;
    const previous = renderer.getRenderTarget();
    for (const [map, layer] of [[this.hairMap, 1], [this.headMap, 2]] as const) {
      cam.layers.set(layer);
      renderer.setRenderTarget(map);
      renderer.render(scene, cam);
    }
    renderer.setRenderTarget(previous);
    scene.background = background;
    // After a render the projection is in the renderer's coordinate system (depth 0–1 for WebGPU)
    this.matrix.value.multiplyMatrices(cam.projectionMatrix, cam.matrixWorldInverse);
  }
  /**
   * The light at world position `p`: the direct fraction Ψ = (1 − coverage)^n through the hair in front of it (n hairs:
   * its depth behind the first hair × density), n itself, and 1 or 0 for the head's shadow, each filtered over 4 texels.
   */
  terms(p: V): { direct: F; n: F; head: F } {
    const clip = this.matrix.mul(vec4(p, 1));
    const ndc = clip.xyz.div(clip.w);
    const uv = vec2(ndc.x.mul(0.5).add(0.5), ndc.y.mul(-0.5).add(0.5));
    const at = uv.mul(MAP).sub(0.5);
    const cell = floor(at), f = fract(at);
    const hairTex = texture(this.hairMap.depthTexture!), headTex = texture(this.headMap.depthTexture!);
    let direct: F = float(0), n: F = float(0), head: F = float(0);
    for (const [dx, dy] of [[0, 0], [1, 0], [0, 1], [1, 1]] as const) {
      const w = (dx ? f.x : float(1).sub(f.x)).mul(dy ? f.y : float(1).sub(f.y));
      const tap = cell.add(vec2(dx + 0.5, dy + 0.5)).div(MAP);
      const behind = max(ndc.z.sub(hairTex.sample(tap).r).mul(this.range).sub(0.0015), 0);
      const hairs = behind.mul(this.look.density);
      n = n.add(hairs.mul(w));
      direct = direct.add(pow(float(1).sub(this.look.coverage), hairs).mul(w));
      head = head.add(select(ndc.z.sub(0.002).greaterThan(headTex.sample(tap).r), float(0), float(1)).mul(w));
    }
    // Outside the light box: unshadowed
    const inside = uv.x.greaterThan(0).and(uv.x.lessThan(1)).and(uv.y.greaterThan(0)).and(uv.y.lessThan(1));
    return { direct: select(inside, direct, float(1)), n: select(inside, n, float(0)), head: select(inside, head, float(1)) };
  }
  dispose() {
    this.hairMap.depthTexture?.dispose();
    this.headMap.depthTexture?.dispose();
    this.hairMap.dispose();
    this.headMap.dispose();
  }
}

/** A hair mesh's strand: the columns it blends at its root (as column numbers), their weights, clumped weights and its depth in the patch. */
export interface MeshStrand { corners: F[]; rootW: F[]; clumpedW: (a: F) => F[]; depth: F }
/**
 * Arm B's mesh (a column grid on the scored scalp patch; hair-look-mesh.ts's meshSource gives `blend`, which picks a
 * strand's face from its hashes `r`) or arm A's and S's guides, as the strand generator needs them.
 */
export type StrandSource = { kind: 'mesh'; grid: [number, number]; blend: (r: (k: number) => F, look: LookUniforms) => MeshStrand } | { kind: 'guides' };

/** Triangles of neighbouring guides from the scene's neighbour pairs: each guide's angular fan, kept where both ends are neighbours too. */
function guideTriangles(input: HairInput): Float32Array {
  const rest = input.rest, VERTS = input.verts ?? DEFAULT_VERTS;
  const near = new Map<number, Set<number>>();
  for (const [a, b] of input.pairs) {
    if (!near.has(a)) near.set(a, new Set());
    if (!near.has(b)) near.set(b, new Set());
    near.get(a)!.add(b); near.get(b)!.add(a);
  }
  const root = (c: number) => [rest[3 * c * VERTS] - HEAD[0], rest[3 * c * VERTS + 1] - HEAD[1], rest[3 * c * VERTS + 2] - HEAD[2]];
  const seen = new Set<string>();
  const out: number[] = [];
  for (const [g, list] of near) {
    const n = root(g), len = Math.hypot(n[0], n[1], n[2]);
    const nn = n.map((x) => x / len);
    // A tangent frame at g: e1 ⟂ n, e2 = n × e1
    const ref = Math.abs(nn[1]) < 0.9 ? [0, 1, 0] : [1, 0, 0];
    const d = ref[0] * nn[0] + ref[1] * nn[1] + ref[2] * nn[2];
    let e1 = ref.map((x, i) => x - d * nn[i]);
    const l1 = Math.hypot(e1[0], e1[1], e1[2]);
    e1 = e1.map((x) => x / l1);
    const e2 = [nn[1] * e1[2] - nn[2] * e1[1], nn[2] * e1[0] - nn[0] * e1[2], nn[0] * e1[1] - nn[1] * e1[0]];
    const fan = [...list].map((o) => { const p = root(o); const q = [p[0] - n[0], p[1] - n[1], p[2] - n[2]]; return [o, Math.atan2(q[0] * e2[0] + q[1] * e2[1] + q[2] * e2[2], q[0] * e1[0] + q[1] * e1[1] + q[2] * e1[2])]; }).sort((a, b) => a[1] - b[1]);
    for (let k = 0; k < fan.length; k++) {
      const [a, ta] = fan[k], [b, tb] = fan[(k + 1) % fan.length];
      const gap = (tb - ta + 2 * Math.PI) % (2 * Math.PI);
      if (gap > (150 * Math.PI) / 180 || !near.get(a)!.has(b)) continue;
      const tri = [g, a, b].sort((x, y) => x - y);
      const key = tri.join(',');
      if (seen.has(key)) continue;
      seen.add(key);
      out.push(...tri, 0);
    }
  }
  return new Float32Array(out);
}

/** What the strand vertex stage hands the fragment stage. */
interface StrandVaryings { tangent: V; local: V; world: V; t: F; depth: F; shade: F; across: F }

/**
 * The strand generator for one arm: `position(ribbon)` is a vertex node for the 32-point template (attributes hairT,
 * and hairSide for ribbons), writing the varyings the hair material reads.
 */
function strandGenerator(input: HairInput, source: StrandSource, look: LookUniforms, noise: THREE.Data3DTexture) {
  const VERTS = input.verts ?? DEFAULT_VERTS, SEGMENTS = VERTS - 1;
  if (!(input.curves * VERTS - 1 < 2 ** 24)) throw new RangeError('hair-look: a vertex index does not fit a float exactly');
  const point = (column: F, layer: F): V => input.point(column.mul(VERTS).add(layer));
  let triangles: { tris: ReturnType<typeof vec4Buffer>; roots: ReturnType<typeof vec4Buffer>; count: number } | null = null;
  if (source.kind === 'guides') {
    const tris = guideTriangles(input);
    const rest = input.rest;
    const roots = new Float32Array(4 * input.curves);
    for (let c = 0; c < input.curves; c++) roots.set([rest[3 * c * VERTS], rest[3 * c * VERTS + 1], rest[3 * c * VERTS + 2], 0], 4 * c);
    triangles = {
      tris: vec4Buffer(tris),
      roots: vec4Buffer(roots),
      count: tris.length / 4,
    };
  }
  const v: StrandVaryings = {
    tangent: varyingProperty('vec3', 'vHairTangent') as unknown as V,
    local: varyingProperty('vec3', 'vHairLocal') as unknown as V,
    world: varyingProperty('vec3', 'vHairWorld') as unknown as V,
    t: varyingProperty('float', 'vHairT') as unknown as F,
    depth: varyingProperty('float', 'vHairDepth') as unknown as F,
    shade: varyingProperty('float', 'vHairShade') as unknown as F,
    across: varyingProperty('float', 'vHairAcross') as unknown as F,
  };
  const position = (ribbon: boolean, width: F | null) => Fn(() => {
    const id = instanceIndex;
    const r = (k: number): F => hash(id.mul(16).add(k));
    const t = attribute('hairT', 'float');
    // Corners (as column numbers) and their weights at the root, then clumped along the strand
    let corners: F[], rootW: F[], clumpedW: (a: F) => F[], depth: F;
    let offset: V = vec3(0, 0, 0);
    if (source.kind === 'mesh') {
      ({ corners, rootW, clumpedW, depth } = source.blend(r, look));
    } else {
      const g = triangles!;
      const tri = g.tris.element(uint(floor(r(1).mul(g.count)).min(g.count - 1))) as unknown as V4;
      corners = [tri.x, tri.y, tri.z];
      const s = sqrt(r(2)), b0 = float(1).sub(s), b1 = s.mul(float(1).sub(r(3))), b2 = s.mul(r(3));
      rootW = [b0, b1, b2];
      // Clumps gather on the triangle's strongest guide
      const first = b0.greaterThanEqual(b1).and(b0.greaterThanEqual(b2)), second = b1.greaterThanEqual(b2);
      const hub = [select(first, float(1), float(0)), select(first, float(0), select(second, float(1), float(0))), select(first.or(second), float(0), float(1))];
      clumpedW = (a: F) => rootW.map((x, m) => mix(x, hub[m], a));
      // The root's offset onto the scalp, turned with the head (the scored draw()'s child offset)
      const rest = (m: number) => (g.roots.element(uint(corners[m])) as unknown as V4).xyz;
      const blend = rest(0).mul(b0).add(rest(1).mul(b1)).add(rest(2).mul(b2));
      const dir = normalize(blend.sub(vec3(...HEAD)));
      offset = turn(input.headRot(), vec3(...HEAD).add(dir.mul(R)).sub(blend));
      depth = clamp(acos(dir.y).sub(THETA[0]).div(THETA[1] - THETA[0]), 0, 1);
    }
    const clumped = select(r(4).lessThan(look.clumpShare), profile(t, look.clump, look.clumpExp), float(0));
    const w = clumpedW(clumped);
    // Catmull–Rom through the blended layers, with the strand cut short by its length variation
    const x = t.mul(float(1).sub(r(5).mul(look.lengthVar))).mul(SEGMENTS);
    const k = clamp(floor(x), 0, SEGMENTS - 1), f = x.sub(k);
    const layer = (dk: number): V => {
      const at = clamp(k.add(dk), 0, SEGMENTS);
      let p: V = point(corners[0], at).mul(w[0]);
      for (let m = 1; m < corners.length; m++) p = p.add(point(corners[m], at).mul(w[m]));
      return p.toVar();
    };
    const p0 = layer(-1), p1 = layer(0), p2 = layer(1), p3 = layer(2);
    const a1 = p2.sub(p0), a2 = p0.mul(2).sub(p1.mul(5)).add(p2.mul(4)).sub(p3), a3 = p1.mul(3).sub(p0).sub(p2.mul(3)).add(p3);
    const centre = p1.mul(2).add(a1.mul(f)).add(a2.mul(f.mul(f))).add(a3.mul(f.mul(f).mul(f))).mul(0.5).add(offset).toVar();
    const tangent = normalize(a1.add(a2.mul(f.mul(2))).add(a3.mul(f.mul(f).mul(3))).add(vec3(0, -1e-6, 0))).toVar();
    // A frame about the strand: N towards the outside of the head, B = T × N
    const out = normalize(centre.sub(input.headPos()));
    const nrm = normalize(out.sub(tangent.mul(dot(out, tangent))).add(vec3(1e-6, 0, 0)));
    const bin = cross(tangent, nrm);
    // Curl: a helix of radius curl · profile, at curlFreq turns a metre (about 0.3 m a strand), its phase per strand
    const radius = profile(t, look.curl, look.curlExp).mul(r(6).mul(0.8).add(0.6));
    const omega = look.curlFreq.mul(2 * Math.PI);
    const angle = r(7).mul(2 * Math.PI).add(omega.mul(t).mul(0.3));
    const curl = nrm.mul(cos(angle)).add(bin.mul(sin(angle))).mul(radius);
    // Frizz: the noise field along a line through it a strand, centred
    const seed = vec3(r(8), r(9), t.mul(3).add(r(10)));
    const frizz = texture3D(noise, seed).xyz.sub(0.5).mul(2).mul(profile(t, look.frizz, look.frizzExp));
    const position = (input.collide ? input.collide(centre.add(curl).add(frizz)) : centre.add(curl).add(frizz)).toVar();
    const turned = normalize(tangent.add(nrm.mul(sin(angle).negate()).add(bin.mul(cos(angle))).mul(radius.mul(omega))));
    v.tangent.assign(turned);
    v.t.assign(t);
    v.depth.assign(depth);
    v.shade.assign(r(11).mul(0.25).add(0.88));
    let final: V = position;
    if (ribbon) {
      const eye = modelWorldMatrixInverse.mul(vec4(cameraPosition, 1)).xyz;
      const side = normalize(cross(turned, eye.sub(position)).add(vec3(0, 1e-7, 0)));
      const across = attribute('hairSide', 'float');
      v.across.assign(across);
      final = position.add(side.mul(across.mul(width!).mul(mix(float(1), float(0.33), t)).mul(0.5)));
    }
    v.local.assign(final);
    v.world.assign(modelWorldMatrix.mul(vec4(final, 1)).xyz);
    return final;
  })();
  return { position, varyings: v };
}

/** The 32-point template: lines (point pairs) or ribbons (two vertices a point, two triangles a segment). */
function template(ribbon: boolean): THREE.InstancedBufferGeometry {
  const per = ribbon ? 2 : 1, count = STRAND_POINTS * per;
  const geometry = new THREE.InstancedBufferGeometry();
  const t = new Float32Array(count), side = new Float32Array(count);
  for (let k = 0; k < STRAND_POINTS; k++) for (let s = 0; s < per; s++) { t[k * per + s] = k / (STRAND_POINTS - 1); side[k * per + s] = ribbon ? 2 * s - 1 : 0; }
  const index: number[] = [];
  for (let k = 0; k + 1 < STRAND_POINTS; k++) {
    if (ribbon) { const a = 2 * k; index.push(a, a + 1, a + 2, a + 1, a + 3, a + 2); }
    else index.push(k, k + 1);
  }
  geometry.setAttribute('position', new THREE.Float32BufferAttribute(new Float32Array(3 * count), 3));
  geometry.setAttribute('hairT', new THREE.Float32BufferAttribute(t, 1));
  geometry.setAttribute('hairSide', new THREE.Float32BufferAttribute(side, 1));
  geometry.setIndex(index);
  geometry.instanceCount = 0;
  return geometry;
}

/** One arm's hair, cage and head; `objects` go in the arm's group. */
export interface HairLook {
  readonly objects: THREE.Object3D[];
  /** Draw `count` strands as lines or ribbons (or neither: count 0). */
  setStrands(count: number, ribbons: boolean): void;
  setCage(on: boolean): void;
  setHead(on: boolean): void;
  dispose(): void;
}

/** The hair look for one arm (`source` says how its strands are made), drawn with `look` and lit by `rig`. */
export function createHairLook(input: HairInput, source: StrandSource, look: LookUniforms, rig: LightRig, noise: THREE.Data3DTexture): HairLook {
  const disposables: { dispose(): void }[] = [];
  const own = <T extends { dispose(): void }>(x: T) => { disposables.push(x); return x; };
  const gen = strandGenerator(input, source, look, noise);
  const v = gen.varyings;
  // ---- the hair material: shaded with the light's maps, or flat ----
  const hairColour = () => {
    const fibre = pow(look.hair.fibre, vec3(mix(float(1.5), float(0.85), pow(v.t, 0.6))));
    const light = rig.terms(v.world);
    const toEye = normalize(cameraPosition.sub(v.world));
    const radiance = shadeHair(look.hair, { T: normalize(v.tangent), L: look.toLight, E: toEye, fibre, direct: light.direct, n: light.n });
    const occlusion = float(1).sub(v.depth.mul(0.45)).mul(mix(float(0.55), float(1), smoothstep(0, 0.2, v.t)));
    const ambient = look.sky.mul(fibre.mul(0.6).add(look.hair.Ab)).mul(occlusion).mul(mix(float(0.6), float(1), light.direct));
    const lit = radiance.mul(look.light).mul(light.head).add(ambient).mul(v.shade);
    const flat = mix(vec3(0.05, 0.035, 0.025), vec3(0.55, 0.42, 0.28), v.t).mul(v.shade);
    return acesFilmicToneMapping(mix(flat, lit, look.shaded), float(1)) as unknown as V;
  };
  const lineMaterial = own(new THREE.LineBasicNodeMaterial());
  lineMaterial.positionNode = gen.position(false, null);
  lineMaterial.colorNode = hairColour();
  const ribbonMaterial = own(new THREE.MeshBasicNodeMaterial({ side: THREE.DoubleSide }));
  ribbonMaterial.positionNode = gen.position(true, look.width);
  ribbonMaterial.colorNode = hairColour();
  // Soft edges across the ribbon and a fading tip, resolved by alpha to coverage under MSAA
  ribbonMaterial.opacityNode = float(1).sub(pow(abs(v.across), 4)).mul(float(1).sub(smoothstep(0.85, 1, v.t)));
  ribbonMaterial.alphaToCoverage = true;
  const lineGeometry = own(template(false)), ribbonGeometry = own(template(true));
  const lines = new THREE.LineSegments(lineGeometry, lineMaterial);
  const ribbons = new THREE.Mesh(ribbonGeometry, ribbonMaterial);
  // ---- the light's hair depth: ribbons a texel or so wide, fewer strands, layer 1 only ----
  const casterGeometry = own(template(true));
  const casterMaterial = own(new THREE.MeshBasicNodeMaterial({ side: THREE.DoubleSide, colorWrite: false }));
  casterMaterial.positionNode = gen.position(true, float(SHADOW_WIDTH));
  const caster = new THREE.Mesh(casterGeometry, casterMaterial);
  caster.layers.set(1);
  // ---- the cage: every column's edges and each layer's edges between neighbouring columns (B); the guides (A) ----
  const cageGeometry = own(new THREE.BufferGeometry());
  {
    const VERTS = input.verts ?? DEFAULT_VERTS, SEGMENTS = VERTS - 1;
    const n = input.curves * VERTS;
    const vertex = new Float32Array(n);
    for (let i = 0; i < n; i++) vertex[i] = i;
    const index: number[] = [];
    for (let c = 0; c < input.curves; c++) for (let k = 0; k < SEGMENTS; k++) index.push(c * VERTS + k, c * VERTS + k + 1);
    if (source.kind === 'mesh') for (const [a, b] of input.pairs) for (let k = 0; k < VERTS; k++) index.push(a * VERTS + k, b * VERTS + k);
    cageGeometry.setAttribute('position', new THREE.Float32BufferAttribute(new Float32Array(3 * n), 3));
    cageGeometry.setAttribute('hairVertex', new THREE.Float32BufferAttribute(vertex, 1));
    cageGeometry.setIndex(index);
  }
  const cageMaterial = own(new THREE.LineBasicNodeMaterial({ transparent: true, opacity: 0.85, depthWrite: false }));
  cageMaterial.positionNode = input.point(attribute('hairVertex', 'float'));
  cageMaterial.colorNode = vec3(0.15, 0.95, 1.0);
  const cage = new THREE.LineSegments(cageGeometry, cageMaterial);
  cage.renderOrder = 2;
  // ---- the head: the sculpted mesh on the sphere body's pose, shaded with the same light; and its caster ----
  const headGeom = own(headGeometry());
  const q = input.headRot(), centre = input.headPos();
  const headNormal = varyingProperty('vec3', 'vHeadNormal') as unknown as V;
  const headWorld = varyingProperty('vec3', 'vHeadWorld') as unknown as V;
  const headPosition = () => Fn(() => {
    const p = turn(q, attribute('position', 'vec3')).add(centre);
    headNormal.assign(turn(q, attribute('normal', 'vec3')));
    headWorld.assign(modelWorldMatrix.mul(vec4(p, 1)).xyz);
    return p;
  })();
  const headMaterial = own(new THREE.MeshBasicNodeMaterial());
  headMaterial.positionNode = headPosition();
  {
    const n = normalize(headNormal), l = look.toLight, e = normalize(cameraPosition.sub(headWorld));
    const light = rig.terms(headWorld);
    // Light through the hair: what arrives directly, plus the forward-scattered part (Zinke's T_f, as for a fibre)
    const through = vec3(light.direct).add(pow(look.hair.af, vec3(light.n)).mul(float(1).sub(light.direct)).mul(0.7 * 0.5));
    const ndl = dot(n, l);
    // Wrapped diffuse with a warm terminator (a cheap stand-in for light under the skin)
    const wrap = clamp(ndl.add(0.25).div(1.25), 0, 1);
    const red = vec3(1, 0.62, 0.5).mul(clamp(ndl.add(0.25), 0, 0.25).mul(4).oneMinus().mul(wrap));
    const diffuse = vec3(wrap).sub(red.mul(0.35));
    const h = normalize(l.add(e));
    const spec = pow(max(dot(n, h), 0), 36).mul(0.05);
    const rim = pow(float(1).sub(max(dot(n, e), 0)), 4).mul(0.25);
    const skin = vec3(new THREE.Color(SKIN).r, new THREE.Color(SKIN).g, new THREE.Color(SKIN).b);
    const sun = look.light.mul(through).mul(light.head);
    headMaterial.colorNode = acesFilmicToneMapping(skin.mul(diffuse.mul(sun).mul(0.32).add(look.sky.mul(n.y.mul(0.35).add(0.75)))).add(sun.mul(spec)).add(look.sky.mul(rim).mul(skin)), float(1)) as unknown as V;
  }
  const head = new THREE.Mesh(headGeom, headMaterial);
  const headCasterMaterial = own(new THREE.MeshBasicNodeMaterial({ colorWrite: false }));
  headCasterMaterial.positionNode = headPosition();
  const headCaster = new THREE.Mesh(headGeom, headCasterMaterial);
  headCaster.layers.set(2);
  for (const o of [lines, ribbons, caster, cage, head, headCaster]) o.frustumCulled = false;
  return {
    objects: [lines, ribbons, caster, cage, head, headCaster],
    setStrands(count, useRibbons) {
      const n = Math.max(0, Math.min(MAX_STRANDS, Math.round(count)));
      lineGeometry.instanceCount = useRibbons ? 0 : n;
      ribbonGeometry.instanceCount = useRibbons ? n : 0;
      lines.visible = !useRibbons && n > 0;
      ribbons.visible = useRibbons && n > 0;
      casterGeometry.instanceCount = Math.min(n, SHADOW_STRANDS);
      caster.visible = n > 0;
    },
    setCage(on) { cage.visible = on; },
    setHead(on) { head.visible = on; headCaster.visible = on; },
    dispose() { for (const d of disposables) d.dispose(); },
  };
}

/** What the page shares between arms: the look uniforms, the light rig and the noise texture. */
export function createLookShared() {
  const look = lookUniforms();
  look.hair.load('brown');
  const rig = new LightRig(look);
  const noise = noiseTexture();
  return { look, rig, noise, dispose() { rig.dispose(); noise.dispose(); } };
}
export type LookShared = ReturnType<typeof createLookShared>;

/**
 * Vertices a frame for `strands` strands: drawn (lines or ribbons) and in the light's depth pass, and the particle
 * reads each makes (four layers of the face's four columns, or of the triangle's three guides).
 */
export function vertexBudget(strands: number, ribbons: boolean, source: StrandSource['kind'] = 'mesh') {
  return { drawn: strands * STRAND_POINTS * (ribbons ? 2 : 1), shadow: Math.min(strands, SHADOW_STRANDS) * STRAND_POINTS * 2, readsPerVertex: source === 'mesh' ? 16 : 12 };
}
