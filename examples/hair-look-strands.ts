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

import { abs, acesFilmicToneMapping, acos, attribute, clamp, cos, cross, dot, exp, float, floor, Fn, fract, hash, instanceIndex, max, mix, modelWorldMatrix, modelWorldMatrixInverse, cameraPosition, normalize, pow, select, sin, smoothstep, sqrt, storage, texture, texture3D, uint, uniform, varyingProperty, vec2, vec3, vec4 } from 'three/tsl';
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
  collide?(p: V, fallSide?: F): V;
  /** Skull centre above the neck joint in the gallery portrait, metres. */
  skullOffset?: number;
  neckRotation?: V4;
  dense?: boolean;
  tied?: boolean;
  waves?: boolean;
  cutLength?: number;
  /** Preserve authored guide paths when fibres share them with a bound mesh. */
  authoredSweep?: boolean;
  male?: boolean;
  scalpRadii?: Float32Array;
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
  terms(p: V, softHair = false): { direct: F; n: F; head: F } {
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
      if (!softHair) {
        const behind = max(ndc.z.sub(hairTex.sample(tap).r).mul(this.range).sub(0.0015), 0);
        const hairs = behind.mul(this.look.density);
        n = n.add(hairs.mul(w));
        direct = direct.add(pow(float(1).sub(this.look.coverage), hairs).mul(w));
      }
      head = head.add(select(ndc.z.sub(0.002).greaterThan(headTex.sample(tap).r), float(0), float(1)).mul(w));
    }
    if (softHair) {
      // Nine fixed taps two texels apart. The quadratic weights fade to
      // zero at a cell change, so crossing it does not jump to new depths.
      const grid = at.mul(0.5).add(0.5);
      const centre = floor(grid), blend = fract(grid);
      const trailing = float(1).sub(blend);
      const weights = [trailing.mul(trailing).mul(0.5), blend.mul(trailing).add(0.5), blend.mul(blend).mul(0.5)];
      for (const x of [0, 1, 2]) for (const y of [0, 1, 2]) {
        const w = weights[x].x.mul(weights[y].y);
        const tap = centre.add(vec2(x - 1, y - 1)).mul(2).add(0.5).div(MAP);
        const behind = max(ndc.z.sub(hairTex.sample(tap).r).mul(this.range).sub(0.0015), 0);
        const hairs = behind.mul(smoothstep(0, 0.006, behind)).mul(this.look.density);
        n = n.add(hairs.mul(w));
        direct = direct.add(pow(float(1).sub(this.look.coverage), hairs).mul(w));
      }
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
  const root = (c: number) => input.tied ? [rest[3*c*VERTS], rest[3*c*VERTS+1]-HEAD[1], -.1] : [rest[3 * c * VERTS] - HEAD[0], rest[3 * c * VERTS + 1] - HEAD[1], rest[3 * c * VERTS + 2] - HEAD[2]];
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
      // Neighbours on the scalp can belong to opposite locks, including at
      // the shoulder. Interpolating their tips draws a bridge across the neck.
      // Keep the root triangle, then follow the dominant guide on a split.
      let split = false;
      if (input.collide) {
        for (let m = 0; m < 3 && !split; m++) {
          const a = 3 * VERTS * tri[m], b = 3 * VERTS * tri[(m+1)%3];
          for (let v = 3; v < VERTS * 3; v += 3) {
            const dx = rest[a+v]-rest[b+v], dz = rest[a+v+2]-rest[b+v+2];
            if (dx*dx + dz*dz > .045*.045) { split = true; break; }
          }
        }
      }
      out.push(...tri, split ? 1 : 0);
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
    for (let c = 0; c < input.curves; c++) roots.set([rest[3 * c * VERTS], rest[3 * c * VERTS + 1], rest[3 * c * VERTS + 2], (input.scalpRadii?.[c] ?? 1) * (rest[3 * (c+1) * VERTS - 1] > .005 ? 1 : -1)], 4 * c);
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
    let tieOffset: V | undefined, scalp: V | undefined;
    let partSide: F | undefined, lock: F | undefined, fallSide: F | undefined;
    let layers: F | undefined;
    const crop = input.collide && input.cutLength === .12;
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
      clumpedW = (a: F) => {
        const pull = input.collide ? max(a, tri.w.mul(smoothstep(0, 0.09, t))) : a;
        return rootW.map((x, m) => mix(x, hub[m], pull));
      };
      // The root's offset onto the scalp, turned with the head (the scored draw()'s child offset)
      const rest = (m: number) => (g.roots.element(uint(corners[m])) as unknown as V4).xyz;
      const blend = rest(0).mul(b0).add(rest(1).mul(b1)).add(rest(2).mul(b2));
      const dir = normalize(blend.sub(vec3(...HEAD)));
      if (input.scalpRadii) {
        // The sign still selects the front/back fall. Its magnitude holds
        // the measured radius of each guide on this portrait.
        const radius = (m: number) => abs((g.roots.element(uint(corners[m])) as unknown as V4).w);
        scalp = dir.mul(radius(0).mul(b0).add(radius(1).mul(b1)).add(radius(2).mul(b2)));
      }
      if (input.collide && !input.tied && !input.authoredSweep) {
        if (VERTS === 32 || input.waves) {
          const fall = (m: number) => (g.roots.element(uint(corners[m])) as unknown as V4).w;
          fallSide = select(select(first,fall(0),select(second,fall(1),fall(2))).lessThan(0),float(-1),float(1));
        }
        const lead = select(first,rest(0),select(second,rest(1),rest(2))).sub(vec3(...HEAD)).div(R);
        const part = mix(dir,lead,tri.w);
        partSide = select(part.x.add(part.z.mul(.09)).lessThan(-.14), float(-1), float(1));
        lock = dir.x.mul(13).add(dir.z.mul(20));
        // Graduate the crop over each ear. Keep length at the nape and
        // leave a few longer temple wisps between the shorter sections.
        const variation = sin(lock.mul(1.7)).mul(.15).add(.75).add(r(12).mul(.1));
        const ear = smoothstep(.42,.88,abs(dir.x));
        const fringe = smoothstep(.36,.79,dir.z);
        layers = (crop ? ear.mul(.37).add(fringe.mul(.12)) : fringe.mul(.16)).mul(variation);
      }
      if (input.tied) tieOffset = blend.sub(vec3(...HEAD)).toVar();
      else offset = turn(input.headRot(), vec3(...HEAD).add(dir.mul(R)).sub(blend));
      depth = clamp(acos(dir.y).sub(THETA[0]).div(THETA[1] - THETA[0]), 0, 1);
    }
    const clumped = select(r(4).lessThan(look.clumpShare), profile(t, look.clump, look.clumpExp), float(0));
    const w = clumpedW(clumped);
    // Catmull–Rom through the blended layers, with the strand cut short by its length variation
    // Shorter inner layers soften the hem. Vary tips within each layer.
    const trim = input.collide ? mix(r(5), depth, float(0.35)) : r(5);
    const fraction = float(1).sub(trim.mul(look.lengthVar));
    const x = t.mul(layers ? fraction.sub(layers) : fraction).mul(SEGMENTS);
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
    // A loose wave for the styled gallery, measured along the actual cut length.
    const length = input.cutLength ?? .3;
    const omega = look.curlFreq.mul(input.collide ? Math.PI : 2 * Math.PI);
    const phase = lock && input.waves ? lock.mul(.46).add(r(7).mul(.35)) : r(7).mul(2 * Math.PI);
    const angle = phase.add(omega.mul(t).mul(length));
    const curl = nrm.mul(cos(angle)).add(bin.mul(sin(angle))).mul(radius);
    // Frizz: the noise field along a line through it a strand, centred
    const seed = vec3(r(8), r(9), t.mul(3).add(r(10)));
    const frizz = texture3D(noise, seed).xyz.sub(0.5).mul(2).mul(profile(t, look.frizz, look.frizzExp));
    let styled = centre.add(curl).add(frizz);
    if (tieOffset) {
      // Fan out from the elastic around the simulated centre lines. A short
      // arch near the tie keeps the bundle clear of the back of the skull.
      const high = tieOffset.y.greaterThan(0);
      const u = tieOffset.x.div(.015), v = tieOffset.y.sub(select(high,float(.055),float(-.044))).div(.015);
      const arch = t.mul(10).mul(exp(t.mul(-4.4)));
      const fan = smoothstep(.025,.43,t).mul(float(1).sub(t.mul(.29)));
      const ripple = sin(t.mul(12).add(u.mul(4)).add(v.mul(3)));
      const dx = u.mul(.028).add(ripple.mul(.008)).mul(fan);
      const dy = arch.mul(select(high,float(.052),float(.009))).add(v.mul(.013).mul(fan));
      const dz = select(high,float(-.063),float(-.033)).mul(arch)
        .add(fan.mul(v.mul(-.012).add(ripple.mul(.008))));
      // Rotate the bundle cross-section through the bend. Without this,
      // a vertical disc of roots collapses to a line where the tail turns.
      const turnOut = smoothstep(0,.125,t);
      const spread = v.mul(.023).mul(turnOut);
      styled = styled.add(turn(input.headRot(),vec3(dx,dy.sub(spread.mul(.29)),dz.sub(spread))));
    }
    if (partSide && lock) {
      // Render-time temple sweep: turn the fringe around the skull rather than
      // stretching it sideways. Keep the root, fall height and radial distance.
      const rot = input.headRot();
      const local = turn(vec4(rot.xyz.negate(), rot.w), styled.sub(input.headPos())).toVar();
      const radiusXZ = sqrt(local.x.mul(local.x).add(local.z.mul(local.z))).toVar();
      const side = partSide;
      // A lock can start across the part from its eventual temple. Keep
      // its signed angle until it has cleared the forehead.
      const azimuth = acos(clamp(local.z.div(max(radiusXZ, .00001)), -1, 1))
        .mul(select(local.x.mul(side).lessThan(0),float(-1),float(1)));
      const sweep = smoothstep(.023, .065, float(.077).sub(local.y)).mul(smoothstep(0, .09, t));
      const angleOut = azimuth.add(max(float(.98).sub(azimuth.mul(.64)), 0).mul(sweep));
      const wave = sin(lock.mul(.43).add(t.mul(input.waves ? 16 : 10))).mul(input.waves ? .012 : .005)
        .add(.003).mul(smoothstep(.06, .48, t));
      const radiusOut = radiusXZ.add(wave);
      const swept = vec3(sin(angleOut).mul(radiusOut).mul(side), local.y, cos(angleOut).mul(radiusOut));
      styled = input.headPos().add(turn(rot, mix(local, swept, smoothstep(.001, .032, local.z).mul(smoothstep(0, .1, t)).mul(smoothstep(-.23,-.14,local.y)))));
    }
    const position = (input.collide ? input.collide(styled,fallSide) : styled).toVar();
    const turned = normalize(tangent.add(nrm.mul(sin(angle).negate()).add(bin.mul(cos(angle))).mul(radius.mul(omega))));
    v.tangent.assign(turned);
    v.t.assign(t);
    v.depth.assign(depth);
    v.shade.assign(lock ? r(11).mul(.32).add(.74).add(sin(lock.mul(2.1)).mul(.13)) : r(11).mul(.25).add(.88));
    let final: V = position;
    if (partSide) {
      // Follow the narrower temples in head space, fading out down the lengths.
      const rot = input.headRot();
      const local = turn(vec4(rot.xyz.negate(), rot.w), position.sub(input.headPos())).toVar();
      const fit = smoothstep(-.099, .022, local.y).mul(smoothstep(.016,.088,abs(local.x)));
      // Keep the loose front locks outside the face and throat even when
      // a guide slips under the spherical skull. Fade off before the chest.
      const guard = smoothstep(.027,.062,float(.075).sub(local.y))
        .mul(smoothstep(-.235,-.15,local.y)).mul(smoothstep(-.056,.004,local.z)).mul(smoothstep(0,.085,t));
      const widthAtY = smoothstep(-.145,-.045,local.y).mul(.018).add(.059);
      const fitted = local.x.mul(float(1).sub(fit.mul(.154)));
      const temple = max(fitted.mul(partSide),widthAtY).mul(partSide);
      let lateral = mix(fitted,temple,guard);
      if (crop) {
        const tuck = smoothstep(.55,1,t).mul(smoothstep(.07,.103,abs(lateral)));
        lateral = lateral.mul(float(1).sub(tuck.mul(.12)));
      }
      if (fallSide && lock) {
        // Keep long front sections on the outside of the neckline. Keep
        // their movement in world space below the rotating jaw.
        const chest = smoothstep(.12,.235,input.headPos().y.sub(position.y)).mul(max(fallSide,0));
        const section = sin(lock.mul(.8)).mul(.016).add(.075);
        const worldX = position.x.sub(input.headPos().x);
        const width = max(worldX.mul(partSide),section).mul(partSide);
        final = position.add(vec3(width.sub(worldX).mul(chest),0,0));
        lateral = mix(lateral,local.x,chest);
      }
      if (input.waves && lock) {
        const phase = local.y.mul(48).add(lock.mul(.29));
        const fall = smoothstep(.0,.12,local.y.negate());
        const body = sin(phase).mul(.011).add(sin(phase.mul(.53)).mul(.005)).add(.007);
        lateral = lateral.add(body.mul(fall).mul(partSide));
      }
      final = final.add(turn(rot,vec3(lateral.sub(local.x),0,0)));
    }
    if (scalp) {
      const anchor = input.headPos().add(turn(input.headRot(),scalp));
      final = mix(anchor,final,smoothstep(0,.17,t));
    }
    if (ribbon) {
      const eye = modelWorldMatrixInverse.mul(vec4(cameraPosition, 1)).xyz;
      const side = normalize(cross(turned, eye.sub(final)).add(vec3(0, 1e-7, 0)));
      const across = attribute('hairSide', 'float');
      v.across.assign(across);
      const taper = mix(float(1), float(input.dense ? .68 : .33), t);
      const tip = input.collide ? taper.mul(float(1).sub(smoothstep(.82,1,t).mul(.72))) : taper;
      final = final.add(side.mul(across.mul(width!).mul(tip).mul(0.5)));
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
export function createHairLook(input: HairInput, source: StrandSource, look: LookUniforms, rig: LightRig, noise: THREE.Data3DTexture, face?: THREE.BufferGeometry): HairLook {
  const disposables: { dispose(): void }[] = [];
  const own = <T extends { dispose(): void }>(x: T) => { disposables.push(x); return x; };
  const gen = strandGenerator(input, source, look, noise);
  const v = gen.varyings;
  // ---- the hair material: shaded with the light's maps, or flat ----
  const hairColour = () => {
    const rootToTip = mix(float(1.5), float(0.85), pow(v.t, 0.6));
    // Reuse the stable lock and strand variation to shift fibre absorption.
    const absorption = input.collide ? rootToTip.add(clamp(v.shade.sub(1), -0.3, 0.3).mul(-0.18)) : rootToTip;
    const fibre = pow(look.hair.fibre, vec3(absorption));
    const light = rig.terms(v.world);
    const toEye = normalize(cameraPosition.sub(v.world));
    const tangent = normalize(v.tangent);
    const radiance = shadeHair(look.hair, { T: tangent, L: look.toLight, E: toEye, fibre, direct: light.direct, n: light.n });
    const occlusion = float(1).sub(v.depth.mul(0.45)).mul(mix(float(0.55), float(1), smoothstep(0, 0.2, v.t)));
    const ambient = look.sky.mul(fibre.mul(0.6).add(look.hair.Ab)).mul(occlusion).mul(mix(float(0.6), float(1), light.direct));
    let lit = radiance.mul(look.light).mul(light.head).add(ambient).mul(v.shade);
    if (input.collide) {
      const half = toEye.add(look.toLight);
      const halfLength = sqrt(dot(half, half));
      const alignment = abs(dot(tangent, half)).div(max(halfLength, 1e-4));
      const sheen = pow(max(float(1).sub(alignment), 0), 4).mul(smoothstep(0, 0.35, halfLength));
      const reflection = mix(fibre, vec3(1), 0.10).mul(sheen.mul(0.065)).mul(light.direct).mul(light.head);
      lit = lit.add(fibre.mul(0.035).add(reflection).mul(v.shade));
    }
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
  ribbonMaterial.opacityNode = input.dense
    ? float(1).sub(pow(abs(v.across),10).mul(.45)).mul(float(1).sub(smoothstep(.94,1,v.t)))
    : float(1).sub(pow(abs(v.across),4)).mul(float(1).sub(smoothstep(.85,1,v.t)));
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
  const headGeom = face ?? own(headGeometry());
  const q = input.headRot(), centre = input.headPos();
  const headNormal = varyingProperty('vec3', 'vHeadNormal') as unknown as V;
  const headWorld = varyingProperty('vec3', 'vHeadWorld') as unknown as V;
  const portrait = varyingProperty('vec3', 'vPortrait') as unknown as V;
  const headPosition = () => Fn(() => {
    const local = attribute('position','vec3');
    let rotation = q;
    // Recover the pivot from the solved head pose. Normalized quaternion
    // blending keeps each neck ring round while the collar stays anchored.
    const arm = vec3(0,input.skullOffset ?? 0,0);
    if (face) {
      portrait.assign(local);
      const flex = smoothstep(-.164,-.093,local.y);
      const jaw = smoothstep(.046,.077,local.z);
      const weight = max(flex,jaw);
      const skull = select(q.w.lessThan(0),q.negate(),q);
      const neutral = vec4(0,0,0,1);
      if (input.neckRotation) {
        const neck = input.neckRotation;
        const mid = select(neck.w.lessThan(0),neck.negate(),neck);
        const lower = mix(neutral,mid,smoothstep(-.158,-.098,local.y));
        rotation = normalize(mix(lower,skull,max(jaw,smoothstep(-.139,-.080,local.y))));
      } else rotation = normalize(mix(neutral,skull,weight));
    }
    const p = face ? centre.sub(turn(q,arm)).add(turn(rotation,local.add(arm))) : turn(q,local).add(centre);
    headNormal.assign(turn(rotation, attribute('normal', 'vec3')));
    headWorld.assign(modelWorldMatrix.mul(vec4(p, 1)).xyz);
    return p;
  })();
  const headMaterial = own(new THREE.MeshBasicNodeMaterial());
  headMaterial.positionNode = headPosition();
  {
    const n = normalize(headNormal), l = look.toLight, e = normalize(cameraPosition.sub(headWorld));
    const light = rig.terms(headWorld, Boolean(face));
    // Light through the hair: what arrives directly, plus the forward-scattered part (Zinke's T_f, as for a fibre)
    const through = vec3(light.direct).add(pow(look.hair.af, vec3(light.n)).mul(float(1).sub(light.direct)).mul(0.7 * 0.5));
    const ndl = dot(n, l);
    // Wrapped diffuse with a warm terminator (a cheap stand-in for light under the skin)
    const wrap = clamp(ndl.add(0.25).div(1.25), 0, 1);
    const red = vec3(1, 0.62, 0.5).mul(clamp(ndl.add(0.25), 0, 0.25).mul(4).oneMinus().mul(wrap));
    const diffuse = vec3(wrap).sub(red.mul(0.35));
    const h = normalize(l.add(e));
    const nh = max(dot(n,h),0);
    let spec = pow(nh, face ? 24 : 36).mul(face ? .009 : .05);
    const rim = pow(float(1).sub(max(dot(n, e), 0)), 4).mul(face ? .08 : .25);
    let skin: V = face ? attribute('color', 'vec3') : vec3(new THREE.Color(SKIN).r, new THREE.Color(SKIN).g, new THREE.Color(SKIN).b);
    if (face) {
      // Softly tapered brows in local space, unaffected by the moving light.
      const x = abs(portrait.x).mul(1000), y = portrait.y.mul(1000);
      const u = x.sub(35).div(23);
      const arch = float(input.male ? 12.7 : 14).sub(u.mul(u).mul(input.male ? 2.5 : 3.8)).sub(smoothstep(40,55,x).mul(4));
      const width = mix(float(input.male ? 4.8 : 3.8),float(1.1),smoothstep(27,54,x));
      const taper = smoothstep(11,20,x).mul(smoothstep(46,55,x).oneMinus());
      const brow = smoothstep(.18,1,abs(y.sub(arch)).div(width)).oneMinus().mul(taper).mul(smoothstep(.055,.074,portrait.z));
      skin = mix(skin,vec3(.068,.034,.021),brow.mul(.84));

      // Resolve the iris per fragment across the coarse eye rings. A small
      // inward offset gives both eyes a shared focus in front of the head.
      const eye = attribute('eyeMask','float');
      const dx = x.sub(30.55), dy = y.add(.18);
      const radius = sqrt(dx.mul(dx).add(dy.mul(dy)));
      const iris = mix(vec3(.16,.079,.034),vec3(.029,.016,.012),smoothstep(2.7,4.95,radius));
      const pupil = mix(vec3(.007,.004,.003),iris,smoothstep(2.0,2.4,radius));
      const sclera = vec3(.54,.47,.41).mul(smoothstep(0,4,y).mul(-.42).add(1));
      skin = mix(skin,mix(pupil,sclera,smoothstep(5.6,6.15,radius)),eye);
      spec = mix(spec,pow(nh,190).mul(.42),eye);
    }
    // The neck sits in broad, bounced light beneath the chin. Attenuate
    // both hard depth-map shadows together through the jaw transition.
    const direct = through.mul(light.head);
    const sun = look.light.mul(face ? mix(vec3(.43),direct,smoothstep(-.103,-.045,portrait.y)) : direct);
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
