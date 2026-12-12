// The fashion runway's scene (STE-3785), apart from its drawing so the GPU test and the check script run
// the same scene through World (tests-gpu/fashion-runway.gpu.test.ts, scripts/fashion-runway.ts). One
// mannequin walks a loop round a catwalk in one outfit at a time. Every asset is made here, in code: the
// skeleton is the cape crowd's (examples/cape-crowd-scene.ts: a 14-bone Three.js skeleton and its walk
// cycle), with the shoulders set wider and the arms turned a little out, and its own capsule and sphere
// proxies (bindSkeleton). Each outfit is one cloth (World.addCloth) of procedural panels built on the
// mannequin's rest pose: lofted tubes and sheets, pinned through skin weights at the collar, shoulders or
// waist, some rings held softly to the skin. Accessories use the same solver: a purse (a rigid box) on a
// particle strap pinned at the shoulder, a bead necklace pinned at the nape, and earrings (rigid drops on
// short particle chains pinned to the head). Version 1 is single-layer: one garment against the body
// (layered garments need cloth-on-cloth contact between garments, a known gap). Hair is not built; the
// accessory list is where it would go. Public API only.

import { clearPattern, posedCapsules } from './posed-capsules.ts';
import { alignStudio, type StudioContact } from './studio-contact.ts';
import * as THREE from 'three/webgpu';
import type { Body, Cloth, ParticleSet, ProxySpec, SkeletonBinding, Vec3, World } from 'three-avbd';
import { BONES, type BoneName, contactDistanceFor, type Gait, gaitAt, makeSkeleton, poseSkeleton, START, started } from './cape-crowd-scene.ts';

export { BONES, gaitAt };

/**
 * Two steps a 60 Hz frame and ten rigid iterations, as the garment crowd (docs/CLOTH_DESIGN.md §7 row 3), with
 * twenty for the cloth (World particleIterations; CLOTH_DESIGN §3.5 asks 20 for metre-long pieces): at ten the
 * skirt stretched 4.9% past rest against its 3% limit, at twenty 3.8%. The particle contact margin is a tenth
 * of the particle radius (World particleMarginFraction): with the default 1 cm margin, 5 mm particles rest
 * half inside the body.
 */
export const WORLD = { dt: 1 / 120, iterations: 10, particleIterations: 20, particleMarginFraction: 0.1 } as const;

/** The catwalk: a loop of two straights `straight` m long joined by half circles of `radius` m, on a platform. */
export const RUNWAY = { straight: 6, radius: 0.6, width: 2.4, length: 9, height: 0.4 } as const;

/**
 * Walk speeds: the cape crowd's walk-to-run blend (gaitAt: 0 walk, 1 run), from a stroll to a brisk walk.
 * The page's slider runs between `min` and `max`; the World's speculative contact distance is sized for `max`.
 */
export const PACE = { min: -0.4, max: 0.4, start: 0 } as const;

// ---------------------------------------------------------------------------------------------------------
// The mannequin

const bone = (name: BoneName) => BONES.indexOf(name);
/** The shoulder and upper-arm bones' sideways offsets (m): wider than the cape crowd's (0.06 and 0.16), so sleeves and bodices fit between arm and chest. */
export const SHOULDER = { shoulder: 0.08, arm: 0.21 } as const;
/** Extra outward turn of the upper arms (rad, about the bone's z), on top of the walk cycle's 0.07. */
export const ARM_OUT = 0.1;

/** The mannequin's collision proxies, in their bones' frames (m). Drawn as the figure. */
export const PROXIES: readonly ProxySpec[] = [
  { bone: 'hips', capsule: { from: [-0.08, 0, 0], to: [0.08, 0, 0], radius: 0.12 } },
  { bone: 'spine', capsule: { from: [0, 0, 0], to: [0, 0.12, 0], radius: 0.115 } },          // waist
  { bone: 'spine', capsule: { from: [-0.06, 0.27, 0], to: [0.06, 0.27, 0], radius: 0.13 } },  // chest
  { bone: 'spine', capsule: { from: [-0.12, 0.36, 0], to: [0.12, 0.36, 0], radius: 0.065 } }, // shoulders
  { bone: 'neck', capsule: { from: [0, -0.02, 0], to: [0, 0.1, 0], radius: 0.055 } },
  { bone: 'head', sphere: { center: [0, 0.1, 0], radius: 0.11 } },
  { bone: 'armL', capsule: { from: [0, -0.02, 0], to: [0, -0.27, 0], radius: 0.05 } },
  { bone: 'forearmL', capsule: { from: [0, -0.02, 0], to: [0, -0.26, 0], radius: 0.045 } },
  { bone: 'armR', capsule: { from: [0, -0.02, 0], to: [0, -0.27, 0], radius: 0.05 } },
  { bone: 'forearmR', capsule: { from: [0, -0.02, 0], to: [0, -0.26, 0], radius: 0.045 } },
  { bone: 'thighL', capsule: { from: [0, -0.03, 0], to: [0, -0.4, 0], radius: 0.075 } },
  { bone: 'shinL', capsule: { from: [0, -0.03, 0], to: [0, -0.38, 0], radius: 0.055 } },
  { bone: 'thighR', capsule: { from: [0, -0.03, 0], to: [0, -0.4, 0], radius: 0.075 } },
  { bone: 'shinR', capsule: { from: [0, -0.03, 0], to: [0, -0.38, 0], radius: 0.055 } },
];
export const PROXY_FRICTION = 0.5;

/** The cape crowd's skeleton with wider shoulders (SHOULDER), standing in the rest pose at the origin facing +z. */
export function makeMannequin(fit?: StudioContact): { root: THREE.Object3D; bones: THREE.Bone[]; skeleton: THREE.Skeleton } {
  const made = makeSkeleton();
  const b = made.bones;
  b[bone('shoulderL')].position.x = SHOULDER.shoulder;
  b[bone('armL')].position.x = SHOULDER.arm;
  b[bone('shoulderR')].position.x = -SHOULDER.shoulder;
  b[bone('armR')].position.x = -SHOULDER.arm;
  if (fit) alignStudio(b,fit);
  made.root.updateMatrixWorld(true);
  made.skeleton.calculateInverses();
  return made;
}

/** Where the loop is `d` m along it (from the start of the near straight): x, z and heading (rad about y, 0 facing +z). */
export function loopAt(d: number): { x: number; z: number; yaw: number } {
  const { straight: s, radius: r } = RUNWAY;
  const half = Math.PI * r;
  const total = 2 * s + 2 * half;
  let u = ((d % total) + total) % total;
  if (u < s) return { x: -r, z: -s / 2 + u, yaw: 0 };
  u -= s;
  if (u < half) {
    const a = u / r;
    return { x: -r * Math.cos(a), z: s / 2 + r * Math.sin(a), yaw: a };
  }
  u -= half;
  if (u < s) return { x: r, z: s / 2 - u, yaw: Math.PI };
  const a = (u - s) / r;
  return { x: r * Math.cos(a), z: -s / 2 - r * Math.sin(a), yaw: Math.PI + a };
}
export const LOOP_LENGTH = 2 * RUNWAY.straight + 2 * Math.PI * RUNWAY.radius;

/** The walker's state: time since the start (s), distance along the loop (m), gait phase (rad). */
export interface Walker { time: number; distance: number; phase: number }
export const walkerStart = (): Walker => ({ time: 0, distance: 0, phase: 0 });

/**
 * Advance the walker by `dt` s at `gait`: from standing, the stride's amplitude, cadence and speed rise
 * together over START (the crowds' start), so the garments, built on the rest pose, are not struck by
 * limbs in mid-stride at the first step. The gait may change between calls (the speed slider): distance
 * and phase are integrated, so nothing jumps.
 */
export function advanceWalker(w: Walker, gait: Gait, dt: number): void {
  // d(walked)/dt is the stride's amount (started()): integrate over the step's midpoint
  const amount = started(w.time + dt / 2, START).amount;
  w.distance += gait.speed * amount * dt;
  w.phase += 2 * Math.PI * gait.stride * amount * dt;
  w.time += dt;
}

const Y = new THREE.Vector3(0, 1, 0);
const Z = new THREE.Vector3(0, 0, 1);
const turnOut = new THREE.Quaternion();
/** Pose the mannequin at the walker's state: the cape crowd's walk cycle, arms turned out by ARM_OUT, placed on the loop. */
export function poseMannequin(root: THREE.Object3D, bones: readonly THREE.Bone[], gait: Gait, w: Walker, fit?: StudioContact): void {
  // poseSkeleton at a time within the start (or its end) gives the stride's amount; the path's phase is
  // chosen so the gait phase it computes is the walker's
  const t = Math.min(w.time, START);
  const { walked } = started(t, START);
  poseSkeleton(root, bones, { radius: 1, angle: 0, direction: 1, phase: w.phase - 2 * Math.PI * gait.stride * walked }, gait, t, START);
  // Clearance comes from the upper-arm angle, never a widened clavicle.
  const out = fit ? ARM_OUT + .03 : ARM_OUT;
  bones[bone('armL')].quaternion.multiply(turnOut.setFromAxisAngle(Z, out));
  bones[bone('armR')].quaternion.multiply(turnOut.setFromAxisAngle(Z, -out));
  const at = loopAt(w.distance);
  root.position.set(at.x, RUNWAY.height, at.z);
  root.quaternion.setFromAxisAngle(Y, at.yaw);
  root.updateMatrixWorld(true);
}

// ---------------------------------------------------------------------------------------------------------
// Fabrics and methods

/**
 * Fabric presets: areal density (kg/m²), edge stretch stiffness (N/m) with a strain limit, quadratic bending
 * (N·m), Rayleigh damping (s), friction, aerodynamic drag factor and particle radius (m). Hand-tuned to
 * look and behave in rank order (silk lightest and floppiest, denim heaviest and stiffest), not measured
 * from real cloth.
 */
export interface Fabric { label: string; density: number; stretch: number; strainLimit: number; bending: number; damping: number; friction: number; drag: number; color: number }
export const FABRICS = {
  linen: { label: 'Linen', density:.13, stretch:12000, strainLimit:.025, bending:1.5e-5, damping:.0003, friction:.43, drag:1.15, color:0x9f8e75 },
  silk: { label: 'Silk', density: 0.08, stretch: 5e3, strainLimit: 0.03, bending: 2e-6, damping: 0, friction: 0.2, drag: 1.2, color: 0x962243 },
  cotton: { label: 'Cotton', density: 0.15, stretch: 1e4, strainLimit: 0.02, bending: 2e-5, damping: 0, friction: 0.5, drag: 1, color: 0xe8e2d0 },
  denim: { label: 'Denim', density: 0.4, stretch: 2e4, strainLimit: 0.015, bending: 2e-4, damping: 0.001, friction: 0.6, drag: 0.9, color: 0x35507a },
  wool: { label: 'Wool', density: 0.3, stretch: 1e4, strainLimit: 0.025, bending: 8e-5, damping: 0.001, friction: 0.7, drag: 1, color: 0x7a5a44 },
} as const satisfies Record<string, Fabric>;
export type FabricName = keyof typeof FABRICS;

/** Every particle's radius (m), garments and chains: small beside the 3 cm spacing, so panels fit close to the body. */
export const THICKNESS = 0.005;

/**
 * Cloth-against-cloth contact (the page's Method): none; vertex spheres (addCloth selfCollision, setSelfCollision on
 * the chains); or vertex–triangle and edge–edge rows (addCloth selfContact 'triangles', setSelfContact on the chains).
 * The garment, strap and necklace all take the same one, so a strap lies on a shirt rather than through it.
 */
export const METHODS = { off: 'Off', vertex: 'Vertex spheres', triangles: 'Triangles' } as const;
export type Method = keyof typeof METHODS;
/** The pair thickness of 'triangles' (m, per set: half each). */
export const SELF_THICKNESS = 2 * THICKNESS;

// ---------------------------------------------------------------------------------------------------------
// Garments: procedural panels on the rest pose

/** Four skeleton bone indices and four weights, from up to four [bone, weight] pairs. */
function skinOf(entries: [BoneName, number][]): { bones: number[]; weights: number[] } {
  const bones = [0, 0, 0, 0];
  const weights = [0, 0, 0, 0];
  entries.slice(0, 4).forEach(([name, w], k) => { bones[k] = bone(name); weights[k] = w; });
  return { bones, weights };
}
/** The collar's skin across a garment's shoulders at x (m, + the figure's left): spine and the shoulder on that side, more towards the end (the cape crowd's collarSkin). */
function collarSkinAt(x: number, half: number): { bones: number[]; weights: number[] } {
  const u = Math.max(-1, Math.min(1, x / half));
  const shoulder = 0.6 * Math.abs(u);
  return skinOf([['spine', 0.9 - shoulder], [u >= 0 ? 'shoulderL' : 'shoulderR', shoulder], ['neck', 0.1]]);
}

/** A garment as built: render vertices (world, at the rest pose), triangles, pins and soft follows (vertex indices, four bones and weights each). */
export interface GarmentShape {
  positions: number[];
  index: number[];
  pins: { vertices: number[]; bones: number[]; weights: number[] };
  follows: { vertices: number[]; bones: number[]; weights: number[]; stiffness: number }[];
}

/** A ring of a lofted tube in the figure's frame: height, centre and half-widths (m). */
interface Ring { y: number; rx: number; rz: number; cx?: number; cz?: number }
/** Key rings resampled to about `spacing` m apart down the tube (linear between keys). */
function profile(keys: Ring[], spacing = 0.03): Ring[] {
  const out: Ring[] = [keys[0]];
  for (let k = 1; k < keys.length; k++) {
    const [a, b] = [keys[k - 1], keys[k]];
    const n = Math.max(1, Math.round(Math.abs(a.y - b.y) / spacing));
    for (let s = 1; s <= n; s++) {
      const t = s / n;
      const lerp = (p: number | undefined, q: number | undefined) => (p ?? 0) + t * ((q ?? 0) - (p ?? 0));
      out.push({ y: lerp(a.y, b.y), rx: lerp(a.rx, b.rx), rz: lerp(a.rz, b.rz), cx: lerp(a.cx, b.cx), cz: lerp(a.cz, b.cz) });
    }
  }
  return out;
}

export class Builder {
  readonly positions: number[] = [];
  readonly index: number[] = [];
  readonly pins: GarmentShape['pins'] = { vertices: [], bones: [], weights: [] };
  readonly follows: GarmentShape['follows'] = [];
  private readonly point = new THREE.Vector3();
  readonly root: THREE.Object3D;
  readonly bones: readonly THREE.Bone[];
  readonly fit?: StudioContact;
  constructor(root: THREE.Object3D, bones: readonly THREE.Bone[], fit?: StudioContact) {
    this.fit = fit;
    this.root = root;
    this.bones = bones;
  }
  /** A vertex at `local` in the figure's frame (or in a bone's frame, given). */
  vertex(local: Vec3, frame: THREE.Object3D = this.root): number {
    this.point.set(...local).applyMatrix4(frame.matrixWorld);
    this.positions.push(this.point.x, this.point.y, this.point.z);
    return this.positions.length / 3 - 1;
  }
  /** Quads between consecutive rows of vertex indices (each row closed into a loop if `closed`). */
  grid(rows: number[][], closed: boolean): void {
    for (let j = 0; j + 1 < rows.length; j++) {
      const [top, low] = [rows[j], rows[j + 1]];
      const n = closed ? top.length : top.length - 1;
      for (let i = 0; i < n; i++) {
        const i1 = (i + 1) % top.length;
        this.index.push(top[i], low[i], top[i1], top[i1], low[i], low[i1]);
      }
    }
  }
  pin(vertices: number[], skin: (v: number) => { bones: number[]; weights: number[] }): void {
    for (const v of vertices) {
      const s = skin(v);
      this.pins.vertices.push(v);
      this.pins.bones.push(...s.bones);
      this.pins.weights.push(...s.weights);
    }
  }
  follow(vertices: number[], stiffness: number, skin: (v: number) => { bones: number[]; weights: number[] }): void {
    const f = { vertices: [] as number[], bones: [] as number[], weights: [] as number[], stiffness };
    for (const v of vertices) {
      const s = skin(v);
      f.vertices.push(v);
      f.bones.push(...s.bones);
      f.weights.push(...s.weights);
    }
    this.follows.push(f);
  }
  /** The x of vertex v in the figure's frame (built at the rest pose, facing +z: world x less the root's). */
  localX(v: number): number { return this.positions[3 * v] - this.root.position.x; }
  /**
   * A tube round the body: rings in the figure's frame, `around` vertices each (θ = 0 at the front, +x the
   * figure's left); with `gap` (rad) open at the front (a coat). Rows of vertex indices, top first.
   */
  tube(rings: Ring[], around: number, gap = 0): number[][] {
    // Grade the upper panels between the arms, leaving room for the deltoids.
    if (this.fit) {
      const shoulder = this.fit.pivots.get('upperArmL')![0];
      rings = rings.map(r => {
        const chest = shoulder - (rings[0].y === 1.315 && shoulder > .175 ? .012 : .033);
        const rx = chest + Math.max(0,1.30-r.y)*.26 + Math.max(0,1-r.y)*.5;
        return { ...r, rx: Math.min(r.rx, rx) };
      });
    }
    return rings.map((r) => Array.from({ length: gap > 0 ? around + 1 : around }, (_, i) => {
      const a = gap > 0 ? gap / 2 + (i * (2 * Math.PI - gap)) / around : (2 * Math.PI * i) / around;
      // Pull the sides of a shirt down to the armpits. Keep the front
      // and back of the collar high and clear of the neck.
      const yoke = this.fit && rings[0].y === 1.475;
      const broad = this.fit && this.fit.pivots.get('upperArmL')![0] > .175;
      // Keep the first few side-seam rows spaced apart under the raised arm.
      const depth = broad ? Math.max(0, 1-(1.475-r.y)/.82) : Math.max(0,(r.y-.80)/.675);
      const drop = yoke ? .306 * Math.abs(Math.sin(a))**2.6 * depth
        : this.fit && rings[0].y === 1.315 ? (broad ? .16 * Math.sin(a)**4 * Math.max(0,(r.y-1.04)/.275)
            : .084 * Math.sin(a)**6 * Math.max(0,(r.y-1.10)/.215)) : 0;
      const skirt = this.fit && rings[0].y === 1.315 ? Math.max(0,(.92-r.y)/.75) : 0;
      const pleat = skirt*(.029*Math.cos(14*a)+.009*Math.cos(7*a));
      // Bias-cut cowl neckline. Drape the front edge lower between the bust points.
      const cowl = this.fit && rings[0].y === 1.315
        ? Math.max(0, (r.y-1.19)/.125)*Math.max(0,Math.cos(a))**5 : 0;
      return this.vertex([(r.cx ?? 0) + (r.rx+pleat) * Math.sin(a), r.y-drop-.032*cowl+.012*skirt*Math.sin(7*a),
        (r.cz ?? 0) + (r.rz + pleat + .022*cowl + (yoke ? .065 : 0)) * Math.cos(a)]);
    }));
  }
  /** A sleeve: a tube down an upper-arm bone's -y from `top` to `bottom` (m), radius from `r0` to `r1`. */
  sleeve(arm: THREE.Bone, top: number, bottom: number, r0: number, r1: number): number[][] {
    const n = Math.max(1, Math.round((top - bottom) / 0.03));
    const around = Math.max(12, Math.round((2 * Math.PI * r0) / 0.03));
    return Array.from({ length: n + 1 }, (_, j) => {
      const t = j / n;
      const y = top + t * (bottom - top);
      const r = r0 + t * (r1 - r0);
      return Array.from({ length: around }, (_, i) => {
        const a = (2 * Math.PI * i) / around;
        const elbow = arm.children[0].position;
        // A sleeve cap rises over the deltoid and scoops down under the arm.
        const outer = Math.sin(a) * Math.sign(arm.position.x);
        const cap = this.fit ? (.077 * outer - .081) * (1-t) : 0;
        const dx = this.fit ? elbow.x*Math.min(1,(y+cap)/elbow.y) : 0;
        return this.vertex([dx+r * Math.sin(a), y+cap, r * Math.cos(a)], arm);
      });
    });
  }
  shape(): GarmentShape { return { positions: this.positions, index: this.index, pins: this.pins, follows: this.follows }; }
}

/** The shoulders of a shirt or coat: the yoke rings, from above the shoulder line to the chest. */
const YOKE: Ring[] = [
  { y: 1.475, rx: 0.2, rz: 0.1 },
  { y: 1.41, rx: 0.195, rz: 0.165 },
  { y: 1.32, rx: 0.215, rz: 0.16 },
];

/** Pin a top-of-shoulders row on the collar skin and hold the next row softly. */
function hangFromShoulders(g: Builder, rows: number[][]): void {
  g.pin(rows[0], (v) => collarSkinAt(g.localX(v), 0.2));
  g.follow(rows[1], 400, (v) => collarSkinAt(g.localX(v), 0.2));
  // Light tailoring through the fitted chest and waist. Let the coat tails swing.
  if (g.fit) for (const row of rows.slice(2)) {
    const y = g.positions[3 * row[0] + 1] - RUNWAY.height;
    if (y < .94) break;
    const w = Math.min(1, Math.max(0, (y - .98) / .18));
    g.follow(row, 220, () => skinOf([['spine',w],['hips',1-w]]));
  }
}

/** Sleeves on both arms, `length` m down from the shoulder joint; the top ring pinned to the upper arm, the cuff held softly (to the forearm past the elbow). */
function sleeves(g: Builder, length: number, r0: number, r1: number): void {
  for (const side of ['L', 'R'] as const) {
    const arm = g.bones[bone(`arm${side}`)];
    const broad = g.fit && g.fit.pivots.get('upperArmL')![0] > .175;
    const rows = g.sleeve(arm, 0, -length, r0, broad ? r1+.009 : r1);
    g.grid(rows, true);
    g.pin(rows[0], () => skinOf([[`arm${side}`, 1]]));
    if (g.fit) {
      // Register the sleeve around the elbow as the arm swings.
      const mid = rows[Math.min(rows.length-2, Math.round(.19/.03))];
      g.follow(mid, 120, () => skinOf([[`arm${side}`, 1]]));
    }
    const cuff = rows[rows.length - 1];
    if (length > 0.32) g.follow(cuff, g.fit ? 40 : 150, () => skinOf([[`forearm${side}`, 1]]));
  }
}

/**
 * Trousers or shorts: a yoke round the hips, split at the crotch into two leg tubes ending at `hem` m (with
 * half-widths `legEnd`). The legs share the crotch line's vertices, so the mesh is one manifold piece.
 */
function trousers(g: Builder, hem: number, legTop: [number, number], legEnd: [number, number], legX: number): void {
  const M = 28; // yoke vertices on each side
  // A full seat and a low crotch: hip flexion and the knee's bend lengthen the back and front of the leg by
  // several centimetres, which a tight cut can only take as stretch
  const narrow = g.fit && g.fit.pivots.get('upperArmL')![0]<.175;
  const seat = g.fit ? (narrow ? .19 : .201) : .185;
  const yoke = g.tube(profile(g.fit && hem >= .4 ? [
    { y:1.03, rx:.158, rz:.104 }, { y:.975, rx:.191, rz:.132 },
    { y:.9, rx:.234, rz:.175 }, { y:.8, rx:.24, rz:seat },
  ] : g.fit ? [
    { y:1.03, rx:.158, rz:.104 }, { y:.975, rx:.182, rz:.125 }, { y:.9, rx:narrow ? .218 : .205, rz:.159 },
    { y:.8, rx:.227, rz:seat },
  ] : [{ y: 1.03, rx: 0.21, rz: 0.145 }, { y: 0.95, rx: 0.24, rz: 0.175 }, { y: 0.8, rx: 0.24, rz: seat }]), 2 * M);
  g.grid(yoke, true);
  g.pin(yoke[0], () => skinOf([['hips', 1]]));
  g.follow(yoke[1], 300, () => skinOf([['hips', 1]]));
  // Support the seat through the hip twist without pinning either leg.
  if (g.fit) for (const row of yoke.slice(2,5)) {
    g.follow(row, 85, () => skinOf([['hips', 1]]));
  }
  const bottom = yoke[yoke.length - 1];
  // The crotch line, back to front under the hips, between the legs
  const K = 10;
  const crotchY = g.fit ? .735 : .75;
  const zBack = -seat;
  const crotch = Array.from({ length: K }, (_, k) => g.vertex([0, crotchY, zBack + ((k + 1) * 2 * -zBack) / (K + 1)]));
  // Leg top rings, both turning the yoke's way: left = front → left → back, then the crotch back to front
  const left = [...bottom.slice(0, M + 1), ...crotch];
  const right = [...bottom.slice(M), bottom[0], ...crotch.slice().reverse()];
  const keys: Ring[] = [{ y: 0.7, ...ellipse(legTop) }, { y: hem, ...ellipse(legEnd) }];
  for (const [ring, cx] of [[left, legX], [right, -legX]] as const) {
    const top = ring.map((v) => [g.positions[3 * v] - g.root.position.x, g.positions[3 * v + 1] - g.root.position.y, g.positions[3 * v + 2] - g.root.position.z] as Vec3);
    // Arc-length fractions round the top ring, turned to start at its first vertex's angle round the leg
    const lengths = top.map((p, i) => Math.hypot(...(sub(top[(i + 1) % top.length], p))));
    const total = lengths.reduce((a, b) => a + b, 0);
    const start = Math.atan2(top[0][0] - cx, top[0][2]);
    let acc = 0;
    const angles = top.map((_, i) => { const a = start + (2 * Math.PI * acc) / total; acc += lengths[i]; return a; });
    const rows: number[][] = [ring];
    // Two blend rings from the top ring's shape to the leg's ellipse, then the leg down to the hem
    const legRings = profile(keys);
    const first = legRings[0];
    const onLeg = (r: Ring, a: number): Vec3 => {
      const ease = g.fit ? (narrow ? .005 : .011) + .011*Math.cos(8*a) : 0;
      return [cx + (r.rx+ease)*Math.sin(a),r.y,(r.rz+ease)*Math.cos(a)];
    };
    for (const t of [1 / 3, 2 / 3]) rows.push(top.map((p, i) => { const q = onLeg(first, angles[i]); return g.vertex([p[0] + t * (q[0] - p[0]), p[1] + t * (q[1] - p[1]), p[2] + t * (q[2] - p[2])]); }));
    for (const r of legRings) rows.push(angles.map((a) => g.vertex(onLeg(r, a))));
    g.grid(rows, true);
    if (g.fit && hem < .4) {
      // Hold each cuff to its own shin so the foot cannot step through it.
      const shin = cx > 0 ? 'shinL' : 'shinR';
      for (const row of rows.slice(-3)) g.follow(row, 150, () => skinOf([[shin,1]]));
    }
  }
}
const ellipse = ([rx, rz]: [number, number]) => ({ rx, rz });
const sub = (a: Vec3, b: Vec3): Vec3 => [a[0] - b[0], a[1] - b[1], a[2] - b[2]];

/** An outfit: its label, what the page says about it, and its builder (on a mannequin posed at rest). */
export interface Outfit { label: string; about: string; build(g: Builder): void }
export const OUTFITS = {
  dress: {
    label: 'Flowy dress', about: 'a strapless maxi dress: a fitted bodice pinned under the arms and held softly to the waist, a wide skirt free to the ankles',
    build(g) {
      const broad = g.fit && g.fit.pivots.get('upperArmL')![0] > .175;
      // Keep a continuous waist curve and just enough ease for the ribs.
      const rows = g.tube(profile(g.fit ? [
        { y:1.315, rx:broad ? .174:.144, rz:broad ? .157:.137, cz:.005 },
        { y:1.25, rx:broad ? .172:.143, rz:broad ? .146:.128, cz:.006 },
        { y:1.165, rx:broad ? .154:.138, rz:broad ? .113:.105, cz:.008 },
        { y:1.10, rx:broad ? .154:.145, rz:.104, cz:.007 },
        { y:1.035, rx:.161, rz:.108 },
        { y:.95, rx:.184, rz:.124, cz:-.006 },
        { y:.87, rx:.216, rz:.159 },
        { y:.7, rx:.294, rz:.245 }, { y:.18, rx:.515, rz:.468 },
      ] : [
        { y: 1.315, rx: 0.202, rz: 0.16 }, { y: 1.25, rx: 0.2, rz: 0.155 }, { y: 1.12, rx: 0.16, rz: 0.15 },
        { y: 1.0, rx: 0.215, rz: 0.155 }, { y: 0.95, rx: 0.235, rz: 0.165 }, { y: 0.7, rx: 0.33, rz: 0.3 }, { y: 0.25, rx: 0.52, rz: 0.48 },
      ]), 80);
      g.grid(rows, true);
      g.pin(rows[0], () => skinOf([['spine', 1]]));
      const fitted = rows.slice(1).filter((r) => g.positions[3 * r[0] + 1] >= (g.fit ? .94 : 1.0) + RUNWAY.height - 1e-9);
      fitted.forEach((r) => {
        const y = g.positions[3 * r[0] + 1] - RUNWAY.height;
        const w = Math.min(1, Math.max(0, (y - 1.0) / (g.fit ? .18 : .3)));
        g.follow(r, 300, () => skinOf([['spine', w], ['hips', 1 - w]]));
      });
    },
  },
  cape: {
    label: 'Cape', about: 'a long cape: a sheet from a collar over the shoulders to the calves, flaring out, pinned along the collar',
    build(g) {
      const nx = 21;
      const rows: number[][] = [];
      const top = 1.48;
      const bottom = 0.3;
      const ny = Math.round((top - bottom) / 0.03) + 1;
      for (let j = 0; j < ny; j++) {
        const s = j / (ny - 1);
        const half = g.fit ? .155 + .265 * s : .25 + .17 * s;
        const z = (g.fit ? -.135 : -.12) - (g.fit ? .13 : .08) * Math.min(1, j / (g.fit ? 6 : 4));
        rows.push(Array.from({ length: nx }, (_, i) => g.vertex([(2 * i / (nx - 1) - 1) * half, top - j * 0.03, z])));
      }
      g.grid(rows, false);
      g.pin(rows[0], (v) => collarSkinAt(g.localX(v), 0.25));
      // A short shoulder yoke keeps the cape clear of the swinging elbows.
      if (g.fit) for (const row of rows.slice(1,10)) {
        g.follow(row, 70, v => collarSkinAt(g.localX(v), .25));
      }
    },
  },
  coat: {
    label: 'Long coat', about: 'an open-front coat to below the knee with long sleeves: hung from the shoulders, the sleeves pinned at the shoulder and held softly at the cuff',
    build(g) {
      const rows = g.tube(profile([...YOKE, { y: 1.15, rx: 0.21, rz: 0.165 }, { y: 0.95, rx: 0.25, rz: 0.18 }, { y: 0.7, rx: 0.3, rz: 0.24 }, { y: 0.38, rx: 0.36, rz: 0.3 }]), 72, 0.5);
      g.grid(rows, false);
      hangFromShoulders(g, rows);
      sleeves(g, g.fit ? .46 : .55, .08, .07);
    },
  },
  skirt: {
    label: 'Skirt', about: 'an A-line skirt to the knee, pinned at the waistband',
    build(g) {
      const rows = g.tube(profile([{ y: 1.02, rx: 0.215, rz: 0.15 }, { y: 0.95, rx: 0.235, rz: 0.16 }, { y: 0.8, rx: 0.29, rz: 0.24 }, { y: 0.45, rx: 0.44, rz: 0.4 }]), 72);
      g.grid(rows, true);
      g.pin(rows[0], () => skinOf([['hips', 1]]));
    },
  },
  shorts: {
    label: 'Flowy shorts', about: 'wide shorts to mid-thigh: a yoke pinned at the waistband, split at the crotch into two loose legs',
    build(g) { trousers(g, 0.5, [0.12, 0.16], [0.14, 0.17], 0.125); },
  },
  shirt: {
    label: 'Shirt', about: 'a loose short-sleeved shirt to the hips: hung from the shoulders, the sleeves pinned at the shoulder',
    build(g) {
      const rows = g.tube(profile([...YOKE, { y: 1.15, rx: 0.2, rz: 0.15 }, { y: 0.95, rx: 0.235, rz: 0.16 }, { y: 0.87, rx: 0.245, rz: 0.17 }]), 64);
      g.grid(rows, true);
      hangFromShoulders(g, rows);
      sleeves(g, g.fit ? .25 : 0.17, 0.075, 0.072);
    },
  },
  trousers: {
    label: 'Trousers', about: 'straight trousers to the ankle: a yoke pinned at the waistband, split at the crotch into two legs',
    build(g) { trousers(g, g.fit ? .104 : 0.04, [0.12, 0.16], [0.135, 0.145], 0.12); },
  },
} as const satisfies Record<string, Outfit>;
export type OutfitName = keyof typeof OUTFITS;

/** Build an outfit's panels on a mannequin posed at the walker's start (standing at the start of the loop). */
export function garmentShape(outfit: OutfitName, root: THREE.Object3D, bones: readonly THREE.Bone[], fit?: StudioContact): GarmentShape {
  const g = new Builder(root, bones, fit);
  OUTFITS[outfit].build(g);
  if (fit) clearPattern(g.positions, posedCapsules(bones,fit.proxies), THICKNESS+.003);
  return g.shape();
}

// ---------------------------------------------------------------------------------------------------------
// Accessories

/** The accessories: a purse on a strap, a necklace and earrings. Hair would be one more entry here (not built). */
export const ACCESSORIES = { purse: 'Purse', necklace: 'Necklace', earrings: 'Earrings' } as const;
export type AccessoryName = keyof typeof ACCESSORIES;

/** The purse: a rigid box (m, kg/m³) and its strap's particles (spacing m, mass kg each, stiffness N/m). */
export const PURSE = { size: [0.2, 0.14, 0.06] as Vec3, density: 200, friction: 0.5, spacing: 0.025, beadMass: 0.003, stiffness: 2e4, strainLimit: 0.01 } as const;
/** The necklace: beads round the neck (m apart, kg), a closed loop pinned at the nape. */
export const NECKLACE = { beads: 34, radius: 0.075, mass: 0.002, stiffness: 2e4, strainLimit: 0.01, radiusBead: 0.006 } as const;
/** An earring: `links` particles down from the lobe, then a rigid drop (sphere, m, kg/m³). */
export const EARRING = { links: 3, spacing: 0.012, mass: 0.0005, drop: 0.012, density: 2500, stiffness: 2e4, strainLimit: 0.01 } as const;

/** A chain of particles along a polyline (figure frame), about `spacing` apart: points in world. */
function chainAlong(points: Vec3[], spacing: number, root: THREE.Object3D): number[] {
  const out: number[] = [];
  const p = new THREE.Vector3();
  for (let k = 0; k + 1 < points.length; k++) {
    const [a, b] = [points[k], points[k + 1]];
    const n = Math.max(1, Math.round(Math.hypot(...sub(b, a)) / spacing));
    for (let s = 0; s < n || (k + 2 === points.length && s === n); s++) {
      const t = s / n;
      p.set(a[0] + t * (b[0] - a[0]), a[1] + t * (b[1] - a[1]), a[2] + t * (b[2] - a[2])).applyMatrix4(root.matrixWorld);
      out.push(p.x, p.y, p.z);
    }
  }
  return out;
}

/** How far forward of the body (m, figure frame) the strap and purse must sit to clear an outfit's front at rest. */
function frontClearance(shape: GarmentShape | null, root: THREE.Object3D, x0: number, x1: number, y0: number, y1: number): number {
  if (!shape) return 0;
  let front = -Infinity;
  const p = shape.positions;
  for (let k = 0; k < p.length; k += 3) {
    const x = p[k] - root.position.x;
    const y = p[k + 1] - root.position.y;
    const z = p[k + 2] - root.position.z;
    if (x >= x0 && x <= x1 && y >= y0 && y <= y1) front = Math.max(front, z);
  }
  return front;
}

// ---------------------------------------------------------------------------------------------------------
// The scene

export interface RunwayOptions {
  fit?: StudioContact;
  dance?: ReturnType<typeof import("./runway-dance.ts").runwayDance>;
  outfit: OutfitName;
  fabric: FabricName;
  method: Method;
  accessories: readonly AccessoryName[];
}
export const DEFAULTS: RunwayOptions = { outfit: 'dress', fabric: 'silk', method: 'off', accessories: ['purse', 'necklace', 'earrings'] };

/** Particles, bodies and targets a scene of these options needs (World capacities): an outfit's particles from its built shape. */
export function capacityFor(options: RunwayOptions): { particles: number; bodies: number; targets: number } {
  const { root, bones } = makeMannequin(options.fit);
  poseMannequin(root, bones, gaitAt(PACE.start), walkerStart(), options.fit);
  const garment = garmentShape(options.outfit, root, bones, options.fit).positions.length / 3;
  const accessories = { purse: 64, necklace: NECKLACE.beads, earrings: 2 * EARRING.links };
  const particles = garment + options.accessories.reduce((n, a) => n + accessories[a], 0);
  // Proxies, the runway (platform and floor), the purse and two drops
  const bodies = (options.fit?.proxies ?? PROXIES).length + 2 + (options.accessories.includes('purse') ? 1 : 0) + (options.accessories.includes('earrings') ? 2 : 0);
  return { particles, bodies, targets: BONES.length };
}

/** World options for a scene of these options. */
export const worldOptions = (options: RunwayOptions, dt: number = WORLD.dt) => {
  const c = capacityFor(options);
  return {
    maxBodies: c.bodies + 4,
    maxParticles: c.particles + 16,
    // The trouser inseams bunch against both legs during the crossover.
    ...(options.dance && options.outfit === 'trousers' ? {
      storage: { growth:'adaptive' as const, perBody:{ pairs:8, manifolds:6, contacts:16, staged:6 } },
    } : {}),
    maxTargets: c.targets,
    ...WORLD,
    dt,
    particleContactDistance: contactDistanceFor(gaitAt(PACE.max), dt),
  };
};

export interface Accessory {
  name: AccessoryName;
  /** Its particle chains (strap, necklace, earring links). */
  sets: ParticleSet[];
  /** Its rigid bodies (the purse, the drops). */
  bodies: Body[];
  /** Chain pairs and rest lengths, for the stretch check: [set, a, b, rest]. */
  links: { set: ParticleSet; a: number; b: number; rest: number }[];
}

export interface Runway {
  options: RunwayOptions;
  root: THREE.Object3D;
  bones: THREE.Bone[];
  skeleton: THREE.Skeleton;
  binding: SkeletonBinding;
  cloth: Cloth;
  geometry: THREE.BufferGeometry;
  shape: GarmentShape;
  /** Pinned particles of the cloth (particle indices). */
  pinned: number[];
  accessories: Accessory[];
  platform: Body;
  walker: Walker;
  gait: Gait;
  counts: { particles: number; clothParticles: number; triangles: number; edges: number; bodies: number; accessoryParticles: number };
  /** Advance the walk by dt at the current pace, pose the mannequin and hand the pose to the World (before world.update). */
  frame(dt: number): void;
  /** Set the walk's pace (gaitAt), from PACE.min to PACE.max. */
  setPace(pace: number): void;
}

/**
 * Build the mannequin, the outfit and the accessories in `world` (made with worldOptions(options)). The
 * mannequin stands at the start of the loop in the rest pose; frame(dt) walks it. Throws if the World is
 * too small.
 */
export function buildRunway(world: World, options: RunwayOptions = DEFAULTS): Runway {
  const fabric: Fabric = FABRICS[options.fabric];
  let gait = gaitAt(PACE.start);
  const walker = walkerStart();
  const { root, bones, skeleton } = makeMannequin(options.fit);
  poseMannequin(root, bones, gait, walker, options.fit);

  if (options.dance) {
    root.position.set(0, RUNWAY.height, 0);
    root.updateMatrixWorld(true);
  }
  const dance = options.dance?.(bones);
  let rate = 1;
  const { width, length, height } = RUNWAY;
  const platform = world.addBox({ size: [width, height, length], position: [0, height / 2, 0], fixed: true, friction: 0.6 });
  const floor = world.addBox({ size: [24, 1, 24], position: [0, -0.5, 0], fixed: true, friction: 0.6 });
  if (!platform || !floor) throw new Error('buildRunway: no room for the runway');
  const binding = world.bindSkeleton({ skeleton, proxies: options.fit?.proxies ?? PROXIES, friction: PROXY_FRICTION });
  if (!binding) throw new Error('buildRunway: no room for the mannequin');

  // The outfit: one cloth
  const shape = garmentShape(options.outfit, root, bones, options.fit);
  const geometry = new THREE.BufferGeometry();
  geometry.setAttribute('position', new THREE.BufferAttribute(new Float32Array(shape.positions), 3));
  geometry.setIndex(shape.index);
  const self = options.method === 'vertex' ? { selfCollision: true } : options.method === 'triangles' ? { selfContact: 'triangles' as const, selfThickness: SELF_THICKNESS } : {};
  const cloth = world.addCloth(geometry, {
    density: fabric.density, thickness: THICKNESS, friction: fabric.friction, stretch: fabric.stretch, strainLimit: fabric.strainLimit,
    bending: fabric.bending, ...(fabric.damping > 0 ? { damping: fabric.damping } : {}), aero: { drag: fabric.drag }, ...self,
  });
  if (!cloth) throw new Error('buildRunway: no room for the outfit');
  const toParticle = (v: number) => {
    const p = cloth.topology.renderToParticle[v];
    if (p < 0) throw new Error(`buildRunway: vertex ${v} has no particle`);
    return p;
  };
  const pinned = shape.pins.vertices.map(toParticle);
  binding.pin(cloth.set, pinned, { bones: shape.pins.bones, weights: shape.pins.weights });
  for (const f of shape.follows) binding.attach(cloth.set, f.vertices.map(toParticle), { bones: f.bones, weights: f.weights }, { stiffness: f.stiffness });

  // Accessories
  const chainSelf = (set: ParticleSet, triangles: number[] = []) => {
    if (options.method === 'vertex') world.setSelfCollision(set, true);
    if (options.method === 'triangles') world.setSelfContact(set, { thickness: SELF_THICKNESS, triangles });
  };
  const accessories: Accessory[] = [];
  const chain = (positions: number[], mass: number, radius = THICKNESS) => {
    const set = world.addParticles({ positions, mass, radius, friction: 0.4 });
    if (!set) throw new Error('buildRunway: no room for an accessory');
    return set;
  };
  const links = (set: ParticleSet, pairs: [number, number][], stiffness: number, strainLimit?: number) => {
    world.addDistanceConstraints(set, pairs, { stiffness, ...(strainLimit ? { strainLimit } : {}) });
    const p = set.positions;
    return pairs.map(([a, b]) => ({ set, a, b, rest: Math.hypot(p[3 * a] - p[3 * b], p[3 * a + 1] - p[3 * b + 1], p[3 * a + 2] - p[3 * b + 2]) }));
  };
  const local = (v: Vec3) => new THREE.Vector3(...v).applyMatrix4(root.matrixWorld);
  for (const name of options.accessories) {
    if (name === 'purse') {
      // Crossbody: from the right shoulder over the chest to the left hip, clear of the outfit's front
      const front = frontClearance(shape, root, -0.15, 0.25, 0.85, 1.45) + 0.015;
      const zChest = Math.max(0.155, front);
      const [w, h, d] = PURSE.size;
      const pz = Math.max(0.19, frontClearance(shape, root, 0.0, 0.24, 0.8, 1.0) + 0.02 + d / 2);
      const top: Vec3 = [0.1, 0.99, pz];
      const strap = chainAlong([[-0.12, 1.49, 0], [-0.12, 1.47, 0.09], [-0.08, 1.4, zChest], [top[0], top[1] + 0.01, Math.max(zChest, pz - 0.01)]], PURSE.spacing, root);
      // The chain's last point sits at the purse's top; the box below it
      const set = chain(strap, PURSE.beadMass);
      const n = set.count;
      const at = local([top[0], top[1] - h / 2, pz]);
      const yaw = new THREE.Quaternion().setFromRotationMatrix(new THREE.Matrix4().extractRotation(root.matrixWorld));
      const purse = world.addBox({ size: [w, h, d], position: [at.x, at.y, at.z], rotation: [yaw.x, yaw.y, yaw.z, yaw.w], density: PURSE.density, friction: PURSE.friction });
      if (!purse) throw new Error('buildRunway: no room for the purse');
      const pairs = Array.from({ length: n - 1 }, (_, i) => [i, i + 1] as [number, number]);
      const l = links(set, pairs, PURSE.stiffness, PURSE.strainLimit);
      binding.pin(set, [0, 1], { bones: [bone('shoulderR'), bone('spine'), 0, 0, bone('shoulderR'), bone('spine'), 0, 0], weights: [0.6, 0.4, 0, 0, 0.6, 0.4, 0, 0] });
      world.attach(set, n - 1, purse);
      chainSelf(set);
      accessories.push({ name, sets: [set], bodies: [purse], links: l });
    } else if (name === 'necklace') {
      // A loop round the neck above every outfit's top, dipping at the front; pinned at the nape
      const { beads, radius } = NECKLACE;
      const pts: number[] = [];
      for (let k = 0; k < beads; k++) {
        const a = (2 * Math.PI * k) / beads; // 0 at the nape
        const front = 0.5 - 0.5 * Math.cos(a);
        const p = local([radius * 1.15 * Math.sin(a), 1.53 - 0.035 * front * front, -radius * Math.cos(a) + 0.01 * front]);
        pts.push(p.x, p.y, p.z);
      }
      const set = chain(pts, NECKLACE.mass, NECKLACE.radiusBead);
      const pairs = Array.from({ length: beads }, (_, k) => [k, (k + 1) % beads] as [number, number]);
      const l = links(set, pairs, NECKLACE.stiffness, NECKLACE.strainLimit);
      binding.pin(set, [0], { bones: [bone('neck'), 0, 0, 0], weights: [1, 0, 0, 0] });
      chainSelf(set);
      accessories.push({ name, sets: [set], bodies: [], links: l });
    } else {
      // Earrings: a short chain from each lobe, a rigid drop on the end
      const sets: ParticleSet[] = [];
      const bodies: Body[] = [];
      const all: Accessory['links'] = [];
      for (const sx of [1, -1]) {
        const pts: number[] = [];
        for (let k = 0; k < EARRING.links; k++) {
          const p = local([sx * 0.112, 1.66 - k * EARRING.spacing, 0.0]);
          pts.push(p.x, p.y, p.z);
        }
        const set = chain(pts, EARRING.mass, 0.003);
        const last = EARRING.links - 1;
        const at = local([sx * 0.112, 1.66 - last * EARRING.spacing - EARRING.drop - 0.003, 0]);
        const drop = world.addSphere({ radius: EARRING.drop, position: [at.x, at.y, at.z], density: EARRING.density, friction: 0.3 });
        if (!drop) throw new Error('buildRunway: no room for an earring');
        all.push(...links(set, Array.from({ length: last }, (_, i) => [i, i + 1] as [number, number]), EARRING.stiffness, EARRING.strainLimit));
        binding.pin(set, [0], { bones: [bone('head'), 0, 0, 0], weights: [1, 0, 0, 0] });
        world.attach(set, last, drop);
        sets.push(set);
        bodies.push(drop);
      }
      accessories.push({ name, sets, bodies, links: all });
    }
  }

  const accessoryParticles = accessories.reduce((n, a) => n + a.sets.reduce((m, s) => m + s.count, 0), 0);
  const run: Runway = {
    options, root, bones, skeleton, binding, cloth, geometry, shape, pinned, accessories, platform, walker, gait,
    counts: {
      particles: cloth.set.count + accessoryParticles, clothParticles: cloth.set.count, triangles: cloth.topology.triangles.length / 3,
      edges: cloth.topology.edges.length / 2, bodies: binding.proxies.length + 2 + accessories.reduce((n, a) => n + a.bodies.length, 0), accessoryParticles,
    },
    frame(dt) {
      if (dance) dance(dt*rate);
      else {
        advanceWalker(walker, gait, dt);
        poseMannequin(root, bones, gait, walker, options.fit);
      }
      binding.update();
    },
    setPace(pace) {
      gait = gaitAt(Math.min(PACE.max, Math.max(PACE.min, pace)));
      rate = 1 + Math.min(PACE.max, Math.max(PACE.min, pace));
      run.gait = gait;
    },
  };
  return run;
}
