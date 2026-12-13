// The hair gallery page's scene (STE-3657; examples/hair.html), apart from the GPU: the hairstyle presets, their groom,
// the bust (head, neck, shoulders, torso) and how it moves when dragged or shaken, and the wind. Plain numbers only, so
// tests/hair-scene.test.ts runs it in Node with no device.
//
// It reuses the hair evaluation's head, root sequence and per-hair material (examples/hair-eval-scene.ts, §8.3 of
// docs/RODS_DESIGN.md): the head sphere of radius R about HEAD on a neck pivot PIVOT, the gallery's own continuous crown
// and swept side part using rootAt, V = 20,000 hairs of 0.03 kg at 0.3 m, and each hair's GA and EI. What is this page's own:
// - five loose cuts plus two tail lengths (hair-tied.ts); shoulder is §8.3's 0.3 m in 25 vertices;
// - a torso capsule under the shoulders (long hair rests on the back), so the bust has four colliders, the kernel's most;
// - a groom that drapes: below the head each root's path falls, and where it would enter the shoulders or the torso it
//   slides over them, outwards and down the front or back, so no vertex starts inside a collider;
// - the bust moves: dragged, it follows the pointer on a spring and leans into the motion; let go, it springs home.
//   "Shake" and "Nod" turn the head on the neck pivot. The collar follows the torso while the upper neck turns with the skull;
// - wind: a gusting acceleration on every hair vertex, added to gravity (not air drag: the hair's own damping stands in).

import { add, APPROVED_DAMPING, CONTACT, DT, EI, GA, HEAD, MASS, norm, normalAt, PSI, type Q, qaxis, R, rootAt, rotate, scale, sub, THETA, V, type V3 } from './hair-eval-scene.ts';

export { DT, HEAD, R };
// Gallery only. Nod at the skull base, leaving the reference evaluation unchanged.
export const PIVOT: V3 = [0, 1.557, 0];
export type { Q, V3 };

export type Style = 'swept' | 'short' | 'shoulder' | 'long' | 'waves' | 'ponytail' | 'low';
export type Method = 'S' | 'A';

/** A hairstyle: its length (m), vertices a guide, and the lift off the scalp at the nape and at the crown (m). */
export interface StylePreset { label: string; length: number; verts: number; lift: readonly [number, number]; swept?: boolean }
export const STYLES: Record<Style, StylePreset> = {
  swept: { label: 'Swept back', swept: true, length: .12, verts: 13, lift: [.003, .044] },
  short: { label: 'Crop', length: 0.12, verts: 13, lift: [0.003, 0.018] },
  waves: { label: 'Waves', length: .375, verts: 29, lift: [.005,.029] },
  ponytail: { label: 'Ponytail', length: .345, verts: 25, lift: [0,0] },
  low: { label: 'Low tail', length: .27, verts: 22, lift: [0,0] },
  // §8.3's groom: 0.3 m in 24 segments of 1.25 cm, lifted 4 mm at the nape to 40 mm at the crown
  shoulder: { label: 'Shoulder', length: 0.3, verts: 25, lift: [0.004, 0.04] },
  // 32 vertices: the strand kernel's workgroup is 32 threads up to 32 vertices, 64 above
  long: { label: 'Long', length: 0.5, verts: 32, lift: [0.004, 0.04] },
};
export const STYLE_ORDER: Style[] = ['short', 'swept', 'shoulder', 'long', 'waves'];
export const CUTS: Style[] = [...STYLE_ORDER, 'ponytail', 'low'];

/** Guide counts offered. Arm A (World particles) is offered up to A_MAX_GUIDES: at 2,000 guides its World holds about 200 MB. */
export const GUIDE_CHOICES = [500, 1000, 2000, 5000, 10000, 20000] as const;
export const A_MAX_GUIDES = 2000;
/** Hairs drawn, interpolated between guides in the vertex shader (examples/hair-look-strands.ts). */
export const DRAWN_STRANDS = 20000;
/** The strand kernel's setting: 8 substeps × 8 iterations a 1/120 s step (the paper's h = 1/960 s; §8.12). */
export const STRAND_STEPS = { substeps: 8, iterations: 8 } as const;
/** Arm A's World: one 1/120 s step of 10 iterations (§8.3's), the library default initial guess. */
export const WORLD_ITERATIONS = 10;
/** Particle damping on every vertex, both methods: the value the owner approved for the hair scene on 2026-12-10 (§8.9). */
export const DAMPING = APPROVED_DAMPING;

export interface Settings { style: Style; guides: number; method: Method; wind: number }
export const DEFAULTS: Settings = { style: 'waves', guides: 2000, method: 'S', wind: 0 };

/** The page's settings from its URL (?style=, ?guides=, ?method=, ?wind= in percent); anything unknown is the default. */
export function parseSettings(search: string): Settings {
  const q = new URLSearchParams(search);
  const style = CUTS.find((s) => s === q.get('style')) ?? DEFAULTS.style;
  const method: Method = q.get('method') === 'A' ? 'A' : 'S';
  const asked = Number(q.get('guides'));
  let guides = (GUIDE_CHOICES as readonly number[]).includes(asked) ? asked : DEFAULTS.guides;
  if (method === 'A') guides = Math.min(guides, A_MAX_GUIDES);
  const w = Number(q.get('wind'));
  const wind = Number.isFinite(w) ? Math.max(0, Math.min(100, Math.round(w))) / 100 : 0;
  return { style, guides, method, wind };
}
/** The query string for `s` (defaults left out). */
export function formatSettings(s: Settings): string {
  const q = new URLSearchParams();
  if (s.style !== DEFAULTS.style) q.set('style', s.style);
  if (s.guides !== DEFAULTS.guides) q.set('guides', String(s.guides));
  if (s.method !== DEFAULTS.method) q.set('method', s.method);
  if (s.wind > 0) q.set('wind', String(Math.round(s.wind * 100)));
  const text = q.toString();
  return text ? `?${text}` : '';
}

// ---- the bust: four colliders, at rest (offset 0) ----
export interface Capsule { a: V3; b: V3; r: number }
/** The torso: a capsule across the chest under the shoulders, 0.44 m wide and 0.24 m deep. */
export const TORSO: Capsule = { a: [-0.1, 1.05, 0], b: [0.1, 1.05, 0], r: 0.12 };
export const NECK_CAPSULE: Capsule = { a: [0,1.39,0], b: [0,1.531,0], r: .052 };
export const SHOULDERS: Capsule = { a: [-.139,1.30,0], b: [.139,1.30,0], r: .079 };
/** The capsules a falling groom path slides over (at rest). */
const BODY: Capsule[] = [SHOULDERS, TORSO];

/** The bust's pose: its translation (shoulders, torso, neck and head) and the head's rotation about PIVOT. */
export interface Pose { offset: V3; rotation: Q }
export const REST_POSE: Pose = { offset: [0, 0, 0], rotation: [0, 0, 0, 1] };

/** Where the head frame is for `pose`: the neck pivot, moved with the bust. */
export const pivotAt = (pose: Pose): V3 => add(PIVOT, pose.offset);
/** The head sphere's centre for `pose`. */
export const headCentreAt = (pose: Pose): V3 => add(pivotAt(pose), rotate(pose.rotation, sub(HEAD, PIVOT)));

/** The kernel's colliders (src/hair/strand-solver.ts StrandCollider): neck endpoints expressed in the moving head frame so its base follows the chest. */
export function strandColliders(pose: Pose): { a: V3; b: V3; radius: number; attached: boolean }[] {
  const [x,y,z,w] = pose.rotation;
  const inHead = (p: V3) => rotate([-x,-y,-z,w], sub(p,PIVOT));
  return [
    { a: sub(HEAD, PIVOT), b: sub(HEAD, PIVOT), radius: R, attached: true },
    { a: inHead(NECK_CAPSULE.a), b: inHead(NECK_CAPSULE.b), radius: NECK_CAPSULE.r, attached: true },
    { a: add(SHOULDERS.a, pose.offset), b: add(SHOULDERS.b, pose.offset), radius: SHOULDERS.r, attached: false },
    { a: add(TORSO.a, pose.offset), b: add(TORSO.b, pose.offset), radius: TORSO.r, attached: false },
  ];
}

/** Every collider in the world for `pose` (the drawn strands' push-out): the head sphere, then the three capsules. */
export function worldShapes(pose: Pose): { head: V3; neck: Capsule; shoulders: Capsule; torso: Capsule } {
  const move = (c: Capsule): Capsule => ({ a: add(c.a, pose.offset), b: add(c.b, pose.offset), r: c.r });
  return { head: headCentreAt(pose), neck: move(NECK_CAPSULE), shoulders: move(SHOULDERS), torso: move(TORSO) };
}

/** Distance from `p` to capsule `c`'s axis segment, and the nearest point on it. */
export function toCapsule(p: V3, c: Capsule): { distance: number; nearest: V3 } {
  const ab = sub(c.b, c.a);
  const len2 = ab[0] ** 2 + ab[1] ** 2 + ab[2] ** 2;
  const t = len2 > 0 ? Math.max(0, Math.min(1, ((p[0] - c.a[0]) * ab[0] + (p[1] - c.a[1]) * ab[1] + (p[2] - c.a[2]) * ab[2]) / len2)) : 0;
  const nearest = add(c.a, scale(ab, t));
  return { distance: norm(sub(p, nearest)), nearest };
}

// ---- the groom ----
/** How far a groom path keeps from the shoulders and torso (m): the contact radius and 2 mm. */
export const GROOM_CLEARANCE = CONTACT + 0.002;
/** How far in front of the shoulders' axis (m) a falling path must leave the head to drape down the front. */
const SHOULDER_RIDGE = 0.005;
/** Step of the dense walk a path is sampled from (m). */
const WALK = 5e-4;

/** The evaluation patch misses a 20 mm polar cap and a wedge all the way to the forehead.
 * Keep its equal-area radial sequence, but cover a full turn. Raise the edge over the brow,
 * blending back to the original lower edge around the temples. ψ = ±π faces forward. */
export function scalpEdge(psi: number): number {
  const u = Math.max(0, Math.min(1, (Math.abs(psi) - 1.72) / 1.02));
  // Lower the fine front edge around a shallow, slightly off-centre peak.
  const peak = Math.exp(-(((Math.sin(psi) + .11) / .23) ** 2));
  return THETA[1] - .35 * u * u * (3 - 2 * u)
    + u * (.045 * peak + .012 * Math.sin(12 * psi) + .006 * Math.cos(23 * psi));
}

function galleryRoot(c: number, guides: number): [number, number] {
  const [t, p] = rootAt(c, guides);
  const area = (Math.cos(THETA[0]) - Math.cos(t)) / (Math.cos(THETA[0]) - Math.cos(THETA[1]));
  const psi = p * Math.PI / PSI[1];
  return [Math.acos(1 - area * (1 - Math.cos(scalpEdge(psi)))), psi];
}

/** Equal chords along a lifted great circle, then down over the shoulders and torso. */
export function styleStrand(style: StylePreset, theta0: number, psi: number): V3[] {
  const [liftNape, liftCrown] = style.lift;
  const n = normalAt(theta0, psi);
  // The part curves off centre from the front hairline and fans out towards the back.
  // Sweep the fringe towards either temple rather than laying it over the eyes.
  const part = n[0] + 0.14 + 0.09 * n[2];
  const back = Math.min(1, Math.max(0, -n[2] * 2));
  // Short swept locks share a direction within a patch of scalp. Roll the
  // forelock away from the face and flatten the sides around the ears.
  const swept = style.swept;
  const roll = Math.sin(14 * n[0] + 9 * n[2]) * Math.cos(7 * n[2]);
  const z = swept ? -.58 + .12 * roll : (0.64 * n[2] - 0.12) * (1 - back) + n[2] * back;
  const sweep: V3 = [Math.sign(part || 1) * Math.sqrt(1 - z * z), 0, z];
  const toward = add(scale(sweep, 1 - back), scale(normalAt(Math.PI / 2, psi), back));
  const radial = scale(toward, 1 / norm(toward));
  const dot = n[0] * radial[0] + n[2] * radial[2];
  const tangent = scale(sub(radial, scale(n, dot)), 1 / Math.sqrt(1 - dot * dot));
  const crest = Math.max(0, n[1]) * Math.min(1, Math.max(0, .6 + n[2]));
  const h = swept ? liftNape + (liftCrown - liftNape) * crest * (1 + .18 * roll)
    : liftNape + (liftCrown - liftNape) * (1 - theta0 / THETA[1]) * (part > 0 ? 1 : 0.8);
  const arc = (R + h) * Math.acos(dot);
  const seg = style.length / (style.verts - 1);
  const side = radial[2] * (R + h) > SHOULDER_RIDGE ? 1 : -1;
  const slide = (() => { const d: V3 = [0.5 * radial[0], 0, radial[2] + 1.2 * side]; const n = norm(d); return scale(d, 1 / n); })();
  const pts: V3[] = [add(HEAD, scale(normalAt(theta0, psi), R))];
  let last = pts[0];
  let prev = pts[0];
  let fall: V3 | null = null;
  const take = (p: V3) => {
    // The next vertex is where the walk first leaves the sphere of radius seg about the last one (on the step prev → p)
    while (pts.length < style.verts && norm(sub(p, last)) >= seg) {
      const d = sub(p, prev), f = sub(prev, last);
      const a = d[0] ** 2 + d[1] ** 2 + d[2] ** 2, b = 2 * (d[0] * f[0] + d[1] * f[1] + d[2] * f[2]), c = f[0] ** 2 + f[1] ** 2 + f[2] ** 2 - seg * seg;
      const t = a > 0 ? (-b + Math.sqrt(Math.max(0, b * b - 4 * a * c))) / (2 * a) : 1;
      const v = add(prev, scale(d, t));
      pts.push(v);
      last = v;
      prev = v;
    }
    prev = p;
  };
  for (let s = WALK; pts.length < style.verts; s += WALK) {
    let p: V3;
    if (s <= arc) {
      // Lift while sweeping, instead of a long radial spike and an abrupt right-angle bend.
      const a = s / (R + h);
      const d = add(scale(n, Math.cos(a)), scale(tangent, Math.sin(a)));
      const rise = Math.min(1, s / Math.min(arc, 0.062));
      const lift = liftNape * Math.min(1, s / 0.007) + (h - liftNape) * rise * (2 - rise);
      p = add(HEAD, scale(d, R + lift));
    } else {
      // The fall: straight down, or along the surface where a body is in the way
      const from: V3 = fall ?? add(HEAD, scale(radial, R + h));
      let next: V3 = [from[0], from[1] - WALK, from[2]];
      for (const body of BODY) {
        const { distance, nearest } = toCapsule(next, body);
        const keep = body.r + GROOM_CLEARANCE;
        if (distance < keep) {
          // Slide: step along the surface, downwards and in the slide direction, then back onto it
          const n = distance > 1e-9 ? scale(sub(next, nearest), 1 / distance) : slide;
          const along = add([0, -1, 0], scale(slide, 1.5));
          const tangent = sub(along, scale(n, along[0] * n[0] + along[1] * n[1] + along[2] * n[2]));
          const tl = norm(tangent);
          next = add(from, scale(tl > 1e-9 ? scale(tangent, 1 / tl) : slide, WALK));
          const again = toCapsule(next, body);
          if (again.distance < keep) next = add(again.nearest, scale(sub(next, again.nearest), keep / Math.max(again.distance, 1e-9)));
        }
      }
      fall = next;
      p = next;
    }
    take(p);
    if (s > 20 * style.length) throw new Error('hair-scene: a groom path did not reach its length');
  }
  return pts;
}

/** The groom for `style` at `guides` guides: every vertex (curve by curve) and each root's direction from the head centre. */
export function groom(style: Style, guides: number, first = 0, end = guides, out?: { positions: Float32Array; dirs: Float64Array }): { positions: Float32Array; dirs: Float64Array } {
  const preset = STYLES[style];
  const result = out ?? { positions: new Float32Array(3 * guides * preset.verts), dirs: new Float64Array(3 * guides) };
  for (let c = first; c < end; c++) {
    const [theta, psi] = galleryRoot(c, guides);
    result.dirs.set(normalAt(theta, psi), 3 * c);
    styleStrand(preset, theta, psi).forEach((p, k) => result.positions.set(p, 3 * (c * preset.verts + k)));
  }
  return result;
}

/**
 * One guide's material at `guides` guides: it stands for V / guides hairs, so the total mass and stiffness are the same
 * at every count. Mass per length is §8.3's (0.03 kg for V hairs of 0.3 m), so longer hair is heavier.
 */
export function material(style: Style, guides: number): { mass: number; stretchShear: number; bendTwist: number } {
  const preset = STYLES[style];
  const n = V / guides;
  // Treat set locks as bundles resisting bend, not as independent loose fibres.
  // Gallery art direction only. Keep the evaluation material unchanged.
  const hold = preset.swept ? 1200 : 1;
  return { mass: (MASS * (n / V) * (preset.length / 0.3)) / (preset.verts - 1), stretchShear: n * GA, bendTwist: n * EI * hold };
}

// ---- the bust's motion ----
/** Spring rates (rad/s) when held and when let go, the fastest the bust moves (m/s), how far it reaches (m) and its lean. */
export const MOTION = { follow: 18, home: 8.5, maxSpeed: 1.78, reach: [0.22, 0.12, 0.22] as V3, leanPerSpeed: 0.32, maxLean: 0.34 } as const;
// Time in seconds, yaw, pitch (positive down), roll in degrees.
// Unequal excursions and a smaller answering beat leave time to settle.
export const GESTURES = {
  shake: { degrees: 35, seconds: 1.64, keys: [
    [0,0,0,0], [.26,-29,2,2], [.65,35,4,-2], [1.01,-24,2,1.5],
    [1.35,9,1,-.6], [1.64,0,0,0],
  ] },
  nod: { degrees: 21.5, seconds: 1.38, keys: [
    [0,0,0,0], [.16,0,-2,0], [.43,0,21.5,0], [.76,0,-3,0],
    [1.02,0,10,0], [1.38,0,0,0],
  ] },
} as const;
function gestureAngles(kind: keyof typeof GESTURES, t: number): V3 {
  const keys = GESTURES[kind].keys;
  const i = keys.findIndex(k => k[0] > t);
  if (i < 1) return [0,0,0];
  const a = keys[i-1], b = keys[i];
  const u = (t-a[0])/(b[0]-a[0]);
  const blend = .5 - .5*Math.cos(Math.PI*u);
  return [1,2,3].map(k => a[k]+(b[k]-a[k])*blend) as V3;
}
const qmul = (a: Q, b: Q): Q => [
  a[3] * b[0] + a[0] * b[3] + a[1] * b[2] - a[2] * b[1],
  a[3] * b[1] - a[0] * b[2] + a[1] * b[3] + a[2] * b[0],
  a[3] * b[2] + a[0] * b[1] - a[1] * b[0] + a[2] * b[3],
  a[3] * b[3] - a[0] * b[0] - a[1] * b[1] - a[2] * b[2],
];
/** `p` held within the bust's reach. */
export const clampReach = (p: V3): V3 => [0, 1, 2].map((i) => Math.max(-MOTION.reach[i], Math.min(MOTION.reach[i], p[i]))) as V3;

/** The bust's motion: a held target it follows on a spring (home when let go), a sideways lean, and the gestures. */
export class BustMotion {
  offset: V3 = [0, 0, 0];
  velocity: V3 = [0, 0, 0];
  private target: V3 | null = null;
  private gesture: { kind: keyof typeof GESTURES; t: number; from: V3 } | null = null;
  private angles: V3 = [0,0,0];
  private lean = 0;
  /** Follow `target` (a bust offset; held within reach) until released. */
  hold(target: V3): void { this.target = clampReach(target); }
  release(): void { this.target = null; }
  get held(): boolean { return this.target !== null; }
  /** Start a shake or a nod (one replaces another). */
  play(kind: keyof typeof GESTURES): void { this.gesture = { kind, t: 0, from: this.angles }; }
  get playing(): keyof typeof GESTURES | null { return this.gesture?.kind ?? null; }
  reset(): void {
    this.offset = [0, 0, 0]; this.velocity = [0, 0, 0]; this.target = null; this.gesture = null; this.angles = [0,0,0]; this.lean = 0;
  }
  /** Advance by `dt` (s) and return the pose. */
  advance(dt: number): Pose {
    const goal = this.target ?? [0, 0, 0];
    const w = this.target ? MOTION.follow : MOTION.home;
    // Track closely while held. On release allow a small rebound past home.
    const damping = this.target ? .86 : .66;
    for (let i = 0; i < 3; i++) this.velocity[i] += (w * w * (goal[i] - this.offset[i]) - 2 * damping * w * this.velocity[i]) * dt;
    const speed = norm(this.velocity);
    if (speed > MOTION.maxSpeed) this.velocity = scale(this.velocity, MOTION.maxSpeed / speed);
    for (let i = 0; i < 3; i++) this.offset[i] += this.velocity[i] * dt;
    // The head tips against sideways motion (a roll about the view axis), eased
    const want = Math.max(-MOTION.maxLean, Math.min(MOTION.maxLean, -MOTION.leanPerSpeed * this.velocity[0]));
    this.lean += (want - this.lean) * Math.min(1, 10 * dt);
    if (this.gesture) {
      const { kind, from } = this.gesture;
      const t = this.gesture.t += dt;
      // Blend from the current gesture when the other button interrupts it.
      const fade = .5 + .5*Math.cos(Math.PI*Math.min(1,t/.22));
      this.angles = add(scale(gestureAngles(kind,t), 1-fade), scale(from,fade));
      if (t >= GESTURES[kind].seconds) this.gesture = null;
    }
    const [yaw,pitch,roll] = scale(this.angles, Math.PI/180);
    const rotation = qmul(qaxis([0,1,0],yaw), qmul(qaxis([1,0,0],pitch),qaxis([0,0,1],this.lean+roll)));
    return { offset: [...this.offset], rotation };
  }
}

/**
 * The headless checks' scripted motion, 10 s at 1/120 s (tests-gpu/hair-gallery.gpu.test.ts, scripts/hair-gallery-probe.ts):
 * 0–2 s still (the hair settles; its rest is read at 2 s), 2–4 s the bust dragged left and right (±0.16 m at 1 Hz, with a
 * bob), then let go and a shake (4–5.64 s), a nod (6.25–7.63 s), and still to 10 s, where the return to rest is read.
 */
export const SCRIPT = { steps: 1200, rest: 240, release: 480, nod: 750 } as const;
export function scriptedPose(motion: BustMotion, n: number): Pose {
  if (n > SCRIPT.rest && n < SCRIPT.release) {
    const t = (n - SCRIPT.rest) * DT;
    motion.hold([0.16 * Math.sin(2 * Math.PI * t), 0.03 * Math.sin(4 * Math.PI * t), 0]);
  }
  if (n === SCRIPT.release) { motion.release(); motion.play('shake'); }
  if (n === SCRIPT.nod) motion.play('nod');
  return motion.advance(DT);
}

// ---- wind ----
/** Full-strength wind (m/s² at the mean gust) and its mean direction: from the viewer's left and a little in front. */
export const WIND = { accel: 9, direction: [1, 0.08, -0.5] as V3 } as const;
/** The wind's acceleration at `time` (s) for `strength` 0–1: gusts (a sum of slow sines, 0.22–1.02 of the mean) swinging ±17° about up. */
export function windAt(time: number, strength: number): V3 {
  if (!(strength > 0)) return [0, 0, 0];
  const gust = 0.62 + 0.22 * Math.sin(2 * Math.PI * 0.23 * time) + 0.12 * Math.sin(2 * Math.PI * 0.71 * time + 1.3) + 0.06 * Math.sin(2 * Math.PI * 1.7 * time + 0.4);
  const swing = 0.3 * Math.sin(2 * Math.PI * 0.11 * time + 0.7);
  const d = rotate(qaxis([0, 1, 0], swing), WIND.direction);
  return scale(d, (Math.min(1, strength) * WIND.accel * gust) / norm(d));
}
/** Gravity plus the wind: what every hair vertex accelerates by when nothing holds it. */
export const gravityWith = (wind: V3): V3 => [wind[0], wind[1] - 9.81, wind[2]];

/** The tips' displacement between two readings (3 a vertex, curve by curve): RMS and largest (m). */
export function tipDrift(a: ArrayLike<number>, b: ArrayLike<number>, verts: number): { rms: number; max: number } {
  const curves = a.length / (3 * verts);
  let sum = 0, max = 0;
  for (let c = 0; c < curves; c++) {
    const o = 3 * (c * verts + verts - 1);
    const d = Math.hypot(a[o] - b[o], a[o + 1] - b[o + 1], a[o + 2] - b[o + 2]);
    sum += d * d;
    if (d > max) max = d;
  }
  return { rms: Math.sqrt(sum / curves), max };
}

/** Scalp patch the roots cover (for the page's text): θ from the crown and ψ about the back, degrees. */
export const PATCH_DEGREES = { theta: [0, Math.round((THETA[1] * 180) / Math.PI)], psi: [-180, 180] };
