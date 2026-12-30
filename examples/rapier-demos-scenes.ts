// Rapier's own 3D demos as engine-neutral scenes (STE-3787). Each scene is written from the sizes, counts and
// spacings of the demo of the same name in Rapier's examples3d at 475caa3 (Apache-2.0); no code is copied.
// Two engines build the same description: rapier-demos-rapier.ts and rapier-demos-avbd.ts. No DOM, no engine.
// Lengths in metres, y up. Rapier's defaults hold where a scene says nothing: density 1, friction 0.5, gravity -9.81.

export type V3 = [number, number, number];
export type Q4 = [number, number, number, number];

export type Shape =
  | { kind: 'box'; half: V3 }
  | { kind: 'ball'; radius: number }
  /** Along y: `half` is the straight part's half length. */
  | { kind: 'capsule'; radius: number; half: number }
  | { kind: 'hull'; points: number[] };

/** One shape of a body, placed in the body's frame. */
export interface Part { shape: Shape; at?: V3; turn?: Q4 }

export interface BodySpec {
  parts: Part[];
  /** Drawn with the body, and in neither engine. */
  drawn?: Part[];
  at: V3;
  turn?: Q4;
  /** Default 'dynamic'. A kinematic body goes where the scene's `tick` moves it. */
  type?: 'dynamic' | 'fixed' | 'kinematic';
  velocity?: V3;
  spin?: V3;
  density?: number;
  friction?: number;
  /** Default 0. Both engines take the average of the two bodies'. */
  restitution?: number;
  /** Bitmasks: two bodies touch when each is in a group the other touches. Default: all. */
  group?: number;
  touches?: number;
  linearDamping?: number;
  angularDamping?: number;
  gravityScale?: number;
  /** Rapier only: solver iterations its demo adds for this body's island. */
  extraIterations?: number;
  /** 0xrrggbb; default: from the palette by index. */
  color?: number;
}

/** Anchors and axes are in each body's own frame. The bodies' starting turn is the joint's rest. */
export interface JointSpec {
  type: 'ball' | 'fixed' | 'hinge' | 'slider';
  a: number;
  b: number;
  anchorA: V3;
  anchorB: V3;
  axis?: V3;
  limits?: [number, number];
}

/** What a scene's `tick` may do before each step. */
export interface Actions {
  /** Where a kinematic body is at the end of the coming step. */
  move(body: number, at: V3, turn: Q4): void;
}

export interface Stage {
  gravity: V3;
  bodies: BodySpec[];
  joints: JointSpec[];
  /** Before step `step` (from 0) of `dt` seconds. */
  tick?(step: number, dt: number, actions: Actions): void;
  /** Camera: from, to. */
  view: [V3, V3];
}

const box = (x: number, y: number, z: number): Part[] => [{ shape: { kind: 'box', half: [x, y, z] } }];
const ball = (radius: number): Part[] => [{ shape: { kind: 'ball', radius } }];
const capsule = (half: number, radius: number): Part[] => [{ shape: { kind: 'capsule', radius, half } }];
const ground = (x: number, height = 0.1, z = x): BodySpec => ({ parts: box(x, height, z), at: [0, -height, 0], type: 'fixed' });
const G: V3 = [0, -9.81, 0];
const about = (axis: 'x' | 'y' | 'z', angle: number): Q4 => {
  const s = Math.sin(angle / 2), c = Math.cos(angle / 2);
  return axis === 'x' ? [s, 0, 0, c] : axis === 'y' ? [0, s, 0, c] : [0, 0, s, c];
};
export const turnBy = (q: Q4, v: V3): V3 => {
  const [x, y, z, w] = q;
  const t: V3 = [2 * (y * v[2] - z * v[1]), 2 * (z * v[0] - x * v[2]), 2 * (x * v[1] - y * v[0])];
  return [v[0] + w * t[0] + y * t[2] - z * t[1], v[1] + w * t[1] + z * t[0] - x * t[2], v[2] + w * t[2] + x * t[1] - y * t[0]];
};
export const compose = (a: Q4, b: Q4): Q4 => [
  a[3] * b[0] + a[0] * b[3] + a[1] * b[2] - a[2] * b[1],
  a[3] * b[1] - a[0] * b[2] + a[1] * b[3] + a[2] * b[0],
  a[3] * b[2] + a[0] * b[1] - a[1] * b[0] + a[2] * b[3],
  a[3] * b[3] - a[0] * b[0] - a[1] * b[1] - a[2] * b[2],
];

// --- The scenes. `n` is the demo's own count constant times the scale -----------------------------

function dominoes(n: number): Stage {
  const width = 1, thick = 0.1, tau = 2 * Math.PI;
  const bodies: BodySpec[] = [ground(200.1)];
  let angle = 0, radius = 10, skip = 0;
  for (let i = 0; i < n; i++) {
    const around = tau * radius, before = angle;
    angle += (tau * thick * 4) / around;
    const lap = angle % tau < before % tau;
    const tilt = lap || i === n - 1 ? 0.2 : 0;
    if (skip === 0) {
      const turn = about('y', angle), axis = turnBy(turn, [0, 0, 1]), s = Math.sin(tilt / 2);
      bodies.push({ parts: box(thick, width * 2, width), at: [Math.sin(angle) * radius, width * 2 + 0.1, Math.cos(angle) * radius],
        turn: compose([axis[0] * s, axis[1] * s, axis[2] * s, Math.cos(tilt / 2)], turn), color: i % 2 ? 0x8fd694 : 0xa98bd6 });
    } else skip--;
    if (lap) skip = 5;
    radius += 1.5 / around;
  }
  const r = radius + 6;
  return { gravity: G, bodies, joints: [], view: [[r * 1.05, r * 0.95, r * 1.05], [0, 0, 0]] };
}

function keva(levels: number): Stage {
  const h: V3 = [0.1, 0.5, 2], tall = [0, 9, 13, 17, 21, 41];
  const bodies: BodySpec[] = [ground(50)];
  let base = 0;
  for (let level = levels; level >= 1; level--) {
    const rows = tall[level], width = 2 * h[2] * level;
    let nx = level, nz = level * 3 + 1;
    const gap = (h[2] * nx - h[0]) / (nz - 1), shift = -width / 2;
    for (let i = 0; i < rows; i++) {
      [nx, nz] = [nz, nx];
      const even = i % 2 === 0, d: V3 = even ? h : [h[2], h[1], h[0]];
      for (let j = 0; j < nx; j++) for (let k = 0; k < nz; k++) {
        const x = (even ? gap : d[0]) * j * 2, z = (even ? d[2] : gap) * k * 2;
        bodies.push({ parts: box(...d), at: [x + d[0] + shift, d[1] * i * 2 + d[1] + base, z + d[2] + shift] });
      }
    }
    // The floor of planks that closes this level
    const d: V3 = [h[2], h[0], h[1]];
    for (let i = 0; i < Math.trunc(width / (d[0] * 2) + 1e-6); i++) for (let j = 0; j < Math.trunc(width / (d[2] * 2) + 1e-6); j++) {
      bodies.push({ parts: box(...d), at: [i * d[0] * 2 + d[0] + shift, d[1] + rows * h[1] * 2 + base, j * d[2] * 2 + d[2] + shift] });
    }
    base += rows * h[1] * 2 + h[0] * 2;
  }
  return { gravity: G, bodies, joints: [], view: [[base * 0.62, base * 0.6, base * 0.95], [0, base * 0.42, 0]] };
}

function boxes(n: number): Stage {
  const bodies: BodySpec[] = [ground(200.1)], mid = 2 * Math.trunc(n / 2);
  let lean = -n;
  for (let j = 0; j < n; j++) {
    for (let i = 0; i < n; i++) for (let k = 0; k < n; k++) bodies.push({ parts: box(1, 1, 1), at: [i * 2 - mid + lean, j * 2 + 1, k * 2 - mid + lean] });
    lean -= 0.05 * (n - 1);
  }
  const c = lean - mid + n;
  return { gravity: G, bodies, joints: [], view: [[c + n * 4.2, n * 2.6, c + n * 4.2], [c, n * 0.7, c]] };
}

function balls(n: number): Stage {
  const bodies: BodySpec[] = [], mid = (3 * n) / 2;
  for (let i = 0; i < n; i++) for (let j = 0; j < n; j++) for (let k = 0; k < n; k++) {
    bodies.push({ parts: ball(1), at: [i * 3 - mid, j * 3 + 1.5, k * 3 - mid], density: 0.477, ...(j ? {} : { type: 'fixed' as const, color: 0x8b9098 }) });
  }
  return { gravity: G, bodies, joints: [], view: [[n * 4, n * 3.4, n * 4], [0, n * 0.7, 0]] };
}

function capsules(layers: number): Stage {
  const n = 8, bodies: BodySpec[] = [ground(200.1)];
  let lean = -n * 1.5;
  for (let j = 0; j < layers; j++) {
    for (let i = 0; i < n; i++) for (let k = 0; k < n; k++) bodies.push({ parts: capsule(1, 1), at: [i * 3 - 12 + lean, j * 4 + 4.5, k * 3 - 12 + lean] });
    lean -= 0.05 * (n - 1);
  }
  const c = -12 + lean / 2 - 8;
  return { gravity: G, bodies, joints: [], view: [[c + 70, 48, c + 70], [c, 12, c]] };
}

function stacks(height: number): Stage {
  const bodies: BodySpec[] = [ground(200)], one = box(1, 1, 1), lift = 50;
  const pyramid = (x0: number) => {
    for (let i = 0; i < height; i++) for (let j = i; j < height; j++) for (let k = i; k < height; k++) {
      bodies.push({ parts: one, at: [i + (k - i) * 2 + x0 - height, i * 2 + lift, i + (j - i) * 2 - height] });
    }
  };
  const wall = (x: number) => {
    for (let i = 0; i < height; i++) for (let j = i; j < height; j++) bodies.push({ parts: one, at: [x, i * 2 + lift, i + (j - i) * 2 - height] });
  };
  for (const x of [-110, -80, -50, -20]) pyramid(x);
  for (const x of [-2, 4, 10]) wall(x);
  const around = 24, step = (2 * Math.PI) / around, radius = (1.3 * around) / Math.PI;
  for (let i = 0; i < 8; i++) for (let j = 0; j < around; j++) {
    const turn = about('y', (i / 2 + j) * step), out = turnBy(turn, [0, i * 2, radius]);
    bodies.push({ parts: one, at: [out[0] + 25, out[1] + lift, out[2]], turn });
  }
  return { gravity: G, bodies, joints: [], view: [[-20, 62, 128], [-44, 22, 0]] };
}

function pyramid(height: number): Stage {
  const bodies: BodySpec[] = [{ parts: box(100, 1, 100), at: [0, -1, 0], type: 'fixed' }], h = 0.975;
  for (let i = 0; i < height; i++) {
    const brick = i & 1 ? 1 : 0;
    const from = Math.trunc(i / 2), to = height - Math.trunc((i + 1) / 2);
    for (let j = from; j < to; j++) for (let k = from; k < to; k++) {
      bodies.push({ parts: box(h, h, h), at: [-height + 2.25 * j + brick, 1 + 2.5 * i, -height + 2.25 * k + brick], density: 1000 });
    }
  }
  const r = height * 2.2;
  return { gravity: G, bodies, joints: [], view: [[r * 1.15, r * 0.85, r * 1.15], [0, height * 0.55, 0]] };
}

function manyPyramids(count: number): Stage {
  const bodies: BodySpec[] = [ground(50, 0.1, count * 2 + 50)];
  for (let p = 0; p < count; p++) for (let i = 0; i < 20; i++) for (let j = i; j < 20; j++) {
    bodies.push({ parts: box(0.5, 0.5, 0.5), at: [i * 0.5 + (j - i) - 10, i + 0.5, (p - count / 2) * 4] });
  }
  return { gravity: G, bodies, joints: [], view: [[46, 30, count * 2 + 34], [0, 5, 0]] };
}

function compounds(layers: number): Stage {
  const n = 8, r = 0.2, bodies: BodySpec[] = [ground(50)];
  const parts: Part[] = [{ shape: { kind: 'box', half: [r * 10, r, r] } },
    { shape: { kind: 'box', half: [r, r * 10, r] }, at: [r * 10, r * 10, 0] }, { shape: { kind: 'box', half: [r, r * 10, r] }, at: [-r * 10, r * 10, 0] }];
  let lean = -n * r * 1.5;
  for (let j = 0; j < layers; j++) {
    for (let i = 0; i < n; i++) for (let k = 0; k < n; k++) bodies.push({ parts, at: [i * 5 - 4 + lean, j * 5 + 3.5, k * 2 - 4 + lean] });
    lean -= 0.05 * r * (n - 1);
  }
  return { gravity: G, bodies, joints: [], view: [[42, 34, 46], [12, 8, 2]] };
}

function groups(n: number): Stage {
  const bodies: BodySpec[] = [ground(5),
    { parts: box(1, 0.1, 1), at: [0, 1, 0], type: 'fixed', group: 1, touches: 1, color: 0x4fae6a },
    { parts: box(1, 0.1, 1), at: [0, 2, 0], type: 'fixed', group: 2, touches: 2, color: 0x4d83d6 }];
  // Rapier's floor is in every group and touches every group, as a body with no groups is here
  const mid = 0.2 * Math.trunc(n / 2);
  for (let j = 0; j < 4; j++) for (let i = 0; i < n; i++) for (let k = 0; k < n; k++) {
    const green = k % 2 === 0, bit = green ? 1 : 2;
    bodies.push({ parts: box(0.1, 0.1, 0.1), at: [i * 0.2 - mid, j * 0.2 + 2.5, k * 0.2 - mid], group: bit, touches: bit, color: green ? 0x4fae6a : 0x4d83d6 });
  }
  return { gravity: G, bodies, joints: [], view: [[4.6, 3.4, 4.6], [0, 1.1, 0]] };
}

function platforms(n: number): Stage {
  const r = 0.2, mid = 0.2 * n, bodies: BodySpec[] = [ground(10)];
  for (let i = 0; i < n; i++) for (let j = 0; j < n; j++) for (let k = 0; k < n; k++) {
    bodies.push({ parts: box(r, r, r), at: [i * 0.4 - mid, j * 0.4 + (j >= n / 2 ? 5 : 3), k * 0.4 - mid] });
  }
  const low = bodies.length, high = low + 1;
  bodies.push({ parts: box(2, r, 2), at: [0, 2.3, 0], type: 'kinematic', color: 0xe8a33d }, { parts: box(2, r, 2), at: [0, 5.3, 0], type: 'kinematic', color: 0xe8a33d });
  // Rapier sets the velocities after each step, so the first step moves nothing
  const a: V3 = [0, 2.3, 0], b: V3 = [0, 5.3, 0];
  let turnA = 0, turnB = 0;
  return { gravity: G, bodies, joints: [], view: [[9, 6.5, 9], [0, 2.6, 0]],
    tick(step, dt, act) {
      if (step === 0) return;
      const t = step * dt, y = Math.cos(t * 2), z = Math.sin(t) * 2;
      a[1] += y * dt; a[2] += z * dt; turnA += dt;
      b[1] -= y * dt; b[2] -= z * dt; turnB -= 0.5 * dt;
      act.move(low, a, about('y', turnA));
      act.move(high, b, about('y', turnB));
    } };
}

function damping(n: number): Stage {
  const bodies: BodySpec[] = [];
  for (let i = 0; i < n; i++) {
    const a = (i / n) * 2 * Math.PI, x = Math.sin(a), y = Math.cos(a);
    bodies.push({ parts: box(0.2, 0.2, 0.2), at: [x, y, 0], velocity: [x * 10, y * 10, 0], spin: [0, 0, 100], linearDamping: ((i + 1) / n) * 10, angularDamping: ((n - i) / n) * 10 });
  }
  return { gravity: [0, 0, 0], bodies, joints: [], view: [[1, 1, 20], [1, 1, 0]] };
}

function friction(): Stage {
  const turn = about('y', 0.3), push = turnBy(turn, [0, 0, 50]);
  return { gravity: G, joints: [], view: [[46, 26, 66], [14, 0, 32]], bodies: [
    { parts: box(100, 0.1, 100), at: [0, 0, 0], type: 'fixed', friction: 1.5 },
    { parts: box(2, 1, 3), at: [0, 1.1, 0], turn, velocity: push, friction: 1.5 }] };
}

function heavyChain(links: number): Stage {
  const r = 0.2, bodies: BodySpec[] = [], joints: JointSpec[] = [];
  for (let i = 0; i < links; i++) {
    const radius = i === links - 1 ? r * 10 : r, near = r * 1.1, far = radius + r * 0.1;
    bodies.push({ parts: ball(radius), at: [0, 0, i ? (i - 1) * 2 * near + near + far : 0], type: i ? 'dynamic' : 'fixed', extraIterations: 16, ...(i === links - 1 ? { color: 0xe0633f } : {}) });
    if (i) joints.push({ type: 'ball', a: i - 1, b: i, anchorA: i === 1 ? [0, 0, 0] : [0, 0, near], anchorB: i === 1 ? [0, 0, -near * 2] : [0, 0, -far] });
  }
  const l = links * 0.44;
  return { gravity: G, bodies, joints, view: [[l * 3.2 + 6, l * 0.2, l * 0.4], [0, -l * 0.45, 0]] }; // room for the ball at both ends of its swing
}

function heavyCube(levels: number): Stage {
  const len = 2, r = 0.2, out = len / 2 - r, cube = len * 2;
  const bodies: BodySpec[] = [{ parts: box(len, len, len), at: [0, -len - r, 0], type: 'fixed' }];
  for (let i = 0; i < levels; i++) {
    const y = i * r * 4, up = (i + 0.5) * r * 4;
    bodies.push({ parts: box(len / 2, r, r), at: [0, y, -out] }, { parts: box(len / 2, r, r), at: [0, y, out] },
      { parts: box(r, r, len / 2), at: [-out, up, 0] }, { parts: box(r, r, len / 2), at: [out, up, 0] });
  }
  bodies.push({ parts: box(cube / 2, cube / 2, cube / 2), at: [0, cube / 2 + (levels - 0.25) * r * 4, 0], extraIterations: 36, color: 0xe0633f });
  const h = levels * r * 4 + cube;
  return { gravity: G, bodies, joints: [], view: [[h * 1.35, h * 0.85, h * 1.35], [0, h * 0.34, 0]] };
}

/** A sheet of balls: `down` rows from a held edge. */
function sheet(n: number, type: 'ball' | 'fixed', held: (k: number) => boolean, place: (k: number, i: number) => V3, bodies: BodySpec[], joints: JointSpec[], anchors: { along: [V3, V3]; across: [V3, V3] }): void {
  const first = bodies.length;
  for (let k = 0; k < n; k++) for (let i = 0; i < n; i++) {
    const me = first + k * n + i, fixed = i === 0 && held(k);
    bodies.push({ parts: ball(0.4), at: place(k, i), type: fixed ? 'fixed' : 'dynamic', ...(fixed ? { color: 0x8b9098 } : {}) });
    if (i) joints.push({ type, a: me - 1, b: me, anchorA: anchors.along[0], anchorB: anchors.along[1] });
    if (k) joints.push({ type, a: me - n, b: me, anchorA: anchors.across[0], anchorB: anchors.across[1] });
  }
}

function ballSheet(n: number): Stage {
  const bodies: BodySpec[] = [], joints: JointSpec[] = [];
  sheet(n, 'ball', k => k % 4 === 0 || k === n - 1, (k, i) => [k, 0, i], bodies, joints, { along: [[0, 0, 0], [0, 0, -1]], across: [[0, 0, 0], [-1, 0, 0]] });
  return { gravity: G, bodies, joints, view: [[-n * 0.75, -n * 0.2, n * 1.35], [n * 0.5, -n * 0.42, n * 0.1]] };
}

function jointGrid(n: number): Stage {
  const bodies: BodySpec[] = [], joints: JointSpec[] = [];
  sheet(n, 'ball', () => true, (k, i) => [k, -i, 0], bodies, joints, { along: [[0, -0.5, 0], [0, 0.5, 0]], across: [[0.5, 0, 0], [-0.5, 0, 0]] });
  return { gravity: [0, -10, 0], bodies, joints, view: [[n * 0.5, -n * 0.35, n * 1.25], [n * 0.5, -n * 0.5, 0]] };
}

function fixedSheets(layers: number): Stage {
  const bodies: BodySpec[] = [], joints: JointSpec[] = [], n = 5;
  for (let m = 0; m < 10; m++) for (let l = 0; l < layers; l++) for (let j = 0; j < 5; j++) {
    sheet(n, 'fixed', k => k === 0 || k === n - 1, (k, i) => [j * 10 + k, l * 3, m * 7 + i], bodies, joints, { along: [[0, 0, 0], [0, 0, -1]], across: [[0, 0, 0], [-1, 0, 0]] });
  }
  return { gravity: G, bodies, joints, view: [[-26, layers * 1.4, 88], [26, layers * 1.35, 30]] };
}

function hingeChains(columns: number): Stage {
  const bodies: BodySpec[] = [], joints: JointSpec[] = [], shift = 2, one = box(0.4, 0.4, 0.4), n = 10;
  for (let l = 0; l < 4; l++) for (let j = 0; j < columns; j++) {
    const y = l * 60, x = j * 8;
    let parent = bodies.push({ parts: one, at: [x, y, 0], type: 'fixed', color: 0x8b9098 }) - 1;
    for (let i = 0; i < n; i++) {
      const z = i * 4 + 2, first = bodies.length;
      for (const at of [[x, y, z], [x + 2, y, z], [x + 2, y, z + 2], [x, y, z + 2]] as V3[]) bodies.push({ parts: one, at });
      const hinge = (a: number, b: number, axis: V3, anchorB: V3) => joints.push({ type: 'hinge', a, b, axis, anchorA: [0, 0, 0], anchorB });
      hinge(parent, first, [0, 0, 1], [0, 0, -shift]);
      hinge(first, first + 1, [1, 0, 0], [-shift, 0, 0]);
      hinge(first + 1, first + 2, [0, 0, 1], [0, 0, -shift]);
      hinge(first + 2, first + 3, [1, 0, 0], [shift, 0, 0]);
      parent = first + 3;
    }
  }
  const w = columns * 8;
  return { gravity: G, bodies, joints, view: [[w * 1.0 + 60, 95, 190], [w * 0.45, 75, 0]] };
}

function ropes(side: number): Stage {
  const bodies: BodySpec[] = [], joints: JointSpec[] = [], segments = 60;
  for (let i = 0; i < side; i++) for (let k = 0; k < side; k++) {
    // Rapier's top body has no shape; a small ball stands for it here (nothing reaches it)
    let parent = bodies.push({ parts: ball(0.2), at: [i * 4, 0, k * 4], type: 'fixed', group: 2, touches: 2, color: 0x8b9098 }) - 1;
    for (let s = 0; s < segments; s++) {
      const me = bodies.push({ parts: capsule(0.35, 0.1), at: [i * 4, -(s + 0.5), k * 4], velocity: [2, 0, 0] }) - 1;
      joints.push({ type: 'ball', a: parent, b: me, anchorA: s ? [0, -0.5, 0] : [0, 0, 0], anchorB: [0, 0.5, 0] });
      parent = me;
    }
  }
  const c = (side - 1) * 2;
  return { gravity: G, bodies, joints, view: [[c - 52, -14, c - 52], [c, -30, c]] };
}

function ragdolls(layers: number): Stage {
  const bodies: BodySpec[] = [{ parts: box(100, 1, 100), at: [0, -1, 0], type: 'fixed' }], joints: JointSpec[] = [];
  const lying: Q4 = about('z', -Math.PI / 2);
  const shirts = [0xc8553d, 0x3d6fc8, 0xe0b44a, 0x5fa66f, 0x9b6bb5, 0x4aa8a0];
  let count = 0;
  for (let layer = 0; layer < layers; layer++) for (let row = 0; row < 5; row++) for (let col = 0; col < 5; col++) {
    const o: V3 = [col * 2.2, 1.5 + layer * 2.6, row * 2.2], shirt = shirts[count++ % shirts.length], skin = 0xe3b594;
    // Dropped exactly upright a doll has no side to fall to: Rapier's rounding picks one, three-avbd keeps the balance
    // and stacks them like cards. So each gets its own small push, the same on both sides.
    const push: V3 = [0, 0, 0.15 * Math.sin(count * 2.4)];
    const part = (at: V3, parts: Part[], color: number, velocity?: V3) => ({ me: bodies.push({ parts, at: [o[0] + at[0], o[1] + at[1], o[2] + at[2]], color, ...(velocity ? { velocity } : {}) }) - 1, at });
    type Limb = ReturnType<typeof part>;
    const join = (a: Limb, b: Limb, at: V3, limits?: [number, number]) => {
      const local = (l: Limb): V3 => [at[0] - l.at[0], at[1] - l.at[1], at[2] - l.at[2]];
      joints.push({ type: limits ? 'hinge' : 'ball', a: a.me, b: b.me, anchorA: local(a), anchorB: local(b), ...(limits ? { axis: [0, 0, 1] as V3, limits } : {}) });
    };
    const arm: Part[] = [{ shape: { kind: 'capsule', half: 0.14, radius: 0.06 }, turn: lying }];
    const torso = part([0, 0, 0], capsule(0.3, 0.15), shirt, push);
    join(torso, part([0, 0.55, 0], ball(0.15), skin), [0, 0.42, 0]);
    for (const s of [-1, 1]) {
      const upper = part([s * 0.36, 0.25, 0], arm, shirt), fore = part([s * 0.7, 0.25, 0], arm, skin);
      const thigh = part([s * 0.09, -0.52, 0], capsule(0.16, 0.07), 0x46505e), shin = part([s * 0.09, -0.92, 0], capsule(0.16, 0.07), 0x46505e);
      join(torso, upper, [s * 0.19, 0.25, 0]);
      join(upper, fore, [s * 0.53, 0.25, 0], [0, 2.5]);
      join(torso, thigh, [s * 0.09, -0.33, 0]);
      join(thigh, shin, [s * 0.09, -0.72, 0], [0, 2.3]);
    }
  }
  return { gravity: G, bodies, joints, view: [[-9, 8.5, -9], [4.5, 2.6, 4.5]] };
}

function washer(n: number): Stage {
  const speed = (Math.PI / 180) * 25, step = Math.PI / 18, thin = 0.1 * step, parts: Part[] = [];
  const wedge = (inner: number, outer: number, from: number, to: number) => {
    const points: number[] = [];
    for (const z of [-10, 10]) for (const a of [from, to]) for (const r of [inner, outer]) points.push(r * Math.cos(a), r * Math.sin(a), z);
    parts.push({ shape: { kind: 'hull', points } });
  };
  for (let i = 0; i < 36; i++) {
    wedge(16, 18, i * step - thin, (i + 1) * step + thin);
    if (i % 9 === 0) wedge(14, 16, i * step, (i + 1) * step);
  }
  const bodies: BodySpec[] = [{ parts: box(60, 1, 60), at: [0, -1, 0], type: 'fixed' }, { parts, at: [0, 21, 0], type: 'kinematic', color: 0x9aa7b5 }];
  const a = 0.2 * (20 / n), side = n; // the same block of boxes at every scale, cut finer
  for (let x = 0; x < side; x++) for (let y = 0; y < side; y++) for (let z = 0; z < side; z++) {
    bodies.push({ parts: box(a, a, a), at: [4 * a * x - 2 * a * side, 4 * a * y - 2 * a * side + 21, 4 * a * z - 2 * a * side], density: 1000 });
  }
  return { gravity: [0, -10, 0], bodies, joints: [], view: [[17, 27, 50], [0, 19, 0]],
    tick(i, dt, act) { const t = (i + 1) * dt; act.move(1, [0.001 * t, 21 - 0.002 * t, 0], about('z', speed * t)); } };
}

function restitution(): Stage {
  const bodies: BodySpec[] = [{ parts: box(20, 1, 2), at: [0, -1, 0], type: 'fixed', restitution: 1 }];
  for (let j = 0; j < 2; j++) for (let i = 0; i <= 10; i++) bodies.push({ parts: ball(0.5), at: [(i - 5) * 2, 10 * (j + 1), 0], restitution: i / 10 });
  return { gravity: G, bodies, joints: [], view: [[0, 7, 30], [0, 8, 0]] };
}
function newtonCradle(): Stage {
  const bodies: BodySpec[] = [], joints: JointSpec[] = [], n = 5, radius = 0.5, length = 10 * radius;
  for (let i = 0; i < n; i++) {
    const x = i * 2.02 * radius;
    const hook = bodies.push({ parts: ball(0.08), at: [x, length, 0], type: 'fixed', color: 0x8b9098 }) - 1;
    const string: Part = { ...box(0.02, (length - radius) / 2, 0.02)[0], at: [0, (length + radius) / 2, 0] };
    const b = bodies.push({ parts: ball(radius), drawn: [string], at: [x, 0, 0], restitution: 1, ...(i === n - 1 ? { velocity: [7, 0, 0] as V3 } : {}) }) - 1;
    joints.push({ type: 'ball', a: hook, b, anchorA: [0, 0, 0], anchorB: [0, length, 0] });
  }
  return { gravity: G, bodies, joints, view: [[5, 4, 22], [2, 2.4, 0]] };
}
function sliders(columns: number): Stage {
  const bodies: BodySpec[] = [], joints: JointSpec[] = [], one = box(0.4, 0.4, 0.4), n = 5, d = Math.SQRT1_2;
  for (let m = 0; m < 8; m++) for (let l = 0; l < 8; l++) for (let j = 0; j < columns; j++) {
    const x = j * 4, y = l * n * 2, z = m * (n + 2);
    let parent = bodies.push({ parts: one, at: [x, y, z], type: 'fixed', color: 0x8b9098 }) - 1;
    for (let i = 0; i < n; i++) {
      const b = bodies.push({ parts: one, at: [x, y, z + i + 1] }) - 1;
      joints.push({ type: 'slider', a: parent, b, axis: i % 2 ? [-d, d, 0] : [d, d, 0], anchorA: [0, 0, 0], anchorB: [0, 0, -1], limits: [-2, 0] });
      parent = b;
    }
  }
  const w = columns * 4;
  return { gravity: G, bodies, joints, view: [[w * 0.95 + 70, 70, 130], [w * 0.5, 28, 20]] };
}

// --- The list ---------------------------------------------------------------------------------------

export interface Demo {
  id: string;
  /** Rapier's own name for it. */
  name: string;
  group: 'Collisions' | 'Dynamics' | 'Joints' | 'Stress tests' | 'Box3D scenes';
  /** Rapier's source, under examples3d/. */
  source: string;
  build(n: number): Stage;
  /** Values of the demo's count constant, small to large; `own` is Rapier's. */
  counts: number[];
  own: number;
  /** What the constant counts. */
  unit: string;
  /** How this differs from Rapier's demo, if it does. */
  note?: string;
}

const fixedSize = { counts: [1], own: 1, unit: '' };
export const DEMOS: Demo[] = [
  { id: 'domino', name: 'Domino', group: 'Collisions', source: 'domino3.rs', build: dominoes, counts: [500, 1000, 2000, 4000, 8000, 16000], own: 4000, unit: 'dominoes' },
  { id: 'keva', name: 'Keva tower', group: 'Collisions', source: 'keva3.rs', build: keva, counts: [1, 2, 3, 4, 5], own: 5, unit: 'storeys' },
  { id: 'platform', name: 'Platform', group: 'Collisions', source: 'platform3.rs', build: platforms, counts: [4, 6, 8, 10], own: 6, unit: 'boxes a side' },
  { id: 'compound', name: 'Compound', group: 'Collisions', source: 'compound3.rs', build: compounds, counts: [4, 8, 15, 30, 60], own: 15, unit: 'layers' },
  { id: 'groups', name: 'Collision groups', group: 'Collisions', source: 'collision_groups3.rs', build: groups, counts: [4, 8], own: 8, unit: 'boxes a side' },
  { id: 'damping', name: 'Damping', group: 'Dynamics', source: 'damping3.rs', build: damping, counts: [10, 20, 40], own: 10, unit: 'boxes' },
  { id: 'friction', name: 'Friction', group: 'Dynamics', source: 'debug_friction3.rs', build: friction, ...fixedSize },
  { id: 'restitution', name: 'Restitution', group: 'Dynamics', source: 'restitution3.rs', build: restitution, ...fixedSize },
  { id: 'cradle', name: 'Newton cradle', group: 'Dynamics', source: 'newton_cradle3.rs', build: newtonCradle, ...fixedSize },
  { id: 'heavy-chain', name: 'High mass ratio: chain', group: 'Dynamics', source: 'debug_chain_high_mass_ratio3.rs', build: heavyChain, counts: [9, 17, 33, 65], own: 17, unit: 'links',
    note: 'Rapier adds 16 solver iterations for this chain, as its demo does.' },
  { id: 'heavy-cube', name: 'High mass ratio: cube', group: 'Dynamics', source: 'debug_cube_high_mass_ratio3.rs', build: heavyCube, counts: [2, 4, 8], own: 4, unit: 'levels',
    note: 'Rapier adds 36 solver iterations for the cube, as its demo does.' },
  { id: 'joint-ball', name: 'Ball joints', group: 'Joints', source: 'stress_tests/joint_ball3.rs', build: ballSheet, counts: [25, 50, 100, 150], own: 100, unit: 'balls a side' },
  { id: 'joint-fixed', name: 'Fixed joints', group: 'Joints', source: 'stress_tests/joint_fixed3.rs', build: fixedSheets, counts: [2, 5, 10, 20], own: 10, unit: 'layers' },
  { id: 'joint-hinge', name: 'Revolute joints', group: 'Joints', source: 'stress_tests/joint_revolute3.rs', build: hingeChains, counts: [10, 25, 50, 100], own: 50, unit: 'chains a row' },
  { id: 'joint-slider', name: 'Prismatic joints', group: 'Joints', source: 'stress_tests/joint_prismatic3.rs', build: sliders, counts: [5, 10, 25, 50], own: 50, unit: 'chains a row' },
  { id: 'ropes', name: 'Ropes', group: 'Joints', source: 'stress_tests/ropes3.rs', build: ropes, counts: [2, 4, 8, 16], own: 8, unit: 'ropes a side' },
  { id: 'ragdolls', name: 'Ragdoll piles', group: 'Joints', source: 'stress_tests/ragdolls3.rs', build: ragdolls, counts: [1, 2, 5, 10, 20], own: 5, unit: 'layers of 25',
    note: "Rapier's web build has no limits for ball joints, so neck, shoulders and hips swing freely on both sides. Elbows and knees keep their limits. Each doll starts with a slight push, so none can balance upright." },
  { id: 'boxes', name: 'Boxes', group: 'Stress tests', source: 'stress_tests/boxes3.rs', build: boxes, counts: [5, 10, 14, 20, 25], own: 10, unit: 'boxes a side' },
  { id: 'balls', name: 'Balls', group: 'Stress tests', source: 'stress_tests/balls3.rs', build: balls, counts: [10, 14, 20, 28], own: 20, unit: 'balls a side' },
  { id: 'capsules', name: 'Capsules', group: 'Stress tests', source: 'stress_tests/capsules3.rs', build: capsules, counts: [12, 24, 47, 94], own: 47, unit: 'layers of 64' },
  { id: 'stacks', name: 'Stacks', group: 'Stress tests', source: 'stress_tests/stacks3.rs', build: stacks, counts: [6, 9, 12, 16], own: 12, unit: 'rows high' },
  { id: 'pyramid', name: 'Pyramid', group: 'Stress tests', source: 'stress_tests/pyramid3.rs', build: pyramid, counts: [10, 20, 30, 40, 50], own: 50, unit: 'rows high' },
  { id: 'many-pyramids', name: 'Many pyramids', group: 'Stress tests', source: 'stress_tests/many_pyramids3.rs', build: manyPyramids, counts: [5, 10, 20, 40, 80], own: 40, unit: 'pyramids' },
  { id: 'washer', name: 'Washer', group: 'Box3D scenes', source: 'b3d_washer.rs', build: washer, counts: [10, 15, 20, 28], own: 20, unit: 'boxes a side',
    note: 'Other sizes cut the same load finer or coarser.' },
  { id: 'joint-grid', name: 'Joint grid', group: 'Box3D scenes', source: 'b3d_joint_grid.rs', build: jointGrid, counts: [25, 50, 100, 150], own: 100, unit: 'balls a side' },
];

export const demo = (id: string): Demo => {
  const found = DEMOS.find(d => d.id === id);
  if (!found) throw new Error(`Unknown demo ${id}`);
  return found;
};

/** Rapier demos this page does not run yet, and what each waits for. */
export const WAITING: { name: string; needs: string }[] = [
  { name: 'Rope joints', needs: 'rope joints and a character controller' },
  { name: 'Character controller', needs: 'a character controller' },
  { name: 'Vehicle controller', needs: 'a vehicle controller' },
  { name: 'Vehicle joints', needs: 'joints with chosen free axes' },
  { name: 'Locked rotations', needs: 'axis locks' },
  { name: 'One-way platforms', needs: 'one-way contacts' },
  { name: 'Voxels', needs: 'voxel shapes' },
  { name: 'Inverse kinematics', needs: 'multibody joints' },
];
