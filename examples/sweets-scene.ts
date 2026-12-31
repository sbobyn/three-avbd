// The scene of examples/sweets.html: a glass jar of jelly beans (capsules) and cut-sugar gems (convex hulls) on a tray, at
// their true size, and the jar's motion as it tips. The jar's staves and foot are hulls too, so every bean in it rests on
// hulls. The jar is a single compound. Lengths here are in centimetres. No DOM or Three.js, so tests-gpu can run it.
import { type Body, convexHull, type HullShape, type Quat, type Vec3, type World } from 'three-avbd';

const CM = 0.01, metres = (v: readonly number[]): Vec3 => [v[0] * CM, v[1] * CM, v[2] * CM];
/** World.create's options for it: a sweet is 2 cm long. */
export const WORLD = { units: { length: 0.02 }, dt: 1 / 240, requireHulls: true } as const;
export const RATE = 240, SWEETS = 255, BODIES = SWEETS + 40;
export const BEAN = { radius: 0.56, half: 0.5 };
/** Inside radius (to the middle of a stave), height, wall and floor thickness; it stands `x` along the tray. */
export const JAR = { radius: 4.7, height: 12.5, wall: 0.35, floor: 0.7, staves: 15, x: -9 };
/** The tray's inside, its rim and its board's thickness. */
export const TRAY = { long: 38, wide: 23, rim: 1.3, edge: 1, board: 0.9 };

/** A stone cut in rings of points: [radius, height] each, `sides` round, every other ring turned by half a side. */
const cut = (sides: number, rings: readonly (readonly [number, number, number?])[], stretch = 1): HullShape => convexHull(rings.flatMap(([r, y, turn = 0]) =>
  r === 0 ? [0, y * CM, 0] : Array.from({ length: sides }, (_, i) => { const a = ((i + 0.5 + turn) / sides) * 2 * Math.PI; return [r * stretch * Math.cos(a) * CM, y * CM, r * Math.sin(a) * CM]; }).flat()))!;
/** Brilliant, emerald cut, trillion and a boiled-sweet barrel, of few faces: a hull pair's cost grows with both hulls' edges. */
export const makeGems = (): HullShape[] => [
  cut(6, [[0.68, 0.5], [1.05, 0.14], [0, -0.8]]),
  cut(4, [[0.72, 0.5], [1.05, 0.12], [0.5, -0.6]], 1.35),
  cut(3, [[0.7, 0.5], [1.22, 0.12], [0, -0.7]]),
  cut(6, [[0.95, 0.5], [0.95, -0.5]]),
];

const mul = (a: Quat, b: Quat): Quat => [
  a[3] * b[0] + a[0] * b[3] + a[1] * b[2] - a[2] * b[1], a[3] * b[1] - a[0] * b[2] + a[1] * b[3] + a[2] * b[0],
  a[3] * b[2] + a[0] * b[1] - a[1] * b[0] + a[2] * b[3], a[3] * b[3] - a[0] * b[0] - a[1] * b[1] - a[2] * b[2]];
const turned = (q: Quat, v: readonly number[]): Vec3 => { const p = mul(mul(q, [v[0], v[1], v[2], 0]), [-q[0], -q[1], -q[2], q[3]]); return [p[0], p[1], p[2]]; };
const smooth = (a: number, b: number, x: number): number => { const t = Math.min(1, Math.max(0, (x - a) / (b - a))); return t * t * (3 - 2 * t); };

/**
 * Where the jar's floor centre is, and its turn, when tipped by `angle` (radians): over the edge of its foot until it lies
 * down, then raised so its mouth clears the tray.
 */
export function jarPose(angle: number): { at: Vec3; turn: Quat } {
  const out = JAR.radius + JAR.wall, turn: Quat = [0, 0, -Math.sin(angle / 2), Math.cos(angle / 2)];
  // The lowest of the four corners of its outline, with the foot's edge at the origin
  const corners = [[0, 0], [-2 * out, 0], [0, JAR.height], [-2 * out, JAR.height]].map(([x, y]) => turned(turn, [x, y, 0])[1]);
  const lift = -Math.min(...corners) + 8 * smooth(1.6, 2.1, angle), foot = turned(turn, [-out, 0, 0]);
  return { at: [JAR.x + out + foot[0], lift + foot[1], foot[2]], turn };
}

const staves = (height: number, bottom: number): number[][] => Array.from({ length: JAR.staves }, (_, i) => {
  // From the middle of the stave to its corners, so the glass drawn round inside the staves touches every one
  const out = 1 / Math.cos(Math.PI / JAR.staves), points: number[] = [];
  for (const r of [JAR.radius * out, (JAR.radius + JAR.wall) * out]) for (const y of [bottom, height]) for (const k of [i - 0.5, i + 0.5]) {
    const a = (k / JAR.staves) * 2 * Math.PI;
    points.push(...metres([r * Math.cos(a), y, r * Math.sin(a)]));
  }
  return points;
});

export interface Sweets { beans: Body[]; gems: { shape: HullShape; bodies: Body[] }[]; jar: Body[]; /** Tip the jar to this angle over the next step or update. */ tip(angle: number): void; /** Every sweet back in the jar, as it was when it had been filled. */ refill(): void }

/** Builds it and lets the jar fill: about four seconds of steps. */
export async function buildSweets(world: World, gems = makeGems(), jarMode: 'compound' | 'separate' = 'compound'): Promise<Sweets> {
  const wood = { fixed: true, friction: 0.45 }, { long, wide, rim, edge, board } = TRAY;
  world.addBox({ size: metres([400, 2, 400]), position: metres([0, -1 - board, 0]), ...wood });
  world.addBox({ size: metres([long + 2 * edge, board, wide + 2 * edge]), position: metres([0, -board / 2, 0]), ...wood });
  for (const s of [-1, 1]) {
    world.addBox({ size: metres([long + 2 * edge, rim, edge]), position: metres([0, rim / 2, s * (wide + edge) / 2]), ...wood });
    world.addBox({ size: metres([edge, rim, wide]), position: metres([s * (long + edge) / 2, rim / 2, 0]), ...wood });
  }
  const glass = { fixed: true, friction: 0.2 }, stand = metres(jarPose(0).at);
  const foot = Array.from({ length: JAR.staves }, (_, i) => { const a = ((i + 0.5) / JAR.staves) * 2 * Math.PI, r = (JAR.radius + JAR.wall) / Math.cos(Math.PI / JAR.staves); return [0, JAR.floor].flatMap((y) => metres([r * Math.cos(a), y, r * Math.sin(a)])); }).flat();
  const parts = [foot, ...staves(JAR.height, JAR.floor)];
  // Separate staves are the comparison for scripts/compound-jar.ts. Either way the pivot is the floor centre.
  const glassBodies = jarMode === 'separate'
    ? parts.map((points) => world.addHull({ points, position: stand, ...glass })!)
    : [world.addCompound({ parts: parts.map((points) => ({ shape: 'hull', points })), position: stand, ...glass })!];
  const jar = glassBodies.map((body) => {
    // The body's centre of mass and turn in that frame
    return { body, middle: [body.position[0] - stand[0], body.position[1] - stand[1], body.position[2] - stand[2]] as Vec3, own: [...body.rotation] as Quat };
  });
  // A chute above it while it fills
  const chute = staves(75, 0).map((points) => world.addHull({ points, position: metres([JAR.x, JAR.height + 0.05, 0]), ...glass })!);
  let seed = 11;
  const rand = (): number => (seed = (seed * 1664525 + 1013904223) >>> 0) / 2 ** 32;
  const beans: Body[] = [], stones = gems.map((shape) => ({ shape, bodies: [] as Body[] }));
  for (let i = 0; i < SWEETS; i++) {
    const layer = Math.floor(i / 13), k = i % 13, r = k < 1 ? 0 : k < 5 ? 1.75 : 3.35, a = (k < 1 ? 0 : k < 5 ? (k - 1) / 4 : (k - 5) / 8) * 2 * Math.PI + layer * 0.7;
    const position = metres([JAR.x + r * Math.cos(a), 2 + layer * 2.5, r * Math.sin(a)]), u = [rand() - 0.5, rand() - 0.5, rand() - 0.5, rand() - 0.5], l = Math.hypot(...u), rotation = u.map((x) => x / l) as Quat;
    // A little drag, for the beans would roll to the ends of the tray
    const damping = { linear: 0.15, angular: 1.6 };
    if (rand() < 0.55) beans.push(world.addCapsule({ radius: BEAN.radius * CM, halfLength: BEAN.half * CM, position, rotation, friction: 0.35, damping })!);
    else { const set = stones[Math.floor(rand() * stones.length)]; set.bodies.push(world.addHull({ shape: set.shape, position, rotation, friction: 0.4, damping })!); }
  }
  for (let i = 0; i < 4 * RATE; i++) { world.step(); if (i % 40 === 39) await world.read(); }
  for (const stave of chute) stave.remove();
  for (let i = 0; i < RATE / 2; i++) world.step();
  await world.read();
  const filled = [...jar.map((stave) => stave.body), ...beans, ...stones.flatMap((set) => set.bodies)].map((body) => ({ body, position: [...body.position] as Vec3, rotation: [...body.rotation] as Quat }));
  return {
    beans, gems: stones, jar: jar.map((stave) => stave.body),
    tip(angle) {
      const { at, turn } = jarPose(angle);
      for (const { body, middle, own } of jar) { const arm = turned(turn, middle); body.moveTo([at[0] * CM + arm[0], at[1] * CM + arm[1], at[2] * CM + arm[2]], mul(turn, own)); }
    },
    refill() { for (const { body, position, rotation } of filled) body.set({ position, rotation, velocity: [0, 0, 0], angularVelocity: [0, 0, 0] }); },
  };
}
