// Hair evaluation viewer (STE-3657, docs/RODS_DESIGN.md §8): the evaluation's head-shake scene live, for arm A (guide
// strands), arm B (a hair mesh's columns) or both side by side, built by examples/hair-eval-scene.ts as
// scripts/hair-eval.ts builds it. Reached by URL only (not in the gallery or the Vite build: hair is v0.6 work, and arm B
// is for the owner's review, §8.7).
//
// Stepping follows the script: each step sets the head's target to the timeline's pose for that step's time, then
// World.step(); at most two steps a frame and two frames of steps on the GPU (hair-eval-pacing.ts), so a slow GPU runs
// the scene in slow motion, never with bigger steps.
// Live metrics (opt-in) read every particle back once a second without holding stepping: a read is taken at the step
// boundary it is asked at. The step timer (opt-in) drains the queue and holds drawing for its 10-step block, at most
// TIMER_HOLD.
//
// The old line meshes (the Hair control's last entry, with the Draw control) are the simulated curves and the drawn
// strands as line meshes whose vertices read their particles (and, for a drawn strand, the head's rotation) from the
// solver's body buffer in the vertex shader. The drawn strands are all V = 20,000 of them, or the 1,000 that M5 and M6
// sample, weighted as the script's draw() weights them. Each mesh is made the first time it is shown (2026-12-10: every
// build made all three, 0.4–1.0 s of weighting and 32 MB of attributes an arm for A, for a view that is off by default).
//
// Encoding (2026-12-10, scripts/hair-viewer-probe.ts cost, M4 Max, headless Dawn). The page's Worlds turn on library
// opt-ins, ENCODINGS below: a B small step encoded 575 dispatches, 515 of them indirect (8 µs each on the host) and
// 371 of them empty, 4.6 ms of host time a step and 4.3 ms on the GPU. With `?encode=viewer` it is 229 and 5,
// 0.44 ms and 3.2 ms: the three dispatch options leave the positions at step 1,200 the same to the bit (both arms,
// both sizes), and colour compaction does too except for B large. The page's own encoding ('fast') also freezes the
// colouring, which the host makes itself (4 colours for the hair mesh, where the GPU's needs 12): 102 dispatches,
// 0.24 ms and 1.4 ms. It solves the particles in another order, so its hair is not the scored run's hair to the bit
// (docs/FINDINGS.md 2026-12-10). `?encode=default` builds the Worlds as the scored script does.
//
// Rebuilds (2026-12-10, scripts/hair-viewer-probe.ts, M4 Max): a build was 1–29 s of main-thread work, most of it the
// library measuring rest lengths (World.endPosition copies the whole set per end); the scene now passes them, and a build
// is 0.3–1.5 s (A at 5,000 guides the longest). It still yields to the page between stages and says which one is running. The old worlds are destroyed before the new ones are made (A and B large
// together hold 651 MB), and readings in flight on them are dropped, never awaited. Checked in a browser by the lead on
// 2026-12-10 (Apple metal-3, 120 Hz): it renders correctly.
//
// The hair look (2026-12-10, RODS_DESIGN §8.10): render-time strands, shading, light maps, the cage and the sculpted
// head come from examples/hair-look-*.ts. Their controls write shared uniforms (no rebuild) except the coarse hair mesh,
// which rebuilds arm B through the same builder with HairEvalSpec.grid and its own groom.
//
// Arm S (2026-12-11, RODS_DESIGN §8.13): the per-strand Stable Cosserat Rods kernel (src/hair/, §8.12) on the same
// guides, built by examples/hair-strand-arm.ts with no World: one dispatch a step, its positions buffer drawn directly by
// the render-time hair. Its substeps × iterations and initial guess change live (no rebuild); its guide count (the
// scaling slider) and damping rebuild it. Each arm's line shows its GPU time a step (timestamps: the kernel's pass, or the
// World's step by phase) and the host time of its encode and submit. Arm A can be built with the library's opt-in
// inertial particle guess (World particleGuess, §8.13; ?aguess=inertial), which the scored scene does not use.

import { attribute, color, cross, mix, storage, uint } from 'three/tsl';
import * as THREE from 'three/webgpu';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
import { BodyMesh, recommendedLimits, World, type WorldOptions } from '../src/lib/index.ts';
import { B_POS, B_ROT, BODY_FLOATS } from '../src/lib/advanced.ts';
import { StepPacer } from './hair-eval-pacing.ts';
import { APPROVED_DAMPING, type BuildStage, type Built, buildHairEval, type DrawWeights, DT, GRIDS, GUIDE_COUNTS, HZ, phaseAt, scoredSpec, SEGMENTS, segmentLengths, type Size, stepTo, V, VERTS } from './hair-eval-scene.ts';
import { releaseRenderer, requireWebGpu, startExample } from './startup.ts';
import { mountLookControls } from './hair-look-controls.ts';
import { COARSE_GRIDS, coarseGroom, meshSource } from './hair-look-mesh.ts';
import { createHairLook, createLookShared, type HairInput, type HairLook, vertexBudget, worldHairInput } from './hair-look-strands.ts';
import { buildStrandArm, proxyMeshes, STRAND_CHOICES, STRAND_GUIDES, STRAND_SETTINGS, type StrandArm, type StrandStage } from './hair-strand-arm.ts';

const status = document.getElementById('status')!;
const armButtons = [...document.querySelectorAll<HTMLButtonElement>('#arms button')];
const sizeButtons = [...document.querySelectorAll<HTMLButtonElement>('#sizes button')];
const dampingBox = document.getElementById('damping') as HTMLInputElement;
const dampingRate = document.getElementById('dampingRate') as HTMLInputElement;
const dampingText = document.getElementById('dampingText') as HTMLOutputElement;
const showSelect = document.getElementById('show') as HTMLSelectElement;
const pauseButton = document.getElementById('pause') as HTMLButtonElement;
const restartButton = document.getElementById('restart') as HTMLButtonElement;
const metricsBox = document.getElementById('metrics') as HTMLInputElement;
const timingBox = document.getElementById('timing') as HTMLInputElement;
const strandSetting = document.getElementById('strandSetting') as HTMLSelectElement;
const strandGuess = document.getElementById('strandGuess') as HTMLSelectElement;
const strandGuides = document.getElementById('strandGuides') as HTMLInputElement;
const strandGuidesText = document.getElementById('strandGuidesText') as HTMLOutputElement;
const aGuessBox = document.getElementById('aGuess') as HTMLInputElement;
const startup = startExample(status);

/** The page's arms: A and B are World arms (examples/hair-eval-scene.ts), S the per-strand kernel (hair-strand-arm.ts). */
type Arm = 'A' | 'B' | 'S';
type View = Arm | 'AB' | 'AS' | 'BS';
/** Each view's arms, left to right as the camera first looks. */
const VIEWS: Record<View, Arm[]> = { A: ['A'], B: ['B'], S: ['S'], AB: ['A', 'B'], AS: ['A', 'S'], BS: ['B', 'S'] };
type OldLines = 'curves' | 'samples' | 'all';
/** Most steps one frame runs (two make a 60 Hz frame). */
const MAX_STEPS = 2;
/** Side by side, each arm's head is this far from the middle (m): A at −x, which is on the left seen from the front, as the camera first looks. */
const APART = 0.42;
const LIMITS = { stretch: 0.02, speed: 0.05 } as const; // M3's gates (§8.6)
/** Most frames of steps submitted and not yet finished by the GPU (hair-eval-pacing.ts). */
const MAX_IN_FLIGHT = 2;
/**
 * What the page's Worlds add to the scene's options, by `?encode=`: library opt-ins that change what a step encodes.
 * - 'viewer': the scene has no rigid body with mass, so the rigid primal is skipped; the primal and dual are
 *   dispatched directly, sized from the World's counters readback (an indirect dispatch costs 8 µs of host time in
 *   Dawn, a direct one 0.4); and colour compaction keeps one stray particle from holding 10 spare colours open in arm
 *   B (cap 25 → 15). The first three are bit-identical by design, and measured so here. Compaction is another valid
 *   colouring: at step 1,200 the positions are the same to the bit for A small, A large and B small, and differ for
 *   B large.
 * - 'fast' (the page's own): also the colouring frozen (no colouring pass, no empty colour) on the host's slot-order
 *   colouring (2 colours for the guides, 4 for the hair mesh), and the guides solved one dispatch an iteration (the
 *   library leaves the hair mesh's tets on the default primal). Another order of the same solve.
 * - 'default': none. The scored script uses none of them.
 */
type Encoding = 'fast' | 'viewer' | 'default';
const VIEWER_DISPATCH = { directPrimal: true, directDual: true, skipRigidPrimal: true } as const;
const ENCODINGS: Record<Encoding, Pick<WorldOptions, 'dispatch' | 'rotatingCompaction'>> = {
  fast: { dispatch: { ...VIEWER_DISPATCH, staticColors: true, greedyColors: true, blockPrimal: true }, rotatingCompaction: true },
  viewer: { dispatch: VIEWER_DISPATCH, rotatingCompaction: true },
  default: {},
};
/** The step timer holds drawing at most this long (ms); past it the page draws again and the reading is dropped. */
const TIMER_HOLD = 1000;
const fmt = (n: number) => n.toLocaleString('en-US');
const LABEL: Record<Arm, string> = { A: 'A, guide strands', B: 'B, hair mesh', S: 'S, strand kernel' };
const STAGES: Record<BuildStage | StrandStage | 'drawing', string> = {
  records: 'making the kernel\'s records', solver: 'making the kernel (shader and buffers)',
  groom: 'laying out the groom', world: 'creating the World (shaders and buffers)', bodies: 'adding the head', particles: 'adding particles (library)',
  pins: 'pinning the roots (library)', rows: 'adding stretch rows (library)', rods: 'adding rod elements (library)', neighbours: 'finding neighbours',
  mesh: 'making the hair mesh', lateral: 'adding lateral rows (library)', tets: 'making tets', addTets: 'adding tets (library)', samples: 'weighting sample strands',
  drawing: 'making the hair',
};

/**
 * The settings a build is made from (coarse: arm B on the coarse scalp-extruded hair mesh, hair-look-mesh.ts; encode:
 * ENCODINGS, or the scored script's Worlds with `?encode=default`; guides, substeps, iterations, guess:
 * arm S's; aGuess: arm A's World particleGuess).
 */
interface Settings {
  view: View; size: Size; damping: number | null; coarse: boolean; encode: Encoding;
  guides: number; substeps: number; iterations: number; guess: 'inertial' | 'adaptive'; aGuess: 'adaptive' | 'inertial';
}

/** One arm's simulation, as the page steps and reads it. */
interface Sim {
  /** Advance to step n (time n·DT). */
  step(n: number): void;
  /** Every vertex's position and velocity, 3 a vertex. */
  read(): Promise<{ x: Float32Array; v: Float32Array }>;
  readonly error: Error | null;
  readonly queue: GPUQueue;
  /** GPU time of one step (ms), by timestamps, to `done`; never called back without them. */
  timeNextStep(done: (ms: number) => void): void;
  destroy(): void;
}

/** One arm's simulation, what draws it, and its live readings. */
interface Run {
  arm: Arm;
  sim: Sim;
  /** The World arm's build (A, B), or arm S's. */
  built: Built | null;
  strands: StrandArm | null;
  /** What its hair is drawn from. */
  input: HairInput;
  curves: number;
  group: THREE.Group;
  /** The old line meshes, each made the first time it is shown. */
  old: Record<OldLines, THREE.LineSegments | null>;
  /** The render-time hair, cage and sculpted head (hair-look-strands.ts), and the collision sphere's mesh. */
  look: HairLook;
  sphere: THREE.Object3D;
  disposables: { dispose(): void }[];
  rest: number[];
  /** How long the build took (s), and its slowest stage. */
  buildNote: string;
  /** Steps taken (the next step is n + 1). */
  n: number;
  shown: { stretch: number; peak: number; speed: number; atMark: number | null; markCycle: number; stepMs: number | null };
  /** GPU ms a step (timestamps; null until read or without them), and host ms of each step's encode and submit (this window, the last). */
  costs: { gpuMs: number | null; encode: number; encodes: number; encodeMs: number | null };
}

/** A World arm's Sim. */
function worldSim(built: Built): Sim {
  const world = built.world;
  return {
    step: (n) => stepTo(built, n),
    async read() {
      await world.read();
      if (world.error) throw world.error;
      return { x: built.set.positions, v: built.set.velocities };
    },
    get error() { return world.error; },
    queue: world.device.queue,
    timeNextStep: (done) => world.solver.profileNextStep((p) => done(p.total)),
    destroy: () => world.destroy(),
  };
}

/** Arm S's Sim: the kernel's step, its readback, and its pass timestamps. */
function strandSim(arm: StrandArm): Sim {
  let waiting: ((ms: number) => void) | null = null;
  let reading = false;
  return {
    step(n) {
      arm.step(n);
      if (!waiting || reading || !arm.solver.timestamped) return;
      const done = waiting;
      waiting = null;
      reading = true;
      // Every frame since the last reading is timed; their mean is what is shown
      arm.solver.gpuTimes().then((ms) => { reading = false; if (ms.length) done(ms.reduce((a, b) => a + b, 0) / ms.length); }, () => { reading = false; });
    },
    read: () => arm.read(),
    error: null,
    queue: arm.solver.device.queue,
    timeNextStep: (done) => { waiting = done; },
    destroy: () => arm.destroy(),
  };
}

/** The body buffer as a storage node, and a slot's position or rotation in it. */
function bodyBuffer(world: World) {
  if (!world.bodyAttribute) throw new Error('hair-eval: the World has no body attribute (made without a renderer?)');
  const perBody = BODY_FLOATS / 4;
  const bodies = storage(world.bodyAttribute, 'vec4', world.solver.bodyCapacity * perBody).toReadOnly();
  return {
    pos: (slot: THREE.Node<'float'>) => bodies.element(uint(slot).mul(perBody).add(B_POS / 4)).xyz,
    rot: (slot: number) => bodies.element(uint(slot * perBody + B_ROT / 4)),
  };
}

/** Every simulated curve as line segments between its vertices (read through the arm's HairInput), coloured root to tip. */
function curveLines(input: HairInput, root: number, tip: number): THREE.LineSegments {
  const n = input.curves * VERTS;
  const vertex = new Float32Array(n);
  const along = new Float32Array(n);
  const index = new Uint32Array(2 * input.curves * SEGMENTS);
  let t = 0;
  for (let i = 0; i < n; i++) {
    vertex[i] = i;
    along[i] = (i % VERTS) / SEGMENTS;
    if (i % VERTS < SEGMENTS) { index[t++] = i; index[t++] = i + 1; }
  }
  if (!(n - 1 < 2 ** 24)) throw new RangeError('hair-eval: a vertex index does not fit a vertex attribute exactly');
  const geometry = new THREE.BufferGeometry();
  geometry.setAttribute('position', new THREE.Float32BufferAttribute(new Float32Array(3 * n), 3));
  geometry.setAttribute('hairVertex', new THREE.Float32BufferAttribute(vertex, 1));
  geometry.setAttribute('hairAlong', new THREE.Float32BufferAttribute(along, 1));
  geometry.setIndex(new THREE.BufferAttribute(index, 1));
  const material = new THREE.LineBasicNodeMaterial();
  material.positionNode = input.point(attribute('hairVertex', 'float'));
  material.colorNode = mix(color(root), color(tip), attribute('hairAlong', 'float'));
  const lines = new THREE.LineSegments(geometry, material);
  lines.frustumCulled = false;
  return lines;
}

/**
 * Drawn strands as line segments: each vertex the weighted sum of up to four simulated curves' vertices at the same
 * place along them, plus its strand's offset turned by the head's rotation, as the script's draw(x, q) makes it. Each
 * strand's colour is scaled a little (a fixed hash of its number), so neighbouring strands can be told apart.
 */
function drawnLines(built: Built, strands: DrawWeights[], root: number, tip: number): THREE.LineSegments {
  const n = strands.length * VERTS;
  const slots = new Float32Array(4 * n);
  const weights = new Float32Array(4 * n);
  const offsets = new Float32Array(3 * n);
  const along = new Float32Array(n);
  const tint = new Float32Array(n);
  const index = new Uint32Array(2 * strands.length * SEGMENTS);
  let t = 0;
  strands.forEach(({ idx, w, offset }, s) => {
    const shade = 0.7 + 0.5 * (((s * 2654435761) >>> 0) / 2 ** 32);
    for (let k = 0; k < VERTS; k++) {
      const v = s * VERTS + k;
      for (let m = 0; m < 4; m++) {
        // Arm A blends three guides: the fourth weight is 0 on the first guide's slot
        slots[4 * v + m] = built.set.slot(idx[Math.min(m, idx.length - 1)] * VERTS + k);
        weights[4 * v + m] = m < w.length ? w[m] : 0;
      }
      offsets.set(offset, 3 * v);
      along[v] = k / SEGMENTS;
      tint[v] = shade;
      if (k < SEGMENTS) { index[t++] = v; index[t++] = v + 1; }
    }
  });
  const geometry = new THREE.BufferGeometry();
  geometry.setAttribute('position', new THREE.Float32BufferAttribute(new Float32Array(3 * n), 3));
  geometry.setAttribute('hairSlots', new THREE.Float32BufferAttribute(slots, 4));
  geometry.setAttribute('hairWeights', new THREE.Float32BufferAttribute(weights, 4));
  geometry.setAttribute('hairOffset', new THREE.Float32BufferAttribute(offsets, 3));
  geometry.setAttribute('hairAlong', new THREE.Float32BufferAttribute(along, 1));
  geometry.setAttribute('hairTint', new THREE.Float32BufferAttribute(tint, 1));
  geometry.setIndex(new THREE.BufferAttribute(index, 1));
  const material = new THREE.LineBasicNodeMaterial();
  const body = bodyBuffer(built.world);
  const s = attribute('hairSlots', 'vec4');
  const w = attribute('hairWeights', 'vec4');
  const blend = body.pos(s.x).mul(w.x).add(body.pos(s.y).mul(w.y)).add(body.pos(s.z).mul(w.z)).add(body.pos(s.w).mul(w.w));
  // The offset turned by the head's unit quaternion q = (u, w): v + 2w(u × v) + 2u × (u × v)
  const q = body.rot(built.head.index);
  const v = attribute('hairOffset', 'vec3');
  const turn = cross(q.xyz, v).mul(2);
  material.positionNode = blend.add(v.add(turn.mul(q.w)).add(cross(q.xyz, turn)));
  material.colorNode = mix(color(root), color(tip), attribute('hairAlong', 'float')).mul(attribute('hairTint', 'float'));
  const lines = new THREE.LineSegments(geometry, material);
  lines.frustumCulled = false;
  return lines;
}

/**
 * The URL's settings (?arm=A|B|S|AB|AS|BS, ?size=small|large, ?damping=<rate>; damping=0 or absent: off;
 * ?encode=viewer|default; arm S: ?guides=<2,000–100,000>, ?steps=<substeps>x<iterations>, ?guess=adaptive; ?aguess=inertial).
 */
function fromUrl(): Settings {
  const q = new URLSearchParams(location.search);
  const view = (Object.keys(VIEWS) as View[]).find((v) => v === q.get('arm')) ?? 'AB';
  const size = q.get('size') === 'large' ? 'large' : 'small';
  const rate = Number(q.get('damping'));
  const guides = Math.round(Number(q.get('guides')) / STRAND_GUIDES.step) * STRAND_GUIDES.step;
  const [substeps, iterations] = STRAND_CHOICES.find(([k, n]) => q.get('steps') === `${k}x${n}`) ?? [STRAND_SETTINGS.paper.substeps, STRAND_SETTINGS.paper.iterations];
  return {
    view, size, damping: Number.isFinite(rate) && rate > 0 ? rate : null, coarse: q.get('mesh') === 'coarse', encode: q.get('encode') === 'default' ? 'default' : q.get('encode') === 'viewer' ? 'viewer' : 'fast',
    guides: guides >= STRAND_GUIDES.min && guides <= STRAND_GUIDES.max ? guides : GUIDE_COUNTS.small, substeps, iterations,
    guess: q.get('guess') === 'adaptive' ? 'adaptive' : 'inertial', aGuess: q.get('aguess') === 'inertial' ? 'inertial' : 'adaptive',
  };
}

/** Resolves after the page has drawn a frame (a timeout after the next animation frame runs after its paint). */
const nextPaint = () => new Promise<void>((resolve) => requestAnimationFrame(() => setTimeout(resolve, 0)));
const message = (error: unknown) => (error instanceof Error ? error.message : String(error));

try {
  requireWebGpu();
  const renderer = startup.own(new THREE.WebGPURenderer({ antialias: true, requiredLimits: await recommendedLimits() }), releaseRenderer);
  await renderer.init();
  renderer.setPixelRatio(Math.min(devicePixelRatio, 2));
  renderer.setSize(innerWidth, innerHeight);
  document.body.append(renderer.domElement);
  // A lost device ends the page with its reason (not a freeze); at shutdown the scope has already stopped
  const gpuDevice = (renderer.backend as unknown as { device?: GPUDevice }).device;
  if (gpuDevice) startup.guard(gpuDevice.lost.then((info) => { if (!startup.stopped) throw new Error(`the GPU device was lost (${info.reason}${info.message ? `: ${info.message}` : ''})`); }));

  const scene = new THREE.Scene();
  scene.background = new THREE.Color(0x15181d);
  const camera = new THREE.PerspectiveCamera(40, innerWidth / innerHeight, 0.02, 50);
  const controls = startup.own(new OrbitControls(camera, renderer.domElement), (c) => c.dispose());
  controls.target.set(0, 1.42, 0);
  scene.add(new THREE.HemisphereLight(0xe8eeff, 0x3a3228, 1.6));
  const sun = new THREE.DirectionalLight(0xffffff, 2.2);
  sun.position.set(1, 3, -2);
  scene.add(sun);
  // The render-time hair's shared uniforms, light maps and noise; its controls rebuild only for the coarse mesh
  const lookShared = startup.own(createLookShared(), (s) => s.dispose());

  let settings = fromUrl();
  let paused = false;
  /** Why the last build or run stopped, shown until the next build. */
  let failure: string | null = null;
  /** Counts builds and failures: a reading or timer started under an older one is dropped when it lands. */
  let generation = 0;
  let busy = false;
  let timing = false;
  /** How many steps a frame runs, and how many frames of steps the GPU still holds. */
  const pacer = new StepPacer({ dt: DT, maxSteps: MAX_STEPS, maxInFlight: MAX_IN_FLIGHT });
  let probeStarted = 0;
  /** The runs on show (empty while rebuilding); released before the renderer at shutdown. */
  const holder = startup.own({ runs: [] as Run[] }, (h) => { for (const run of h.runs) teardown(run); h.runs = []; });

  function teardown(run: Run) {
    scene.remove(run.group);
    for (const d of run.disposables) d.dispose();
    run.sim.destroy();
  }
  /** Drop every run (a World error, or a failed build): say why, and wait for the next setting or Restart. */
  function dropRuns(reason: string) {
    generation++;
    busy = timing = false;
    pacer.reset();
    for (const run of holder.runs) teardown(run);
    holder.runs = [];
    failure = reason;
    status.textContent = `${reason}\nPick a setting or Restart (R) to build again.`;
  }

  async function buildRun(arm: Arm, x: number): Promise<Run | null> {
    const coarse = arm === 'B' && settings.coarse;
    const spec = arm === 'S' ? null : { ...scoredSpec(arm, settings.size), damping: settings.damping ?? 0, ...(coarse ? { grid: COARSE_GRIDS[settings.size] } : {}) };
    const label = `Building ${LABEL[arm]} (${arm === 'S' ? `${fmt(settings.guides)} guides` : settings.size})`;
    const started = performance.now();
    const times = new Map<string, number>();
    let current = '', at = started;
    const stage = async (name: BuildStage | StrandStage | 'drawing', detail = '') => {
      const now = performance.now();
      if (current) times.set(current, (times.get(current) ?? 0) + now - at);
      current = name;
      at = now;
      status.textContent = `${label}: ${STAGES[name]}${detail}… ${((now - started) / 1000).toFixed(1)} s`;
      await nextPaint();
    };
    let built: Built | null = null;
    let strands: StrandArm | null = null;
    try {
      let input: HairInput;
      let sim: Sim;
      if (arm === 'S') {
        strands = await buildStrandArm(renderer, { guides: settings.guides, substeps: settings.substeps, iterations: settings.iterations, damping: settings.damping ?? 0, initialGuess: settings.guess }, stage);
        if (startup.stopped) { strands.destroy(); return null; }
        input = strands.input;
        sim = strandSim(strands);
      } else {
        // Arm A's World with the opt-in inertial particle guess when asked (?aguess=inertial; the scored scene does not use it)
        const guess = arm === 'A' && settings.aGuess === 'inertial' ? { particleGuess: 'inertial' as const } : {};
        built = await buildHairEval((options) => World.create({ renderer, ...options, ...ENCODINGS[settings.encode], ...guess }), spec!, coarse ? coarseGroom(COARSE_GRIDS[settings.size]) : null, stage);
        if (startup.stopped) { built.world.destroy(); return null; }
        input = worldHairInput(built);
        sim = worldSim(built);
      }
      await stage('drawing');
      const skin = new THREE.MeshStandardNodeMaterial({ color: 0xc9a58c, roughness: 0.8 });
      const shoulderMaterial = new THREE.MeshStandardNodeMaterial({ color: 0x55606d, roughness: 0.9 });
      const disposables: { dispose(): void }[] = [skin, shoulderMaterial];
      const group = new THREE.Group();
      group.position.x = x;
      let sphere: THREE.Object3D;
      if (built) {
        const head = new BodyMesh(built.world, { bodies: 'sphere', material: skin });
        const capsules = new BodyMesh(built.world, { bodies: 'capsule', material: shoulderMaterial });
        capsules.setColor(built.neck, 0xc9a58c);
        group.add(head, capsules);
        disposables.push(head.geometry, capsules.geometry);
        sphere = head;
      } else {
        // Arm S has no World: the head and proxies are plain meshes, posed after each step (stepRuns)
        const proxies = proxyMeshes(skin, shoulderMaterial);
        group.add(...proxies.objects);
        disposables.push(...proxies.disposables);
        sphere = proxies.sphere;
        const step = sim.step;
        sim = { ...sim, step: (n) => { step(n); proxies.update(strands!.rotation); } };
      }
      const look = createHairLook(input, arm === 'B' ? meshSource(spec!.grid ?? GRIDS[settings.size]) : { kind: 'guides' }, lookShared.look, lookShared.rig, lookShared.noise);
      group.add(...look.objects);
      scene.add(group);
      const rest = built ? segmentLengths(built, built.set.positions.slice()) : strands!.rest;
      disposables.push(look);
      times.set(current, (times.get(current) ?? 0) + performance.now() - at);
      const [slowest, slowestMs] = [...times].reduce((a, b) => (b[1] > a[1] ? b : a));
      const buildNote = `built in ${((performance.now() - started) / 1000).toFixed(1)} s (slowest: ${STAGES[slowest as BuildStage]}, ${(slowestMs / 1000).toFixed(1)} s)`;
      return { arm, sim, built, strands, input, curves: input.curves, group, old: { curves: null, samples: null, all: null }, look, sphere, disposables, rest, buildNote, n: 0, shown: { stretch: 0, peak: 0, speed: 0, atMark: null, markCycle: 0, stepMs: null }, costs: { gpuMs: null, encode: 0, encodes: 0, encodeMs: null } };
    } catch (error) {
      built?.world.destroy();
      strands?.destroy();
      throw new Error(`${label} failed while ${STAGES[current as BuildStage] ?? 'starting'}: ${message(error)}`);
    }
  }

  async function build() {
    // The old worlds go first, so two sets are never held at once; readings in flight on them are dropped
    generation++;
    busy = timing = false;
    pacer.reset();
    failure = null;
    for (const run of holder.runs) teardown(run);
    holder.runs = [];
    const view = VIEWS[settings.view];
    const arms: [Arm, number][] = view.length === 2 ? [[view[0], -APART], [view[1], APART]] : [[view[0], 0]];
    const runs: Run[] = [];
    try {
      for (const [arm, x] of arms) {
        const run = await buildRun(arm, x);
        if (!run) { for (const r of runs) teardown(r); return; }
        runs.push(run);
      }
    } catch (error) {
      for (const r of runs) teardown(r);
      dropRuns(message(error));
      return;
    }
    holder.runs = runs;
    // Arm S takes any live change made while it was being built
    for (const run of runs) run.strands?.configure({ substeps: settings.substeps, iterations: settings.iterations, initialGuess: settings.guess });
    applyShow();
    window_ = { start: performance.now(), frames: 0, steps: 0, cpu: 0 };
    lastRead = lastTimed = performance.now();
    // Frame the head(s) and the hair from the front (the face looks along +z; the groom covers the back), a little to
    // one side and at about head height
    const wide = VIEWS[settings.view].length > 1;
    controls.target.set(0, 1.48, 0);
    camera.position.set(wide ? 0.45 : 0.3, 1.6, wide ? 2.0 : 1.1);
    camera.updateProjectionMatrix();
  }

  // One rebuild at a time: a request made while one runs replaces the waiting one
  let wanted: Settings | null = null;
  let rebuilding = false;
  async function drain() {
    rebuilding = true;
    try {
      while (wanted !== null && !startup.stopped) {
        settings = wanted;
        wanted = null;
        reflect();
        await build();
      }
    } finally {
      rebuilding = false;
    }
  }
  const request = (next: Settings) => {
    wanted = next;
    if (!rebuilding) startup.guard(drain());
  };

  // ---- controls ----
  const reflect = () => {
    for (const b of armButtons) b.setAttribute('aria-pressed', String(b.dataset.arm === settings.view));
    for (const b of sizeButtons) b.setAttribute('aria-pressed', String(b.dataset.size === settings.size));
    dampingBox.checked = settings.damping !== null;
    if (settings.damping !== null) dampingRate.value = String(settings.damping);
    dampingText.value = settings.damping === null ? 'off: the scored scene (§8.3)' : `${settings.damping} /s on every particle${settings.damping === APPROVED_DAMPING ? ': approved 2026-12-10, unscored' : ': not the approved value'}`;
    const url = new URL(location.href);
    url.searchParams.set('arm', settings.view);
    url.searchParams.set('size', settings.size);
    if (settings.coarse) url.searchParams.set('mesh', 'coarse');
    else url.searchParams.delete('mesh');
    if (settings.encode !== 'fast') url.searchParams.set('encode', settings.encode);
    else url.searchParams.delete('encode');
    if (settings.damping === null) url.searchParams.delete('damping');
    else url.searchParams.set('damping', String(settings.damping));
    // Arm S's settings and arm A's guess: in the URL only when not the page's defaults
    strandSetting.value = `${settings.substeps}x${settings.iterations}`;
    strandGuess.value = settings.guess;
    strandGuides.value = String(settings.guides);
    strandGuidesText.value = `${fmt(settings.guides)} guides, ${fmt(settings.guides * VERTS)} vertices`;
    aGuessBox.checked = settings.aGuess === 'inertial';
    const paper = settings.substeps === STRAND_SETTINGS.paper.substeps && settings.iterations === STRAND_SETTINGS.paper.iterations;
    for (const [key, value, unset] of [['steps', `${settings.substeps}x${settings.iterations}`, paper], ['guess', settings.guess, settings.guess === 'inertial'], ['guides', String(settings.guides), settings.guides === GUIDE_COUNTS.small], ['aguess', settings.aGuess, settings.aGuess === 'adaptive']] as const) {
      if (unset) url.searchParams.delete(key);
      else url.searchParams.set(key, value);
    }
    history.replaceState(null, '', url);
  };
  /** Arm S's substeps, iterations or guess, changed on the running kernel (no rebuild); its peak stretch and 10 s mark start again. */
  const strandLive = (change: Partial<Pick<Settings, 'substeps' | 'iterations' | 'guess'>>) => {
    settings = { ...settings, ...change };
    if (wanted) wanted = { ...wanted, ...change };
    reflect();
    for (const run of holder.runs) if (run.strands) {
      run.strands.configure({ substeps: settings.substeps, iterations: settings.iterations, initialGuess: settings.guess });
      run.shown.peak = 0;
      run.shown.atMark = null;
    }
  };
  /** One of a run's old line meshes, made when it is first shown (all 20,000 strands: 0.4–1.0 s of weighting for arm A). */
  const oldLines = (run: Run, which: OldLines): THREE.LineSegments => {
    const { built } = run;
    const lines = which === 'curves' || !built ? (run.arm === 'B' ? curveLines(run.input, 0x6b4a2b, 0xd8b98a) : curveLines(run.input, 0x4a3420, 0xb08a5c))
      : which === 'samples' ? drawnLines(built, built.weights, 0x2c1d12, 0xe9cf9f)
      : drawnLines(built, built.weightsFor(V), 0x2c1d12, 0xd9bd8c);
    run.group.add(lines);
    run.disposables.push(lines.geometry, lines.material as THREE.Material);
    return lines;
  };
  const applyShow = () => {
    const show = showSelect.value;
    const old = lookState.mode === 'off';
    for (const run of holder.runs) {
      // Arm S has no drawn-strand weights: its simulated curves stand for every Draw setting
      const shown: Record<OldLines, boolean> = run.built
        ? { all: old && show === 'all', samples: old && (show === 'samples' || show === 'curves-samples'), curves: old && (show === 'curves' || show === 'curves-samples') }
        : { all: false, samples: false, curves: old };
      for (const which of ['curves', 'samples', 'all'] as const) {
        if (shown[which]) run.old[which] ??= oldLines(run, which);
        const lines = run.old[which];
        if (lines) lines.visible = shown[which];
      }
      run.look.setStrands(old ? 0 : lookState.strands, lookState.mode === 'ribbons');
      run.look.setCage(lookState.cage);
      run.look.setHead(lookState.head);
      run.sphere.visible = !lookState.head;
    }
    sun.position.copy(lookShared.look.toLight.value);
  };
  const lookState = mountLookControls(document.getElementById('look')!, lookShared, { coarse: settings.coarse }, () => applyShow(), () => request({ ...settings, coarse: lookState.coarse }));
  const setPaused = (on: boolean) => {
    paused = on;
    pauseButton.setAttribute('aria-pressed', String(on));
    pauseButton.textContent = on ? 'Resume (P)' : 'Pause (P)';
  };
  dampingRate.value = String(settings.damping ?? APPROVED_DAMPING);
  for (const b of armButtons) b.addEventListener('click', () => request({ ...settings, view: b.dataset.arm as View }));
  for (const b of sizeButtons) b.addEventListener('click', () => request({ ...settings, size: b.dataset.size as Size }));
  const dampingWanted = () => {
    const rate = Number(dampingRate.value);
    return dampingBox.checked && Number.isFinite(rate) && rate > 0 ? rate : null;
  };
  dampingBox.addEventListener('change', () => request({ ...settings, damping: dampingWanted() }));
  dampingRate.addEventListener('change', () => { if (dampingBox.checked) request({ ...settings, damping: dampingWanted() }); });
  showSelect.addEventListener('change', applyShow);
  pauseButton.addEventListener('click', () => setPaused(!paused));
  restartButton.addEventListener('click', () => request({ ...settings }));
  const onKey = (event: KeyboardEvent) => {
    if (event.repeat || event.target instanceof HTMLInputElement || event.target instanceof HTMLSelectElement) return;
    if (event.code === 'KeyP') setPaused(!paused);
    if (event.code === 'KeyR') request({ ...settings });
  };
  addEventListener('keydown', onKey);
  startup.own(onKey, (callback) => removeEventListener('keydown', callback));
  for (const [k, n] of STRAND_CHOICES) strandSetting.add(new Option(`${k} × ${n}${k === STRAND_SETTINGS.paper.substeps && n === STRAND_SETTINGS.paper.iterations ? ' (paper, h = 1/960 s)' : k === STRAND_SETTINGS.scored.substeps && n === STRAND_SETTINGS.scored.iterations ? ' (scored, §8.3)' : ` (h = 1/${Math.round(k / DT)} s)`}`, `${k}x${n}`));
  Object.assign(strandGuides, { min: String(STRAND_GUIDES.min), max: String(STRAND_GUIDES.max), step: String(STRAND_GUIDES.step) });
  reflect();
  strandSetting.addEventListener('change', () => { const [k, n] = strandSetting.value.split('x').map(Number); strandLive({ substeps: k, iterations: n }); });
  strandGuess.addEventListener('change', () => strandLive({ guess: strandGuess.value === 'adaptive' ? 'adaptive' : 'inertial' }));
  strandGuides.addEventListener('input', () => { strandGuidesText.value = `${fmt(Number(strandGuides.value))} guides, ${fmt(Number(strandGuides.value) * VERTS)} vertices (release to rebuild S)`; });
  // The guide count and A's guess rebuild only when their arm is on show
  const rebuildFor = (arm: Arm, next: Settings) => {
    if (VIEWS[settings.view].includes(arm)) request(next);
    else { settings = next; if (wanted) wanted = { ...wanted, guides: next.guides, aGuess: next.aGuess }; reflect(); }
  };
  strandGuides.addEventListener('change', () => rebuildFor('S', { ...settings, guides: Number(strandGuides.value) }));
  aGuessBox.addEventListener('change', () => rebuildFor('A', { ...settings, aGuess: aGuessBox.checked ? 'inertial' : 'adaptive' }));
  for (const el of [...armButtons, ...sizeButtons, dampingBox, dampingRate, showSelect, pauseButton, restartButton, metricsBox, timingBox, strandSetting, strandGuess, strandGuides, aGuessBox]) el.disabled = false;

  // ---- live metrics and the step timer: stepping (and, for the timer, drawing) waits while either runs ----
  let lastRead = 0, lastTimed = 0;
  /** Read every run back and update its stretch and speed (M3's two failing gates). */
  async function readMetrics(runs: Run[], mark: boolean, gen: number) {
    // Every read is asked for now, at this step's boundary, and lands later while stepping goes on
    const asked = runs.map((run) => ({ run, n: run.n, read: run.sim.read() }));
    for (const { run, n, read } of asked) {
      const { x, v } = await read;
      if (gen !== generation) return;
      let stretch = 0;
      for (let c = 0, m = 0; c < run.curves; c++) for (let k = 0; k < SEGMENTS; k++, m++) {
        const o = 3 * (c * VERTS + k);
        const e = Math.hypot(x[o + 3] - x[o], x[o + 4] - x[o + 1], x[o + 5] - x[o + 2]) / run.rest[m] - 1;
        if (e > stretch) stretch = e;
      }
      let speed = 0;
      for (let i = 0; i < v.length; i += 3) speed = Math.max(speed, Math.hypot(v[i], v[i + 1], v[i + 2]));
      const shown = run.shown;
      shown.stretch = stretch;
      shown.peak = Math.max(shown.peak, stretch);
      shown.speed = speed;
      if (mark) { shown.atMark = speed; shown.markCycle = n / (10 * HZ); }
    }
  }
  /** M1's method once: drain the queue, run 10 steps of every run, drain again; ms a step for each run. */
  async function timeSteps(runs: Run[], gen: number) {
    for (const run of runs) {
      const queue = run.sim.queue;
      await queue.onSubmittedWorkDone();
      if (gen !== generation) return;
      const t0 = performance.now();
      for (let s = 0; s < 10; s++) run.sim.step(++run.n);
      await queue.onSubmittedWorkDone();
      if (gen !== generation) return;
      // Drawing came back before the block ended: the reading included a frame, so it is not shown
      run.shown.stepMs = timing ? (performance.now() - t0) / 10 : run.shown.stepMs;
    }
  }
  /** Run a reading or the timer; a failure under the current build drops the runs with its reason, a stale one is ignored. */
  const probe = (work: (gen: number) => Promise<void>, holdDrawing: boolean) => {
    const gen = generation;
    busy = true;
    timing = holdDrawing;
    probeStarted = performance.now();
    work(gen).then(
      () => { if (gen === generation) busy = timing = false; },
      (error) => { if (gen === generation) dropRuns(`Stopped the run: ${message(error)}`); },
    );
  };

  const lines = (run: Run): string[] => {
    const { built, shown, costs } = run;
    const time = run.n * DT;
    const grid = settings.coarse ? COARSE_GRIDS[settings.size] : GRIDS[settings.size];
    const what = run.arm === 'B' ? `${grid[0]} × ${grid[1]} columns${settings.coarse ? ' (coarse hair mesh, unscored)' : ''}`
      : run.arm === 'S' ? `${fmt(run.curves)} guides, ${settings.substeps} substeps × ${settings.iterations} iterations a step (h = 1/${Math.round(settings.substeps / DT)} s), ${settings.guess} guess${settings.substeps === STRAND_SETTINGS.paper.substeps && settings.iterations === STRAND_SETTINGS.paper.iterations ? ' (the paper\'s setting)' : ''}`
      : `${fmt(GUIDE_COUNTS[settings.size])} guides${settings.aGuess === 'inertial' ? ', inertial particle guess (opt-in, unscored)' : ''}`;
    const pass = (ok: boolean) => (ok ? 'within' : 'over');
    const gpu = costs.gpuMs === null ? (run.arm === 'S' && !run.strands!.solver.timestamped ? 'GPU – (no timestamp-query)' : 'GPU –') : `GPU ${costs.gpuMs.toFixed(2)} ms`;
    return [
      `${LABEL[run.arm]}: ${what}, ${fmt(run.curves * VERTS)} ${run.arm === 'S' ? 'vertices' : 'particles'}${built?.tets ? `, ${fmt(built.tetList.length / 4)} tets` : ''}; ${run.buildNote}`,
      `  cost a step: ${gpu} (timestamps, ${run.arm === 'S' ? 'the kernel\'s pass' : 'the World\'s step'}) · CPU encode ${costs.encodeMs === null ? '–' : `${costs.encodeMs.toFixed(3)} ms`}`,
      `  t ${(time % 10).toFixed(2)} s of 10, cycle ${Math.floor(time / 10) + 1}: ${phaseAt(time)}`,
      metricsBox.checked
        ? `  stretch ${(100 * shown.stretch).toFixed(2)}% now, peak ${(100 * shown.peak).toFixed(2)}% (${pass(shown.peak <= LIMITS.stretch)} 2%)`
        : '  stretch: live metrics off',
      metricsBox.checked
        ? `  fastest ${shown.speed.toFixed(3)} m/s now; at the last 10 s mark ${shown.atMark === null ? '–' : `${shown.atMark.toFixed(3)} m/s (${pass(shown.atMark < LIMITS.speed)} 0.05; cycle ${shown.markCycle})`}`
        : '  fastest: live metrics off',
      `  step ${shown.stepMs === null ? '–' : `${shown.stepMs.toFixed(2)} ms`} (10-step block, queue drained)`,
    ];
  };

  /** The render-time hair's vertex work a frame (every arm on show). */
  const lookLine = () => {
    if (lookState.mode === 'off') return 'Hair: the old line meshes';
    const b = vertexBudget(lookState.strands, lookState.mode === 'ribbons');
    const arms = holder.runs.length;
    // Arm B blends a face's four columns, arm A a triangle's three guides (four layers each)
    const reads = [...new Set(holder.runs.map((run) => vertexBudget(0, false, run.arm === 'B' ? 'mesh' : 'guides').readsPerVertex))].join(' or ');
    return `Hair: ${fmt(lookState.strands)} strands × 32 points an arm as ${lookState.mode}; ${fmt(arms * b.drawn)} drawn + ${fmt(arms * b.shadow)} light-map vertices a frame, ${reads} particle reads each`;
  };
  let window_ = { start: performance.now(), frames: 0, steps: 0, cpu: 0 };
  let rate = { frameMs: 0, speed: 0, cpuMs: 0 };
  let shownText = '';
  let previous: number | null = null; // seconds between frames, capped, from the timestamp the loop passes
  request(settings);
  await startup.animate(renderer, (now) => {
    const dt = previous === null || !Number.isFinite(now) ? 0 : Math.min((now - previous) / 1000, 0.1);
    previous = Number.isFinite(now) ? now : null;
    const runs = holder.runs;
    if (runs.length && !rebuilding) {
      const broken = runs.find((run) => run.sim.error);
      if (broken) dropRuns(`Stopped the run: ${LABEL[broken.arm]}: ${message(broken.sim.error)}`);
    }
    if (holder.runs.length && !rebuilding) {
      // Stepping waits only for the step timer (a reading lands while it goes on) and while the GPU holds MAX_IN_FLIGHT
      // frames of steps; the time of a frame that waits is made up on the next (hair-eval-pacing.ts), so a GPU slower than
      // real time gives slow motion, not a queue, and a faster one is never held to half speed
      let mark = false;
      if (!paused) {
        const steps = pacer.frame(dt, timing);
        const t = performance.now();
        let ran = 0;
        while (ran < steps) {
          for (const run of runs) {
            const t0 = performance.now();
            run.sim.step(++run.n);
            run.costs.encode += performance.now() - t0;
            run.costs.encodes++;
          }
          ran++;
          window_.steps++;
          // The end of a final hold (every 10 s): read there before the next step, as M3 reads its end
          if (runs[0].n % (10 * HZ) === 0) { mark = true; break; }
        }
        pacer.refund(steps - ran);
        window_.cpu += performance.now() - t;
        if (ran > 0) {
          pacer.submitted();
          const gen = generation;
          runs[0].sim.queue.onSubmittedWorkDone().then(() => { if (gen === generation) pacer.landed(); }, () => undefined);
        }
      }
      if (!paused && !timing) {
        // One reading or timer out at a time (a 10 s mark that comes while one is out is not read)
        if (busy) lastRead = Math.max(lastRead, now - 1000);
        else if (mark && metricsBox.checked) { probe((gen) => readMetrics(runs, true, gen), false); lastRead = now; }
        else if (metricsBox.checked && now - lastRead >= 1000) { probe((gen) => readMetrics(runs, false, gen), false); lastRead = now; }
        // The timer's 10 steps must not pass a 10 s mark, which is read on its own step
        else if (timingBox.checked && now - lastTimed >= 3000 && runs[0].n % (10 * HZ) < 10 * HZ - 10) { probe((gen) => timeSteps(runs, gen), true); lastTimed = now; }
      }
      // Never hold drawing for long: past TIMER_HOLD the page draws again (that timer reading is then not shown)
      if (timing && performance.now() - probeStarted > TIMER_HOLD) timing = false;
      window_.frames++;
      const elapsed = now - window_.start;
      if (elapsed >= 500) {
        rate = { frameMs: elapsed / window_.frames, speed: (window_.steps * DT * 1000) / elapsed, cpuMs: window_.cpu / window_.frames };
        window_ = { start: now, frames: 0, steps: 0, cpu: 0 };
        // Each arm's encode over the window, and one step's GPU time asked for (it lands later)
        const gen = generation;
        for (const run of runs) {
          if (run.costs.encodes) run.costs.encodeMs = run.costs.encode / run.costs.encodes;
          run.costs.encode = run.costs.encodes = 0;
          run.sim.timeNextStep((ms) => { if (gen === generation) run.costs.gpuMs = ms; });
        }
      }
      const damping = settings.damping === null ? 'off (scored)' : `${settings.damping} /s`;
      const waiting = busy && performance.now() - probeStarted > 2000 ? ` · waiting ${((performance.now() - probeStarted) / 1000).toFixed(0)} s for the GPU` : '';
      const text = [
        `${paused ? 'Paused' : 'Running'} · damping ${damping} · frame ${rate.frameMs.toFixed(1)} ms · ×${rate.speed.toFixed(2)} real time · update CPU ${rate.cpuMs.toFixed(2)} ms${settings.encode !== 'fast' ? ` · ${settings.encode} encoding (?encode=${settings.encode})` : ''}${waiting}`,
        ...holder.runs.flatMap(lines),
        lookLine(),
      ].join('\n');
      if (text !== shownText) status.textContent = shownText = text;
    } else if (failure && !rebuilding) {
      shownText = '';
    }
    controls.update();
    // The step timer holds drawing so its block has the queue to itself. The render-time hair first draws the light's
    // hair depth and head maps (two small passes), around both heads when side by side
    if (!timing) {
      if (holder.runs.length && (lookState.mode !== 'off' || lookState.head)) lookShared.rig.render(renderer, scene, new THREE.Vector3(0, 1.45, 0), holder.runs.length > 1 ? 0.5 + APART : 0.5);
      renderer.render(scene, camera);
    }
  });

  const resize = () => {
    if (startup.stopped) return;
    camera.aspect = innerWidth / innerHeight;
    camera.updateProjectionMatrix();
    renderer.setSize(innerWidth, innerHeight);
  };
  addEventListener('resize', resize);
  startup.own(resize, (callback) => removeEventListener('resize', callback));
  Object.assign(window, { hairEval: holder });
} catch (error) {
  await startup.fail(error);
}
