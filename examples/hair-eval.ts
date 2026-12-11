// Hair evaluation viewer (STE-3657, docs/RODS_DESIGN.md §8): the evaluation's head-shake scene live, for arm A (guide
// strands), arm B (a hair mesh's columns) or both side by side, built by examples/hair-eval-scene.ts as
// scripts/hair-eval.ts builds it. Reached by URL only (not in the gallery or the Vite build: hair is v0.6 work, and arm B
// is for the owner's review, §8.7).
//
// Stepping follows the script: each step sets the head's target to the timeline's pose for that step's time, then
// World.step(); at most two steps a frame, so a slow frame runs the scene in slow motion, never with bigger steps.
// The simulated curves and the drawn strands are line meshes whose vertices read their particles (and, for a drawn
// strand, the head's rotation) from the solver's body buffer in the vertex shader. The drawn strands are the 1,000 that
// M5 and M6 sample, weighted as the script's draw() weights them. Live metrics read every particle back; stepping
// waits for each read, so a reading belongs to a known step. Not yet checked in a browser.

import { attribute, color, cross, mix, storage, uint } from 'three/tsl';
import * as THREE from 'three/webgpu';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
import { BodyMesh, recommendedLimits, World } from '../src/lib/index.ts';
import { B_POS, B_ROT, BODY_FLOATS } from '../src/lib/advanced.ts';
import { APPROVED_DAMPING, type Arm, type Built, buildHairEval, DT, GRIDS, GUIDE_COUNTS, HZ, phaseAt, SAMPLES, scoredSpec, SEGMENTS, segmentLengths, type Size, stepTo, VERTS } from './hair-eval-scene.ts';
import { releaseRenderer, requireWebGpu, startExample } from './startup.ts';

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
const startup = startExample(status);

type View = Arm | 'AB';
/** Most steps one frame runs (two make a 60 Hz frame). */
const MAX_STEPS = 2;
/** Side by side, each arm's head is this far from the middle (m): A at +x, which is on the left seen from behind, as the camera first looks. */
const APART = 0.42;
const LIMITS = { stretch: 0.02, speed: 0.05 } as const; // M3's gates (§8.6)
const fmt = (n: number) => n.toLocaleString('en-US');
const LABEL: Record<Arm, string> = { A: 'A, guide strands', B: 'B, hair mesh', H: 'H, guides with soft rows' };

/** The settings a build is made from. */
interface Settings { view: View; size: Size; damping: number | null }

/** One arm's world, what draws it, and its live readings. */
interface Run {
  arm: Arm;
  built: Built;
  group: THREE.Group;
  curves: THREE.LineSegments;
  drawn: THREE.LineSegments;
  disposables: { dispose(): void }[];
  rest: number[];
  /** Steps taken (the next step is n + 1). */
  n: number;
  shown: { stretch: number; peak: number; speed: number; atMark: number | null; markCycle: number; read: number; stepMs: number | null };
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

/** Every simulated curve as line segments between its particles, coloured root to tip. */
function curveLines(built: Built, root: number, tip: number): THREE.LineSegments {
  const n = built.curves * VERTS;
  const slots = new Float32Array(n);
  const along = new Float32Array(n);
  const index = new Uint32Array(2 * built.curves * SEGMENTS);
  let t = 0;
  for (let i = 0; i < n; i++) {
    slots[i] = built.set.slot(i);
    along[i] = (i % VERTS) / SEGMENTS;
    if (i % VERTS < SEGMENTS) { index[t++] = i; index[t++] = i + 1; }
  }
  if (!(slots[n - 1] < 2 ** 24)) throw new RangeError('hair-eval: a particle slot does not fit a vertex attribute exactly');
  const geometry = new THREE.BufferGeometry();
  geometry.setAttribute('position', new THREE.Float32BufferAttribute(new Float32Array(3 * n), 3));
  geometry.setAttribute('hairSlot', new THREE.Float32BufferAttribute(slots, 1));
  geometry.setAttribute('hairAlong', new THREE.Float32BufferAttribute(along, 1));
  geometry.setIndex(new THREE.BufferAttribute(index, 1));
  const material = new THREE.LineBasicNodeMaterial();
  const body = bodyBuffer(built.world);
  material.positionNode = body.pos(attribute('hairSlot', 'float'));
  material.colorNode = mix(color(root), color(tip), attribute('hairAlong', 'float'));
  const lines = new THREE.LineSegments(geometry, material);
  lines.frustumCulled = false;
  return lines;
}

/**
 * The drawn sample strands as line segments: each vertex the weighted sum of up to four simulated curves' vertices at
 * the same place along them, plus its strand's offset turned by the head's rotation, as the script's draw(x, q) makes it.
 */
function drawnLines(built: Built, root: number, tip: number): THREE.LineSegments {
  const n = SAMPLES * VERTS;
  const slots = new Float32Array(4 * n);
  const weights = new Float32Array(4 * n);
  const offsets = new Float32Array(3 * n);
  const along = new Float32Array(n);
  const index = new Uint32Array(2 * SAMPLES * SEGMENTS);
  let t = 0;
  built.weights.forEach(({ idx, w, offset }, s) => {
    for (let k = 0; k < VERTS; k++) {
      const v = s * VERTS + k;
      for (let m = 0; m < 4; m++) {
        // Arm A blends three guides: the fourth weight is 0 on the first guide's slot
        slots[4 * v + m] = built.set.slot(idx[Math.min(m, idx.length - 1)] * VERTS + k);
        weights[4 * v + m] = m < w.length ? w[m] : 0;
      }
      offsets.set(offset, 3 * v);
      along[v] = k / SEGMENTS;
      if (k < SEGMENTS) { index[t++] = v; index[t++] = v + 1; }
    }
  });
  const geometry = new THREE.BufferGeometry();
  geometry.setAttribute('position', new THREE.Float32BufferAttribute(new Float32Array(3 * n), 3));
  geometry.setAttribute('hairSlots', new THREE.Float32BufferAttribute(slots, 4));
  geometry.setAttribute('hairWeights', new THREE.Float32BufferAttribute(weights, 4));
  geometry.setAttribute('hairOffset', new THREE.Float32BufferAttribute(offsets, 3));
  geometry.setAttribute('hairAlong', new THREE.Float32BufferAttribute(along, 1));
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
  material.colorNode = mix(color(root), color(tip), attribute('hairAlong', 'float'));
  const lines = new THREE.LineSegments(geometry, material);
  lines.frustumCulled = false;
  return lines;
}

/** The URL's settings (?arm=A|B|AB, ?size=small|large, ?damping=<rate>; damping=0 or absent: off). */
function fromUrl(): Settings {
  const q = new URLSearchParams(location.search);
  const view = (['A', 'B', 'AB'] as const).find((v) => v === q.get('arm')) ?? 'AB';
  const size = q.get('size') === 'large' ? 'large' : 'small';
  const rate = Number(q.get('damping'));
  return { view, size, damping: Number.isFinite(rate) && rate > 0 ? rate : null };
}

try {
  requireWebGpu();
  const renderer = startup.own(new THREE.WebGPURenderer({ antialias: true, requiredLimits: await recommendedLimits() }), releaseRenderer);
  await renderer.init();
  renderer.setPixelRatio(Math.min(devicePixelRatio, 2));
  renderer.setSize(innerWidth, innerHeight);
  document.body.append(renderer.domElement);

  const scene = new THREE.Scene();
  scene.background = new THREE.Color(0x15181d);
  const camera = new THREE.PerspectiveCamera(40, innerWidth / innerHeight, 0.02, 50);
  const controls = startup.own(new OrbitControls(camera, renderer.domElement), (c) => c.dispose());
  controls.target.set(0, 1.42, 0);
  scene.add(new THREE.HemisphereLight(0xe8eeff, 0x3a3228, 1.6));
  const sun = new THREE.DirectionalLight(0xffffff, 2.2);
  sun.position.set(1, 3, -2);
  scene.add(sun);

  let settings = fromUrl();
  let paused = false;
  /** The runs on show (empty while rebuilding); released before the renderer at shutdown. */
  const holder = startup.own({ runs: [] as Run[] }, (h) => { for (const run of h.runs) teardown(run); h.runs = []; });

  function teardown(run: Run) {
    scene.remove(run.group);
    for (const d of run.disposables) d.dispose();
    run.built.world.destroy();
  }

  async function buildRun(arm: Arm, x: number): Promise<Run | null> {
    const spec = { ...scoredSpec(arm, settings.size), damping: settings.damping ?? 0 };
    const built = await buildHairEval((options) => World.create({ renderer, ...options }), spec);
    if (startup.stopped) { built.world.destroy(); return null; }
    const skin = new THREE.MeshStandardNodeMaterial({ color: 0xc9a58c, roughness: 0.8 });
    const shoulderMaterial = new THREE.MeshStandardNodeMaterial({ color: 0x55606d, roughness: 0.9 });
    const head = new BodyMesh(built.world, { bodies: 'sphere', material: skin });
    const capsules = new BodyMesh(built.world, { bodies: 'capsule', material: shoulderMaterial });
    capsules.setColor(built.neck, 0xc9a58c);
    const curves = arm === 'B' ? curveLines(built, 0x6b4a2b, 0xd8b98a) : curveLines(built, 0x4a3420, 0xb08a5c);
    const drawn = drawnLines(built, 0x2c1d12, 0xe9cf9f);
    const group = new THREE.Group();
    group.position.x = x;
    group.add(head, capsules, curves, drawn);
    scene.add(group);
    const rest = segmentLengths(built, built.set.positions.slice());
    const disposables = [skin, shoulderMaterial, head.geometry, capsules.geometry, curves.geometry, curves.material as THREE.Material, drawn.geometry, drawn.material as THREE.Material];
    return { arm, built, group, curves, drawn, disposables, rest, n: 0, shown: { stretch: 0, peak: 0, speed: 0, atMark: null, markCycle: 0, read: 0, stepMs: null } };
  }

  async function build() {
    // A readback or the step timer in flight finishes on the old worlds first
    await pending;
    for (const run of holder.runs) teardown(run);
    holder.runs = [];
    const arms: [Arm, number][] = settings.view === 'AB' ? [['A', APART], ['B', -APART]] : [[settings.view, 0]];
    const runs: Run[] = [];
    for (const [arm, x] of arms) {
      status.textContent = `Building arm ${LABEL[arm]} (${settings.size})…`;
      const run = await buildRun(arm, x);
      if (!run) { for (const r of runs) teardown(r); return; }
      runs.push(run);
    }
    holder.runs = runs;
    applyShow();
    window_ = { start: performance.now(), frames: 0, steps: 0, cpu: 0 };
    lastRead = lastTimed = performance.now();
    owed = 0;
    // Frame the head(s) from behind and to one side, where the hair is
    const wide = settings.view === 'AB';
    controls.target.set(0, 1.42, 0);
    camera.position.set(wide ? 1.1 : 0.75, 1.62, wide ? -1.6 : -0.95);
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
    if (settings.damping === null) url.searchParams.delete('damping');
    else url.searchParams.set('damping', String(settings.damping));
    history.replaceState(null, '', url);
  };
  const applyShow = () => {
    const show = showSelect.value;
    for (const run of holder.runs) { run.curves.visible = show !== 'drawn'; run.drawn.visible = show !== 'curves'; }
  };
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
  for (const el of [...armButtons, ...sizeButtons, dampingBox, dampingRate, showSelect, pauseButton, restartButton, metricsBox, timingBox]) el.disabled = false;

  // ---- live metrics and the step timer: stepping (and, for the timer, drawing) waits while either runs ----
  let busy = false;
  let timing = false;
  let pending: Promise<void> = Promise.resolve();
  let lastRead = 0, lastTimed = 0;
  /** Read every run back and update its stretch and speed (M3's two failing gates). */
  async function readMetrics(runs: Run[], mark: boolean) {
    for (const run of runs) {
      const { built } = run;
      await built.world.read();
      if (built.world.error) throw built.world.error;
      const x = built.set.positions, v = built.set.velocities;
      let stretch = 0;
      for (let c = 0, m = 0; c < built.curves; c++) for (let k = 0; k < SEGMENTS; k++, m++) {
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
      shown.read = run.n;
      if (mark) { shown.atMark = speed; shown.markCycle = run.n / (10 * HZ); }
    }
  }
  /** M1's method once: drain the queue, run 10 steps of every run, drain again; ms a step for each run. */
  async function timeSteps(runs: Run[]) {
    for (const run of runs) {
      const queue = run.built.world.device.queue;
      await queue.onSubmittedWorkDone();
      const t0 = performance.now();
      for (let s = 0; s < 10; s++) stepTo(run.built, ++run.n);
      await queue.onSubmittedWorkDone();
      run.shown.stepMs = (performance.now() - t0) / 10;
    }
  }
  const probe = (work: () => Promise<void>, holdDrawing: boolean) => {
    busy = true;
    timing = holdDrawing;
    const done = work().finally(() => { busy = false; timing = false; });
    pending = done.catch(() => undefined);
    startup.guard(done);
  };

  const lines = (run: Run): string[] => {
    const { built, shown } = run;
    const time = run.n * DT;
    const grid = GRIDS[settings.size];
    const what = run.arm === 'B' ? `${grid[0]} × ${grid[1]} columns` : `${fmt(GUIDE_COUNTS[settings.size])} guides`;
    const pass = (ok: boolean) => (ok ? 'within' : 'over');
    return [
      `${LABEL[run.arm]}: ${what}, ${fmt(built.curves * VERTS)} particles${built.tets ? `, ${fmt(built.tetList.length / 4)} tets` : ''}`,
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

  let window_ = { start: performance.now(), frames: 0, steps: 0, cpu: 0 };
  let rate = { frameMs: 0, speed: 0, cpuMs: 0 };
  let owed = 0;
  let shownText = '';
  let previous: number | null = null; // seconds between frames, capped, from the timestamp the loop passes
  request(settings);
  await startup.animate(renderer, (now) => {
    const dt = previous === null || !Number.isFinite(now) ? 0 : Math.min((now - previous) / 1000, 0.1);
    previous = Number.isFinite(now) ? now : null;
    const runs = holder.runs;
    if (runs.length && !rebuilding) {
      for (const run of runs) if (run.built.world.error) throw run.built.world.error;
      if (!paused && !busy) {
        owed = Math.min(owed + dt, MAX_STEPS * DT);
        let steps = Math.min(MAX_STEPS, Math.floor(owed / DT + 1e-9));
        owed -= steps * DT;
        const t = performance.now();
        let mark = false;
        for (; steps > 0; steps--) {
          for (const run of runs) stepTo(run.built, ++run.n);
          window_.steps++;
          // The end of a final hold (every 10 s): read there before the next step, as M3 reads its end
          if (runs[0].n % (10 * HZ) === 0) { mark = true; break; }
        }
        window_.cpu += performance.now() - t;
        if (mark && metricsBox.checked) { probe(() => readMetrics(runs, true), false); lastRead = now; }
        else if (metricsBox.checked && now - lastRead >= 1000) { probe(() => readMetrics(runs, false), false); lastRead = now; }
        // The timer's 10 steps must not pass a 10 s mark, which is read on its own step
        else if (timingBox.checked && now - lastTimed >= 3000 && runs[0].n % (10 * HZ) < 10 * HZ - 10) { probe(() => timeSteps(runs), true); lastTimed = now; }
      }
      window_.frames++;
      const elapsed = now - window_.start;
      if (elapsed >= 500) {
        rate = { frameMs: elapsed / window_.frames, speed: (window_.steps * DT * 1000) / elapsed, cpuMs: window_.cpu / window_.frames };
        window_ = { start: now, frames: 0, steps: 0, cpu: 0 };
      }
      const damping = settings.damping === null ? 'off (scored)' : `${settings.damping} /s`;
      const text = [
        `${paused ? 'Paused' : 'Running'} · damping ${damping} · frame ${rate.frameMs.toFixed(1)} ms · ×${rate.speed.toFixed(2)} real time · update CPU ${rate.cpuMs.toFixed(2)} ms`,
        ...runs.flatMap(lines),
      ].join('\n');
      if (text !== shownText) status.textContent = shownText = text;
    }
    controls.update();
    // The step timer holds drawing so its block has the queue to itself
    if (!timing) renderer.render(scene, camera);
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
