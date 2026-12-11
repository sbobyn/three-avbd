// Triangle self-contact (STE-3288): stacks of three cloth sheets dropped onto spheres that then turn, with cloth
// self-contact off, on (vertex–triangle and edge–edge rows: addCloth({ selfContact: 'triangles' })), or on with the
// 'directional' pad. The scene is self-contact-scene.ts (its header has the measured limits); this file draws it and
// handles the controls. Each sheet is a ClothMesh and the spheres and ground are BodyMeshes, drawn from the solver's
// buffers. A count or mode button and Run again rebuild the World (the old one and its meshes are destroyed first).
// Every second of wall time the cloth is read back and the first stack's edges through triangles are counted on the
// CPU (a spatial hash: 10 to 30 ms on an M4 Max; every stack is the same scene); nothing else is read back.
//
// Not yet checked in a browser: no browser, screenshot or dev server may run on the development machine, so this page
// is checked by typecheck, the build and headless Dawn only (its scene in tests-gpu/self-contact.gpu.test.ts and
// scripts/self-contact-page.ts, which steps it as this file does). Look first at: whether the sheets land and fold
// over the sphere without poking through each other (and how badly they do with the mode off); where the crossings
// that remain are (the folds at the hem); the frame time and speed in the status line; the hitch, if any, each second
// when the count is taken.

import * as THREE from 'three/webgpu';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
import { BodyMesh, ClothMesh, recommendedLimits, World } from 'three-avbd';
import { buildSelfContact, COUNTS, crossings, DURATION, type Mode, MODE_LABELS, MODES, phaseAt, type Rate, RATES, SELF_THICKNESS, type SelfContactScene, SHEET, SPACING, sphereAngleAt, START, START_MODE, START_RATE, turnSpheres, worldOptions } from './self-contact-scene.ts';
import { releaseRenderer, requireWebGpu, startExample } from './startup.ts';

const status = document.getElementById('status')!;
const presetBox = document.getElementById('presets')!;
const modeBox = document.getElementById('modes')!;
const rateBox = document.getElementById('rates')!;
const againButton = document.getElementById('again') as HTMLButtonElement;
const startup = startExample(status);

/** Sheet colours, lowest first. */
const PALETTE = [0xc8553d, 0xf2d0a4, 0x588b8b] as const;
const fmt = (n: number) => n.toLocaleString('en-US');

/** One build's world, its meshes and what the status line measures about it. */
interface Run {
  world: World;
  scene: SelfContactScene;
  /** Steps a 60 Hz frame (five at 300 Hz, two at 120): slower frames run the scene in slow motion. */
  stepsPerFrame: number;
  meshes: THREE.Mesh[];
  materials: THREE.Material[];
  /** The last count of the first stack: simulated time it was read at, the edges through triangles (-1: not finite), CPU ms. */
  read: { t: number; count: number; ms: number } | null;
  reading: boolean;
  lastRead: number;
  window: { start: number; frames: number; steps: number; cpu: number };
  shown: { frameMs: number; stepsPerSecond: number; speed: number; cpuMs: number };
}

try {
  requireWebGpu();
  const limits = await recommendedLimits();
  const renderer = startup.own(new THREE.WebGPURenderer({ antialias: true, requiredLimits: limits }), releaseRenderer);
  await renderer.init();
  renderer.setPixelRatio(Math.min(devicePixelRatio, 2));
  renderer.setSize(innerWidth, innerHeight);
  document.body.append(renderer.domElement);

  const scene = new THREE.Scene();
  scene.background = new THREE.Color(0xe9e4da);
  const camera = new THREE.PerspectiveCamera(45, innerWidth / innerHeight, 0.05, 200);
  const controls = startup.own(new OrbitControls(camera, renderer.domElement), c => c.dispose());
  controls.maxPolarAngle = Math.PI * 0.49;
  // Cheap lighting for old GPUs: a hemisphere and one directional light, no shadow map
  scene.add(new THREE.HemisphereLight(0xfffaf0, 0x7a6a58, 1.5));
  const sun = new THREE.DirectionalLight(0xffffff, 2.2);
  sun.position.set(0.5, 1, 0.4);
  scene.add(sun);

  /** Look at the grid of stacks from above and to the side, far enough back to see all of it. */
  function frameCamera(run: Run) {
    const { columns, rows } = run.scene.layout;
    const reach = 1.1 + (Math.max(columns, rows) - 1) * SPACING * 0.75;
    controls.target.set(0, 0.3, 0);
    camera.position.copy(new THREE.Vector3(2.0, 1.6, 3.0).normalize().multiplyScalar(2.0 * reach)).add(controls.target);
  }

  /** The one world on show (null while rebuilding); released before the renderer at shutdown. */
  const holder = startup.own({ run: null as Run | null }, h => { if (h.run) teardown(h.run); h.run = null; });

  function teardown(run: Run) {
    for (const mesh of run.meshes) {
      scene.remove(mesh);
      // ClothMeshes and BodyMeshes own their geometries
      mesh.geometry.dispose();
    }
    run.world.destroy();
    run.scene.geometry.dispose();
    for (const material of run.materials) material.dispose();
  }

  async function build(count: number, mode: Mode, rate: Rate) {
    if (holder.run) teardown(holder.run);
    holder.run = null;
    const world = await World.create({ renderer, ...worldOptions(count, rate) });
    if (startup.stopped) { world.destroy(); return; }
    const stepsPerFrame = Math.round(1 / 60 / world.dt);
    world.maxSubsteps = stepsPerFrame;
    const built = buildSelfContact(world, count, mode);
    const materials: THREE.Material[] = [];
    const material = (options: THREE.MeshStandardNodeMaterialParameters) => {
      const m = new THREE.MeshStandardNodeMaterial(options);
      materials.push(m);
      return m;
    };
    const sheetMaterials = PALETTE.map((color) => material({ color, roughness: 0.85, side: THREE.DoubleSide }));
    const sheets = built.stacks.flatMap((layers) => layers.map((cloth, j) => new ClothMesh(world, cloth, { material: sheetMaterials[j % sheetMaterials.length] })));
    const spheres = new BodyMesh(world, { bodies: built.spheres, parts: 'sphere', material: material({ color: 0x3d6fc8, roughness: 0.5 }) });
    const ground = new BodyMesh(world, { bodies: [built.ground], material: material({ color: 0xb9ada0, roughness: 1 }) });
    const meshes: THREE.Mesh[] = [ground, spheres, ...sheets];
    scene.add(...meshes);
    holder.run = { world, scene: built, stepsPerFrame, meshes, materials, read: null, reading: false, lastRead: performance.now(),
      window: { start: performance.now(), frames: 0, steps: 0, cpu: 0 }, shown: { frameMs: 0, stepsPerSecond: 0, speed: 0, cpuMs: 0 } };
    frameCamera(holder.run);
  }

  // One rebuild at a time: a request made while one runs replaces the waiting one
  let wanted: { count: number; mode: Mode; rate: Rate } | null = null;
  let current: number = START;
  let mode: Mode = START_MODE;
  let rate: Rate = START_RATE;
  let rebuilding = false;
  async function drain() {
    rebuilding = true;
    try {
      while (wanted !== null && !startup.stopped) {
        const next = wanted;
        wanted = null;
        await build(next.count, next.mode, next.rate);
      }
    } finally {
      rebuilding = false;
    }
  }
  const presetButtons = COUNTS.map((count) => {
    const button = document.createElement('button');
    button.type = 'button';
    button.textContent = fmt(count);
    button.setAttribute('aria-pressed', 'false');
    button.addEventListener('click', () => { current = count; request(); });
    presetBox.append(button);
    return { count, button };
  });
  const modeButtons = MODES.map((m) => {
    const button = document.createElement('button');
    button.type = 'button';
    button.textContent = MODE_LABELS[m];
    button.setAttribute('aria-pressed', 'false');
    button.addEventListener('click', () => { mode = m; request(); });
    modeBox.append(button);
    return { mode: m, button };
  });
  const rateButtons = (Object.keys(RATES) as Rate[]).map((r) => {
    const button = document.createElement('button');
    button.type = 'button';
    button.textContent = RATES[r].label;
    button.setAttribute('aria-pressed', 'false');
    button.addEventListener('click', () => { rate = r; request(); });
    rateBox.append(button);
    return { rate: r, button };
  });
  const request = () => {
    wanted = { count: current, mode, rate };
    for (const p of presetButtons) p.button.setAttribute('aria-pressed', String(p.count === current));
    for (const p of modeButtons) p.button.setAttribute('aria-pressed', String(p.mode === mode));
    for (const p of rateButtons) p.button.setAttribute('aria-pressed', String(p.rate === rate));
    if (!rebuilding) startup.guard(drain());
  };
  againButton.addEventListener('click', request);
  againButton.disabled = false;
  request();

  const PHASE = { settling: 'settling', turning: 'the spheres turn', holding: 'holding', done: 'done (Run again restarts)' } as const;
  const lines = (run: Run): string => {
    const { world, shown, read } = run;
    const t = world.stepCount * world.dt;
    const counts = run.scene.counts;
    return [
      `Stacks:       ${fmt(counts.stacks)} (${fmt(counts.sheets)} sheets, ${fmt(counts.particles)} particles, ${fmt(counts.triangles)} triangles; radius ${(1e3 * SHEET.radius).toFixed(0)} mm)`,
      `Self-contact: ${run.scene.mode === 'off' ? 'off' : `${MODE_LABELS[run.scene.mode].toLowerCase()}, τ ${(1e3 * SELF_THICKNESS).toFixed(0)} mm`}; clashFallback '${world.solver.clashFallback}'`,
      `World:        ${(1 / world.dt).toFixed(0)} Hz, ${world.iterations} iterations`,
      `Time:         ${Math.min(t, DURATION).toFixed(1)} of ${DURATION} s, ${PHASE[phaseAt(t)]}; spheres at ${((sphereAngleAt(t) * 180) / Math.PI).toFixed(0)}°`,
      `First stack:  ${read ? read.count < 0 ? 'a position is not finite' : `${fmt(read.count)} edges through triangles at ${read.t.toFixed(1)} s (counted in ${read.ms.toFixed(0)} ms)` : '…'}`,
      `Frame time:   ${shown.frameMs.toFixed(1)} ms (${(shown.frameMs > 0 ? 1000 / shown.frameMs : 0).toFixed(0)} fps), drawing included`,
      `Steps/s:      ${shown.stepsPerSecond.toFixed(0)} of ${(1 / world.dt).toFixed(0)}: simulation at ×${shown.speed.toFixed(2)} real time`,
      `update() CPU: ${shown.cpuMs.toFixed(2)} ms (encode and submit)`,
    ].join('\n');
  };

  let shownText = '';
  let previous: number | null = null; // seconds between frames, from the timestamp the loop passes
  await startup.animate(renderer, (now) => {
    const real = previous === null || !Number.isFinite(now) ? 0 : (now - previous) / 1000;
    previous = Number.isFinite(now) ? now : null;
    const run = holder.run;
    if (run) {
      if (run.world.error) throw run.world.error;
      const before = run.world.stepCount;
      const t = performance.now();
      const seconds = Math.min(real, run.stepsPerFrame * run.world.dt);
      // The spheres' pose at the end of this frame's steps: the steps slide them there (kinematic)
      turnSpheres(run.scene, before * run.world.dt + seconds);
      run.world.update(seconds);
      run.window.cpu += performance.now() - t;
      run.window.steps += run.world.stepCount - before;
      run.window.frames++;
      // Every second: one readback, then the first stack's crossings counted on the CPU
      if (!run.reading && now - run.lastRead >= 1000) {
        run.reading = true;
        run.lastRead = now;
        const at = run.world.stepCount * run.world.dt;
        startup.guard(run.world.read().then(() => {
          run.reading = false;
          if (holder.run !== run) return;
          const c0 = performance.now();
          const count = crossings(run.scene, 0);
          run.read = { t: at, count, ms: performance.now() - c0 };
        }));
      }
      const elapsed = now - run.window.start;
      if (elapsed >= 500 && run.window.frames > 0) {
        const w = run.window;
        run.shown = { frameMs: elapsed / w.frames, stepsPerSecond: (w.steps * 1000) / elapsed, speed: (w.steps * run.world.dt * 1000) / elapsed, cpuMs: w.cpu / w.frames };
        run.window = { start: now, frames: 0, steps: 0, cpu: 0 };
      }
      const text = lines(run);
      if (text !== shownText) status.textContent = shownText = text;
    } else if (shownText !== 'Rebuilding…') {
      status.textContent = shownText = 'Rebuilding…';
    }
    controls.update();
    renderer.render(scene, camera);
  });

  const resize = () => {
    if (startup.stopped) return;
    camera.aspect = innerWidth / innerHeight;
    camera.updateProjectionMatrix();
    renderer.setSize(innerWidth, innerHeight);
  };
  addEventListener('resize', resize);
  startup.own(resize, callback => removeEventListener('resize', callback));
  Object.assign(window, { selfContact: holder });
} catch (error) {
  await startup.fail(error);
}
