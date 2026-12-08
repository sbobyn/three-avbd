// Twisting cloth (STE-3691): a scene after NeDO's example (https://github.com/zhojyu/nedo, Apache-2.0), rebuilt from
// its published parameters; no code or assets of theirs. The scene is nedo-twist-scene.ts (what differs from NeDO's
// values, and the limit of this library's cloth self-contact, are in its header); this file draws it and handles the
// controls. Each sheet is a ClothMesh, drawn from the solver's buffers. A count button, the self-collision switch
// and Run again rebuild the World (the old one and its meshes are destroyed first). Every two seconds the first
// sheet is read back and the edges piercing its own triangles are counted on the CPU (tens of milliseconds, which
// shows as a hitch): the status line says how far the sheet has passed through itself.
//
// Not yet checked in a browser: no browser, screenshot or dev server may run on the development machine, so this page
// is checked by typecheck, the build and headless Dawn only (its scene in tests-gpu/nedo-twist.gpu.test.ts and
// scripts/nedo-twist.ts). Look first at: whether the sheet winds into a rope or tangles; where it passes through
// itself (the count in the status line, and with the switch off); whether the held rows turn smoothly; the hitch
// every two seconds when the count is taken.

import * as THREE from 'three/webgpu';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
import { ClothMesh, recommendedLimits, World } from '../src/lib/index.ts';
import { buildNedoTwist, COUNTS, type NedoTwist, selfIntersections, SHEET, sheetState, SPACING, START, THEIRS, TWIST, twistAngleAt, worldOptions } from './nedo-twist-scene.ts';
import { releaseRenderer, requireWebGpu, startExample } from './startup.ts';

const status = document.getElementById('status')!;
const presetBox = document.getElementById('presets')!;
const againButton = document.getElementById('again') as HTMLButtonElement;
const selfButton = document.getElementById('self') as HTMLButtonElement;
const startup = startExample(status);

const PALETTE = [0xc8553d, 0x588b8b, 0xe0b44a, 0x93b7be] as const;
const fmt = (n: number) => n.toLocaleString('en-US');

interface Run {
  world: World;
  scene: NedoTwist;
  /** Steps a 60 Hz frame: slower frames run the scene in slow motion. */
  stepsPerFrame: number;
  meshes: THREE.Mesh[];
  materials: THREE.Material[];
  /** The first sheet as last read back, and whether a readback is under way. */
  read: { crossings: number; strain: number; reach: number } | null;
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
  // Cheap lighting for old GPUs: a hemisphere and one directional light, no shadow map
  scene.add(new THREE.HemisphereLight(0xfffaf0, 0x7a6a58, 1.5));
  const sun = new THREE.DirectionalLight(0xffffff, 2.2);
  sun.position.set(0.5, 1, 0.8);
  scene.add(sun);

  /** The one world on show (null while rebuilding); released before the renderer at shutdown. */
  const holder = startup.own({ run: null as Run | null }, h => { if (h.run) teardown(h.run); h.run = null; });

  function teardown(run: Run) {
    for (const mesh of run.meshes) {
      scene.remove(mesh);
      // ClothMeshes own their geometries
      mesh.geometry.dispose();
    }
    run.world.destroy();
    run.scene.geometry.dispose();
    for (const material of run.materials) material.dispose();
  }

  async function build(count: number, selfCollision: boolean) {
    if (holder.run) teardown(holder.run);
    holder.run = null;
    const world = await World.create({ renderer, ...worldOptions(count) });
    if (startup.stopped) { world.destroy(); return; }
    const stepsPerFrame = Math.round(1 / 60 / world.dt);
    world.maxSubsteps = stepsPerFrame;
    const built = buildNedoTwist(world, count, { selfCollision });
    const materials: THREE.Material[] = [];
    const meshes: THREE.Mesh[] = built.sheets.map((cloth, k) => {
      const material = new THREE.MeshStandardNodeMaterial({ color: PALETTE[k % PALETTE.length], roughness: 0.85, side: THREE.DoubleSide });
      materials.push(material);
      return new ClothMesh(world, cloth, { material });
    });
    scene.add(...meshes);
    holder.run = { world, scene: built, stepsPerFrame, meshes, materials, read: null, reading: false, lastRead: 0,
      window: { start: performance.now(), frames: 0, steps: 0, cpu: 0 }, shown: { frameMs: 0, stepsPerSecond: 0, speed: 0, cpuMs: 0 } };
    // NeDO's view: along x, level with the sheet's middle; far enough back for every sheet
    const reach = 1.25 + (Math.ceil(Math.sqrt(count)) - 1) * SPACING * 0.8;
    controls.target.set(0, 0, 0);
    camera.position.set(0.5 * reach, 0.25 * reach, 2.2 * reach);
  }

  // One rebuild at a time: a request made while one runs replaces the waiting one
  let wanted: { count: number; self: boolean } | null = null;
  let current: number = START;
  let self = true;
  let rebuilding = false;
  async function drain() {
    rebuilding = true;
    try {
      while (wanted !== null && !startup.stopped) {
        const next = wanted;
        wanted = null;
        await build(next.count, next.self);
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
  const request = () => {
    wanted = { count: current, self };
    for (const p of presetButtons) p.button.setAttribute('aria-pressed', String(p.count === current));
    selfButton.setAttribute('aria-pressed', String(self));
    selfButton.textContent = self ? 'Self-collision: on' : 'Self-collision: off (a cloth\'s default)';
    if (!rebuilding) startup.guard(drain());
  };
  againButton.addEventListener('click', request);
  selfButton.addEventListener('click', () => { self = !self; request(); });
  againButton.disabled = false;
  selfButton.disabled = false;
  request();

  const lines = (run: Run): string => {
    const { world, shown, read } = run;
    const t = world.stepCount * world.dt;
    return [
      `Sheets:       ${fmt(run.scene.counts.sheets)} (${fmt(run.scene.counts.particles)} particles, radius ${(1e3 * SHEET.radius).toFixed(1)} mm; NeDO's contact radius ${(1e3 * THEIRS.radius).toFixed(1)} mm)`,
      `World:        ${(1 / world.dt).toFixed(0)} Hz, ${world.iterations} iterations (NeDO: ${(1 / THEIRS.dt).toFixed(0)} Hz, ${THEIRS.iterations}); self-collision ${run.scene.selfCollision ? 'on, vertex against vertex only' : 'off'}`,
      `Time:         ${Math.min(t, TWIST.seconds).toFixed(1)} of ${TWIST.seconds.toFixed(0)} s${t >= TWIST.seconds ? ', held (Run again restarts)' : ''}; ${(twistAngleAt(t) / Math.PI).toFixed(2)} of ${2 * TWIST.turns} turns between the ends`,
      `First sheet:  ${read ? `${fmt(read.crossings)} edges through its own triangles; largest edge strain ${(100 * read.strain).toFixed(0)}%; waist ${(1e3 * read.reach).toFixed(0)} mm from the axis` : '…'}`,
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
      // The held rows' pose at the end of this frame's steps
      run.scene.frame(before * run.world.dt + seconds);
      run.world.update(seconds);
      run.window.cpu += performance.now() - t;
      run.window.steps += run.world.stepCount - before;
      run.window.frames++;
      // The first sheet, every two seconds: a readback, then the crossings counted on the CPU
      if (!run.reading && now - run.lastRead >= 2000) {
        run.reading = true;
        run.lastRead = now;
        startup.guard(run.world.read().then(() => {
          run.reading = false;
          if (holder.run !== run) return;
          const state = sheetState(run.scene.sheets[0], run.scene.centres[0]);
          run.read = { crossings: selfIntersections(run.scene.sheets[0]), strain: state.strain, reach: state.reach };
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
  Object.assign(window, { nedoTwist: holder });
} catch (error) {
  await startup.fail(error);
}
