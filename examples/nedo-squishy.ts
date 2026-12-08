// Squishy ball (STE-3658): a scene after NeDO's example (https://github.com/zhojyu/nedo, Apache-2.0), rebuilt from its
// published parameters; no code or assets of theirs. The scene is nedo-squishy-scene.ts (what differs from NeDO's
// values, and why, is in its header); this file draws it and handles the controls. Each wave of balls is one TetMesh
// (the tets' boundary, set out by the particle radius, from the solver's buffers). A count button or Drop again
// rebuilds the World (the old one and its meshes are destroyed first). With more than one ball, the next wave is
// placed above the heap after a readback. Twice a second the first ball is read back for the status line.
//
// Not yet checked in a browser: no browser, screenshot or dev server may run on the development machine, so this page
// is checked by typecheck, the build and headless Dawn only (its scene in tests-gpu/nedo-squishy.gpu.test.ts and
// scripts/nedo-squishy.ts). Look first at: whether the ball is a closed round surface (its corners' tets are the
// flattest); whether it lands, flattens and comes back without turning inside out; how long it keeps bouncing;
// at 16 and more, whether the balls stay apart and in the box, and the frame time against the count.

import * as THREE from 'three/webgpu';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
import { BodyMesh, recommendedLimits, TetMesh, World } from '../src/lib/index.ts';
import { BALL, ballState, COUNTS, NedoSquishy, PARTICLES_PER_BALL, POUR, RADIUS, START, TETS_PER_BALL, THEIRS, worldOptions } from './nedo-squishy-scene.ts';
import { releaseRenderer, requireWebGpu, startExample } from './startup.ts';

const status = document.getElementById('status')!;
const presetBox = document.getElementById('presets')!;
const againButton = document.getElementById('again') as HTMLButtonElement;
const caption = document.getElementById('caption')!;
const startup = startExample(status);

/** Two steps make a 60 Hz frame at dt 1/120: slower frames run the scene in slow motion. */
const MAX_STEPS = 2;
const COLORS = [0xe07a5f, 0x3d6fc8, 0xe0b44a, 0x6aa86b, 0x9b6bb5, 0x4aa8a0] as const;
const fmt = (n: number) => n.toLocaleString('en-US');

interface Run {
  world: World;
  squishy: NedoSquishy;
  meshes: THREE.Mesh[];
  materials: THREE.Material[];
  lastWave: number;
  /** The first ball as last read back, and whether a readback is under way. */
  read: ReturnType<typeof ballState> | null;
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
  const camera = new THREE.PerspectiveCamera(45, innerWidth / innerHeight, 0.05, 400);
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
      mesh.geometry.dispose();
    }
    run.world.destroy();
    for (const material of run.materials) material.dispose();
  }

  /** Draw the last `count` balls poured: one TetMesh, its surface set out by the particle radius. */
  function addWave(run: Run, count: number) {
    if (count === 0) return;
    const balls = run.squishy.balls.slice(run.squishy.balls.length - count);
    const material = new THREE.MeshStandardNodeMaterial({ color: COLORS[run.meshes.length % COLORS.length], roughness: 0.45 });
    run.materials.push(material);
    const mesh = new TetMesh(run.world, balls.map((ball) => ball.tets), { material, offset: RADIUS });
    run.meshes.push(mesh);
    scene.add(mesh);
  }

  async function build(count: number) {
    if (holder.run) teardown(holder.run);
    holder.run = null;
    const world = await World.create({ renderer, ...worldOptions(count) });
    if (startup.stopped) { world.destroy(); return; }
    world.maxSubsteps = MAX_STEPS;
    const squishy = new NedoSquishy(world, count);
    const first = squishy.pourWave(0);
    const materials: THREE.Material[] = [];
    const material = (options: THREE.MeshStandardNodeMaterialParameters) => {
      const m = new THREE.MeshStandardNodeMaterial(options);
      materials.push(m);
      return m;
    };
    const ground = new BodyMesh(world, { bodies: [squishy.walls[0]], material: material({ color: 0xd8d0c2, roughness: 0.85 }) });
    const meshes: THREE.Mesh[] = [ground];
    if (squishy.walls.length > 1) {
      const glass = new BodyMesh(world, { bodies: squishy.walls.slice(1), material: material({ color: 0xb9ada0, roughness: 0.4, transparent: true, opacity: 0.22, depthWrite: false }) });
      glass.renderOrder = 1000;
      meshes.push(glass);
    }
    scene.add(...meshes);
    const run: Run = { world, squishy, meshes, materials, lastWave: world.stepCount, read: null, reading: false, lastRead: 0,
      window: { start: performance.now(), frames: 0, steps: 0, cpu: 0 }, shown: { frameMs: 0, stepsPerSecond: 0, speed: 0, cpuMs: 0 } };
    addWave(run, first);
    holder.run = run;
    // One ball: close, level with where it lands. A box: far enough back to see it whole
    const reach = count === 1 ? 1.1 : 1.4 + squishy.layout.inner;
    controls.target.set(0, count === 1 ? 0.3 : 0.6, 0);
    camera.position.set(0.55 * reach, controls.target.y + 0.35 * reach, 1.3 * reach);
  }

  // One rebuild at a time: a request made while one runs replaces the waiting one
  let wanted: number | null = null;
  let current: number = START;
  let rebuilding = false;
  async function drain() {
    rebuilding = true;
    try {
      while (wanted !== null && !startup.stopped) {
        const next = wanted;
        wanted = null;
        await build(next);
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
    wanted = current;
    for (const p of presetButtons) p.button.setAttribute('aria-pressed', String(p.count === current));
    if (!rebuilding) startup.guard(drain());
  };
  againButton.addEventListener('click', request);
  againButton.disabled = false;
  const world0 = worldOptions(1);
  caption.textContent = `The ball is a cube of ${BALL.cells}³ cells (${fmt(PARTICLES_PER_BALL)} particles, ${fmt(TETS_PER_BALL)} tets) pushed out to a sphere, made in code; contact is a sphere of ${(1e3 * RADIUS).toFixed(0)} mm at each particle. `
    + `Against NeDO's values: the same size, mass, E ${BALL.youngs / 1e3} kPa, ν ${BALL.poisson}, friction ${BALL.friction}, tilt and ${THEIRS.drop} m drop; ${(1 / world0.dt).toFixed(0)} Hz and ${world0.iterations} iterations against their ${(1 / THEIRS.dt).toFixed(0)} Hz and ${THEIRS.iterations}; `
    + 'their mesh is their own. Measured headless on an M4 Max only (docs/FINDINGS.md, "NeDO squishy ball").';
  request();

  /** The next wave once POUR.every seconds have passed since the last: read where the balls are, then place it above them. */
  const nextWave = (run: Run) => {
    if (run.reading || run.squishy.remaining === 0 || (run.world.stepCount - run.lastWave) * run.world.dt < POUR.every) return;
    run.reading = true;
    startup.guard(run.world.read().then(() => {
      run.reading = false;
      if (holder.run !== run) return;
      addWave(run, run.squishy.pourWave(run.squishy.top()));
      run.lastWave = run.world.stepCount;
    }));
  };

  const lines = (run: Run): string => {
    const { world, squishy, shown, read } = run;
    const poured = squishy.balls.length;
    return [
      `Balls:        ${fmt(poured)} of ${fmt(squishy.count)} (${fmt(poured * PARTICLES_PER_BALL)} particles, ${fmt(poured * TETS_PER_BALL)} tets)`,
      `World:        ${(1 / world.dt).toFixed(0)} Hz, ${world.iterations} iterations (NeDO: ${(1 / THEIRS.dt).toFixed(0)} Hz, ${THEIRS.iterations})`,
      `Time:         ${(world.stepCount * world.dt).toFixed(1)} s`,
      `First ball:   ${read ? `lowest point ${(1e3 * read.low).toFixed(0)} mm up, ${(1e3 * (read.high - read.low)).toFixed(0)} mm tall (300 at rest), volume ×${read.volume.toFixed(3)}` : '…'}`,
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
      run.world.update(Math.min(real, MAX_STEPS * run.world.dt));
      run.window.cpu += performance.now() - t;
      run.window.steps += run.world.stepCount - before;
      run.window.frames++;
      nextWave(run);
      // The first ball, twice a second (a readback of the particle region; the drawing needs none)
      if (!run.reading && now - run.lastRead >= 500) {
        run.reading = true;
        run.lastRead = now;
        startup.guard(run.world.read().then(() => {
          run.reading = false;
          if (holder.run !== run) return;
          run.read = ballState(run.squishy.balls[0]);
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
  Object.assign(window, { nedoSquishy: holder });
} catch (error) {
  await startup.fail(error);
}
