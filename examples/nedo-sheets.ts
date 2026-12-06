// Sheets on a spinning sphere (STE-3691): a scene after NeDO's example (https://github.com/zhojyu/nedo, Apache-2.0),
// rebuilt from its published parameters on the public World API; no code or assets of theirs. The scene is
// nedo-sheets-scene.ts (what differs from NeDO's values, and why, is in its header); this file draws it and handles
// the controls. Each sheet is a ClothMesh and the spheres and ground are BodyMeshes (drawn from the solver's buffers,
// nothing read back). Each frame the page turns the spheres to the timeline's angle with Body.moveTo and the frame's
// steps slide them there. A count button and Run again rebuild the World (the old one and its meshes are destroyed
// first).
//
// Not yet checked in a browser: no browser, screenshot or dev server may run on the development machine, so this page
// is checked by typecheck, the build and headless Dawn only (its scene in tests-gpu/nedo-sheets.gpu.test.ts and
// scripts/nedo-sheets.ts, stepped as this file steps it with `--page`). Look first at: whether the sheets land in
// order without poking through each other; whether they wind up as the sphere turns (the lowest about 220°);
// the edges where the wound sheets stretch (up to about 30%); and the speed in the status line.

import * as THREE from 'three/webgpu';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
import { BodyMesh, ClothMesh, recommendedLimits, World } from '../src/lib/index.ts';
import { buildNedoSheets, COUNTS, DURATION, type NedoSheets, SPACING, sphereAngleAt, START, TIMELINE, turnSpheres, worldOptions } from './nedo-sheets-scene.ts';
import { releaseRenderer, requireWebGpu, startExample } from './startup.ts';

const status = document.getElementById('status')!;
const presetBox = document.getElementById('presets')!;
const againButton = document.getElementById('again') as HTMLButtonElement;
const startup = startExample(status);

/** Sheet colours, lowest first. */
const PALETTE = [0xc8553d, 0xf2d0a4, 0x588b8b, 0xffd5c2, 0x93b7be] as const;
const fmt = (n: number) => n.toLocaleString('en-US');

/** One count's world, its meshes and what the status line measures about it. */
interface Run {
  world: World;
  scene: NedoSheets;
  /** Steps a 60 Hz frame (five at dt 1/300): slower frames run the scene in slow motion. */
  stepsPerFrame: number;
  meshes: THREE.Mesh[];
  materials: THREE.Material[];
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

  /** Look at the grid of spheres from NeDO's view direction, far enough back to see all of it. */
  function frameCamera(run: Run) {
    const { columns, rows } = run.scene.layout;
    const reach = 1.1 + (Math.max(columns, rows) - 1) * SPACING * 0.75;
    controls.target.set(0, 0.3, 0);
    camera.position.copy(new THREE.Vector3(2.0, 1.2, 3.0).normalize().multiplyScalar(2.2 * reach)).add(controls.target);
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

  async function build(count: number) {
    if (holder.run) teardown(holder.run);
    holder.run = null;
    const world = await World.create({ renderer, ...worldOptions(count) });
    if (startup.stopped) { world.destroy(); return; }
    const stepsPerFrame = Math.round(1 / 60 / world.dt);
    world.maxSubsteps = stepsPerFrame;
    const built = buildNedoSheets(world, count);
    const materials: THREE.Material[] = [];
    const material = (options: THREE.MeshStandardNodeMaterialParameters) => {
      const m = new THREE.MeshStandardNodeMaterial(options);
      materials.push(m);
      return m;
    };
    const sheets = built.sheets.flatMap((layers) => layers.map((cloth, j) =>
      new ClothMesh(world, cloth, { material: material({ color: PALETTE[j % PALETTE.length], roughness: 0.85, side: THREE.DoubleSide }) })));
    const spheres = new BodyMesh(world, { bodies: built.spheres, parts: 'sphere', material: material({ color: 0x3d6fc8, roughness: 0.5 }) });
    const ground = new BodyMesh(world, { bodies: [built.ground], material: material({ color: 0xb9ada0, roughness: 1 }) });
    const meshes: THREE.Mesh[] = [ground, spheres, ...sheets];
    scene.add(...meshes);
    holder.run = { world, scene: built, stepsPerFrame, meshes, materials,
      window: { start: performance.now(), frames: 0, steps: 0, cpu: 0 }, shown: { frameMs: 0, stepsPerSecond: 0, speed: 0, cpuMs: 0 } };
    frameCamera(holder.run);
  }

  // One rebuild at a time: a request made while one runs replaces the waiting one
  let wanted: number | null = null;
  let current: number = START;
  let rebuilding = false;
  async function drain() {
    rebuilding = true;
    try {
      while (wanted !== null && !startup.stopped) {
        const count = wanted;
        wanted = null;
        await build(count);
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
    button.addEventListener('click', () => request(count));
    presetBox.append(button);
    return { count, button };
  });
  const request = (count: number) => {
    current = count;
    wanted = count;
    for (const p of presetButtons) p.button.setAttribute('aria-pressed', String(p.count === count));
    if (!rebuilding) startup.guard(drain());
  };
  againButton.addEventListener('click', () => request(current));
  againButton.disabled = false;
  request(START);

  const phase = (t: number): string =>
    t < TIMELINE.settle ? 'settling' : t < TIMELINE.settle + TIMELINE.spin ? 'the sphere turns' : t < DURATION ? 'holding' : 'done (Run again restarts)';
  const lines = (run: Run): string => {
    const { world, shown } = run;
    const t = world.stepCount * world.dt;
    return [
      `Spheres:      ${fmt(run.scene.counts.spheres)} (${fmt(run.scene.counts.sheets)} sheets, ${fmt(run.scene.counts.particles)} particles, radius ${(1e3 * run.scene.radius).toFixed(0)} mm)`,
      `World:        ${(1 / world.dt).toFixed(0)} Hz, ${world.iterations} iterations (NeDO: 300 Hz, 15)`,
      `Time:         ${Math.min(t, DURATION).toFixed(1)} of ${DURATION} s, ${phase(t)}; sphere at ${((sphereAngleAt(t) * 180) / Math.PI).toFixed(0)}°`,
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
  Object.assign(window, { nedoSheets: holder });
} catch (error) {
  await startup.fail(error);
}
