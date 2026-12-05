// Jelly pour (STE-3658 D5 slice 3 item 3): 64 to 512 soft cubes of Stable Neo-Hookean tets poured in waves into an
// open box, colliding with each other (addTets `collide`) and with the box, on the public World API. The scene is
// jelly-pour-scene.ts; this file draws it and handles the controls. Each wave of cubes is one TetMesh (their tets'
// boundary surfaces, drawn from the solver's buffers and set out by the particle radius), or with `?debug=particles`
// the particles are one ParticleMesh instead; the box is a BodyMesh. A wave is placed after a readback of where the
// cubes are. The count comes from `?cubes=` or a button; Pour again rebuilds the World. `?damping=` gives every cube's
// tets a strain-rate damping β in ms (TetOptions.damping; default 0: none, the page as it was). Not yet checked in a
// browser: typecheck and build only.

import * as THREE from 'three/webgpu';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
import { BodyMesh, ParticleMesh, recommendedLimits, TetMesh, World } from '../src/lib/index.ts';
import { COUNTS, JellyPour, PARTICLES_PER_CUBE, POUR, RADIUS, START, worldOptions } from './jelly-pour-scene.ts';
import { releaseRenderer, requireWebGpu, startExample } from './startup.ts';

const status = document.getElementById('status')!;
const presetBox = document.getElementById('presets')!;
const pourButton = document.getElementById('pour') as HTMLButtonElement;
const startup = startExample(status);

/** Most steps one frame runs (two make a 60 Hz frame at dt 1/120): slower frames run the pour in slow motion. */
const MAX_STEPS = 2;
const fmt = (n: number) => n.toLocaleString('en-US');
/** `?cubes=` if it is one of COUNTS, else START. */
const requested = (() => {
  const n = Number(new URLSearchParams(location.search).get('cubes'));
  return (COUNTS as readonly number[]).includes(n) ? n : START;
})();
/** `?debug=particles`: draw the particles (spheres of their radius) instead of the cubes' surfaces. */
const drawParticles = new URLSearchParams(location.search).get('debug') === 'particles';
/** `?damping=`: the cubes' tet damping β in ms (above 0 and finite as f32; anything else: none), in seconds. */
const damping = (() => {
  const s = Number(new URLSearchParams(location.search).get('damping')) / 1000;
  return s > 0 && Number.isFinite(Math.fround(s)) ? s : 0;
})();

interface Run {
  world: World;
  pour: JellyPour;
  meshes: THREE.Mesh[];
  materials: THREE.Material[];
  /** Step count at the last wave, and whether a readback for the next is in flight. */
  lastWave: number;
  reading: boolean;
  window: { start: number; frames: number; steps: number };
  shown: { frameMs: number; stepsPerSecond: number; speed: number };
}

try {
  requireWebGpu();
  const renderer = startup.own(new THREE.WebGPURenderer({ antialias: true, requiredLimits: await recommendedLimits() }), releaseRenderer);
  await renderer.init();
  renderer.setPixelRatio(Math.min(devicePixelRatio, 2));
  renderer.setSize(innerWidth, innerHeight);
  document.body.append(renderer.domElement);

  const scene = new THREE.Scene();
  scene.background = new THREE.Color(0xe9e4da);
  const camera = new THREE.PerspectiveCamera(45, innerWidth / innerHeight, 0.05, 50);
  camera.position.set(1.8, 1.6, 2.2);
  const controls = startup.own(new OrbitControls(camera, renderer.domElement), c => c.dispose());
  controls.target.set(0, 0.3, 0);
  controls.maxPolarAngle = Math.PI * 0.49;
  // Cheap lighting for old GPUs: a hemisphere and one directional light, no shadow map
  scene.add(new THREE.HemisphereLight(0xfffaf0, 0x7a6a58, 1.5));
  const sun = new THREE.DirectionalLight(0xffffff, 2.2);
  sun.position.set(0.5, 1, 0.4);
  scene.add(sun);

  const holder = startup.own({ run: null as Run | null }, h => { if (h.run) teardown(h.run); h.run = null; });

  /** The cubes of the latest wave as one surface mesh (unless the particles are drawn instead). */
  function drawWave(run: Run, count: number) {
    if (drawParticles || count === 0) return;
    const material = new THREE.MeshStandardNodeMaterial({ color: 0x6fbf73, roughness: 0.35 });
    const mesh = new TetMesh(run.world, run.pour.cubes.slice(-count).map((c) => c.tets), { material, offset: RADIUS });
    run.materials.push(material);
    run.meshes.push(mesh);
    scene.add(mesh);
  }

  function teardown(run: Run) {
    for (const mesh of run.meshes) {
      scene.remove(mesh);
      mesh.geometry.dispose();
    }
    run.world.destroy();
    for (const material of run.materials) material.dispose();
  }

  async function build(count: number) {
    if (holder.run) teardown(holder.run);
    holder.run = null;
    const world = await World.create({ renderer, ...worldOptions(count) });
    if (startup.stopped) { world.destroy(); return; }
    world.maxSubsteps = MAX_STEPS;
    const pour = new JellyPour(world, count, damping > 0 ? { damping } : {});
    const first = pour.pourWave(0);
    const glass = new THREE.MeshStandardNodeMaterial({ color: 0xb9ada0, roughness: 0.9, transparent: true, opacity: 0.35 });
    const materials: THREE.Material[] = [glass];
    const meshes: THREE.Mesh[] = [new BodyMesh(world, { bodies: pour.walls, material: glass })];
    if (drawParticles) {
      const jelly = new THREE.MeshStandardNodeMaterial({ color: 0x6fbf73, roughness: 0.35 });
      materials.push(jelly);
      meshes.push(new ParticleMesh(world, { material: jelly }));
    }
    scene.add(...meshes);
    const run: Run = { world, pour, meshes, materials, lastWave: world.stepCount, reading: false, window: { start: performance.now(), frames: 0, steps: 0 }, shown: { frameMs: 0, stepsPerSecond: 0, speed: 0 } };
    drawWave(run, first);
    holder.run = run;
  }

  // One rebuild at a time: a request made while one runs replaces the waiting one
  let wanted: number | null = null;
  let current = requested;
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
    const url = new URL(location.href);
    url.searchParams.set('cubes', String(count));
    history.replaceState(null, '', url);
    if (!rebuilding) startup.guard(drain());
  };
  pourButton.addEventListener('click', () => request(current));
  pourButton.disabled = false;
  request(current);

  /** The next wave once POUR.every seconds have passed since the last: read where the cubes are, then place it above them. */
  const nextWave = (run: Run) => {
    if (run.reading || run.pour.remaining === 0 || (run.world.stepCount - run.lastWave) * run.world.dt < POUR.every) return;
    run.reading = true;
    startup.guard(run.world.read().then(() => {
      run.reading = false;
      if (holder.run !== run) return;
      drawWave(run, run.pour.pourWave(run.pour.top()));
      run.lastWave = run.world.stepCount;
    }));
  };

  const lines = (run: Run): string => {
    const { pour, world, shown } = run;
    return [
      `Cubes:        ${fmt(pour.cubes.length)} of ${fmt(pour.count)} poured (${fmt(pour.cubes.length * PARTICLES_PER_CUBE)} particles, ${fmt(pour.cubes.length * 135)} tets)`,
      `World:        ${(1 / world.dt).toFixed(0)} Hz, ${world.iterations} iterations${damping > 0 ? `, tet damping β ${(1e3 * damping).toFixed(1)} ms (?damping=)` : ''}`,
      `Drawn:        ${drawParticles ? 'the particles (?debug=particles)' : `cube surfaces, ${fmt(run.meshes.reduce((n, m) => n + (m instanceof TetMesh ? m.triangles : 0), 0))} triangles`}`,
      `Frame time:   ${shown.frameMs.toFixed(1)} ms (${(shown.frameMs > 0 ? 1000 / shown.frameMs : 0).toFixed(0)} fps), drawing included`,
      `Steps/s:      ${shown.stepsPerSecond.toFixed(0)} of ${(1 / world.dt).toFixed(0)}: simulation at ×${shown.speed.toFixed(2)} real time`,
    ].join('\n');
  };

  let shownText = '';
  let previous: number | null = null;
  await startup.animate(renderer, (now) => {
    const real = previous === null || !Number.isFinite(now) ? 0 : (now - previous) / 1000;
    previous = Number.isFinite(now) ? now : null;
    const run = holder.run;
    if (run) {
      if (run.world.error) throw run.world.error;
      const before = run.world.stepCount;
      run.world.update(Math.min(real, MAX_STEPS * run.world.dt));
      run.window.steps += run.world.stepCount - before;
      run.window.frames++;
      nextWave(run);
      const elapsed = now - run.window.start;
      if (elapsed >= 500 && run.window.frames > 0) {
        const w = run.window;
        run.shown = { frameMs: elapsed / w.frames, stepsPerSecond: (w.steps * 1000) / elapsed, speed: (w.steps * run.world.dt * 1000) / elapsed };
        run.window = { start: now, frames: 0, steps: 0 };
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
  Object.assign(window, { jellyPour: holder });
} catch (error) {
  await startup.fail(error);
}
