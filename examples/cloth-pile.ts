// Cloth pile (STE-3653 D3-11): 4 to 64 self-colliding 32 × 32 sheets dropped in a column onto a fixed sphere and
// box, on the public World API. The scene is cloth-pile-scene.ts; this file draws it and handles the controls. Each
// sheet is a ClothMesh and the props and floor are BodyMeshes (drawn from the solver's buffers, nothing read back).
// A count button, a rate button and Drop again rebuild the World (the old one and its meshes are destroyed first);
// the rates are 120 Hz and 60 Hz with particleCcd 'particles' (RATES). Self-collision turns off and on mid-run
// through the public World.setSelfCollision (STE-3737), without a rebuild. ?replay starts the
// four-sheet drop with ordered solves and early prop contacts (STE-3752).

import * as THREE from 'three/webgpu';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
import { BodyMesh, ClothMesh, recommendedLimits, World } from 'three-avbd';
import { buildClothPile, type ClothPile, COUNTS, RATES, type Rate, REPLAY, setPileSelfCollision, START, worldOptions } from './cloth-pile-scene.ts';
import { releaseRenderer, requireWebGpu, startExample } from './startup.ts';

const status = document.getElementById('status')!;
const presetBox = document.getElementById('presets')!;
const rateBox = document.getElementById('rates')!;
const dropButton = document.getElementById('drop') as HTMLButtonElement;
const selfButton = document.getElementById('self') as HTMLButtonElement;
const startup = startExample(status);
const params = new URLSearchParams(location.search);
const replay = params.has('replay');

/** Most steps one frame runs (two make a 60 Hz frame at dt 1/120, one at 1/60): slower frames run the drop in slow motion. */
const MAX_STEPS = 2;
/** Sheet colours, in turn. */
const PALETTE = [0xc8553d, 0xf2d0a4, 0x588b8b, 0xffd5c2, 0x2d3047, 0x93b7be, 0xe0a458, 0x7a9e7e] as const;
const fmt = (n: number) => n.toLocaleString('en-US');

/** One count's world, its meshes and what the status line measures about it. */
interface Run {
  world: World;
  pile: ClothPile;
  rate: Rate;
  /** Whether the sheets self-collide (World.isSelfColliding; the toggle). */
  selfColliding: boolean;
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
  const camera = new THREE.PerspectiveCamera(45, innerWidth / innerHeight, 0.05, 50);
  camera.position.set(1.6, 1.5, 2.0);
  const controls = startup.own(new OrbitControls(camera, renderer.domElement), c => c.dispose());
  controls.target.set(0, 0.35, 0);
  controls.maxPolarAngle = Math.PI * 0.49;
  // Cheap lighting for old GPUs: a hemisphere and one directional light, no shadow map
  scene.add(new THREE.HemisphereLight(0xfffaf0, 0x7a6a58, 1.5));
  const sun = new THREE.DirectionalLight(0xffffff, 2.2);
  sun.position.set(0.5, 1, 0.4);
  scene.add(sun);

  /** The one world on show (null while rebuilding); released before the renderer at shutdown. */
  const holder = startup.own({ run: null as Run | null }, h => { if (h.run) teardown(h.run); h.run = null; });

  function teardown(run: Run) {
    for (const mesh of run.meshes) {
      scene.remove(mesh);
      // ClothMeshes and BodyMeshes own their geometries
      mesh.geometry.dispose();
    }
    run.world.destroy();
    run.pile.geometry.dispose();
    for (const material of run.materials) material.dispose();
  }

  async function build(count: number, rate: Rate) {
    if (holder.run) teardown(holder.run);
    holder.run = null;
    const preset = replay && count === REPLAY.count && rate === REPLAY.rate ? REPLAY : undefined;
    const world = await World.create({ renderer, ...worldOptions(count, rate), ...preset?.options });
    if (startup.stopped) { world.destroy(); return; }
    world.maxSubsteps = MAX_STEPS;
    const pile = buildClothPile(world, count, preset?.thickness);
    const materials: THREE.Material[] = [];
    const material = (options: THREE.MeshStandardNodeMaterialParameters) => {
      const m = new THREE.MeshStandardNodeMaterial(options);
      materials.push(m);
      return m;
    };
    const sheets = pile.sheets.map((cloth, k) => new ClothMesh(world, cloth, { material: material({ color: PALETTE[k % PALETTE.length], roughness: 0.85, side: THREE.DoubleSide }) }));
    const sphere = new BodyMesh(world, { bodies: [pile.sphere], parts: 'sphere', material: material({ color: 0x3d6fc8, roughness: 0.5 }) });
    const box = new BodyMesh(world, { bodies: [pile.box], material: material({ color: 0x8a5a3b, roughness: 0.7 }) });
    const floor = new BodyMesh(world, { bodies: [pile.floor], material: material({ color: 0xb9ada0, roughness: 1 }) });
    const meshes: THREE.Mesh[] = [floor, sphere, box, ...sheets];
    scene.add(...meshes);
    holder.run = { world, pile, rate, selfColliding: true, meshes, materials,
      window: { start: performance.now(), frames: 0, steps: 0, cpu: 0 }, shown: { frameMs: 0, stepsPerSecond: 0, speed: 0, cpuMs: 0 } };
  }

  // One rebuild at a time: a request made while one runs replaces the waiting one
  let wanted: { count: number; rate: Rate } | null = null;
  let current: number = replay ? REPLAY.count : START;
  let currentRate: Rate = replay ? REPLAY.rate : 'hz120';
  let rebuilding = false;
  async function drain() {
    rebuilding = true;
    try {
      while (wanted !== null && !startup.stopped) {
        const { count, rate } = wanted;
        wanted = null;
        await build(count, rate);
        showSelf();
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
  const rateButtons = (Object.keys(RATES) as Rate[]).map((rate) => {
    const button = document.createElement('button');
    button.type = 'button';
    button.textContent = RATES[rate].label;
    button.setAttribute('aria-pressed', 'false');
    button.addEventListener('click', () => { currentRate = rate; request(current); });
    rateBox.append(button);
    return { rate, button };
  });
  const request = (count: number) => {
    current = count;
    wanted = { count, rate: currentRate };
    for (const p of presetButtons) p.button.setAttribute('aria-pressed', String(p.count === count));
    for (const r of rateButtons) r.button.setAttribute('aria-pressed', String(r.rate === currentRate));
    if (!rebuilding) startup.guard(drain());
  };
  dropButton.addEventListener('click', () => request(current));
  dropButton.disabled = false;
  // Self-collision off and on mid-run (public World.setSelfCollision): off, the sheets fall through each other
  const showSelf = () => {
    const run = holder.run;
    selfButton.disabled = !run;
    selfButton.setAttribute('aria-pressed', String(run?.selfColliding ?? true));
    selfButton.textContent = run && !run.selfColliding ? 'Self-collision: off' : 'Self-collision: on';
  };
  selfButton.addEventListener('click', () => {
    const run = holder.run;
    if (!run) return;
    run.selfColliding = setPileSelfCollision(run.world, run.pile, !run.selfColliding);
    showSelf();
  });
  request(current);

  const lines = (run: Run): string => {
    const { pile, world, shown } = run;
    return [
      `Sheets:       ${fmt(pile.counts.sheets)} (${fmt(pile.counts.particles)} particles, radius ${(1e3 * pile.radius).toFixed(1)} mm)`,
      `World:        ${RATES[run.rate].label}, ${world.iterations} iterations; self-collision ${run.selfColliding ? 'on' : 'off'}${world.solver.clashFallback === 'serial' ? ' · ordered replay' : ''}`,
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
  Object.assign(window, { clothPile: holder });
  if (import.meta.env.DEV && ['localhost', '127.0.0.1'].includes(location.hostname) && params.has('review')) {
    const review = document.createElement('script');
    review.type = 'module';
    review.src = 'http://127.0.0.1:4100/review.js';
    document.head.append(review);
  }
} catch (error) {
  await startup.fail(error);
}
