// Terrain: spheres and capsules by the thousand poured over a 513 × 513 heightfield of hills, on the public
// World API (World.addHeightfield): one slider, pour again, and the numbers that matter. The scene is
// terrain-scene.ts; this file draws it and handles the controls. The ground is a three.js mesh made from the
// heightfield body's own grid (the f32 heights the GPU collides with, in its triangulation); the bodies are drawn
// straight from the GPU by BodyMesh. The slider rebuilds the world: the old one and its meshes are destroyed
// first, so a count change never leaks.

import * as THREE from 'three/webgpu';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
import { BodyMesh, recommendedLimits, World } from '../src/lib/index.ts';
import { buildTerrain, COUNTS, countAt, positionOf, PRESETS, SLIDER_STEPS, TERRAIN, type TerrainScene, terrainHeights, terrainLayout, worldOptions } from './terrain-scene.ts';
import { releaseRenderer, requireWebGpu, startExample } from './startup.ts';

const status = document.getElementById('status')!;
const caption = document.getElementById('caption')!;
const slider = document.getElementById('count') as HTMLInputElement;
const countText = document.getElementById('countText') as HTMLOutputElement;
const presetBox = document.getElementById('presets')!;
const pourButton = document.getElementById('pour') as HTMLButtonElement;
const startup = startExample(status);

/** Bodies added to the world per frame while pouring, so a large count never freezes the page. */
const CHUNK = 8_000;
const PALETTE = [0xe0b44a, 0xc8553d, 0x4f8fc0, 0xd9c9a8, 0x9b6bb5, 0xf2f2f2].map(c => new THREE.Color(c));
const fmt = (n: number) => n.toLocaleString('en-US');

/** What one count's world is made of, and what the status line measures about it. */
interface Run {
  world: World;
  scene: TerrainScene;
  ground: THREE.Mesh;
  spheres: BodyMesh;
  capsules: BodyMesh;
  materials: THREE.Material[];
  /** The measuring window: since when (ms), frames and steps in it, and the CPU time spent in update(). */
  window: { start: number; frames: number; steps: number; cpu: number };
  /** The last window's numbers, shown until the next. */
  shown: { frameMs: number; stepsPerSecond: number; speed: number; cpuMs: number };
}

/** The heightfield's grid as a lit mesh: the same samples and the same two triangles a cell (heightfield.ts). */
function groundGeometry(scene: TerrainScene): THREE.BufferGeometry {
  const hf = scene.terrain.heightfield!.heightfield;
  const { rows, columns } = hf;
  const yc = hf.center[1];
  const positions = new Float32Array(3 * rows * columns);
  const colors = new Float32Array(3 * rows * columns);
  const low = new THREE.Color(0x4d6b3c), high = new THREE.Color(0xb9a77a), rim = new THREE.Color(0x6d6458), c = new THREE.Color();
  for (let i = 0; i < rows; i++) for (let j = 0; j < columns; j++) {
    const v = i * columns + j;
    const y = hf.local[v] + yc;
    positions.set([hf.xs[j], y, hf.zs[i]], 3 * v);
    c.copy(low).lerp(high, Math.min(Math.max((y + TERRAIN.hills) / (2 * TERRAIN.hills), 0), 1));
    if (y > TERRAIN.hills * 1.5) c.lerp(rim, Math.min((y - TERRAIN.hills * 1.5) / TERRAIN.rim, 1));
    colors.set([c.r, c.g, c.b], 3 * v);
  }
  // Triangle 2c is (v00, v11, v01) and 2c + 1 is (v00, v10, v11), counter-clockwise from above
  const index = new Uint32Array(6 * (rows - 1) * (columns - 1));
  let k = 0;
  for (let i = 0; i < rows - 1; i++) for (let j = 0; j < columns - 1; j++) {
    const v00 = i * columns + j, v01 = v00 + 1, v10 = v00 + columns, v11 = v10 + 1;
    index.set([v00, v11, v01, v00, v10, v11], k);
    k += 6;
  }
  const geometry = new THREE.BufferGeometry();
  geometry.setAttribute('position', new THREE.BufferAttribute(positions, 3));
  geometry.setAttribute('color', new THREE.BufferAttribute(colors, 3));
  geometry.setIndex(new THREE.BufferAttribute(index, 1));
  geometry.computeVertexNormals();
  return geometry;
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
  scene.background = new THREE.Color(0x9fb4c8);
  scene.fog = new THREE.Fog(0x9fb4c8, 150, 420);
  const camera = new THREE.PerspectiveCamera(45, innerWidth / innerHeight, 0.5, 1000);
  const controls = startup.own(new OrbitControls(camera, renderer.domElement), c => c.dispose());
  controls.maxPolarAngle = Math.PI * 0.48;
  // Cheap lighting for old GPUs: a hemisphere and one directional light, no shadow map
  scene.add(new THREE.HemisphereLight(0xe8f0ff, 0x4a4030, 1.6));
  const sun = new THREE.DirectionalLight(0xffffff, 2.4);
  sun.position.set(0.6, 1, 0.25);
  scene.add(sun);

  // Low-poly bodies: at 64,000 of them the vertex count is what the GPU pays for
  const sphereGeometry = startup.own(new THREE.IcosahedronGeometry(0.5, 1), g => g.dispose());
  const capsuleGeometry = startup.own(new THREE.CapsuleGeometry(0.5, 1, 3, 8), g => g.dispose());
  // One grid for every count: only the pour changes
  const heights = terrainHeights();

  /** The one world on show (null while rebuilding); released last-to-first at shutdown, before the renderer. */
  const holder = startup.own({ run: null as Run | null }, h => { if (h.run) teardown(h.run); h.run = null; });

  function teardown(run: Run) {
    for (const mesh of [run.spheres, run.capsules, run.ground]) {
      scene.remove(mesh);
      mesh.geometry.dispose(); // a BodyMesh's releases its ID and colour storage
    }
    run.world.destroy();
    for (const material of run.materials) material.dispose();
  }

  /** Build the world for `count` bodies: the terrain now, the pour over the next frames. */
  async function build(count: number) {
    if (holder.run) teardown(holder.run);
    holder.run = null;
    const layout = terrainLayout(count);
    const world = await World.create({ renderer, ...worldOptions(layout) });
    if (startup.stopped) { world.destroy(); return; }
    // One step a frame at most: slower than 60 fps the simulation slows down instead of spiralling
    world.maxSubsteps = 1;
    const pour = buildTerrain(world, count, heights);
    const materials = [
      new THREE.MeshStandardNodeMaterial({ vertexColors: true, roughness: 0.95 }),
      new THREE.MeshStandardNodeMaterial({ color: 0xffffff, roughness: 0.5 }),
      new THREE.MeshStandardNodeMaterial({ color: 0xffffff, roughness: 0.5 }),
    ];
    const ground = new THREE.Mesh(groundGeometry(pour), materials[0]);
    const spheres = new BodyMesh(world, { bodies: 'sphere', geometry: sphereGeometry, material: materials[1] });
    const capsules = new BodyMesh(world, { bodies: 'capsule', geometry: capsuleGeometry, material: materials[2] });
    scene.add(ground, spheres, capsules);

    // Frame the pour, keeping the viewing direction the visitor has orbited to
    const distance = Math.max(40, layout.half * 2.2);
    const target = new THREE.Vector3(0, 0, 0);
    const offset = camera.position.lengthSq() === 0 ? new THREE.Vector3(0.7, 0.55, 0.8) : camera.position.clone().sub(controls.target);
    camera.position.copy(target).addScaledVector(offset.normalize(), distance);
    controls.target.copy(target);
    camera.updateProjectionMatrix();

    holder.run = { world, scene: pour, ground, spheres, capsules, materials,
      window: { start: performance.now(), frames: 0, steps: 0, cpu: 0 }, shown: { frameMs: 0, stepsPerSecond: 0, speed: 0, cpuMs: 0 } };
    caption.textContent = '';
  }

  // One rebuild at a time: a request made while one runs replaces the waiting one
  let wanted: number | null = null;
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
  const request = (count: number) => {
    wanted = count;
    if (!rebuilding) startup.guard(drain());
  };

  // Controls: a log slider, presets, and pour again
  slider.max = String(SLIDER_STEPS);
  const presetButtons = PRESETS.map((count) => {
    const button = document.createElement('button');
    button.type = 'button';
    button.textContent = count >= 1000 ? `${count / 1000}k` : String(count);
    button.setAttribute('aria-pressed', 'false');
    button.addEventListener('click', () => choose(count));
    presetBox.append(button);
    return { count, button };
  });
  const show = (count: number) => {
    countText.value = fmt(count);
    for (const p of presetButtons) p.button.setAttribute('aria-pressed', String(p.count === count));
  };
  const choose = (count: number) => {
    slider.value = String(positionOf(count));
    show(count);
    request(count);
  };
  slider.addEventListener('input', () => show(countAt(Number(slider.value))));
  slider.addEventListener('change', () => { request(countAt(Number(slider.value))); slider.blur(); });
  const pourAgain = () => {
    const run = holder.run;
    if (run && run.scene.remaining === 0) run.scene.restack();
  };
  pourButton.addEventListener('click', pourAgain);
  slider.disabled = pourButton.disabled = false;
  choose(COUNTS.start);
  const onKey = (event: KeyboardEvent) => {
    if (event.target instanceof HTMLInputElement || event.repeat) return;
    if (event.code === 'KeyR') pourAgain();
  };
  addEventListener('keydown', onKey);
  startup.own(onKey, callback => removeEventListener('keydown', callback));

  const lines = (run: Run): string => {
    const { scene: pour, world, shown } = run;
    const done = pour.remaining === 0;
    const spheres = pour.pile.filter(b => b.shape === 'sphere').length;
    return [
      done ? `Bodies:       ${fmt(pour.pile.length)} (${fmt(spheres)} spheres, ${fmt(pour.pile.length - spheres)} capsules)` : `Pouring:      ${fmt(pour.pile.length)} of ${fmt(pour.layout.count)} bodies…`,
      `Terrain:      ${TERRAIN.samples} × ${TERRAIN.samples} heightfield, ${fmt(2 * (TERRAIN.samples - 1) ** 2)} triangles`,
      done ? `Frame time:   ${shown.frameMs.toFixed(1)} ms (${(shown.frameMs > 0 ? 1000 / shown.frameMs : 0).toFixed(0)} fps), drawing included` : 'Frame time:   waiting for the pour',
      done ? `Steps/s:      ${shown.stepsPerSecond.toFixed(0)} of ${(1 / world.dt).toFixed(0)}: simulation at ×${shown.speed.toFixed(2)} real time` : '',
      done ? `update() CPU: ${shown.cpuMs.toFixed(2)} ms (encode and submit)` : '',
    ].filter(Boolean).join('\n');
  };

  let shownText = '';
  let previous: number | null = null; // seconds between frames, capped, from the timestamp the loop passes
  await startup.animate(renderer, (now) => {
    const dt = previous === null || !Number.isFinite(now) ? 0 : Math.min((now - previous) / 1000, 0.1);
    previous = Number.isFinite(now) ? now : null;
    const run = holder.run;
    if (run) {
      if (run.world.error) throw run.world.error;
      if (run.scene.remaining > 0) {
        for (const body of run.scene.fill(CHUNK)) (body.shape === 'sphere' ? run.spheres : run.capsules).setColor(body, PALETTE[(body.index * 2654435761 >>> 0) % PALETTE.length]);
        if (run.scene.remaining === 0) {
          caption.textContent = 'The first step builds its shaders and buffers and can take a second. Frame time includes drawing the 524,288-triangle ground. The public World API has no GPU step timer, so the step cost is shown as steps per second and simulation speed (steps × dt ÷ time); update() CPU is encoding and submitting only. The pour is spheres and capsules; boxes and hulls collide with heightfields too, but this page does not pour them.';
          run.window = { start: now, frames: 0, steps: 0, cpu: 0 };
        }
      } else {
        const before = run.world.stepCount;
        const t = performance.now();
        run.world.update(dt);
        run.window.cpu += performance.now() - t;
        run.window.steps += run.world.stepCount - before;
        run.window.frames++;
        const elapsed = now - run.window.start;
        if (elapsed >= 500 && run.window.frames > 0) {
          const w = run.window;
          run.shown = { frameMs: elapsed / w.frames, stepsPerSecond: (w.steps * 1000) / elapsed, speed: (w.steps * run.world.dt * 1000) / elapsed, cpuMs: w.cpu / w.frames };
          run.window = { start: now, frames: 0, steps: 0, cpu: 0 };
        }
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
  Object.assign(window, { terrain: holder });
} catch (error) {
  await startup.fail(error);
}
