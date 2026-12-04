// Flag field (STE-3653 D3-5): flags in gusty wind, 1 to 1,024 of them, on the public World API: one
// cloth with aerodynamic triangles (addCloth's `aero`) pushed by World.wind. The scene is
// flag-field-scene.ts; this file draws it and handles the controls. The flags are one ClothMesh
// (drawn from the solver's body buffer, nothing read back), the poles an instanced mesh that is not
// in the World. The count control rebuilds the World (the old one and its meshes are destroyed
// first); the wind slider changes World.wind in place. Not yet checked in a browser: its scene runs
// headless in tests-gpu/flag-field.gpu.test.ts.

import * as THREE from 'three/webgpu';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
import { ClothMesh, recommendedLimits, World } from '../src/lib/index.ts';
import { buildFlagField, COUNTS, countAt, FIELD, type FlagField, POLE, positionOf, PRESETS, SLIDER_STEPS, WIND, worldOptions } from './flag-field-scene.ts';
import { releaseRenderer, requireWebGpu, startExample } from './startup.ts';

const status = document.getElementById('status')!;
const caption = document.getElementById('caption')!;
const slider = document.getElementById('count') as HTMLInputElement;
const countText = document.getElementById('countText') as HTMLOutputElement;
const presetBox = document.getElementById('presets')!;
const windSlider = document.getElementById('wind') as HTMLInputElement;
const windText = document.getElementById('windText') as HTMLOutputElement;
const startup = startExample(status);

/** Most steps one frame runs (two make a 60 Hz frame): slower frames run the wind in slow motion. */
const MAX_STEPS = 2;
const fmt = (n: number) => n.toLocaleString('en-US');

/** One count's world, its meshes and what the status line measures about it. */
interface Run {
  world: World;
  field: FlagField;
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
  scene.background = new THREE.Color(0xa9c1d6);
  const fog = new THREE.Fog(0xa9c1d6, 40, 160);
  scene.fog = fog;
  const camera = new THREE.PerspectiveCamera(45, innerWidth / innerHeight, 0.1, 600);
  const controls = startup.own(new OrbitControls(camera, renderer.domElement), c => c.dispose());
  controls.maxPolarAngle = Math.PI * 0.49;
  // Cheap lighting for old GPUs: a hemisphere and one directional light, no shadow map
  scene.add(new THREE.HemisphereLight(0xeef4ff, 0x56684a, 1.6));
  const sun = new THREE.DirectionalLight(0xffffff, 2.2);
  sun.position.set(-0.4, 1, 0.6);
  scene.add(sun);

  const poleGeometry = startup.own(new THREE.CylinderGeometry(POLE.radius, POLE.radius, POLE.height, 8), g => g.dispose());
  const groundGeometry = startup.own(new THREE.PlaneGeometry(1, 1).rotateX(-Math.PI / 2), g => g.dispose());

  /** The one world on show (null while rebuilding); released before the renderer at shutdown. */
  const holder = startup.own({ run: null as Run | null }, h => { if (h.run) teardown(h.run); h.run = null; });
  let speed: number = WIND.speed;

  function teardown(run: Run) {
    for (const mesh of run.meshes) {
      scene.remove(mesh);
      // The ClothMesh's geometry is its own; the poles' and ground's are shared between runs
      if (mesh instanceof ClothMesh) mesh.geometry.dispose();
      if (mesh instanceof THREE.InstancedMesh) mesh.dispose();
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
    const field = buildFlagField(world, count, speed);
    const materials = [
      new THREE.MeshStandardNodeMaterial({ vertexColors: true, roughness: 0.85 }),
      new THREE.MeshStandardNodeMaterial({ color: 0xd8d8d8, roughness: 0.4, metalness: 0.6 }),
      new THREE.MeshStandardNodeMaterial({ color: 0x6f8a55, roughness: 1 }),
    ];
    const flags = new ClothMesh(world, field.cloth, { material: materials[0] as THREE.NodeMaterial });
    const poles = new THREE.InstancedMesh(poleGeometry, materials[1], count);
    const m = new THREE.Matrix4();
    field.poles.forEach((p, k) => poles.setMatrixAt(k, m.makeTranslation(p[0], POLE.height / 2, p[2])));
    const [hx, hz] = field.layout.half;
    const ground = new THREE.Mesh(groundGeometry, materials[2]);
    ground.scale.set(2 * hx + 4 * FIELD.along, 1, 2 * hz + 4 * FIELD.across);
    const meshes: THREE.Mesh[] = [ground, poles, flags];
    scene.add(...meshes);

    // Frame the field, keeping the direction the visitor has orbited to
    const distance = Math.max(4, 1.6 * Math.max(hx, hz) + 3);
    const target = new THREE.Vector3(0, POLE.height * 0.7, 0);
    const offset = camera.position.lengthSq() === 0 ? new THREE.Vector3(-0.35, 0.3, 0.9) : camera.position.clone().sub(controls.target);
    camera.position.copy(target).addScaledVector(offset.normalize(), distance);
    controls.target.copy(target);
    camera.far = distance * 8;
    camera.updateProjectionMatrix();
    fog.near = distance * 1.2;
    fog.far = distance * 4;

    holder.run = { world, field, meshes, materials,
      window: { start: performance.now(), frames: 0, steps: 0, cpu: 0 }, shown: { frameMs: 0, stepsPerSecond: 0, speed: 0, cpuMs: 0 } };
    caption.textContent = 'The first step builds its shaders and buffers and can take a second. The public World API has no GPU step timer, so the step cost is shown as steps per second and simulation speed (steps × dt ÷ time); update() CPU is encoding and submitting only. Flags do not collide with each other or their poles.';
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

  // Controls: a log slider and presets for the count, and the wind's speed
  slider.max = String(SLIDER_STEPS);
  const presetButtons = PRESETS.map((count) => {
    const button = document.createElement('button');
    button.type = 'button';
    button.textContent = fmt(count);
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
  windSlider.max = String(WIND.max);
  windSlider.value = String(speed);
  const showWind = () => { windText.value = `${speed.toFixed(1)} m/s`; };
  windSlider.addEventListener('input', () => {
    speed = Number(windSlider.value);
    showWind();
    holder.run?.field.setWind(speed);
  });
  showWind();
  slider.disabled = windSlider.disabled = false;
  choose(COUNTS.start);

  const lines = (run: Run): string => {
    const { field, world, shown } = run;
    const { flags, particles, triangles } = field.counts;
    return [
      `Flags:        ${fmt(flags)} (${fmt(particles)} particles, ${fmt(triangles)} aero triangles)`,
      `Wind:         ${speed.toFixed(1)} m/s, gusts ±${(100 * WIND.gust).toFixed(0)}%`,
      `Frame time:   ${shown.frameMs.toFixed(1)} ms (${(shown.frameMs > 0 ? 1000 / shown.frameMs : 0).toFixed(0)} fps), drawing included`,
      `Steps/s:      ${shown.stepsPerSecond.toFixed(0)} of ${(1 / world.dt).toFixed(0)}: simulation at ×${shown.speed.toFixed(2)} real time`,
      `update() CPU: ${shown.cpuMs.toFixed(2)} ms (encode and submit)`,
    ].join('\n');
  };

  let shownText = '';
  let previous: number | null = null; // seconds between frames, capped, from the timestamp the loop passes
  await startup.animate(renderer, (now) => {
    const dt = previous === null || !Number.isFinite(now) ? 0 : Math.min((now - previous) / 1000, 0.1);
    previous = Number.isFinite(now) ? now : null;
    const run = holder.run;
    if (run) {
      if (run.world.error) throw run.world.error;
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
  Object.assign(window, { flagField: holder });
} catch (error) {
  await startup.fail(error);
}
