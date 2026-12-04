// Tablecloth pull (STE-3653 D3-10): tables laid with a cloth and 30 props each, the cloth's near edge
// pulled off by a target, 1 to 64 tables, on the public World API. The scene is tablecloth-scene.ts;
// this file draws it and handles the controls. The cloths are one ClothMesh and the props, tops and
// floor BodyMeshes (drawn from the solver's body buffer, nothing read back); the table legs are an
// instanced mesh that is not in the World. The count control and Reset rebuild the World (the old one
// and its meshes are destroyed first); Pull starts a pull at the speed slider's speed. Not yet checked
// in a browser: its scene runs headless in tests-gpu/tablecloth.gpu.test.ts.

import * as THREE from 'three/webgpu';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
import { BodyMesh, ClothMesh, recommendedLimits, World } from '../src/lib/index.ts';
import { buildTablecloth, COUNTS, countAt, positionOf, PRESETS, PULL, type Pull, SLIDER_STEPS, TABLE, tableAt, type Tablecloth, worldOptions } from './tablecloth-scene.ts';
import { releaseRenderer, requireWebGpu, startExample } from './startup.ts';

const status = document.getElementById('status')!;
const caption = document.getElementById('caption')!;
const slider = document.getElementById('count') as HTMLInputElement;
const countText = document.getElementById('countText') as HTMLOutputElement;
const presetBox = document.getElementById('presets')!;
const speedSlider = document.getElementById('speed') as HTMLInputElement;
const speedText = document.getElementById('speedText') as HTMLOutputElement;
const pullButton = document.getElementById('pull') as HTMLButtonElement;
const resetButton = document.getElementById('reset') as HTMLButtonElement;
const startup = startExample(status);

/** Most steps one frame runs (two make a 60 Hz frame): slower frames run the pull in slow motion. */
const MAX_STEPS = 2;
/** Table legs (drawn only): square, inset from the top's corners. */
const LEG = { size: 0.05, inset: 0.08 } as const;
const fmt = (n: number) => n.toLocaleString('en-US');

/** One count's world, its meshes and what the status line measures about it. */
interface Run {
  world: World;
  table: Tablecloth;
  meshes: THREE.Mesh[];
  materials: THREE.Material[];
  /** Simulated seconds since the build (the grips' clock), and the pull under way (null: none yet). */
  time: number;
  pull: Pull | null;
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
  const fog = new THREE.Fog(0xe9e4da, 20, 80);
  scene.fog = fog;
  const camera = new THREE.PerspectiveCamera(45, innerWidth / innerHeight, 0.05, 300);
  const controls = startup.own(new OrbitControls(camera, renderer.domElement), c => c.dispose());
  controls.maxPolarAngle = Math.PI * 0.49;
  // Cheap lighting for old GPUs: a hemisphere and one directional light, no shadow map
  scene.add(new THREE.HemisphereLight(0xfffaf0, 0x7a6a58, 1.5));
  const sun = new THREE.DirectionalLight(0xffffff, 2.2);
  sun.position.set(0.5, 1, 0.4);
  scene.add(sun);

  const legGeometry = startup.own(new THREE.BoxGeometry(LEG.size, TABLE.top - TABLE.thickness, LEG.size), g => g.dispose());

  /** The one world on show (null while rebuilding); released before the renderer at shutdown. */
  const holder = startup.own({ run: null as Run | null }, h => { if (h.run) teardown(h.run); h.run = null; });
  let speed: number = PULL.fast;

  function teardown(run: Run) {
    for (const mesh of run.meshes) {
      scene.remove(mesh);
      // The ClothMesh's geometry is its own and BodyMeshes own theirs; the legs' is shared between runs
      if (mesh instanceof ClothMesh || mesh instanceof BodyMesh) mesh.geometry.dispose();
      if (mesh instanceof THREE.InstancedMesh) mesh.dispose();
    }
    run.world.destroy();
    run.table.geometry.dispose();
    for (const material of run.materials) material.dispose();
  }

  async function build(count: number) {
    if (holder.run) teardown(holder.run);
    holder.run = null;
    const world = await World.create({ renderer, ...worldOptions(count) });
    if (startup.stopped) { world.destroy(); return; }
    world.maxSubsteps = MAX_STEPS;
    const table = buildTablecloth(world, count);
    const materials = [
      new THREE.MeshStandardNodeMaterial({ vertexColors: true, roughness: 0.9, side: THREE.DoubleSide }),
      new THREE.MeshStandardNodeMaterial({ color: 0xf4f1ea, roughness: 0.35 }),
      new THREE.MeshStandardNodeMaterial({ color: 0x8a5a3b, roughness: 0.7 }),
      new THREE.MeshStandardNodeMaterial({ color: 0xb9ada0, roughness: 1 }),
      new THREE.MeshStandardNodeMaterial({ color: 0x3d6fc8, roughness: 0.5 }),
    ];
    const cloth = new ClothMesh(world, table.cloth, { material: materials[0] as THREE.NodeMaterial });
    const props = (['plate', 'cup', 'bowl'] as const).map((kind) => new BodyMesh(world, { bodies: table.shapes[kind], material: materials[1] as THREE.NodeMaterial }));
    const boxes = new BodyMesh(world, { bodies: table.props.filter((_, k) => table.kinds[k] === 'box'), material: materials[4] as THREE.NodeMaterial });
    const tops = new BodyMesh(world, { bodies: table.tables, material: materials[2] as THREE.NodeMaterial });
    const floor = new BodyMesh(world, { bodies: [table.floor], material: materials[3] as THREE.NodeMaterial });
    const legs = new THREE.InstancedMesh(legGeometry, materials[2], 4 * count);
    const m = new THREE.Matrix4();
    const lx = TABLE.width / 2 - LEG.inset;
    const lz = TABLE.depth / 2 - LEG.inset;
    for (let k = 0; k < count; k++) {
      const [cx, , cz] = tableAt(table.layout, k);
      [[-lx, -lz], [lx, -lz], [-lx, lz], [lx, lz]].forEach(([x, z], c) => legs.setMatrixAt(4 * k + c, m.makeTranslation(cx + x, (TABLE.top - TABLE.thickness) / 2, cz + z)));
    }
    const meshes: THREE.Mesh[] = [floor, tops, legs, cloth, ...props, boxes];
    scene.add(...meshes);

    // Frame the tables, keeping the direction the visitor has orbited to
    const [hx, hz] = table.layout.half;
    const distance = Math.max(2.6, 1.3 * Math.max(hx, hz) + 2.4);
    const target = new THREE.Vector3(-0.4, TABLE.top, 0);
    const offset = camera.position.lengthSq() === 0 ? new THREE.Vector3(0.55, 0.55, 0.65) : camera.position.clone().sub(controls.target);
    camera.position.copy(target).addScaledVector(offset.normalize(), distance);
    controls.target.copy(target);
    camera.far = distance * 8;
    camera.updateProjectionMatrix();
    fog.near = distance * 1.5;
    fog.far = distance * 5;

    holder.run = { world, table, meshes, materials, time: 0, pull: null,
      window: { start: performance.now(), frames: 0, steps: 0, cpu: 0 }, shown: { frameMs: 0, stepsPerSecond: 0, speed: 0, cpuMs: 0 } };
    pullButton.disabled = false;
    caption.textContent = 'The first step builds its shaders and buffers and can take a second. The public World API has no GPU step timer, so the step cost is shown as steps per second and simulation speed (steps × dt ÷ time); update() CPU is encoding and submitting only. A slow pull carries the props off; at 6 m/s a real cloth slides out from under them, but here the cloth overshoots its grip and bunches, and it drags most props with it (docs/FINDINGS.md, "The tablecloth pull").';
  }

  // One rebuild at a time: a request made while one runs replaces the waiting one
  let wanted: number | null = null;
  let current: number = COUNTS.start;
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
    current = count;
    wanted = count;
    pullButton.disabled = true;
    if (!rebuilding) startup.guard(drain());
  };

  // Controls: a log slider and presets for the count, the pull's speed, Pull and Reset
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
  speedSlider.min = String(PULL.slow);
  speedSlider.max = String(PULL.max);
  speedSlider.value = String(speed);
  const showSpeed = () => { speedText.value = `${speed.toFixed(1)} m/s`; };
  speedSlider.addEventListener('input', () => {
    speed = Number(speedSlider.value);
    showSpeed();
  });
  pullButton.addEventListener('click', () => {
    const run = holder.run;
    // One pull a build: Reset lays the tables again
    if (run && !run.pull) run.pull = { start: run.time, speed };
    pullButton.disabled = true;
  });
  resetButton.addEventListener('click', () => request(current));
  showSpeed();
  slider.disabled = speedSlider.disabled = resetButton.disabled = false;
  choose(COUNTS.start);

  const lines = (run: Run): string => {
    const { table, world, shown, pull } = run;
    const { tables, props, particles, bodies } = table.counts;
    return [
      `Tables:       ${fmt(tables)} (${fmt(particles)} cloth particles, ${fmt(props)} props, ${fmt(bodies)} bodies)`,
      `Pull:         ${pull ? `${pull.speed.toFixed(1)} m/s, under way` : `ready at ${speed.toFixed(1)} m/s`}`,
      `Frame time:   ${shown.frameMs.toFixed(1)} ms (${(shown.frameMs > 0 ? 1000 / shown.frameMs : 0).toFixed(0)} fps), drawing included`,
      `Steps/s:      ${shown.stepsPerSecond.toFixed(0)} of ${(1 / world.dt).toFixed(0)}: simulation at ×${shown.speed.toFixed(2)} real time`,
      `update() CPU: ${shown.cpuMs.toFixed(2)} ms (encode and submit)`,
    ].join('\n');
  };

  let shownText = '';
  let previous: number | null = null; // seconds between frames, capped, from the timestamp the loop passes
  await startup.animate(renderer, (now) => {
    const real = previous === null || !Number.isFinite(now) ? 0 : (now - previous) / 1000;
    previous = Number.isFinite(now) ? now : null;
    const run = holder.run;
    if (run) {
      if (run.world.error) throw run.world.error;
      // The pull advances by what the World will simulate this frame, so the grips never move further a step than the pull says
      const dt = Math.min(real, MAX_STEPS * run.world.dt);
      run.time += dt;
      const before = run.world.stepCount;
      const t = performance.now();
      run.table.frame(run.time, run.pull);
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
  Object.assign(window, { tablecloth: holder });
} catch (error) {
  await startup.fail(error);
}
