// Kinematic meshes: two pans made in code, each one static mesh body (World.addStaticMesh) moved as a fixed body,
// carrying columns of boxes by the thousand, on the public World API: one slider, restack, and the numbers that
// matter. The scene is kinematic-meshes-scene.ts; this file draws it and handles the controls. The pans, the boxes and
// the ground are drawn straight from the GPU by BodyMeshes (a pan's: its own triangles at unit size, placed by its
// body record), so nothing is read back but the World's own contact counters, every 10 steps, to grow contact
// storage. The slider rebuilds the world: the old one and its meshes are destroyed first, so a count change never
// leaks.

import * as THREE from 'three/webgpu';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
import { BodyMesh, recommendedLimits, World } from '../src/lib/index.ts';
import { buildPans, COUNTS, countAt, PAN, type Pan, type PanScene, panLayout, positionOf, PRESETS, SLIDER_STEPS, worldOptions } from './kinematic-meshes-scene.ts';
import { releaseRenderer, requireWebGpu, startExample } from './startup.ts';

const status = document.getElementById('status')!;
const caption = document.getElementById('caption')!;
const slider = document.getElementById('count') as HTMLInputElement;
const countText = document.getElementById('countText') as HTMLOutputElement;
const presetBox = document.getElementById('presets')!;
const restackButton = document.getElementById('restack') as HTMLButtonElement;
const startup = startExample(status);

/** Boxes added to the world per frame while filling, so a large count never freezes the page. */
const CHUNK = 2_500;
/** Each pan's colour, and its boxes' two colours (mixed per box so columns stand apart). */
const PAN_COLORS: Record<Pan, number> = { tray: 0x7c8a99, dish: 0x9a8270 };
const BOX_COLORS: Record<Pan, [number, number]> = { tray: [0x4f8fc0, 0x8bb8dc], dish: [0xc8553d, 0xe08a64] };
const PANS: Pan[] = ['tray', 'dish'];
const fmt = (n: number) => n.toLocaleString('en-US');
const CAPTION = 'Not yet checked in a browser. The first step builds its shaders and buffers and can take a second. Nothing is read back but the World\'s contact counters, every 10 steps, which grow contact storage as the boxes need it ("held" steps keep last step\'s contacts while it grows). In the headless test of this scene none of 2,000 or 10,000 boxes left a pan in 20 s; on a flat turntable without a rim, 54 of 10,000 slid off its edge (docs/FINDINGS.md, "Kinematic meshes"). Continuous collision treats a moving pan as still, as every moving fixed body: a pan moving faster than about a box a step would pass through boxes rather than push them (the dish\'s rim moves at most 0.08 m a step here).';

/** What one count's world is made of, and what the status line measures about it. */
interface Run {
  world: World;
  scene: PanScene;
  boxes: BodyMesh;
  pans: Record<Pan, BodyMesh>;
  materials: THREE.Material[];
  geometries: THREE.BufferGeometry[];
  /** Steps the pans have been driven since the start or the last restack. */
  step: number;
  /** The measuring window: since when (ms), frames and steps in it, and the CPU time spent in update(). */
  window: { start: number; frames: number; steps: number; cpu: number };
  /** The last window's numbers, shown until the next. */
  shown: { frameMs: number; stepsPerSecond: number; speed: number; cpuMs: number };
}

/**
 * A pan's triangles as BodyMesh draws a body: about the body's position (the mesh box's centre) and divided by its
 * size, so the record's size scales them back; normals worked out at that unit size (BodyMesh divides them by the size).
 */
function panGeometry(scene: PanScene, pan: Pan): THREE.BufferGeometry {
  const { positions, indices } = scene.geometry[pan];
  const c = scene.centers[pan], size = scene.pans[pan].size;
  const unit = new Float32Array(positions.length);
  for (let k = 0; k < positions.length; k += 3) for (let a = 0; a < 3; a++) unit[k + a] = (positions[k + a] - c[a]) / size[a];
  const geometry = new THREE.BufferGeometry();
  geometry.setAttribute('position', new THREE.BufferAttribute(unit, 3));
  geometry.setIndex(new THREE.BufferAttribute(indices, 1));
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
  scene.fog = new THREE.Fog(0x9fb4c8, 120, 360);
  const camera = new THREE.PerspectiveCamera(45, innerWidth / innerHeight, 0.2, 1000);
  const controls = startup.own(new OrbitControls(camera, renderer.domElement), c => c.dispose());
  controls.maxPolarAngle = Math.PI * 0.48;
  // Cheap lighting for old GPUs: a hemisphere and one directional light, no shadow map
  scene.add(new THREE.HemisphereLight(0xe8f0ff, 0x4a4030, 1.6));
  const sun = new THREE.DirectionalLight(0xffffff, 2.4);
  sun.position.set(0.6, 1, 0.25);
  scene.add(sun);
  const cube = startup.own(new THREE.BoxGeometry(1, 1, 1), g => g.dispose());

  /** The one world on show (null while rebuilding); released last-to-first at shutdown, before the renderer. */
  const holder = startup.own({ run: null as Run | null }, h => { if (h.run) teardown(h.run); h.run = null; });

  function teardown(run: Run) {
    for (const mesh of [run.boxes, ...Object.values(run.pans)]) {
      scene.remove(mesh);
      mesh.geometry.dispose(); // a BodyMesh's releases its ID and colour storage
    }
    run.world.destroy();
    for (const material of run.materials) material.dispose();
    for (const geometry of run.geometries) geometry.dispose();
  }

  /** Build the world for `count` boxes: the ground and the pans now, the boxes over the next frames. */
  async function build(count: number) {
    if (holder.run) teardown(holder.run);
    holder.run = null;
    const layout = panLayout(count);
    const world = await World.create({ renderer, ...worldOptions(layout) });
    if (startup.stopped) { world.destroy(); return; }
    // One step a frame at most: slower than 60 fps the simulation slows down instead of spiralling
    world.maxSubsteps = 1;
    const pans = buildPans(world, count);
    const materials = [0, 1, 2].map(() => new THREE.MeshStandardNodeMaterial({ color: 0xffffff, roughness: 0.7 }));
    const geometries = PANS.map(pan => panGeometry(pans, pan));
    const boxes = new BodyMesh(world, { bodies: 'box', geometry: cube, material: materials[0] as THREE.NodeMaterial });
    const [tray, dish] = PANS.map((pan, i) => new BodyMesh(world, { bodies: [pans.pans[pan]], geometry: geometries[i], material: materials[i + 1] as THREE.NodeMaterial }));
    boxes.setColor(pans.ground, new THREE.Color(0x5f6f52));
    for (const [pan, mesh] of [['tray', tray], ['dish', dish]] as const) mesh.setColor(pans.pans[pan], new THREE.Color(PAN_COLORS[pan]));
    scene.add(boxes, tray, dish);

    // Frame both pans, keeping the viewing direction the visitor has orbited to
    const distance = Math.max(30, layout.half * 4.5);
    const target = new THREE.Vector3(0, 0, 0);
    const offset = camera.position.lengthSq() === 0 ? new THREE.Vector3(0.2, 0.75, 1) : camera.position.clone().sub(controls.target);
    camera.position.copy(target).addScaledVector(offset.normalize(), distance);
    controls.target.copy(target);
    camera.updateProjectionMatrix();

    holder.run = { world, scene: pans, boxes, pans: { tray, dish }, materials, geometries, step: 0,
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

  // Controls: a log slider, presets, and restack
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
  const restack = () => {
    const run = holder.run;
    if (!run || run.scene.remaining > 0) return;
    run.scene.restack();
    run.step = 0;
  };
  restackButton.addEventListener('click', restack);
  slider.disabled = restackButton.disabled = false;
  choose(COUNTS.start);
  const onKey = (event: KeyboardEvent) => {
    if (event.target instanceof HTMLInputElement || event.repeat) return;
    if (event.code === 'KeyR') restack();
  };
  addEventListener('keydown', onKey);
  startup.own(onKey, callback => removeEventListener('keydown', callback));

  const color = new THREE.Color(), light = new THREE.Color();
  /** Paint a new box in its pan's colours. */
  const paint = (run: Run, body: Parameters<BodyMesh['setColor']>[0], pan: Pan) => {
    const [base, lighter] = BOX_COLORS[pan];
    color.set(base).lerp(light.set(lighter), ((body.index * 2654435761) >>> 0) / 2 ** 32);
    run.boxes.setColor(body, color);
  };

  const lines = (run: Run): string => {
    const { scene: pans, world, shown } = run;
    const done = pans.remaining === 0;
    const triangles = PANS.map(pan => fmt(pans.geometry[pan].indices.length / 3)).join(' and ');
    const storage = world.contactStorage;
    return [
      done ? `Boxes:        ${fmt(pans.boxes.length)} (${fmt(pans.layout.perPan[0])} on the tray, ${fmt(pans.layout.perPan[1])} in the dish)` : `Adding:       ${fmt(pans.boxes.length)} of ${fmt(pans.layout.count)} boxes…`,
      `Pans:         ${triangles} triangles, ${2 * (pans.layout.half + PAN.wall)} m across`,
      done ? `Frame time:   ${shown.frameMs.toFixed(1)} ms (${(shown.frameMs > 0 ? 1000 / shown.frameMs : 0).toFixed(0)} fps), drawing included` : 'Frame time:   waiting for the boxes',
      done ? `Steps/s:      ${shown.stepsPerSecond.toFixed(0)} of ${(1 / world.dt).toFixed(0)}: simulation at ×${shown.speed.toFixed(2)} real time` : '',
      done ? `update() CPU: ${shown.cpuMs.toFixed(2)} ms (encode and submit)` : '',
      done ? `Contacts:     room for ${fmt(storage.capacity.manifolds)} manifolds; ${fmt(storage.overflowSteps ?? 0)} steps overflowed, ${fmt(storage.heldSteps ?? 0)} held` : '',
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
        const start = run.scene.boxes.length;
        run.scene.fill(CHUNK).forEach((body, k) => paint(run, body, run.scene.homes[start + k]));
        if (run.scene.remaining === 0) {
          caption.textContent = CAPTION;
          run.window = { start: now, frames: 0, steps: 0, cpu: 0 };
        }
      } else {
        // The pans' motion for the step this update may take (at most one); if it takes none, the next frame asks again
        run.scene.drive(run.step + 1);
        const before = run.world.stepCount;
        const t = performance.now();
        run.world.update(dt);
        run.window.cpu += performance.now() - t;
        const taken = run.world.stepCount - before;
        run.step += taken;
        run.window.steps += taken;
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
  Object.assign(window, { kinematicMeshes: holder });
} catch (error) {
  await startup.fail(error);
}
