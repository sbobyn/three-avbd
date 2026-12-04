// How many bodies? Boxes and spheres poured into a walled arena, 1,000 to 500,000, on the public World
// API: one slider, one interaction (fire a heavy ball through the pile), and the numbers that matter.
// The scene is showcase-scale-scene.ts; this file draws it and handles the controls. Bodies are drawn
// straight from the GPU by BodyMesh: nothing is read back to draw. The slider rebuilds the world: the
// old one and its meshes are destroyed first, so a count change never leaks.

import * as THREE from 'three/webgpu';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
import { BodyMesh, type Body, recommendedLimits, type Vec3, World } from '../src/lib/index.ts';
import { BALL, buildScale, type Clamp, clampCount, COUNTS, countAt, positionOf, PRESETS, type ScaleScene, scaleLayout, SLIDER_STEPS, STORAGE, worldOptions } from './showcase-scale-scene.ts';
import { releaseRenderer, requireWebGpu, startExample } from './startup.ts';

const status = document.getElementById('status')!;
const caption = document.getElementById('caption')!;
const slider = document.getElementById('count') as HTMLInputElement;
const countText = document.getElementById('countText') as HTMLOutputElement;
const presetBox = document.getElementById('presets')!;
const fireButton = document.getElementById('fire') as HTMLButtonElement;
const startup = startExample(status);
/**
 * Opt-in island sleeping, off by default: `?sleep=1` is the recommended rule (`sleep: true`), and
 * `?sleep=spinners` adds `spinners: 0.5`, so the few spheres left spinning in place on the floor do
 * not keep the whole pile awake (docs/FINDINGS.md 2026-12-04). A pile entirely asleep is not stepped.
 */
const SLEEP_MODE = new URLSearchParams(location.search).get('sleep');
const SLEEP = SLEEP_MODE === '1' || SLEEP_MODE === 'spinners';
/** The recommended rule (defaultSleep(), which `sleep: true` means) with spinners up to 0.5 rad/s excused. */
const SPINNERS = { linear: 0.05, angular: 0.05, time: 0.5, smooth: 16, depth: 0.01, quorum: 0.05, warm: true, spinners: 0.5 };

/** Bodies added to the world per frame while pouring, so a large count never freezes the page. */
const CHUNK = 25_000;
const PALETTE = [0xe0b44a, 0xc8553d, 0x4f8fc0, 0x6aa86b, 0xd9c9a8, 0x9b6bb5].map(c => new THREE.Color(c));
const fmt = (n: number) => n.toLocaleString('en-US');
/** A fired ball's mass over a box's (edge 0.5 m, density 1), to the nearest 10. */
const BALL_MASS_RATIO = Math.round(((4 / 3) * Math.PI * BALL.radius ** 3 * BALL.density) / 0.125 / 10) * 10;

/** What one count's world is made of, and what the status line measures about it. */
interface Run {
  world: World;
  scene: ScaleScene;
  boxes: BodyMesh;
  spheres: BodyMesh;
  balls: BodyMesh;
  arena: BodyMesh;
  materials: THREE.Material[];
  clamp: Clamp;
  /** The measuring window: since when (ms), frames and steps in it, and the CPU time spent in update(). */
  window: { start: number; frames: number; steps: number; cpu: number };
  /** The last window's numbers, shown until the next. */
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
  scene.background = new THREE.Color(0x101216);
  const camera = new THREE.PerspectiveCamera(45, innerWidth / innerHeight, 0.1, 1000);
  const controls = startup.own(new OrbitControls(camera, renderer.domElement), c => c.dispose());
  // Cheap lighting for old GPUs: a hemisphere and one directional light, no shadow map
  scene.add(new THREE.HemisphereLight(0xdde8ff, 0x302820, 1.7));
  const sun = new THREE.DirectionalLight(0xffffff, 2.2);
  sun.position.set(0.5, 1, 0.3);
  scene.add(sun);

  // Spheres of a low-poly mesh: at 250,000 of them the vertex count is what the GPU pays for
  const sphereGeometry = startup.own(new THREE.IcosahedronGeometry(0.5, 1), g => g.dispose());

  /** The one world on show (null while rebuilding); released last-to-first at shutdown, before the renderer. */
  const holder = startup.own({ run: null as Run | null }, h => { if (h.run) teardown(h.run); h.run = null; });

  function teardown(run: Run) {
    for (const mesh of [run.boxes, run.spheres, run.balls, run.arena]) {
      scene.remove(mesh);
      mesh.geometry.dispose(); // releases the mesh's ID and colour storage
    }
    run.world.destroy();
    for (const material of run.materials) material.dispose();
  }

  const material = (color: number, roughness: number, translucent = false) => {
    const m = new THREE.MeshStandardNodeMaterial({ color, roughness });
    if (translucent) Object.assign(m, { transparent: true, opacity: 0.22, depthWrite: false });
    return m;
  };

  /** Build the world for `requested` bodies: the arena now, the pile over the next frames. */
  async function build(requested: number) {
    if (holder.run) teardown(holder.run);
    holder.run = null;
    const clamp = clampCount(requested, limits as { maxStorageBufferBindingSize: number; maxBufferSize: number });
    const layout = scaleLayout(clamp.count);
    const world = await World.create({ renderer, ...worldOptions(layout), storage: STORAGE, ...(SLEEP ? { sleep: SLEEP_MODE === 'spinners' ? SPINNERS : true } : {}) });
    if (startup.stopped) { world.destroy(); return; }
    // One step a frame at most: slower than 60 fps the simulation slows down instead of spiralling
    world.maxSubsteps = 1;
    const pour = buildScale(world, clamp.count);
    const materials = [material(0xd9c9a8, 0.7), material(0xc8553d, 0.5), material(0x3a3f47, 0.9, true), material(0xf2f2f2, 0.3)];
    const isBall = (body: Body) => pour.balls.includes(body);
    const boxes = new BodyMesh(world, { bodies: body => body.shape === 'box' && !body.fixed, material: materials[0] });
    const spheres = new BodyMesh(world, { bodies: body => body.shape === 'sphere' && !isBall(body), geometry: sphereGeometry, material: materials[1] });
    const arena = new BodyMesh(world, { bodies: pour.arena, material: materials[2] });
    const balls = new BodyMesh(world, { bodies: pour.balls, geometry: sphereGeometry, material: materials[3] });
    scene.add(boxes, spheres, arena, balls);

    // Frame the arena, keeping the viewing direction the visitor has orbited to
    const distance = layout.half * 2.6;
    const target = new THREE.Vector3(0, layout.latticeHeight * 0.25, 0);
    const offset = camera.position.lengthSq() === 0 ? new THREE.Vector3(0.65, 0.5, 0.75) : camera.position.clone().sub(controls.target);
    camera.position.copy(target).addScaledVector(offset.normalize(), distance);
    controls.target.copy(target);
    camera.near = Math.max(0.1, distance * 0.01);
    camera.far = distance * 12;
    camera.updateProjectionMatrix();

    holder.run = { world, scene: pour, boxes, spheres, balls, arena, materials, clamp,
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

  // Controls: a log slider, presets, and the one interaction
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
  slider.disabled = fireButton.disabled = false;
  choose(COUNTS.start);

  // Aim: where the pointer's ray meets a plane a quarter of the way up the pile, else its middle
  const pointer = new THREE.Vector2();
  let pointed = false;
  const raycaster = new THREE.Raycaster();
  const fire = (atPointer: boolean) => {
    const run = holder.run;
    if (!run || run.scene.remaining > 0) return;
    const { half, latticeHeight } = run.scene.layout;
    const to = new THREE.Vector3(0, latticeHeight * 0.25, 0);
    if (atPointer && pointed) {
      raycaster.setFromCamera(pointer, camera);
      const hit = new THREE.Vector3();
      if (raycaster.ray.intersectPlane(new THREE.Plane(new THREE.Vector3(0, 1, 0), -to.y), hit) && Math.abs(hit.x) < half && Math.abs(hit.z) < half) to.copy(hit);
    }
    // From up to 30 m in front of the target along the view, so the ball is seen arriving
    const ahead = to.clone().sub(camera.position);
    const from = camera.position.clone().addScaledVector(ahead.clone().normalize(), Math.max(0.6, ahead.length() - 30));
    run.scene.fire([from.x, from.y, from.z] as Vec3, [to.x, to.y, to.z] as Vec3);
  };
  fireButton.addEventListener('click', () => fire(false));
  // A click, not the end of an orbit drag: little movement, little time
  let down: { x: number; y: number; time: number } | null = null;
  const canvas = renderer.domElement;
  const onDown = (e: PointerEvent) => { down = { x: e.clientX, y: e.clientY, time: performance.now() }; };
  const onUp = (e: PointerEvent) => {
    pointer.set((e.clientX / innerWidth) * 2 - 1, -(e.clientY / innerHeight) * 2 + 1);
    pointed = true;
    if (down && Math.hypot(e.clientX - down.x, e.clientY - down.y) < 5 && performance.now() - down.time < 350) fire(true);
    down = null;
  };
  const onMove = (e: PointerEvent) => { pointer.set((e.clientX / innerWidth) * 2 - 1, -(e.clientY / innerHeight) * 2 + 1); pointed = true; };
  canvas.addEventListener('pointerdown', onDown);
  canvas.addEventListener('pointerup', onUp);
  canvas.addEventListener('pointermove', onMove);
  startup.own(canvas, c => { c.removeEventListener('pointerdown', onDown); c.removeEventListener('pointerup', onUp); c.removeEventListener('pointermove', onMove); });
  const onKey = (event: KeyboardEvent) => {
    if (event.target instanceof HTMLInputElement || event.repeat) return;
    // Space on a focused button presses that button instead
    if (event.code === 'Space' && !(event.target instanceof HTMLButtonElement)) { event.preventDefault(); fire(true); }
  };
  addEventListener('keydown', onKey);
  startup.own(onKey, callback => removeEventListener('keydown', callback));

  const lines = (run: Run): string => {
    const { clamp, scene: pour, world, shown } = run;
    const done = pour.remaining === 0;
    return [
      done ? `Bodies:       ${fmt(clamp.count)}` : `Pouring:      ${fmt(pour.pile.length)} of ${fmt(clamp.count)} bodies…`,
      clamp.reason === null ? 'Count:        as chosen' : `Count:        clamped from ${fmt(clamp.requested)}: ${clamp.reason}`,
      done ? `Frame time:   ${shown.frameMs.toFixed(1)} ms (${(shown.frameMs > 0 ? 1000 / shown.frameMs : 0).toFixed(0)} fps), drawing included` : 'Frame time:   waiting for the pour',
      done ? `Steps/s:      ${shown.stepsPerSecond.toFixed(0)} of ${(1 / world.dt).toFixed(0)}: simulation at ×${shown.speed.toFixed(2)} real time` : '',
      done ? `update() CPU: ${shown.cpuMs.toFixed(2)} ms (encode and submit)` : '',
      SLEEP ? `Sleeping:     ${world.sleepStats ? `${fmt(world.sleepStats.sleeping)} asleep, ${fmt(world.sleepStats.awake)} awake` : 'on, read every 10 steps'} (?sleep=${SLEEP_MODE})` : '',
      `Balls fired:  ${pour.balls.length}, each about ${fmt(BALL_MASS_RATIO)}× a box's mass`,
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
        for (const body of run.scene.fill(CHUNK)) (body.shape === 'box' ? run.boxes : run.spheres).setColor(body, PALETTE[(body.index * 2654435761 >>> 0) % PALETTE.length]);
        if (run.scene.remaining === 0) {
          caption.textContent = 'The first step builds its shaders and buffers and can take a second at large counts. Frame time includes drawing. The public World API has no GPU step timer, so the step cost is shown as steps per second and simulation speed (steps × dt ÷ time); update() CPU is encoding and submitting only. Per-kernel GPU time: the benchmark page.';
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
  Object.assign(window, { showcase: holder });
} catch (error) {
  await startup.fail(error);
}
