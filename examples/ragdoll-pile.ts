// Ragdoll pile (STE-3697): capsule ragdolls with hinge and swing-twist limits dropped down a walled
// staircase onto a floor with blocks, 1 to 4,000 of them in one World, and a wrecking arm sweeping
// the floor. The scene is ragdoll-pile-scene.ts; this file draws it and handles the controls.
// Bodies are drawn straight from the GPU by BodyMesh (capsule limbs, sphere heads): nothing is read
// back to draw. The count control rebuilds the World; the old one and its meshes are destroyed first.
// On a dev server with the local-only SMPL files (examples/smpl-bodies.ts), each ragdoll can be drawn as a body mesh
// skinned from the same bodies instead ("Body: mesh | capsules"); without them the page is as before.

import * as THREE from 'three/webgpu';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
import { BodyMesh, recommendedLimits, World } from 'three-avbd';
import { buildRagdollPile, COUNTS, countAt, pileLayout, positionOf, PRESETS, type RagdollPile, SLIDER_STEPS, WORLD, worldOptions } from './ragdoll-pile-scene.ts';
import { addBodyToggle, HumanoidMeshes, loadBodyModels } from './smpl-bodies.ts';
import { capsuleRagdollRig } from './smpl-retarget.ts';
import { releaseRenderer, requireWebGpu, startExample } from './startup.ts';

const status = document.getElementById('status')!;
const caption = document.getElementById('caption')!;
const slider = document.getElementById('count') as HTMLInputElement;
const countText = document.getElementById('countText') as HTMLOutputElement;
const presetBox = document.getElementById('presets')!;
const dropButton = document.getElementById('drop') as HTMLButtonElement;
const armButton = document.getElementById('arm') as HTMLButtonElement;
const pauseButton = document.getElementById('pause') as HTMLButtonElement;
const startup = startExample(status);

/** Most steps one frame runs: a slower frame plays the scene in slow motion rather than fall behind. */
const MAX_STEPS = 2;
/** Above this many ragdolls the shadow map is off (older GPUs). */
const SHADOW_LIMIT = 200;
const fmt = (n: number) => n.toLocaleString('en-US');
const SHIRTS = [0xc8553d, 0x3d6fc8, 0xe0b44a, 0x6aa86b, 0x9b6bb5, 0xd9774a, 0x4aa8a0, 0xb8434f].map(c => new THREE.Color(c));

/** One count's world, its meshes and what the status line measures about it. */
interface Run {
  world: World;
  pile: RagdollPile;
  meshes: THREE.Mesh[];
  materials: THREE.Material[];
  /** The ragdolls as capsules and spheres, and as body meshes (null without the local files). */
  capsules: THREE.Mesh[];
  bodies: HumanoidMeshes | null;
  /** Seconds the arm has swept (simulated). */
  armTime: number;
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
  renderer.shadowMap.enabled = true;
  document.body.append(renderer.domElement);

  const scene = new THREE.Scene();
  scene.background = new THREE.Color(0x101216);
  const camera = new THREE.PerspectiveCamera(45, innerWidth / innerHeight, 0.1, 1000);
  const controls = startup.own(new OrbitControls(camera, renderer.domElement), c => c.dispose());
  scene.add(new THREE.HemisphereLight(0xdde8ff, 0x302820, 1.5));
  const sun = new THREE.DirectionalLight(0xffffff, 2.3);
  sun.position.set(-8, 16, 6);
  sun.shadow.mapSize.set(2048, 2048);
  scene.add(sun, sun.target);
  // Body meshes where the local files are served (null elsewhere: capsules only, no toggle)
  const models = await loadBodyModels();
  const rig = capsuleRagdollRig();
  let drawMeshes = models !== null;
  const showBodies = (run: Run | null) => {
    if (!run?.bodies) return;
    run.bodies.visible = drawMeshes;
    for (const m of run.capsules) m.visible = !drawMeshes;
  };

  /** The one world on show (null while rebuilding); released before the renderer at shutdown. */
  const holder = startup.own({ run: null as Run | null }, h => { if (h.run) teardown(h.run); h.run = null; });
  let paused = false;
  let sweeping = false;

  function teardown(run: Run) {
    for (const mesh of run.meshes) {
      scene.remove(mesh);
      mesh.geometry.dispose(); // a BodyMesh's releases its ID and colour storage
    }
    run.world.destroy();
    for (const material of run.materials) material.dispose();
  }

  const material = (color: number, roughness: number, translucent = false) => {
    const m = new THREE.MeshStandardNodeMaterial({ color, roughness });
    if (translucent) Object.assign(m, { transparent: true, opacity: 0.18, depthWrite: false });
    return m;
  };

  async function build(count: number) {
    if (holder.run) teardown(holder.run);
    holder.run = null;
    const layout = pileLayout(count);
    const world = await World.create({ renderer, ...worldOptions(layout) });
    if (startup.stopped) { world.destroy(); return; }
    world.maxSubsteps = MAX_STEPS;
    const pile = buildRagdollPile(world, count);
    const ground = pile.arena.filter(b => !pile.walls.includes(b));
    const materials = [material(0xd9c9a8, 0.6), material(0xe8dcc8, 0.5), material(0x5a616b, 0.9), material(0x3a3f47, 0.9, true), material(0xf2a33a, 0.4)];
    const limbs = new BodyMesh(world, { bodies: 'capsule', material: materials[0] });
    const heads = new BodyMesh(world, { bodies: 'sphere', material: materials[1] });
    const floor = new BodyMesh(world, { bodies: ground, material: materials[2] });
    const wallMesh = new BodyMesh(world, { bodies: pile.walls, material: materials[3] });
    const arm = new BodyMesh(world, { bodies: [pile.arm], material: materials[4] });
    // Each ragdoll's pelvis and torso in a shirt colour
    pile.ragdolls.forEach((doll, n) => {
      const shirt = SHIRTS[n % SHIRTS.length];
      limbs.setColor(doll.bodies[0], shirt.clone().multiplyScalar(0.7));
      limbs.setColor(doll.bodies[1], shirt);
    });
    const meshes: THREE.Mesh[] = [limbs, heads, floor, wallMesh, arm];
    const shadows = count <= SHADOW_LIMIT;
    sun.castShadow = shadows;
    for (const m of [limbs, heads, arm]) m.castShadow = shadows;
    for (const m of [limbs, heads, floor]) m.receiveShadow = shadows;
    const bodies = models ? new HumanoidMeshes(world, models, rig, pile.ragdolls.map(d => d.bodies)) : null;
    if (bodies) {
      bodies.castShadow = bodies.receiveShadow = shadows;
      meshes.push(...bodies.meshes);
      materials.push(...bodies.materials);
    }
    scene.add(...meshes);

    // Frame the arena, keeping the direction the visitor has orbited to
    const { half, end } = layout;
    const target = new THREE.Vector3(0, 0.6, end * 0.55);
    const distance = Math.max(14, Math.hypot(half, end / 2) * 2.2);
    const offset = camera.position.lengthSq() === 0 ? new THREE.Vector3(0.75, 0.55, 0.6) : camera.position.clone().sub(controls.target);
    camera.position.copy(target).addScaledVector(offset.normalize(), distance);
    controls.target.copy(target);
    camera.near = Math.max(0.1, distance * 0.005);
    camera.far = distance * 10;
    camera.updateProjectionMatrix();
    const s = sun.shadow.camera;
    s.left = s.bottom = -Math.max(half, end / 2) - 2;
    s.right = s.top = Math.max(half, end / 2) + 2;
    s.far = 80;
    s.updateProjectionMatrix();
    sun.target.position.set(0, 0, end / 2);
    sun.position.set(-8, 16, end / 2 + 6);

    holder.run = { world, pile, meshes, materials, capsules: [limbs, heads], bodies, armTime: 0,
      window: { start: performance.now(), frames: 0, steps: 0, cpu: 0 }, shown: { frameMs: 0, stepsPerSecond: 0, speed: 0, cpuMs: 0 } };
    showBodies(holder.run);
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

  // Controls: a log slider and presets for the count, drop again, the arm and pause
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
  const setPaused = (on: boolean) => {
    paused = on;
    pauseButton.textContent = on ? 'Resume (P)' : 'Pause (P)';
    pauseButton.setAttribute('aria-pressed', String(on));
  };
  const setSweeping = (on: boolean) => {
    sweeping = on;
    armButton.textContent = on ? 'Stop the arm (A)' : 'Sweep the arm (A)';
    armButton.setAttribute('aria-pressed', String(on));
  };
  const dropAgain = () => {
    const run = holder.run;
    if (!run) return;
    run.pile.dropAgain();
    run.armTime = 0;
  };
  slider.addEventListener('input', () => show(countAt(Number(slider.value))));
  slider.addEventListener('change', () => { request(countAt(Number(slider.value))); slider.blur(); });
  dropButton.addEventListener('click', dropAgain);
  armButton.addEventListener('click', () => setSweeping(!sweeping));
  pauseButton.addEventListener('click', () => setPaused(!paused));
  const onKey = (event: KeyboardEvent) => {
    if (event.target instanceof HTMLInputElement || event.repeat) return;
    if (event.code === 'KeyP') setPaused(!paused);
    if (event.code === 'KeyD') dropAgain();
    if (event.code === 'KeyA') setSweeping(!sweeping);
  };
  addEventListener('keydown', onKey);
  startup.own(onKey, callback => removeEventListener('keydown', callback));
  if (models) addBodyToggle(status, drawMeshes, (on) => { drawMeshes = on; showBodies(holder.run); });
  slider.disabled = dropButton.disabled = armButton.disabled = pauseButton.disabled = false;
  choose(COUNTS.start);
  caption.textContent = 'Steps of 1/60 s at 10 iterations (the World defaults), at most ' + MAX_STEPS + ' a frame: a slower frame plays in slow motion. ' +
    'The public World API has no GPU step timer: frame time includes drawing, and update() is encoding and submitting only. ' +
    'Known limits, measured headless on one machine: hinges go up to about 20° past their limits on hard landings and come back; ' +
    'about 1 % of the bodies (limbs resting on step edges) keep jittering instead of coming to rest; landing limbs can sink up to their radius into a step for a few steps.';

  const lines = (run: Run): string => {
    const c = run.pile.counts;
    const s = run.shown;
    const contacts = run.world.contactStorage.demand?.contacts;
    return [
      `Ragdolls:     ${fmt(c.ragdolls)}${paused ? ', paused' : ''}${sweeping ? ', arm sweeping' : ''}`,
      `Bodies:       ${fmt(c.bodies)} (+ ${fmt(run.pile.arena.length + 1)} fixed)`,
      `Joints:       ${fmt(c.joints)} (${fmt(c.hinges)} hinges, ${fmt(c.swingTwist)} swing-twist)`,
      `Contacts:     ${contacts === undefined ? '…' : fmt(contacts)}`,
      `Frame time:   ${s.frameMs.toFixed(1)} ms (${(s.frameMs > 0 ? 1000 / s.frameMs : 0).toFixed(0)} fps), drawing included`,
      `Steps/s:      ${s.stepsPerSecond.toFixed(0)} of ${(1 / WORLD.dt).toFixed(0)}: simulation at ×${s.speed.toFixed(2)} real time`,
      `update() CPU: ${s.cpuMs.toFixed(2)} ms (encode and submit)`,
      ...(run.bodies ? [`Drawn as:     ${drawMeshes ? `body meshes (${run.bodies.detail}, ${run.bodies.trianglesPerFigure.map(fmt).join(' / ')} triangles)` : 'capsules'}, ${fmt(lastDraws)} draws last frame`] : []),
    ].join('\n');
  };

  /** Draw calls of the last frame (the renderer's count resets at each frame's start). */
  let lastDraws = 0;
  let shownText = '';
  let previous: number | null = null;
  await startup.animate(renderer, (now) => {
    const real = previous === null || !Number.isFinite(now) ? 0 : (now - previous) / 1000;
    previous = Number.isFinite(now) ? now : null;
    const run = holder.run;
    if (run) {
      if (run.world.error) throw run.world.error;
      if (!paused) {
        const dt = Math.min(real, MAX_STEPS * WORLD.dt);
        // The arm is posed where it will be after this frame's steps; it slides there over them
        if (sweeping) run.pile.sweep(run.armTime + dt);
        const before = run.world.stepCount;
        const t = performance.now();
        run.world.update(dt);
        run.window.cpu += performance.now() - t;
        const steps = run.world.stepCount - before;
        run.window.steps += steps;
        if (sweeping) run.armTime += steps * WORLD.dt;
      }
      run.window.frames++;
      const elapsed = now - run.window.start;
      if (elapsed >= 500 && run.window.frames > 0) {
        const w = run.window;
        run.shown = { frameMs: elapsed / w.frames, stepsPerSecond: (w.steps * 1000) / elapsed, speed: (w.steps * WORLD.dt * 1000) / elapsed, cpuMs: w.cpu / w.frames };
        run.window = { start: now, frames: 0, steps: 0, cpu: 0 };
      }
      const text = lines(run);
      if (text !== shownText) status.textContent = shownText = text;
    } else if (shownText !== 'Building…') {
      status.textContent = shownText = 'Building…';
    }
    controls.update();
    renderer.render(scene, camera);
    lastDraws = renderer.info.render.drawCalls;
  });

  const resize = () => {
    if (startup.stopped) return;
    camera.aspect = innerWidth / innerHeight;
    camera.updateProjectionMatrix();
    renderer.setSize(innerWidth, innerHeight);
  };
  addEventListener('resize', resize);
  startup.own(resize, callback => removeEventListener('resize', callback));
  Object.assign(window, { ragdollPile: holder });
} catch (error) {
  await startup.fail(error);
}
