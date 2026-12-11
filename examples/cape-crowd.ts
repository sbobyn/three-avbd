// Cape crowd (D2-8): figures on Three.js skeletons built in code, bound to one World with
// bindSkeleton, each wearing a particle cape pinned at the collar through skin weights, marching
// round rings through crates and balls. The scene is cape-crowd-scene.ts; this file draws it and
// handles the controls. Figures are drawn as their collision proxies (BodyMesh capsules and
// spheres) and the capes as a surface whose vertices are read from the particles' records in the
// vertex shader (three-avbd/advanced's body layout): nothing is read back to draw. The count
// control rebuilds the World; the old one and its meshes are destroyed first.
// On a dev server with the local-only SMPL files (examples/smpl-bodies.ts), each figure can be drawn as a body mesh
// skinned from its proxies instead ("Body: mesh | capsules"); without them the page is as before.

import { attribute, cross, faceDirection, normalize, storage, transformNormalToView, uint, varying } from 'three/tsl';
import * as THREE from 'three/webgpu';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
import { BodyMesh, type Body, recommendedLimits, World } from 'three-avbd';
import { B_POS, BODY_FLOATS } from 'three-avbd/advanced';
import { buildCrowd, CAPE, CAPE_PARTICLES, type CapeCrowd, capeAt, COUNTS, countAt, type GaitName, positionOf, PRESETS, SLIDER_STEPS, WORLD, worldOptions } from './cape-crowd-scene.ts';
import { addBodyToggle, HumanoidMeshes, loadBodyModels } from './smpl-bodies.ts';
import { crowdRig } from './smpl-retarget.ts';
import { releaseRenderer, requireWebGpu, startExample } from './startup.ts';

const status = document.getElementById('status')!;
const caption = document.getElementById('caption')!;
const slider = document.getElementById('count') as HTMLInputElement;
const countText = document.getElementById('countText') as HTMLOutputElement;
const presetBox = document.getElementById('presets')!;
const gaitButton = document.getElementById('gait') as HTMLButtonElement;
const pauseButton = document.getElementById('pause') as HTMLButtonElement;
const resetButton = document.getElementById('reset') as HTMLButtonElement;
const startup = startExample(status);

/** Most steps one frame runs: a slower frame runs the scene in slow motion rather than move the limbs further per step. */
const MAX_STEPS = 4;
/** Above this many figures the shadow map is off (older GPUs). */
const SHADOW_LIMIT = 256;
const fmt = (n: number) => n.toLocaleString('en-US');
const CAPE_COLORS = [0xc8553d, 0x3d6fc8, 0xe0b44a, 0x6aa86b, 0x9b6bb5, 0xd9774a, 0x4aa8a0, 0xb8434f].map(c => new THREE.Color(c));

/** One count's world, its meshes and what the status line measures about it. */
interface Run {
  world: World;
  crowd: CapeCrowd;
  meshes: THREE.Mesh[];
  materials: THREE.Material[];
  /** The figures as proxies (capsules and spheres), and as body meshes (null without the local files). */
  capsules: THREE.Mesh[];
  bodies: HumanoidMeshes | null;
  time: number;
  window: { start: number; frames: number; steps: number; cpu: number; host: number };
  shown: { frameMs: number; stepsPerSecond: number; speed: number; cpuMs: number; hostMs: number };
}

/**
 * Every cape as one surface: each vertex is a particle, placed from the solver's body buffer at the
 * particle's slot, its normal from its four neighbours. One draw for all capes.
 */
function capeSurface(world: World, crowd: CapeCrowd, material: THREE.MeshStandardNodeMaterial): THREE.Mesh {
  const { nx, ny } = CAPE;
  const n = crowd.figures.length * CAPE_PARTICLES;
  // Slots fit f32 exactly (< 2^24): each vertex's own, and its left, right, upper and lower neighbours' (itself at an edge)
  const own = new Float32Array(n);
  const around = new Float32Array(4 * n);
  const colors = new Float32Array(3 * n);
  const index: number[] = [];
  crowd.figures.forEach((figure, f) => {
    const color = CAPE_COLORS[f % CAPE_COLORS.length];
    const base = f * CAPE_PARTICLES;
    for (let j = 0; j < ny; j++) for (let i = 0; i < nx; i++) {
      const v = base + capeAt(i, j);
      const at = (a: number, b: number) => figure.cape.slot(capeAt(Math.min(Math.max(a, 0), nx - 1), Math.min(Math.max(b, 0), ny - 1)));
      own[v] = at(i, j);
      around.set([at(i - 1, j), at(i + 1, j), at(i, j - 1), at(i, j + 1)], 4 * v);
      color.toArray(colors, 3 * v);
      if (i < nx - 1 && j < ny - 1) {
        const [a, b, c, d] = [v, v + 1, v + nx, v + nx + 1];
        index.push(a, c, b, b, c, d);
      }
    }
  });
  const geometry = new THREE.BufferGeometry();
  geometry.setAttribute('position', new THREE.Float32BufferAttribute(new Float32Array(3 * n), 3));
  geometry.setAttribute('slot', new THREE.Float32BufferAttribute(own, 1));
  geometry.setAttribute('around', new THREE.Float32BufferAttribute(around, 4));
  geometry.setAttribute('capeColor', new THREE.Float32BufferAttribute(colors, 3));
  geometry.setIndex(index);
  const perBody = BODY_FLOATS / 4;
  const bodies = storage(world.bodyAttribute!, 'vec4', world.solver.bodyCapacity * perBody).toReadOnly();
  const at = (slot: THREE.Node<'float'>) => bodies.element(uint(slot).mul(perBody).add(B_POS / 4)).xyz;
  const around4 = attribute('around', 'vec4');
  material.positionNode = at(attribute('slot', 'float'));
  const normal = varying(cross(at(around4.y).sub(at(around4.x)), at(around4.w).sub(at(around4.z))));
  material.normalNode = transformNormalToView(normalize(normal)).mul(faceDirection);
  material.colorNode = attribute('capeColor', 'vec3');
  material.side = THREE.DoubleSide;
  const mesh = new THREE.Mesh(geometry, material);
  mesh.frustumCulled = false;
  return mesh;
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
  const fog = new THREE.Fog(0x101216, 30, 90);
  scene.fog = fog;
  const camera = new THREE.PerspectiveCamera(45, innerWidth / innerHeight, 0.1, 400);
  const controls = startup.own(new OrbitControls(camera, renderer.domElement), c => c.dispose());
  scene.add(new THREE.HemisphereLight(0xdde8ff, 0x302820, 1.4));
  const sun = new THREE.DirectionalLight(0xffffff, 2.4);
  sun.position.set(6, 12, 4);
  sun.castShadow = true;
  sun.shadow.mapSize.set(2048, 2048);
  scene.add(sun, sun.target);
  // Body meshes where the local files are served (null elsewhere: proxies only, no toggle)
  const models = await loadBodyModels();
  const rig = crowdRig();
  let drawMeshes = models !== null;
  const showBodies = (run: Run | null) => {
    if (!run?.bodies) return;
    run.bodies.visible = drawMeshes;
    for (const m of run.capsules) m.visible = !drawMeshes;
  };

  /** The one world on show (null while rebuilding); released before the renderer at shutdown. */
  const holder = startup.own({ run: null as Run | null }, h => { if (h.run) teardown(h.run); h.run = null; });
  let gait: GaitName = 'walk';
  let paused = false;

  function teardown(run: Run) {
    for (const mesh of run.meshes) {
      scene.remove(mesh);
      mesh.geometry.dispose(); // a BodyMesh's releases its ID and colour storage
    }
    run.world.destroy();
    for (const material of run.materials) material.dispose();
  }

  const material = (color: number, roughness: number) => new THREE.MeshStandardNodeMaterial({ color, roughness });

  async function build(count: number) {
    if (holder.run) teardown(holder.run);
    holder.run = null;
    const world = await World.create({ renderer, ...worldOptions(count, gait) });
    if (startup.stopped) { world.destroy(); return; }
    world.maxSubsteps = MAX_STEPS;
    const crowd = buildCrowd(world, count, gait);
    const proxies = new Set<Body>(crowd.figures.flatMap(f => f.binding.proxies));
    const materials = [material(0x8a96a3, 0.6), material(0xe8dcc8, 0.5), material(0xd9c9a8, 0.8), material(0xf2f2f2, 0.35), material(0x3a3f47, 0.95), material(0xffffff, 0.7)];
    const limbs = new BodyMesh(world, { bodies: 'capsule', material: materials[0] });
    const heads = new BodyMesh(world, { bodies: body => body.shape === 'sphere' && proxies.has(body), material: materials[1] });
    const crates = new BodyMesh(world, { bodies: body => body.shape === 'box' && !body.fixed, material: materials[2] });
    const balls = new BodyMesh(world, { bodies: body => body.shape === 'sphere' && !proxies.has(body), material: materials[3] });
    const arena = new BodyMesh(world, { bodies: [crowd.ground, ...crowd.walls], material: materials[4] });
    const capes = capeSurface(world, crowd, materials[5] as THREE.MeshStandardNodeMaterial);
    // Each figure's torso in its cape's colour, a shade darker
    crowd.figures.forEach((f, k) => limbs.setColor(f.binding.proxies[1], CAPE_COLORS[k % CAPE_COLORS.length].clone().multiplyScalar(0.7)));
    const meshes: THREE.Mesh[] = [limbs, heads, crates, balls, arena, capes];
    const shadows = count <= SHADOW_LIMIT;
    for (const m of meshes) m.castShadow = m.receiveShadow = shadows;
    arena.castShadow = false;
    sun.castShadow = shadows;
    const bodies = models ? new HumanoidMeshes(world, models, rig, crowd.figures.map(f => f.binding.proxies)) : null;
    if (bodies) {
      bodies.castShadow = bodies.receiveShadow = shadows;
      meshes.push(...bodies.meshes);
      materials.push(...bodies.materials);
    }
    scene.add(...meshes);

    // Frame the arena, keeping the direction the visitor has orbited to
    const half = crowd.layout.half;
    const s = sun.shadow.camera;
    s.left = s.bottom = -half - 1;
    s.right = s.top = half + 1;
    s.far = 60;
    s.updateProjectionMatrix();
    const distance = Math.max(7, half * 2.2);
    const target = new THREE.Vector3(0, 0.9, 0);
    const offset = camera.position.lengthSq() === 0 ? new THREE.Vector3(0.55, 0.42, 0.72) : camera.position.clone().sub(controls.target);
    camera.position.copy(target).addScaledVector(offset.normalize(), distance);
    controls.target.copy(target);
    camera.far = distance * 8;
    camera.updateProjectionMatrix();
    fog.near = distance * 1.2;
    fog.far = distance * 4;

    holder.run = { world, crowd, meshes, materials, capsules: [limbs, heads], bodies, time: 0,
      window: { start: performance.now(), frames: 0, steps: 0, cpu: 0, host: 0 }, shown: { frameMs: 0, stepsPerSecond: 0, speed: 0, cpuMs: 0, hostMs: 0 } };
    showBodies(holder.run);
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
    if (!rebuilding) startup.guard(drain());
  };

  // Controls: a log slider and presets for the count, the gait, pause and reset
  slider.max = String(SLIDER_STEPS);
  const presetButtons = PRESETS.map((count) => {
    const button = document.createElement('button');
    button.type = 'button';
    button.textContent = count >= 1000 ? `${count / 1024}k` : String(count);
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
  const setGait = (next: GaitName) => {
    gait = next;
    gaitButton.textContent = next === 'walk' ? 'Run (G)' : 'Walk (G)';
    gaitButton.setAttribute('aria-pressed', String(next === 'run'));
    request(current); // the gait is part of the scene: rebuilt from time 0
  };
  slider.addEventListener('input', () => show(countAt(Number(slider.value))));
  slider.addEventListener('change', () => { request(countAt(Number(slider.value))); slider.blur(); });
  gaitButton.addEventListener('click', () => setGait(gait === 'walk' ? 'run' : 'walk'));
  pauseButton.addEventListener('click', () => setPaused(!paused));
  resetButton.addEventListener('click', () => request(current));
  const onKey = (event: KeyboardEvent) => {
    if (event.target instanceof HTMLInputElement || event.repeat) return;
    if (event.code === 'KeyP') setPaused(!paused);
    if (event.code === 'KeyR') request(current);
    if (event.code === 'KeyG') setGait(gait === 'walk' ? 'run' : 'walk');
  };
  addEventListener('keydown', onKey);
  startup.own(onKey, callback => removeEventListener('keydown', callback));
  if (models) addBodyToggle(status, drawMeshes, (on) => { drawMeshes = on; showBodies(holder.run); });
  slider.disabled = gaitButton.disabled = pauseButton.disabled = resetButton.disabled = false;
  choose(COUNTS.start);
  caption.textContent = `Figures are drawn as their collision proxies. Each cape is ${CAPE.nx} × ${CAPE.ny} particles; ` +
    `its collar is pinned to the spine and shoulder bones through skin weights. Two steps of 1/120 s a 60 Hz frame, at most ${MAX_STEPS} a frame: a slower frame plays in slow motion. ` +
    'The public World API has no GPU step timer: frame time includes drawing, update() is encoding and submitting only, and "pose" is posing every skeleton and handing it to its binding. ' +
    `Speculative particle contacts (particleContactDistance) are sized to the fastest limb's travel in one step: ${worldOptions(1, 'walk').particleContactDistance} m walking, ${worldOptions(1, 'run').particleContactDistance} m running. ` +
    'There is no full continuous collision, and particles touch shapes at their centres only, never each other.';

  const lines = (run: Run): string => {
    const c = run.crowd.counts;
    const s = run.shown;
    return [
      `Figures:      ${fmt(c.figures)} (${gait})${paused ? ', paused' : ''}`,
      `Bodies:       ${fmt(c.bodies)} (${fmt(c.proxies)} proxies, ${fmt(c.props)} props)`,
      `Particles:    ${fmt(c.particles)}; distance elements ${fmt(c.constraints)}`,
      `Bone targets: ${fmt(c.targets)}`,
      `Frame time:   ${s.frameMs.toFixed(1)} ms (${(s.frameMs > 0 ? 1000 / s.frameMs : 0).toFixed(0)} fps), drawing included`,
      `Steps/s:      ${s.stepsPerSecond.toFixed(0)} of ${(1 / WORLD.dt).toFixed(0)}: simulation at ×${s.speed.toFixed(2)} real time`,
      `CPU a frame:  pose ${s.hostMs.toFixed(2)} ms, update() ${s.cpuMs.toFixed(2)} ms`,
      ...(run.bodies ? [`Drawn as:     ${drawMeshes ? `body meshes (${run.bodies.detail}, ${run.bodies.trianglesPerFigure.map(fmt).join(' / ')} triangles)` : 'proxies'}, ${fmt(lastDraws)} draws last frame`] : []),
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
        // The animation advances by what the World will simulate this frame, so limbs never move further per step than the gait says
        const dt = Math.min(real, MAX_STEPS * WORLD.dt);
        run.time += dt;
        const h = performance.now();
        run.crowd.frame(run.time);
        const t = performance.now();
        const before = run.world.stepCount;
        run.world.update(dt);
        run.window.cpu += performance.now() - t;
        run.window.host += t - h;
        run.window.steps += run.world.stepCount - before;
      }
      run.window.frames++;
      const elapsed = now - run.window.start;
      if (elapsed >= 500 && run.window.frames > 0) {
        const w = run.window;
        run.shown = { frameMs: elapsed / w.frames, stepsPerSecond: (w.steps * 1000) / elapsed, speed: (w.steps * WORLD.dt * 1000) / elapsed, cpuMs: w.cpu / w.frames, hostMs: w.host / w.frames };
        run.window = { start: now, frames: 0, steps: 0, cpu: 0, host: 0 };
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
  Object.assign(window, { capeCrowd: holder });
} catch (error) {
  await startup.fail(error);
}
