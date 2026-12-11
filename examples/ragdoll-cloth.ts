// Ragdolls on a cloth (STE-3653 D3-11): 10 to 450 capsule ragdolls (110 to 4,950 bodies) dropped in layers onto a
// 100 × 100 cloth pinned on its four edges, on the public World API. The scene is ragdoll-cloth-scene.ts; this file
// draws it and handles the controls. The cloth is a ClothMesh and the ragdolls, rim and floor BodyMeshes (drawn from
// the solver's buffers, nothing read back). A count button and Drop again rebuild the World (the old one and its
// meshes are destroyed first). Not yet checked in a browser: its scene runs headless in
// tests-gpu/ragdoll-cloth.gpu.test.ts and scripts/ragdoll-cloth.ts. On a dev server with the local-only SMPL files
// (examples/smpl-bodies.ts), each ragdoll can be drawn as a body mesh skinned from the same bodies instead ("Body:
// mesh | capsules"); without them the page is as before.

import * as THREE from 'three/webgpu';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
import { BodyMesh, ClothMesh, recommendedLimits, World } from 'three-avbd';
import { buildRagdollCloth, COUNTS, type RagdollCloth, START, worldOptions } from './ragdoll-cloth-scene.ts';
import { addBodyToggle, HumanoidMeshes, loadBodyModels } from './smpl-bodies.ts';
import { capsuleRagdollRig } from './smpl-retarget.ts';
import { releaseRenderer, requireWebGpu, startExample } from './startup.ts';

const status = document.getElementById('status')!;
const presetBox = document.getElementById('presets')!;
const dropButton = document.getElementById('drop') as HTMLButtonElement;
const startup = startExample(status);

/** Most steps one frame runs (two make a 60 Hz frame at dt 1/120): slower frames run the drop in slow motion. */
const MAX_STEPS = 2;
const fmt = (n: number) => n.toLocaleString('en-US');

/** One count's world, its meshes and what the status line measures about it. */
interface Run {
  world: World;
  scene: RagdollCloth;
  meshes: THREE.Mesh[];
  materials: THREE.Material[];
  /** The ragdolls as capsules and spheres, and as body meshes (null without the local files). */
  capsules: THREE.Mesh[];
  bodies: HumanoidMeshes | null;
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
  const camera = new THREE.PerspectiveCamera(45, innerWidth / innerHeight, 0.05, 100);
  camera.position.set(8, 7, 10);
  const controls = startup.own(new OrbitControls(camera, renderer.domElement), c => c.dispose());
  controls.target.set(0, 1.6, 0);
  controls.maxPolarAngle = Math.PI * 0.49;
  // Cheap lighting for old GPUs: a hemisphere and one directional light, no shadow map
  scene.add(new THREE.HemisphereLight(0xfffaf0, 0x7a6a58, 1.5));
  const sun = new THREE.DirectionalLight(0xffffff, 2.2);
  sun.position.set(0.5, 1, 0.4);
  scene.add(sun);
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
    world.maxSubsteps = MAX_STEPS;
    const setup = buildRagdollCloth(world, count);
    const materials: THREE.Material[] = [];
    const material = (options: THREE.MeshStandardNodeMaterialParameters) => {
      const m = new THREE.MeshStandardNodeMaterial(options);
      materials.push(m);
      return m;
    };
    const cloth = new ClothMesh(world, setup.cloth, { material: material({ color: 0x588b8b, roughness: 0.85, side: THREE.DoubleSide }) });
    // Each ragdoll: pelvis, torso, head (a sphere), then capsule limbs
    const heads = setup.ragdolls.map((d) => d.bodies[2]);
    const limbs = setup.ragdolls.flatMap((d) => d.bodies.filter((_, k) => k !== 2));
    const limbMesh = new BodyMesh(world, { bodies: limbs, parts: 'capsule', material: material({ color: 0xc8553d, roughness: 0.6 }) });
    const headMesh = new BodyMesh(world, { bodies: heads, parts: 'sphere', material: material({ color: 0xf2d0a4, roughness: 0.6 }) });
    const walls = new BodyMesh(world, { bodies: setup.walls, material: material({ color: 0x8a5a3b, roughness: 0.7, transparent: true, opacity: 0.35 }) });
    const floor = new BodyMesh(world, { bodies: [setup.floor], material: material({ color: 0xb9ada0, roughness: 1 }) });
    const meshes: THREE.Mesh[] = [floor, walls, cloth, limbMesh, headMesh];
    const bodies = models ? new HumanoidMeshes(world, models, rig, setup.ragdolls.map((d) => d.bodies)) : null;
    if (bodies) {
      meshes.push(...bodies.meshes);
      materials.push(...bodies.materials);
    }
    scene.add(...meshes);
    holder.run = { world, scene: setup, meshes, materials, capsules: [limbMesh, headMesh], bodies,
      window: { start: performance.now(), frames: 0, steps: 0, cpu: 0 }, shown: { frameMs: 0, stepsPerSecond: 0, speed: 0, cpuMs: 0 } };
    showBodies(holder.run);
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
  dropButton.addEventListener('click', () => request(current));
  dropButton.disabled = false;
  if (models) addBodyToggle(status, drawMeshes, (on) => { drawMeshes = on; showBodies(holder.run); });
  request(START);

  const lines = (run: Run): string => {
    const { scene: s, world, shown } = run;
    return [
      `Ragdolls:     ${fmt(s.counts.ragdolls)} (${fmt(s.counts.bodies)} bodies, ${fmt(s.counts.joints)} joints, ${fmt(s.counts.particles)} cloth particles)`,
      `Frame time:   ${shown.frameMs.toFixed(1)} ms (${(shown.frameMs > 0 ? 1000 / shown.frameMs : 0).toFixed(0)} fps), drawing included`,
      `Steps/s:      ${shown.stepsPerSecond.toFixed(0)} of ${(1 / world.dt).toFixed(0)}: simulation at ×${shown.speed.toFixed(2)} real time`,
      `update() CPU: ${shown.cpuMs.toFixed(2)} ms (encode and submit)`,
      ...(run.bodies ? [`Drawn as:     ${drawMeshes ? `body meshes (${run.bodies.detail}, ${run.bodies.trianglesPerFigure.map(fmt).join(' / ')} triangles)` : 'capsules'}, ${fmt(lastDraws)} draws last frame`] : []),
    ].join('\n');
  };

  /** Draw calls of the last frame (the renderer's count resets at each frame's start). */
  let lastDraws = 0;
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
  Object.assign(window, { ragdollCloth: holder });
} catch (error) {
  await startup.fail(error);
}
