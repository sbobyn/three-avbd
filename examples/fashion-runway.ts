// Fashion runway (STE-3785): a mannequin (the cape crowd's code-built Three.js skeleton, bound with
// bindSkeleton) walks a catwalk loop in one outfit at a time, each a cloth of procedural panels
// (World.addCloth) pinned through skin weights, with a purse, a necklace and earrings on the same solver.
// The scene is fashion-runway-scene.ts; this file draws it and handles the controls. The mannequin is drawn
// as its collision proxies (BodyMesh), the outfit as a ClothMesh and the chains as ParticleMeshes, all read
// from the solver's records: nothing is read back to draw. Outfit, fabric, cloth contact and accessories are
// part of the scene, so changing one rebuilds the World (the old one and its meshes destroyed first); the
// pace and the wind change the running World. The CC0 studio skin follows the collision proxies, which can also be drawn directly.

import { studioContact } from './studio-contact.ts';
import { linenShirt } from './runway-tailoring.ts';
import { runwaySkin } from './runway-skin.ts';
import { createRunwayStudio, runwayFabric } from './runway-studio.ts';
import * as THREE from 'three/webgpu';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
import { BodyMesh, type Body, ClothMesh, ParticleMesh, recommendedLimits, World } from 'three-avbd';
import {
  ACCESSORIES, type AccessoryName, buildRunway, DEFAULTS, FABRICS, type FabricName, type Method, METHODS, OUTFITS, type OutfitName, PACE,
  makeMannequin, PROXIES, type Runway, type RunwayOptions, RUNWAY, WORLD, worldOptions,
} from './fashion-runway-scene.ts';
import { addBodyToggle, HumanoidMeshes, loadBodyModels } from './smpl-bodies.ts';
import { skeletonRig } from './smpl-retarget.ts';
import { releaseRenderer, requireWebGpu, startExample } from './startup.ts';

const status = document.getElementById('status')!;
const caption = document.getElementById('caption')!;
const outfitSelect = document.getElementById('outfit') as HTMLSelectElement;
const fabricSelect = document.getElementById('fabric') as HTMLSelectElement;
const methodSelect = document.getElementById('method') as HTMLSelectElement;
const paceSlider = document.getElementById('pace') as HTMLInputElement;
const paceText = document.getElementById('paceText') as HTMLOutputElement;
const windSlider = document.getElementById('wind') as HTMLInputElement;
const windText = document.getElementById('windText') as HTMLOutputElement;
const accessoryBox = document.getElementById('accessories')!;
const pauseButton = document.getElementById('pause') as HTMLButtonElement;
const resetButton = document.getElementById('reset') as HTMLButtonElement;
const startup = startExample(status);

/** Most steps one frame runs: a slower frame plays in slow motion rather than move the limbs further per step. */
const MAX_STEPS = 4;
/** The pace slider's notches (0 to PACE_STEPS) run PACE.min to PACE.max; the wind slider's are 1 m/s each. */
const PACE_STEPS = 8;
const paceAt = (notch: number) => PACE.min + ((PACE.max - PACE.min) * notch) / PACE_STEPS;
const fmt = (n: number) => n.toLocaleString('en-US');

interface Run {
  world: World;
  runway: Runway;
  meshes: THREE.Mesh[];
  materials: THREE.NodeMaterial[];
  /** The mannequin as proxies (capsules and a sphere), and as a body mesh (null without the local files). */
  capsules: THREE.Mesh[];
  bodies: HumanoidMeshes | ReturnType<typeof runwaySkin> | null;
  /** Simulated time owed to the walk (s): what a frame left over, less than a step. */
  carry: number;
  window: { start: number; frames: number; steps: number; cpu: number };
  shown: { frameMs: number; stepsPerSecond: number; speed: number; cpuMs: number; stepsPerFrame: number };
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
  startup.own(createRunwayStudio(renderer, scene), release => release());
  const camera = new THREE.PerspectiveCamera(40, innerWidth / innerHeight, 0.05, 80);
  camera.position.set(1.15, 1.58, 2.98);
  const controls = startup.own(new OrbitControls(camera, renderer.domElement), c => c.dispose());
  controls.target.set(0, RUNWAY.height + 1, 0);
  const frame = () => {
    const panel = document.querySelector('aside')!;
    const inset = innerWidth > 900 ? panel.offsetWidth : 0;
    const top = innerWidth <= 600 ? panel.getBoundingClientRect().bottom : 0;
    camera.zoom = Math.max(0.1, 1 - top / innerHeight);
    camera.setViewOffset(innerWidth, innerHeight, -inset/2, -top/2, innerWidth, innerHeight);
  };
  frame();
  const panelSize = new ResizeObserver(frame);
  panelSize.observe(document.querySelector('aside')!);
  startup.own(panelSize, observer => observer.disconnect());
  // One hero asset per page. The extra torso collision proxies remain undrawn.
  const sex = new URLSearchParams(location.search).get('model') === 'male' ? 'male' : 'female';
  const models = await loadBodyModels(sex === 'male' ? 'hero-male' : 'hero');
  const studio = models && models !== 'studio' && 'full' in models ? models.full[sex] : null;
  const fit = studio ? studioContact(studio) : undefined;
  const rig = skeletonRig(makeMannequin().bones, PROXIES);
  let drawMeshes = models !== null;
  const overlay = document.querySelector<HTMLInputElement>('#fit-overlay')!;
  overlay.disabled = !models;
  const showBodies = (run: Run | null) => {
    if (!run?.bodies) return;
    run.bodies.visible = drawMeshes;
    for (const m of run.meshes) if (m instanceof THREE.SkinnedMesh) m.visible = drawMeshes;
    overlay.disabled = !drawMeshes;
    const inspect = drawMeshes && overlay.checked;
    for (const m of run.capsules) {
      m.visible = !drawMeshes || inspect;
      m.castShadow = !inspect;
      m.renderOrder = inspect ? 10 : 0;
      const material = m.material as THREE.MeshStandardNodeMaterial;
      material.wireframe = material.transparent = inspect;
      material.depthTest = material.depthWrite = !inspect;
      material.opacity = inspect ? .18 : 1;
      material.color.setHex(inspect ? 0x28eada : 0xd9d4cc);
      material.needsUpdate = true;
    }
    caption.textContent = captionFor(run.runway);
  };

  const holder = startup.own({ run: null as Run | null }, h => { if (h.run) teardown(h.run); h.run = null; });
  const options: RunwayOptions = sex === 'male'
    ? { ...DEFAULTS, outfit: 'trousers', fabric:'linen', accessories: [] }
    : { ...DEFAULTS, accessories: [] };
  if (fit) options.fit = fit;
  let pace: number = PACE.start;
  let wind = 0;
  let paused = false;
  /** The camera follows the mannequin, keeping the visitor's orbit. */
  const follow = new THREE.Vector3();
  const offset = new THREE.Vector3();

  function teardown(run: Run) {
    for (const mesh of run.meshes) {
      scene.remove(mesh);
      mesh.geometry.dispose();
    }
    run.runway.skeleton.dispose();
    run.world.destroy();
    run.runway.geometry.dispose();
    for (const material of run.materials) material.dispose();
  }

  const standard = (color: number, roughness: number, metalness = 0) => new THREE.MeshStandardNodeMaterial({ color, roughness, metalness });

  async function build() {
    if (holder.run) teardown(holder.run);
    holder.run = null;
    const chosen: RunwayOptions = { ...options, accessories: [...options.accessories] };
    const world = await World.create({ renderer, ...worldOptions(chosen) });
    if (startup.stopped) { world.destroy(); return; }
    world.maxSubsteps = MAX_STEPS;
    const runway = buildRunway(world, chosen);
    runway.setPace(pace);
    applyWind(world);
    const proxies = new Set<Body>(runway.binding.proxies);
    const accessoryBodies = runway.accessories.flatMap(a => a.bodies);
    const fabric = FABRICS[chosen.fabric];
    const materials: THREE.NodeMaterial[] = [
      standard(0xd9d4cc, 0.55), standard(0x24262c, 0.9), standard(0x3b2a22, 0.6), standard(0xd8b45a, 0.25, 0.8),
      runwayFabric(fabric.color, chosen.fabric === 'silk'),
    ];
    const mannequin = new BodyMesh(world, { bodies: body => proxies.has(body) && body.shape === 'capsule', parts: 'capsule', material: materials[0] });
    const head = new BodyMesh(world, { bodies: body => proxies.has(body) && body.shape === 'sphere', parts: 'sphere', material: materials[0] });
    if (head.material !== mannequin.material) materials.push(head.material);
    const stage = new BodyMesh(world, { bodies: body => body.fixed && !proxies.has(body), material: materials[1] });
    const purse = new BodyMesh(world, { bodies: body => body.shape === 'box' && accessoryBodies.includes(body), material: materials[2] });
    const drops = new BodyMesh(world, { bodies: body => body.shape === 'sphere' && accessoryBodies.includes(body), material: materials[3] });
    const outfit = new ClothMesh(world, runway.cloth, { material: materials[4] });
    // One material a chain: a ParticleMesh sets its material's position node
    const chains = runway.accessories.flatMap(a => a.sets).map(set => {
      const material = standard(0xd8b45a, 0.25, 0.8);
      materials.push(material);
      return new ParticleMesh(world, { set, material });
    });
    const meshes: THREE.Mesh[] = [mannequin, head, stage, purse, drops, outfit, ...chains];
    const bodies = studio ? runwaySkin(studio, runway.skeleton) : models ? new HumanoidMeshes(world, models, rig, [rig.proxyIndex.map(k => runway.binding.proxies[k])], { wear: () => sex, outfit: chosen.outfit }) : null;
    if (bodies) {
      meshes.push(...bodies.meshes);
      materials.push(...bodies.materials);
    }
    if (studio && sex === 'male' && chosen.outfit === 'trousers') {
      const shirt = linenShirt(runway.skeleton);
      meshes.push(...shirt.meshes);
      materials.push(...shirt.materials);
    }
    for (const m of meshes) m.castShadow = m.receiveShadow = true;
    scene.add(...meshes);
    holder.run = { world, runway, meshes, materials, capsules: [mannequin, head], bodies, carry: 0, window: { start: performance.now(), frames: 0, steps: 0, cpu: 0 }, shown: { frameMs: 0, stepsPerSecond: 0, speed: 0, cpuMs: 0, stepsPerFrame: 0 } };
    caption.textContent = captionFor(runway);
    showBodies(holder.run);
  }

  function applyWind(world: World) {
    world.wind = { velocity: [wind, 0, 0], gust: wind > 0 ? 0.3 : 0 };
  }

  // One rebuild at a time: a request made while one runs is taken after it
  let wanted = false;
  let rebuilding = false;
  async function drain() {
    rebuilding = true;
    try {
      while (wanted && !startup.stopped) {
        wanted = false;
        await build();
      }
    } finally {
      rebuilding = false;
    }
  }
  const rebuild = () => {
    wanted = true;
    if (!rebuilding) startup.guard(drain());
  };

  // Controls
  const fill = (select: HTMLSelectElement, entries: [string, string][], value: string) => {
    for (const [v, label] of entries) select.append(new Option(label, v, v === value, v === value));
  };
  fill(outfitSelect, Object.entries(OUTFITS).map(([k, o]) => [k, o.label]), options.outfit);
  fill(fabricSelect, Object.entries(FABRICS).map(([k, f]) => [k, `${f.label} (hand-tuned)`]), options.fabric);
  fill(methodSelect, Object.entries(METHODS), options.method);
  outfitSelect.addEventListener('change', () => { options.outfit = outfitSelect.value as OutfitName; rebuild(); });
  fabricSelect.addEventListener('change', () => { options.fabric = fabricSelect.value as FabricName; rebuild(); });
  methodSelect.addEventListener('change', () => { options.method = methodSelect.value as Method; rebuild(); });
  for (const [name, label] of Object.entries(ACCESSORIES) as [AccessoryName, string][]) {
    const box = document.createElement('input');
    box.type = 'checkbox';
    box.id = `acc-${name}`;
    box.checked = options.accessories.includes(name);
    box.addEventListener('change', () => {
      options.accessories = (Object.keys(ACCESSORIES) as AccessoryName[]).filter(a => (document.getElementById(`acc-${a}`) as HTMLInputElement).checked);
      rebuild();
    });
    const tag = document.createElement('label');
    tag.htmlFor = box.id;
    tag.textContent = label;
    accessoryBox.append(box, tag);
  }
  const showPace = () => {
    const g = holder.run?.runway.gait;
    paceText.value = options.dance ? (1+pace).toFixed(1)+'×' : g ? `${g.speed.toFixed(2)} m/s` : `${paceAt(Number(paceSlider.value)).toFixed(1)}`;
  };
  paceSlider.max = String(PACE_STEPS);
  paceSlider.value = String(Math.round(((PACE.start - PACE.min) / (PACE.max - PACE.min)) * PACE_STEPS));
  paceSlider.addEventListener('input', () => {
    pace = paceAt(Number(paceSlider.value));
    holder.run?.runway.setPace(pace);
    showPace();
  });
  windSlider.value = '0';
  windText.value = '0 m/s';
  windSlider.addEventListener('input', () => {
    wind = Number(windSlider.value);
    windText.value = `${wind} m/s`;
    if (holder.run) applyWind(holder.run.world);
  });
  const setPaused = (on: boolean) => {
    paused = on;
    pauseButton.textContent = on ? 'Resume (P)' : 'Pause (P)';
    pauseButton.setAttribute('aria-pressed', String(on));
  };
  pauseButton.addEventListener('click', () => setPaused(!paused));
  resetButton.addEventListener('click', rebuild);
  const onKey = (event: KeyboardEvent) => {
    if (event.target instanceof HTMLInputElement || event.target instanceof HTMLSelectElement || event.repeat) return;
    if (event.code === 'KeyP') setPaused(!paused);
    if (event.code === 'KeyR') rebuild();
  };
  addEventListener('keydown', onKey);
  startup.own(onKey, callback => removeEventListener('keydown', callback));
  overlay.addEventListener('change', () => showBodies(holder.run));
  if (models) addBodyToggle(status, drawMeshes, (on) => { drawMeshes = on; showBodies(holder.run); });
  for (const c of [outfitSelect, fabricSelect, methodSelect, paceSlider, windSlider, pauseButton, resetButton]) c.disabled = false;
  rebuild();

  function captionFor(r: Runway): string {
    const f = FABRICS[r.options.fabric];
    const layers = studio && sex === 'male' && r.options.outfit === 'trousers'
      ? 'The button shirt follows the skeleton. The trousers simulate independently. ' : '';
    return layers + `${OUTFITS[r.options.outfit].label}: ${OUTFITS[r.options.outfit].about}. ` +
      `${f.label} (hand-tuned, not measured): ${f.density} kg/m², ${fmt(f.stretch)} N/m an edge with a ${100 * f.strainLimit}% strain limit, bending ${f.bending} N·m, friction ${f.friction}. ` +
      `Steps of 1/${Math.round(1 / WORLD.dt)} s, ${WORLD.iterations} iterations (${WORLD.particleIterations} for the cloth), at most ${MAX_STEPS} a frame: a slower frame plays in slow motion. ` +
      (holder.run?.bodies && drawMeshes
        ? 'The skin and collision shapes follow the same pose. Collisions approximate the surface and can still clip at bends. '
        : 'The mannequin is drawn as its collision proxies; every garment and accessory is made in code (no downloaded assets). ') +
      'Limits: one garment layer at a time (a coat over a shirt needs cloth-on-cloth contact between garments, not built); panels are lofted tubes, so sleeves are separate pieces with a gap at the armhole; ' +
      'The public World API has no GPU step timer: "frame" includes drawing, and update() is encoding and submitting only.';
  }

  const lines = (run: Run): string => {
    const c = run.runway.counts;
    const sh = run.shown;
    return [
      `Outfit:       ${OUTFITS[run.runway.options.outfit].label}, ${FABRICS[run.runway.options.fabric].label}${paused ? ', paused' : ''}`,
      `Cloth:        ${fmt(c.clothParticles)} vertices, ${fmt(c.triangles)} triangles; chains ${fmt(c.accessoryParticles)} particles`,
      `Collision:    ${run.runway.binding.proxies.length} shapes · ${fit ? "skin fitted" : "reference"}`,
      options.dance ? `Motion:       Rumba · ${(1+pace).toFixed(1)}×` : `Walk:         ${run.runway.gait.speed.toFixed(2)} m/s, ${run.runway.walker.distance.toFixed(1)} m walked`,
      `Frame time:   ${sh.frameMs.toFixed(1)} ms (${(sh.frameMs > 0 ? 1000 / sh.frameMs : 0).toFixed(0)} fps), drawing included`,
      `Per step:     ${(sh.stepsPerFrame > 0 ? sh.frameMs / sh.stepsPerFrame : 0).toFixed(1)} ms (frame time over ${sh.stepsPerFrame.toFixed(1)} steps a frame; an upper bound)`,
      `Steps/s:      ${sh.stepsPerSecond.toFixed(0)} of ${(1 / WORLD.dt).toFixed(0)}: ×${sh.speed.toFixed(2)} real time; update() ${sh.cpuMs.toFixed(2)} ms CPU`,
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
      if (!paused) {
        // The walk advances by what the World will simulate this frame, a step at a time, so limbs never move further per step than the gait says
        const before = run.world.stepCount;
        const t = performance.now();
        let left = Math.min(run.carry + real, MAX_STEPS * WORLD.dt);
        while (left >= WORLD.dt * 0.999) {
          run.runway.frame(WORLD.dt);
          run.world.update(WORLD.dt);
          left -= WORLD.dt;
        }
        run.carry = Math.max(0, left);
        run.window.cpu += performance.now() - t;
        run.window.steps += run.world.stepCount - before;
      }
      run.window.frames++;
      const elapsed = now - run.window.start;
      if (elapsed >= 500 && run.window.frames > 0) {
        const w = run.window;
        run.shown = { frameMs: elapsed / w.frames, stepsPerSecond: (w.steps * 1000) / elapsed, speed: (w.steps * WORLD.dt * 1000) / elapsed, cpuMs: w.cpu / w.frames, stepsPerFrame: w.steps / w.frames };
        run.window = { start: now, frames: 0, steps: 0, cpu: 0 };
      }
      const text = lines(run);
      if (text !== shownText) status.textContent = shownText = text;
      // Follow the mannequin's hips with the orbit target, keeping the camera's offset
      follow.setFromMatrixPosition((options.dance ? run.runway.root : run.runway.bones[0]).matrixWorld);
      follow.y = RUNWAY.height + 1;
      offset.copy(camera.position).sub(controls.target);
      controls.target.copy(follow);
      camera.position.copy(controls.target).add(offset);
      showPace();
    } else if (shownText !== 'Building…') {
      status.textContent = shownText = 'Building…';
    }
    controls.update();
    renderer.render(scene, camera);
  });

  const resize = () => {
    if (startup.stopped) return;
    frame();
    camera.updateProjectionMatrix();
    renderer.setSize(innerWidth, innerHeight);
  };
  addEventListener('resize', resize);
  startup.own(resize, callback => removeEventListener('resize', callback));
  Object.assign(window, { fashionRunway: holder });
} catch (error) {
  await startup.fail(error);
}
