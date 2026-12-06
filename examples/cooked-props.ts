// Cooked props: nine triangle meshes made in code, each cooked once by three-avbd/cook into a box, a sphere, a
// capsule or a convex hull, and poured by the thousand into a walled yard on the public World API. The scene is
// cooked-props-scene.ts; this file draws it and handles the controls. Every body of a model shares its one cooked
// shape (hull bodies one GPU record) and is drawn as the model's own render mesh by one instanced BodyMesh a model,
// straight from the GPU; a second BodyMesh a model draws the cooked collider over it (the preview). The report under
// the controls is the cook's own, per model: what the collider loses against the mesh.
//
// The level control rebuilds the world: models are cooked once per level and kept, and the old world and its meshes
// are destroyed first. Capsules and hulls cannot share a World (docs/API.md "Capsules"): the page refuses that mix
// and says why. Not yet seen in a browser.

import * as THREE from 'three/webgpu';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
import { bodyMeshGeometry, colliderGeometry, cookCollider, type CookedCollider, type CookLevel } from '../src/lib/cook.ts';
import { BodyMesh, recommendedLimits, World } from '../src/lib/index.ts';
import { buildModels, buildProps, COUNTS, countAt, DEFAULT_LEVELS, levelConflict, LEVELS, type Levels, type Model, MODEL_NAMES, type ModelName, pileLayout, positionOf, PRESETS, type PropScene, SLIDER_STEPS, uniformLevels, worldOptions, YARD } from './cooked-props-scene.ts';
import { releaseRenderer, requireWebGpu, startExample } from './startup.ts';

const status = document.getElementById('status')!;
const reportBox = document.getElementById('report')!;
const caption = document.getElementById('caption')!;
const slider = document.getElementById('count') as HTMLInputElement;
const countText = document.getElementById('countText') as HTMLOutputElement;
const presetBox = document.getElementById('presets')!;
const levelSelect = document.getElementById('level') as HTMLSelectElement;
const levelBox = document.getElementById('levels')!;
const previewSelect = document.getElementById('preview') as HTMLSelectElement;
const pourButton = document.getElementById('pour') as HTMLButtonElement;
const startup = startExample(status);

/** Props added to the world per frame while pouring, so a large count never freezes the page. */
const CHUNK = 1_000;
/** Each model's colour and a lighter one, mixed per body so neighbours stand apart. */
const COLORS: Record<ModelName, [number, number]> = {
  rock: [0x7d7f86, 0xa9abb3], bracket: [0x4f8fc0, 0x8bb8dc], ring: [0xc8553d, 0xe08a64], cup: [0xd8d2c4, 0xf2eee4], crate: [0xa8693a, 0xd09a5e],
  barrel: [0x6b4a2b, 0x94683f], bottle: [0x3f8f5b, 0x74bd8c], wedge: [0xcdb23a, 0xe6d27a], star: [0x8a5fc0, 0xb596dc],
};
const PREVIEW_COLOR = 0x35e0c0;
type Preview = 'off' | 'wireframe' | 'translucent' | 'only';
const fmt = (n: number) => n.toLocaleString('en-US');
const pct = (v: number | null, d: number) => (v === null ? '   n/a' : `${(100 * v / d).toFixed(1).padStart(5)}%`);

/** What one build's world is made of, and what the status line measures about it. */
interface Run {
  world: World;
  scene: PropScene;
  levels: Levels;
  ground: THREE.Mesh[];
  /** Per model: its render mesh and its collider preview, each an instanced BodyMesh over the model's bodies. */
  meshes: Record<ModelName, { render: BodyMesh; collider: BodyMesh }>;
  materials: THREE.Material[];
  window: { start: number; frames: number; steps: number; cpu: number };
  shown: { frameMs: number; stepsPerSecond: number; speed: number; cpuMs: number };
}

/** A model's triangles as a flat-shaded three.js geometry in the model's own frame. */
function renderGeometry(model: Model): THREE.BufferGeometry {
  const indexed = new THREE.BufferGeometry();
  indexed.setAttribute('position', new THREE.BufferAttribute(model.positions, 3));
  indexed.setIndex(new THREE.BufferAttribute(model.indices, 1));
  const flat = indexed.toNonIndexed();
  flat.computeVertexNormals();
  indexed.dispose();
  return flat;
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
  scene.fog = new THREE.Fog(0x9fb4c8, 160, 480);
  const camera = new THREE.PerspectiveCamera(45, innerWidth / innerHeight, 0.2, 1200);
  const controls = startup.own(new OrbitControls(camera, renderer.domElement), c => c.dispose());
  controls.maxPolarAngle = Math.PI * 0.48;
  // Cheap lighting for old GPUs: a hemisphere and one directional light, no shadow map
  scene.add(new THREE.HemisphereLight(0xe8f0ff, 0x4a4030, 1.6));
  const sun = new THREE.DirectionalLight(0xffffff, 2.4);
  sun.position.set(0.6, 1, 0.25);
  scene.add(sun);

  // The models and their render meshes, made once; each model is cooked once per level and kept
  const models = buildModels();
  const sources = Object.fromEntries(models.map(m => [m.name, startup.own(renderGeometry(m), g => g.dispose())])) as Record<ModelName, THREE.BufferGeometry>;
  interface Cooked { collider: CookedCollider; render: THREE.BufferGeometry; preview: THREE.BufferGeometry }
  const cache = startup.own(new Map<string, Cooked>(), map => { for (const c of map.values()) { c.render.dispose(); c.preview.dispose(); } map.clear(); });
  const cooked = (model: Model, level: CookLevel): Cooked => {
    const key = `${model.name}/${level}`;
    let entry = cache.get(key);
    if (!entry) {
      const collider = cookCollider(model, { level });
      const surface = colliderGeometry(collider);
      // Both in the body's frame at unit size, as BodyMesh draws a body: the mesh sits where the collider says it is
      entry = { collider, render: bodyMeshGeometry(collider, sources[model.name]), preview: bodyMeshGeometry(collider, surface) };
      surface.dispose();
      cache.set(key, entry);
    }
    return entry;
  };

  /** The one world on show (null while rebuilding); released last-to-first at shutdown, before the renderer. */
  const holder = startup.own({ run: null as Run | null }, h => { if (h.run) teardown(h.run); h.run = null; });
  let preview: Preview = 'off';

  function teardown(run: Run) {
    for (const { render, collider } of Object.values(run.meshes)) for (const mesh of [render, collider]) {
      scene.remove(mesh);
      mesh.geometry.dispose(); // a BodyMesh's releases its ID and colour storage (the cooked geometries it reads are kept)
    }
    for (const mesh of run.ground) { scene.remove(mesh); mesh.geometry.dispose(); }
    run.world.destroy();
    for (const material of run.materials) material.dispose();
  }

  /** Show the preview choice on a run's meshes: the colliders as lines or a see-through surface over the meshes, or in their place. */
  function applyPreview(run: Run) {
    for (const { render, collider } of Object.values(run.meshes)) {
      render.visible = preview !== 'only';
      collider.visible = preview !== 'off';
      const material = collider.material as THREE.MeshStandardNodeMaterial;
      material.wireframe = preview === 'wireframe';
      material.transparent = preview === 'translucent';
      material.opacity = preview === 'translucent' ? 0.4 : 1;
      material.depthWrite = preview !== 'translucent';
      material.needsUpdate = true;
    }
  }

  /** The report under the controls: per model, what its collider loses against its mesh (the cook's own figures). */
  function showReport(levels: Levels) {
    const head = 'model    level    verts  volume  mesh out  coll. out  mean gap  moments  mass from  cook';
    const rows = models.map((m) => {
      const r = cooked(m, levels[m.name]).collider.report;
      const d = r.surface.diagonal;
      const verts = r.level === 'hull' ? String(r.hullVertices[0]) : '-';
      return [
        m.name.padEnd(8), r.level.padEnd(8), verts.padStart(5), `×${r.volume.ratio!.toFixed(2)}`.padStart(7), pct(r.surface.meshBeyondCollider, d).padStart(9), pct(r.surface.colliderBeyondMesh, d).padStart(10),
        pct((r.surface.meshToCollider.mean + r.surface.colliderToMesh.mean) / 2, d).padStart(9), `${(100 * r.mass.momentError!).toFixed(0)}%`.padStart(8), r.mass.source.padStart(10), `${r.timeMs.cook.toFixed(1)} ms`.padStart(9),
      ].join(' ');
    });
    reportBox.textContent = [head, ...rows, '', 'volume: collider over mesh. mesh out / coll. out: the farthest the mesh pokes out of the collider and the collider out of the mesh, as a share of the mesh\'s diagonal. mean gap: the mean distance between the two surfaces. moments: the collider\'s own principal moments against the mesh\'s at equal mass (the bodies here take the mesh\'s mass and moments; their centre of mass is the collider\'s).'].join('\n');
  }

  /** Build the world for `count` props at `levels`: the yard now, the pour over the next frames. */
  async function build(count: number, levels: Levels) {
    if (holder.run) teardown(holder.run);
    holder.run = null;
    const layout = pileLayout(count);
    const colliders = Object.fromEntries(models.map(m => [m.name, cooked(m, levels[m.name]).collider])) as Record<ModelName, CookedCollider>;
    showReport(levels);
    const world = await World.create({ renderer, ...worldOptions(layout) });
    if (startup.stopped) { world.destroy(); return; }
    // One step a frame at most: slower than 60 fps the simulation slows down instead of spiralling
    world.maxSubsteps = 1;
    const pour = buildProps(world, count, colliders);
    const materials: THREE.Material[] = [new THREE.MeshStandardNodeMaterial({ color: 0x77806a, roughness: 0.95 }), new THREE.MeshStandardNodeMaterial({ color: 0x6d6458, roughness: 0.95 })];
    const ground = [pour.floor, ...pour.walls].map((body, k) => {
      const mesh = new THREE.Mesh(new THREE.BoxGeometry(...body.size), materials[k ? 1 : 0]);
      mesh.position.set(...body.position);
      return mesh;
    });
    const meshes = Object.fromEntries(models.map((m) => {
      const entry = cooked(m, levels[m.name]);
      // Pushed back a little in depth, so a collider drawn on the same surface (a crate's box) shows over it
      const renderMaterial = new THREE.MeshStandardNodeMaterial({ color: 0xffffff, roughness: 0.7, polygonOffset: true, polygonOffsetFactor: 1, polygonOffsetUnits: 1 });
      const colliderMaterial = new THREE.MeshStandardNodeMaterial({ color: PREVIEW_COLOR, roughness: 0.6 });
      materials.push(renderMaterial, colliderMaterial);
      // A list of bodies: the mesh follows the pour as the scene adds to it
      return [m.name, {
        render: new BodyMesh(world, { bodies: pour.byModel[m.name], geometry: entry.render, material: renderMaterial }),
        collider: new BodyMesh(world, { bodies: pour.byModel[m.name], geometry: entry.preview, material: colliderMaterial }),
      }];
    })) as Run['meshes'];
    scene.add(...ground, ...Object.values(meshes).flatMap(m => [m.render, m.collider]));

    // Frame the pour, keeping the viewing direction the visitor has orbited to
    const distance = Math.max(25, layout.half * 2.4);
    const target = new THREE.Vector3(0, 0, 0);
    const offset = camera.position.lengthSq() === 0 ? new THREE.Vector3(0.7, 0.55, 0.8) : camera.position.clone().sub(controls.target);
    camera.position.copy(target).addScaledVector(offset.normalize(), distance);
    controls.target.copy(target);
    camera.updateProjectionMatrix();

    const run: Run = { world, scene: pour, levels, ground, meshes, materials,
      window: { start: performance.now(), frames: 0, steps: 0, cpu: 0 }, shown: { frameMs: 0, stepsPerSecond: 0, speed: 0, cpuMs: 0 } };
    applyPreview(run);
    holder.run = run;
    caption.textContent = '';
  }

  // One rebuild at a time: a request made while one runs replaces the waiting one
  let levels: Levels = { ...DEFAULT_LEVELS };
  let count: number = COUNTS.start;
  let wanted: { count: number; levels: Levels } | null = null;
  let rebuilding = false;
  let refused = '';
  async function drain() {
    rebuilding = true;
    try {
      while (wanted !== null && !startup.stopped) {
        const next = wanted;
        wanted = null;
        await build(next.count, next.levels);
      }
    } finally {
      rebuilding = false;
    }
  }
  const request = () => {
    // Capsules and hulls cannot share a World: say so and keep the world on show
    refused = levelConflict(levels) ?? '';
    if (refused) return;
    wanted = { count, levels: { ...levels } };
    if (!rebuilding) startup.guard(drain());
  };

  // Controls: a log slider, presets, a level for every model and one for each, the preview, and pour again
  slider.max = String(SLIDER_STEPS);
  const presetButtons = PRESETS.map((preset) => {
    const button = document.createElement('button');
    button.type = 'button';
    button.textContent = preset >= 1000 ? `${preset / 1000}k` : String(preset);
    button.setAttribute('aria-pressed', 'false');
    button.addEventListener('click', () => choose(preset));
    presetBox.append(button);
    return { count: preset, button };
  });
  const show = (n: number) => {
    countText.value = fmt(n);
    for (const p of presetButtons) p.button.setAttribute('aria-pressed', String(p.count === n));
  };
  const choose = (n: number) => {
    count = n;
    slider.value = String(positionOf(n));
    show(n);
    request();
  };
  slider.addEventListener('input', () => show(countAt(Number(slider.value))));
  slider.addEventListener('change', () => { count = countAt(Number(slider.value)); request(); slider.blur(); });
  const modelSelects = MODEL_NAMES.map((name) => {
    const label = document.createElement('label');
    label.textContent = `${name} `;
    const select = document.createElement('select');
    for (const level of LEVELS) select.add(new Option(level, level, false, level === levels[name]));
    select.addEventListener('change', () => { levels[name] = select.value as CookLevel; syncLevels(); request(); });
    label.append(select);
    levelBox.append(label);
    return { name, select };
  });
  /** The every-model control shows the level they share, or "mixed". */
  const syncLevels = () => {
    const shared = LEVELS.find(level => MODEL_NAMES.every(name => levels[name] === level));
    levelSelect.value = shared ?? 'mixed';
    for (const { name, select } of modelSelects) select.value = levels[name];
  };
  levelSelect.addEventListener('change', () => {
    if (levelSelect.value === 'mixed') return;
    levels = uniformLevels(levelSelect.value as CookLevel);
    syncLevels();
    request();
  });
  previewSelect.addEventListener('change', () => {
    preview = previewSelect.value as Preview;
    if (holder.run) applyPreview(holder.run);
  });
  const pourAgain = () => {
    const run = holder.run;
    if (run && run.scene.remaining === 0) run.scene.restack();
  };
  pourButton.addEventListener('click', pourAgain);
  slider.disabled = pourButton.disabled = levelSelect.disabled = false;
  syncLevels();
  choose(COUNTS.start);
  const onKey = (event: KeyboardEvent) => {
    if (event.target instanceof HTMLInputElement || event.target instanceof HTMLSelectElement || event.repeat) return;
    if (event.code === 'KeyR') pourAgain();
  };
  addEventListener('keydown', onKey);
  startup.own(onKey, callback => removeEventListener('keydown', callback));

  const color = new THREE.Color();
  /** Paint a new prop in its model's colours on its render mesh. */
  const paint = (run: Run, body: Parameters<BodyMesh['setColor']>[0], name: ModelName) => {
    const [base, light] = COLORS[name];
    color.set(base).lerp(new THREE.Color(light), ((body.index * 2654435761) >>> 0) / 2 ** 32);
    run.meshes[name].render.setColor(body, color);
  };

  const lines = (run: Run): string => {
    const { scene: pour, world, shown } = run;
    const done = pour.remaining === 0;
    const mix = LEVELS.map(level => [level, MODEL_NAMES.filter(name => run.levels[name] === level).length] as const).filter(([, n]) => n > 0).map(([level, n]) => `${n} as ${level === 'box' ? 'boxes' : `${level}s`}`).join(', ');
    const triangles = pour.models.reduce((sum, name) => sum + sources[name].getAttribute('position').count / 3, 0);
    const storage = world.contactStorage;
    return [
      refused ? `Not rebuilt:  ${refused}` : '',
      done ? `Props:        ${fmt(pour.pile.length)} of ${MODEL_NAMES.length} models (${mix})` : `Pouring:      ${fmt(pour.pile.length)} of ${fmt(pour.layout.count)} props…`,
      `Cooked:       ${MODEL_NAMES.length} shapes, one a model, shared by every body of it`,
      `Drawn:        ${fmt(triangles)} mesh triangles in ${MODEL_NAMES.length} instanced draws`,
      done ? `Frame time:   ${shown.frameMs.toFixed(1)} ms (${(shown.frameMs > 0 ? 1000 / shown.frameMs : 0).toFixed(0)} fps), drawing included` : 'Frame time:   waiting for the pour',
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
        const start = run.scene.pile.length;
        run.scene.fill(CHUNK).forEach((body, k) => paint(run, body, run.scene.models[start + k]));
        if (run.scene.remaining === 0) {
          caption.textContent = `Not yet checked in a browser. Every model is a mesh made in code (no downloaded assets); the floor and walls are boxes ${YARD.wall} m high. A box, a sphere and a capsule hold every vertex of the mesh; a hull keeps at most 32 of its own hull's vertices, so a rounded mesh pokes out of it a little. No convex shape follows a hollow: the ring's hole, the cup's cavity and the bracket's and star's inside corners are filled at every level here (convex decomposition is a later slice). Bodies take the mesh's mass and moments when the mesh is closed, but sit at the collider's centre, not the mesh's centre of mass. Capsules and hulls cannot share a World. The first step builds its shaders and buffers and can take a second.`;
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
  Object.assign(window, { cookedProps: holder });
} catch (error) {
  await startup.fail(error);
}
