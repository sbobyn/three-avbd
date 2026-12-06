// Compounds: chairs, tables, jacks and L-blocks, each one compound body (World.addCompound) of boxes, capsules and
// spheres, poured by the thousand onto a heightfield of hills, on the public World API: one slider, pour again, and
// the numbers that matter. The scene is compounds-scene.ts; this file draws it and handles the controls. The ground
// is a three.js mesh made from the heightfield body's own grid; the compounds are drawn straight from the GPU by three
// BodyMeshes, one a part shape (a shape's BodyMesh draws every compound's parts of that shape). Nothing is read back
// but the World's own contact counters, every 10 steps, to grow contact storage. The slider rebuilds the world: the
// old one and its meshes are destroyed first, so a count change never leaks.
//
// The page runs two opt-in World options (STE-3765, 2026-12-06; PAGE_OPTIONS in compounds-scene.ts): `stepStartArms`
// and `stickByForce`. Without them the pour of 2,000 never came to rest: a slow downhill creep, and rare events where
// a table and a chair spun up to about 30 rad/s (docs/FINDINGS.md 2026-12-05). `?stepStartArms=0` or `?stickByForce=0`
// in the address turns one off for comparison. Not yet seen in a browser with them.

import * as THREE from 'three/webgpu';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
import { BodyMesh, recommendedLimits, World } from '../src/lib/index.ts';
import { buildCompounds, type CompoundScene, COUNTS, countAt, groundHeights, type Kind, KINDS, pageOptions, pileLayout, positionOf, PRESETS, SLIDER_STEPS, TERRAIN, worldOptions } from './compounds-scene.ts';
import { releaseRenderer, requireWebGpu, startExample } from './startup.ts';

const status = document.getElementById('status')!;
const caption = document.getElementById('caption')!;
const slider = document.getElementById('count') as HTMLInputElement;
const countText = document.getElementById('countText') as HTMLOutputElement;
const presetBox = document.getElementById('presets')!;
const pourButton = document.getElementById('pour') as HTMLButtonElement;
const startup = startExample(status);

/** Compounds added to the world per frame while pouring (each is composed on the CPU), so a large count never freezes the page. */
const CHUNK = 1_000;
/** Each kind's colour and a lighter one, mixed per body so neighbours stand apart. */
const COLORS: Record<Kind, [number, number]> = { chair: [0xa8693a, 0xd09a5e], table: [0xcdb88f, 0xe9dcc0], jack: [0xc8553d, 0xe08a64], lBlock: [0x4f8fc0, 0x8bb8dc] };
const NAMES: Record<Kind, string> = { chair: 'chairs', table: 'tables', jack: 'jacks', lBlock: 'L-blocks' };
const PART_SHAPES = ['box', 'capsule', 'sphere'] as const;
const fmt = (n: number) => n.toLocaleString('en-US');
/** The opt-in World options this visit runs: both on, unless the address turns one off (pageOptions). */
const OPTIONS = pageOptions(location.search);
const onOff = (on: boolean) => on ? 'on' : 'off';

/** What one count's world is made of, and what the status line measures about it. */
interface Run {
  world: World;
  scene: CompoundScene;
  ground: THREE.Mesh;
  meshes: Record<(typeof PART_SHAPES)[number], BodyMesh>;
  materials: THREE.Material[];
  /** The measuring window: since when (ms), frames and steps in it, and the CPU time spent in update(). */
  window: { start: number; frames: number; steps: number; cpu: number };
  /** The last window's numbers, shown until the next. */
  shown: { frameMs: number; stepsPerSecond: number; speed: number; cpuMs: number };
}

/** The heightfield's grid as a lit mesh: the same samples and the same two triangles a cell (heightfield.ts). */
function groundGeometry(scene: CompoundScene): THREE.BufferGeometry {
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
  scene.fog = new THREE.Fog(0x9fb4c8, 120, 360);
  const camera = new THREE.PerspectiveCamera(45, innerWidth / innerHeight, 0.2, 1000);
  const controls = startup.own(new OrbitControls(camera, renderer.domElement), c => c.dispose());
  controls.maxPolarAngle = Math.PI * 0.48;
  // Cheap lighting for old GPUs: a hemisphere and one directional light, no shadow map
  scene.add(new THREE.HemisphereLight(0xe8f0ff, 0x4a4030, 1.6));
  const sun = new THREE.DirectionalLight(0xffffff, 2.4);
  sun.position.set(0.6, 1, 0.25);
  scene.add(sun);

  // Low-poly parts: at 10,000 compounds there are about 50,000 of them
  const geometries = {
    box: startup.own(new THREE.BoxGeometry(1, 1, 1), g => g.dispose()),
    capsule: startup.own(new THREE.CapsuleGeometry(0.5, 1, 3, 8), g => g.dispose()),
    sphere: startup.own(new THREE.IcosahedronGeometry(0.5, 1), g => g.dispose()),
  };
  // One grid for every count: only the pour changes
  const heights = groundHeights();

  /** The one world on show (null while rebuilding); released last-to-first at shutdown, before the renderer. */
  const holder = startup.own({ run: null as Run | null }, h => { if (h.run) teardown(h.run); h.run = null; });

  function teardown(run: Run) {
    for (const mesh of [...Object.values(run.meshes), run.ground]) {
      scene.remove(mesh);
      mesh.geometry.dispose(); // a BodyMesh's releases its ID and colour storage
    }
    run.world.destroy();
    for (const material of run.materials) material.dispose();
  }

  /** Build the world for `count` compounds: the terrain now, the pour over the next frames. */
  async function build(count: number) {
    if (holder.run) teardown(holder.run);
    holder.run = null;
    const layout = pileLayout(count);
    const world = await World.create({ renderer, ...worldOptions(layout), ...OPTIONS });
    if (startup.stopped) { world.destroy(); return; }
    // One step a frame at most: slower than 60 fps the simulation slows down instead of spiralling
    world.maxSubsteps = 1;
    const pour = buildCompounds(world, count, heights);
    const materials = [
      new THREE.MeshStandardNodeMaterial({ vertexColors: true, roughness: 0.95 }),
      ...PART_SHAPES.map(() => new THREE.MeshStandardNodeMaterial({ color: 0xffffff, roughness: 0.6 })),
    ];
    const ground = new THREE.Mesh(groundGeometry(pour), materials[0]);
    const [box, capsule, sphere] = PART_SHAPES.map((shape, i) => new BodyMesh(world, { bodies: shape, geometry: geometries[shape], material: materials[i + 1] as THREE.NodeMaterial }));
    scene.add(ground, box, capsule, sphere);

    // Frame the pour, keeping the viewing direction the visitor has orbited to
    const distance = Math.max(25, layout.half * 2.4);
    const target = new THREE.Vector3(0, 0, 0);
    const offset = camera.position.lengthSq() === 0 ? new THREE.Vector3(0.7, 0.55, 0.8) : camera.position.clone().sub(controls.target);
    camera.position.copy(target).addScaledVector(offset.normalize(), distance);
    controls.target.copy(target);
    camera.updateProjectionMatrix();

    holder.run = { world, scene: pour, ground, meshes: { box, capsule, sphere }, materials,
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

  const color = new THREE.Color();
  /** Paint a new compound in its kind's colours on each mesh drawing its parts. */
  const paint = (run: Run, body: Parameters<BodyMesh['setColor']>[0], kind: Kind) => {
    const [base, light] = COLORS[kind];
    color.set(base).lerp(new THREE.Color(light), ((body.index * 2654435761) >>> 0) / 2 ** 32);
    // The scene's parts are boxes, capsules and spheres only
    for (const shape of new Set(KINDS[kind].map(p => p.shape as (typeof PART_SHAPES)[number]))) run.meshes[shape].setColor(body, color);
  };

  const lines = (run: Run): string => {
    const { scene: pour, world, shown } = run;
    const done = pour.remaining === 0;
    const kinds = (Object.keys(NAMES) as Kind[]).map(k => `${fmt(pour.kinds.filter(v => v === k).length)} ${NAMES[k]}`).join(', ');
    const parts = pour.kinds.reduce((sum, k) => sum + KINDS[k].length, 0);
    const storage = world.contactStorage;
    return [
      done ? `Compounds:    ${fmt(pour.pile.length)} (${kinds})` : `Pouring:      ${fmt(pour.pile.length)} of ${fmt(pour.layout.count)} compounds…`,
      `Parts:        ${fmt(parts)} boxes, capsules and spheres`,
      `Terrain:      ${TERRAIN.samples} × ${TERRAIN.samples} heightfield, ${fmt(2 * (TERRAIN.samples - 1) ** 2)} triangles`,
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
        run.scene.fill(CHUNK).forEach((body, k) => paint(run, body, run.scene.kinds[start + k]));
        if (run.scene.remaining === 0) {
          caption.textContent = `Runs with stepStartArms ${onOff(OPTIONS.stepStartArms)} and stickByForce ${onOff(OPTIONS.stickByForce)} (World options, off by default in the library; add ?stepStartArms=0 or ?stickByForce=0 to the address to compare). ` + 'Not yet checked in a browser. The first step builds its shaders and buffers and can take a second. Nothing is read back but the World\'s contact counters, every 10 steps, which grow contact storage as the heap needs it ("held" steps keep last step\'s contacts while it grows). A pair of compounds collides its 4 deepest pairs of parts: 1 to 5 % of touching pairs have more. Up to 2,000 the parts left over stay within 1.5 cm; at 10,000, jacks interlocked with each other sink up to about 4 cm. Continuous collision is on (the World default since 2026-12-06; ccd: false turns it off): in a headless pour of 10,000 none ended through the ground, where 2 did without it. The furniture is chunky and the pour two layers deep, as chosen before it was on.';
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
  Object.assign(window, { compounds: holder });
} catch (error) {
  await startup.fail(error);
}
