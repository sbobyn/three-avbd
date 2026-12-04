// Heavy on light: a field of towers, each a heavy slab on sixteen piers of small light blocks, the slab
// 10 to 10,000 times the mass of one block (public World API). One interaction: pull a tower's lower
// supports out and its slab comes down through them. The scene is showcase-mass-ratio-scene.ts; this file
// draws it and handles the controls. Bodies are drawn straight from the GPU by BodyMesh. The only readback
// is the slabs' poses, twice a second, for the numbers on screen.

import * as THREE from 'three/webgpu';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
import { BodyMesh, recommendedLimits, World } from '../src/lib/index.ts';
import { buildMassRatio, bodyCount, FIELD, type MassRatioScene, PIERS, RATIOS, START_RATIO, worldOptions } from './showcase-mass-ratio-scene.ts';
import { releaseRenderer, requireWebGpu, startExample } from './startup.ts';

const status = document.getElementById('status')!;
const caption = document.getElementById('caption')!;
const ratioBox = document.getElementById('ratios')!;
const pullButton = document.getElementById('pull') as HTMLButtonElement;
const resetButton = document.getElementById('reset') as HTMLButtonElement;
const startup = startExample(status);

const PALETTE = [0xd9c9a8, 0xcdb88f, 0xe0d4b8, 0xc2b08a].map(c => new THREE.Color(c));
const fmt = (n: number) => n.toLocaleString('en-US', { maximumFractionDigits: 1 });
/** Slab colour by ratio: pale steel at 10:1 to dark red at 10,000:1, a cue that it is heavier. */
const slabColor = (ratio: number) => new THREE.Color(0x9fb4cc).lerp(new THREE.Color(0x8a2a2a), (Math.log10(ratio) - 1) / 3);

/** The numbers from the last readback of the slabs. */
interface Reading { sink: number; sideways: number; speed: number; standing: number }

interface Run {
  world: World;
  scene: MassRatioScene;
  meshes: BodyMesh[];
  materials: THREE.Material[];
  reading: Reading | null;
  inFlight: boolean;
  nextRead: number;
  window: { start: number; frames: number; steps: number };
  shown: { frameMs: number; stepsPerSecond: number };
}

try {
  requireWebGpu();
  const renderer = startup.own(new THREE.WebGPURenderer({ antialias: true, requiredLimits: await recommendedLimits() }), releaseRenderer);
  await renderer.init();
  renderer.setPixelRatio(Math.min(devicePixelRatio, 2));
  renderer.setSize(innerWidth, innerHeight);
  renderer.shadowMap.enabled = true;
  document.body.append(renderer.domElement);

  const scene = new THREE.Scene();
  scene.background = new THREE.Color(0x101216);
  const camera = new THREE.PerspectiveCamera(45, innerWidth / innerHeight, 0.1, 200);
  const half = (FIELD.side * FIELD.pitch) / 2;
  camera.position.set(half * 1.25, half * 0.95, half * 1.6);
  const controls = startup.own(new OrbitControls(camera, renderer.domElement), c => c.dispose());
  controls.target.set(0, 1, 0);
  scene.add(new THREE.HemisphereLight(0xdde8ff, 0x302820, 1.6));
  const sun = new THREE.DirectionalLight(0xffffff, 2.4);
  sun.position.set(8, 16, 6);
  sun.castShadow = true;
  sun.shadow.camera.left = sun.shadow.camera.bottom = -half * 1.3;
  sun.shadow.camera.right = sun.shadow.camera.top = half * 1.3;
  sun.shadow.camera.far = 60;
  scene.add(sun);

  const holder = startup.own({ run: null as Run | null }, h => { if (h.run) teardown(h.run); h.run = null; });

  function teardown(run: Run) {
    for (const mesh of run.meshes) {
      scene.remove(mesh);
      mesh.geometry.dispose(); // releases the mesh's ID and colour storage
    }
    run.world.destroy();
    for (const material of run.materials) material.dispose();
  }

  async function build(ratio: number) {
    if (holder.run) teardown(holder.run);
    holder.run = null;
    const world = await World.create({ renderer, ...worldOptions() });
    if (startup.stopped) { world.destroy(); return; }
    const pile = buildMassRatio(world, ratio);
    const materials = [new THREE.MeshStandardNodeMaterial({ color: 0xd9c9a8, roughness: 0.7 }), new THREE.MeshStandardNodeMaterial({ color: 0xffffff, roughness: 0.45, metalness: 0.2 }), new THREE.MeshStandardNodeMaterial({ color: 0x2a2f36, roughness: 0.95 })];
    const blocks = new BodyMesh(world, { bodies: pile.light, material: materials[0] });
    const slabs = new BodyMesh(world, { bodies: pile.slabs, material: materials[1] });
    const floor = new BodyMesh(world, { bodies: [pile.ground], material: materials[2] });
    for (const mesh of [blocks, slabs, floor]) { mesh.castShadow = mesh.receiveShadow = true; scene.add(mesh); }
    // A colour per tower's blocks; the slabs' colour says how heavy they are
    for (const tower of pile.towers) for (const pier of tower.piers) for (const block of pier) blocks.setColor(block, PALETTE[(tower.i + 2 * tower.j) % PALETTE.length]);
    for (const slab of pile.slabs) slabs.setColor(slab, slabColor(ratio));
    holder.run = { world, scene: pile, meshes: [blocks, slabs, floor], materials, reading: null, inFlight: false, nextRead: 0,
      window: { start: performance.now(), frames: 0, steps: 0 }, shown: { frameMs: 0, stepsPerSecond: 0 } };
  }

  let wanted: number | null = null;
  let rebuilding = false;
  async function drain() {
    rebuilding = true;
    try {
      while (wanted !== null && !startup.stopped) {
        const ratio = wanted;
        wanted = null;
        await build(ratio);
      }
    } finally {
      rebuilding = false;
    }
  }
  let ratio = START_RATIO;
  const request = (next: number) => {
    ratio = next;
    wanted = next;
    for (const b of ratioButtons) b.button.setAttribute('aria-pressed', String(b.ratio === next));
    if (!rebuilding) startup.guard(drain());
  };

  const ratioButtons = RATIOS.map((r) => {
    const button = document.createElement('button');
    button.type = 'button';
    button.textContent = `${r.toLocaleString('en-US')}:1`;
    button.setAttribute('aria-pressed', 'false');
    button.addEventListener('click', () => request(r));
    ratioBox.append(button);
    return { ratio: r, button };
  });
  pullButton.disabled = resetButton.disabled = false;
  request(START_RATIO);
  resetButton.addEventListener('click', () => request(ratio));

  // Pull out the supports of the tower nearest the pointer's ray at the slabs' height, else the next one from the middle
  const pointer = new THREE.Vector2();
  let pointed = false;
  const raycaster = new THREE.Raycaster();
  const pull = (atPointer: boolean) => {
    const run = holder.run;
    if (!run) return;
    let tower = null;
    if (atPointer && pointed) {
      raycaster.setFromCamera(pointer, camera);
      const hit = new THREE.Vector3();
      if (raycaster.ray.intersectPlane(new THREE.Plane(new THREE.Vector3(0, 1, 0), -1.2), hit)) tower = run.scene.nearest(hit.x, hit.z);
    }
    tower ??= run.scene.nearest(0, 0);
    if (tower) run.scene.knock(tower);
  };
  pullButton.addEventListener('click', () => pull(false));
  let down: { x: number; y: number; time: number } | null = null;
  const canvas = renderer.domElement;
  const aim = (e: PointerEvent) => { pointer.set((e.clientX / innerWidth) * 2 - 1, -(e.clientY / innerHeight) * 2 + 1); pointed = true; };
  const onDown = (e: PointerEvent) => { down = { x: e.clientX, y: e.clientY, time: performance.now() }; };
  const onUp = (e: PointerEvent) => {
    aim(e);
    // A click, not the end of an orbit drag: little movement, little time
    if (down && Math.hypot(e.clientX - down.x, e.clientY - down.y) < 5 && performance.now() - down.time < 350) pull(true);
    down = null;
  };
  canvas.addEventListener('pointerdown', onDown);
  canvas.addEventListener('pointerup', onUp);
  canvas.addEventListener('pointermove', aim);
  startup.own(canvas, c => { c.removeEventListener('pointerdown', onDown); c.removeEventListener('pointerup', onUp); c.removeEventListener('pointermove', aim); });
  const onKey = (event: KeyboardEvent) => {
    if (event.repeat || event.target instanceof HTMLInputElement) return;
    // Space on a focused button presses that button instead
    if (event.code === 'Space' && !(event.target instanceof HTMLButtonElement)) { event.preventDefault(); pull(true); }
    if (event.code === 'KeyR') request(ratio);
  };
  addEventListener('keydown', onKey);
  startup.own(onKey, callback => removeEventListener('keydown', callback));

  /** Read the standing towers' slabs back (160 bytes each) and fold them into the numbers on screen. */
  function readSlabs(run: Run) {
    const standing = run.scene.towers.filter(t => !t.knocked);
    run.inFlight = true;
    const { world } = run;
    world.read(standing.map(t => t.slab)).then(() => {
      run.inFlight = false;
      let sink = 0, sideways = 0, speed = 0;
      for (const t of standing) {
        const p = t.slab.position;
        sink = Math.max(sink, t.home[1] - p[1]);
        sideways = Math.max(sideways, Math.hypot(p[0] - t.home[0], p[2] - t.home[2]));
        speed = Math.max(speed, Math.hypot(...t.slab.velocity));
      }
      run.reading = { sink: sink * 1000, sideways: sideways * 1000, speed: speed * 1000, standing: standing.length };
    }, (error) => {
      run.inFlight = false;
      // A world destroyed under a read in flight (a rebuild) is no failure
      if (!world.isDestroyed) startup.guard(Promise.reject(error));
    });
  }

  const lines = (run: Run): string => {
    const { scene: s, shown, reading } = run;
    const perPier = s.ratio / PIERS;
    return [
      `Mass ratio:  ${fmt(s.ratio)}:1, slab to one light block`,
      `Per pier:    ${fmt(perPier)}:1 (the slab rests on ${PIERS} piers)`,
      `Bodies:      ${fmt(bodyCount())}: ${fmt(s.light.length)} light blocks, ${s.slabs.length} slabs`,
      reading ? `Towers:      ${reading.standing} standing, ${s.towers.length - reading.standing} pulled` : 'Towers:      reading…',
      reading ? `Slab sink:   worst ${reading.sink.toFixed(1)} mm below where it was placed at rest` : '',
      reading ? `Sideways:    worst ${reading.sideways.toFixed(1)} mm` : '',
      reading ? `Jitter:      fastest slab ${reading.speed.toFixed(1)} mm/s` : '',
      `Frame time:  ${shown.frameMs.toFixed(1)} ms, ${shown.stepsPerSecond.toFixed(0)} steps/s`,
    ].filter(Boolean).join('\n');
  };
  caption.textContent = 'Sink, sideways drift and speed come from reading the standing slabs back twice a second, measured from where each was placed at rest (towers you have pulled are left out). Each resting contact sits about 1 cm deep by design, so the slabs are placed that deep already.';

  let shownText = '';
  let previous: number | null = null; // seconds between frames, capped, from the timestamp the loop passes
  await startup.animate(renderer, (now) => {
    const dt = previous === null || !Number.isFinite(now) ? 0 : Math.min((now - previous) / 1000, 0.1);
    previous = Number.isFinite(now) ? now : null;
    const run = holder.run;
    if (run) {
      if (run.world.error) throw run.world.error;
      const before = run.world.stepCount;
      run.world.update(dt);
      run.window.steps += run.world.stepCount - before;
      run.window.frames++;
      const elapsed = now - run.window.start;
      if (elapsed >= 500 && run.window.frames > 0) {
        run.shown = { frameMs: elapsed / run.window.frames, stepsPerSecond: (run.window.steps * 1000) / elapsed };
        run.window = { start: now, frames: 0, steps: 0 };
      }
      if (!run.inFlight && now >= run.nextRead) { run.nextRead = now + 500; readSlabs(run); }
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
