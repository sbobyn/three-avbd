// Banded beams (STE-3658): two scenes after NeDO's examples (https://github.com/zhojyu/nedo, Apache-2.0), rebuilt from
// its published parameters; no code or assets of theirs. The scene is nedo-beams-scene.ts (what differs from NeDO's
// values, and why, is in its header); this file draws it and handles the controls. Every beam's surface is drawn by
// two TetMeshes (one for each band material, so the bands show), from the solver's buffers. A count button, the ratio
// slider, the start-at-rest switch and Run again rebuild the World (the old one and its meshes are destroyed first).
// Twice a second the first pair is read back and compared with a bar's theory and the CPU reference's rest.
//
// Not yet checked in a browser: no browser, screenshot or dev server may run on the development machine, so this page
// is checked by typecheck, the build and headless Dawn only (its scene in tests-gpu/nedo-beams.gpu.test.ts and
// scripts/nedo-beams.ts). Look first at: whether the bands show as two colours and the beams are closed surfaces;
// whether the cantilever folds at the wall, falls and swings without tearing or exploding; the status line's
// comparison; the slider at 1:1 and 1,000:1; and Start at rest: particles too, where the cantilever should creep instead.

import * as THREE from 'three/webgpu';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
import { recommendedLimits, TetMesh, World } from '../src/lib/index.ts';
import { buildNedoBeams, COUNTS, deflectionOf, hangingStretch, LENGTH, type NedoBeams, PLACE, RATIO, REFERENCE, rootsOf, START, START_AT_REST, stretchOf, THEIRS, WIDTH, worldOptions } from './nedo-beams-scene.ts';
import { releaseRenderer, requireWebGpu, startExample } from './startup.ts';

const status = document.getElementById('status')!;
const presetBox = document.getElementById('presets')!;
const ratioSlider = document.getElementById('ratio') as HTMLInputElement;
const ratioValue = document.getElementById('ratioValue')!;
const againButton = document.getElementById('again') as HTMLButtonElement;
const restButton = document.getElementById('rest') as HTMLButtonElement;
const startup = startExample(status);

/** Two steps make a 60 Hz frame at dt 1/120: slower frames run the scene in slow motion. */
const MAX_STEPS = 2;
/** The band materials' colours: the pinned end's (light, or soft) and the other (heavy, or stiff). */
const BANDS = [0xf2d0a4, 0x2d3047] as const;
const fmt = (n: number) => n.toLocaleString('en-US');
/** The slider runs 0 to 300 on a log scale from 1:1 to 1,000:1, a hundred notches a decade. */
const ratioAt = (position: number) => {
  const exact = 10 ** (position / 100);
  return exact < 10 ? Math.round(exact * 10) / 10 : Math.round(exact);
};

interface Run {
  world: World;
  beams: NedoBeams;
  startAtRest: boolean;
  meshes: THREE.Mesh[];
  materials: THREE.Material[];
  /** The first pair, as last read back (m), and whether a readback is under way. */
  read: { stretch: number; deflection: number } | null;
  reading: boolean;
  lastRead: number;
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
  const camera = new THREE.PerspectiveCamera(45, innerWidth / innerHeight, 0.05, 400);
  const controls = startup.own(new OrbitControls(camera, renderer.domElement), c => c.dispose());
  // Cheap lighting for old GPUs: a hemisphere and one directional light, no shadow map
  scene.add(new THREE.HemisphereLight(0xfffaf0, 0x7a6a58, 1.5));
  const sun = new THREE.DirectionalLight(0xffffff, 2.2);
  sun.position.set(0.5, 1, 0.8);
  scene.add(sun);

  /** The one world on show (null while rebuilding); released before the renderer at shutdown. */
  const holder = startup.own({ run: null as Run | null }, h => { if (h.run) teardown(h.run); h.run = null; });

  function teardown(run: Run) {
    for (const mesh of run.meshes) {
      scene.remove(mesh);
      mesh.geometry.dispose();
    }
    run.world.destroy();
    for (const material of run.materials) material.dispose();
  }

  /** The blocks the pinned faces sit against (drawn only: the pins are ParticleSet.pin): a ceiling block and a wall block a pair. */
  function supports(count: number, material: THREE.Material): THREE.InstancedMesh {
    const mesh = new THREE.InstancedMesh(new THREE.BoxGeometry(1, 1, 1), material, 2 * count);
    const m = new THREE.Matrix4();
    const thickness = 0.03, face = WIDTH * 1.8;
    for (let k = 0; k < count; k++) {
      const roots = rootsOf(count, k);
      m.makeScale(face, thickness, face).setPosition(roots.mass[0], roots.mass[1] + thickness / 2, roots.mass[2]);
      mesh.setMatrixAt(2 * k, m);
      m.makeScale(thickness, face, face).setPosition(roots.stiffness[0] - thickness / 2, roots.stiffness[1], roots.stiffness[2]);
      mesh.setMatrixAt(2 * k + 1, m);
    }
    return mesh;
  }

  async function build(count: number, ratio: number, startAtRest: boolean) {
    if (holder.run) teardown(holder.run);
    holder.run = null;
    const world = await World.create({ renderer, ...worldOptions(count, { startAtRest: startAtRest ? true : START_AT_REST }) });
    if (startup.stopped) { world.destroy(); return; }
    world.maxSubsteps = MAX_STEPS;
    const beams = buildNedoBeams(world, count, ratio);
    const materials: THREE.Material[] = [];
    const material = (options: THREE.MeshStandardNodeMaterialParameters) => {
      const m = new THREE.MeshStandardNodeMaterial(options);
      materials.push(m);
      return m;
    };
    const all = beams.pairs.flatMap((pair) => [pair.mass, pair.stiffness]);
    // One mesh for each band material over every beam: a band's ends are drawn too, hidden where two bands meet
    const bands = ([0, 1] as const).map((which) => new TetMesh(world, all.map((beam) => beam.tets[which]), { material: material({ color: BANDS[which], roughness: 0.6 }) }));
    const blocks = supports(count, material({ color: 0x8a8f98, roughness: 0.9 }));
    const meshes: THREE.Mesh[] = [...bands, blocks];
    scene.add(...meshes);
    holder.run = { world, beams, startAtRest, meshes, materials, read: null, reading: false, lastRead: 0,
      window: { start: performance.now(), frames: 0, steps: 0, cpu: 0 }, shown: { frameMs: 0, stepsPerSecond: 0, speed: 0, cpuMs: 0 } };
    // Look at the first row from the front, far enough back for every column
    const columns = Math.ceil(Math.sqrt(count / 4));
    const rows = Math.ceil(count / columns);
    const reach = 1.2 + (columns - 1) * PLACE.pitch[0] * 0.6 + (rows - 1) * PLACE.pitch[1] * 0.3;
    controls.target.set(-PLACE.between / 2 + LENGTH / 2, PLACE.height - 0.3, 0);
    camera.position.set(controls.target.x + 0.25 * reach, controls.target.y + 0.2 * reach, 2.2 * reach);
  }

  // One rebuild at a time: a request made while one runs replaces the waiting one
  let wanted: { count: number; ratio: number; startAtRest: boolean } | null = null;
  let current: number = START;
  let ratio: number = RATIO.start;
  /** Whether particles are started at rest too (the World's default), instead of the scene's START_AT_REST. */
  let startAtRest = false;
  let rebuilding = false;
  async function drain() {
    rebuilding = true;
    try {
      while (wanted !== null && !startup.stopped) {
        const next = wanted;
        wanted = null;
        await build(next.count, next.ratio, next.startAtRest);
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
    button.addEventListener('click', () => { current = count; request(); });
    presetBox.append(button);
    return { count, button };
  });
  const request = () => {
    wanted = { count: current, ratio, startAtRest };
    for (const p of presetButtons) p.button.setAttribute('aria-pressed', String(p.count === current));
    restButton.setAttribute('aria-pressed', String(startAtRest));
    restButton.textContent = startAtRest ? 'Start at rest: particles too (the World\'s default)' : 'Start at rest: rigid bodies only';
    ratioValue.textContent = `${fmt(ratio)}:1`;
    if (!rebuilding) startup.guard(drain());
  };
  ratioSlider.value = String(Math.round(100 * Math.log10(ratio)));
  // Show the ratio while dragging; rebuild when the slider is let go (a particle's mass cannot change while the World runs)
  ratioSlider.addEventListener('input', () => { ratioValue.textContent = `${fmt(ratioAt(Number(ratioSlider.value)))}:1`; });
  ratioSlider.addEventListener('change', () => { ratio = Math.min(Math.max(ratioAt(Number(ratioSlider.value)), RATIO.min), RATIO.max); request(); });
  againButton.addEventListener('click', request);
  restButton.addEventListener('click', () => { startAtRest = !startAtRest; request(); });
  againButton.disabled = false;
  restButton.disabled = false;
  request();

  const mm = (metres: number) => (1e3 * metres).toFixed(metres < 0.05 ? 2 : 0);
  const lines = (run: Run): string => {
    const { world, beams, shown, read } = run;
    const theory = hangingStretch(beams.ratio);
    const rest = (REFERENCE.stiffness as Record<number, number>)[beams.ratio];
    return [
      `Pairs:        ${fmt(beams.counts.pairs)} (${fmt(beams.counts.particles)} particles, ${fmt(beams.counts.tets)} tets), ratio ${fmt(beams.ratio)}:1`,
      `World:        ${(1 / world.dt).toFixed(0)} Hz, ${world.iterations} iterations (NeDO: ${(1 / THEIRS.dt).toFixed(0)} Hz, ${THEIRS.iterations}); start at rest ${run.startAtRest ? 'for particles too' : 'for rigid bodies only'}`,
      `Time:         ${(world.stepCount * world.dt).toFixed(1)} s`,
      `Hanging beam: stretched ${read ? mm(read.stretch) : '…'} mm; a bar's theory says ${mm(theory)} mm`,
      `Cantilever:   tip ${read ? mm(read.deflection) : '…'} mm below the wall${rest === undefined ? '' : `; the reference rests at ${mm(rest)} mm`}`,
      `Frame time:   ${shown.frameMs.toFixed(1)} ms (${(shown.frameMs > 0 ? 1000 / shown.frameMs : 0).toFixed(0)} fps), drawing included`,
      `Steps/s:      ${shown.stepsPerSecond.toFixed(0)} of ${(1 / world.dt).toFixed(0)}: simulation at ×${shown.speed.toFixed(2)} real time`,
      `update() CPU: ${shown.cpuMs.toFixed(2)} ms (encode and submit)`,
    ].join('\n');
  };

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
      // The first pair, twice a second (a readback of the particle region; the drawing needs none)
      if (!run.reading && now - run.lastRead >= 500) {
        run.reading = true;
        run.lastRead = now;
        startup.guard(run.world.read().then(() => {
          run.reading = false;
          if (holder.run !== run) return;
          const pair = run.beams.pairs[0];
          run.read = { stretch: stretchOf(pair.mass), deflection: deflectionOf(pair.stiffness) };
        }));
      }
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
  Object.assign(window, { nedoBeams: holder });
} catch (error) {
  await startup.fail(error);
}
