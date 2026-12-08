// NeDO-Web-Sim's benchmark scenes on our side (STE-3774): their meshes (nedo-web-sim-meshes.ts, ported from
// https://github.com/scottstts/NeDO-Web-Sim v0.3.0, Apache-2.0) and their parameters, run by this library's solver.
// What is theirs and what differs is in each scene's module (nedo-web-sim-ball-scene.ts, nedo-web-sim-cloth-scene.ts); this file draws the scene,
// steps it in real time (at most five 1/300 s steps a frame: a slower frame runs it in slow motion) and shows the
// frame time. ?scene= picks the scene. Restart rebuilds the World (the old one and its meshes are destroyed first).
// Their solver is not here: this is our half of a same-scene benchmark, not a side-by-side.
//
// Not yet checked in a browser: no browser, screenshot or dev server may run on the development machine, so this page
// is checked by typecheck, the build and headless Dawn only (the scenes in tests-gpu/nedo-web-sim-ball.gpu.test.ts,
// tests-gpu/nedo-web-sim-cloth.gpu.test.ts and the scripts). Look first at: whether the ball is a closed round surface;
// whether it lands 0.2 s in, squashes and bounces without turning inside out; whether the cloth hangs from its two
// corners and folds onto the floor without tearing or holes; the frame time against the 1/60 s a frame needs.

import * as THREE from 'three/webgpu';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
import { BodyMesh, ClothMesh, recommendedLimits, TetMesh, World, type WorldOptions } from '../src/lib/index.ts';
import * as ball from './nedo-web-sim-ball-scene.ts';
import * as cloth from './nedo-web-sim-cloth-scene.ts';
import { releaseRenderer, requireWebGpu, startExample } from './startup.ts';

const status = document.getElementById('status')!;
const sceneSelect = document.getElementById('scene') as HTMLSelectElement;
const againButton = document.getElementById('again') as HTMLButtonElement;
const caption = document.getElementById('caption')!;
const startup = startExample(status);

/** Five steps make a 60 Hz frame at dt 1/300 (their frame). */
const MAX_STEPS = 5;
const fmt = (n: number) => n.toLocaleString('en-US');

interface SceneRun {
  world: World;
  meshes: THREE.Mesh[];
  materials: THREE.Material[];
  /** One status line about the scene's state, from the last readback. */
  state: () => string;
  /** Read back what `state` shows. */
  read: () => Promise<void>;
  reading: boolean;
  lastRead: number;
  window: { start: number; frames: number; steps: number; cpu: number };
  shown: { frameMs: number; stepsPerSecond: number; speed: number; cpuMs: number };
}

interface SceneDef {
  label: string;
  caption: string;
  camera: { target: [number, number, number]; position: [number, number, number] };
  build: (world: World, material: (o: THREE.MeshStandardNodeMaterialParameters) => THREE.MeshStandardNodeMaterial) => Pick<SceneRun, 'meshes' | 'state' | 'read'>;
  worldOptions: () => Omit<WorldOptions, 'renderer' | 'device'>;
}

const SCENES: Record<string, SceneDef> = {
  ball: {
    label: 'Squishy ball',
    caption: `Their squishy-ball benchmark: a 0.15 m tet sphere, ${fmt(ball.MESH.vertexCount)} vertices and ${fmt(ball.MESH.tetCount)} tets (their generator), rubber (E ${ball.THEIRS.youngs / 1e3} kPa, ν ${ball.THEIRS.poisson}, ${fmt(ball.THEIRS.density)} kg/m³, ${ball.MASS.toFixed(2)} kg), damping ${ball.THEIRS.dampingRate} /s, dropped 0.2 m. `
      + `${Math.round(1 / ball.WORLD.dt)} Hz, ${ball.WORLD.iterations} iterations as theirs. The plane is a box here; contact is a ${1e3 * ball.RADIUS} mm sphere at each vertex (theirs: a 2 mm barrier). Measured headless on an M4 Max only.`,
    camera: { target: [0, 0.15, 0], position: [0.6, 0.45, 0.9] },
    worldOptions: () => ball.worldOptions(),
    build(world, material) {
      const built = ball.buildBall(world);
      const ground = new BodyMesh(world, { bodies: [built.ground], material: material({ color: 0xd8d0c2, roughness: 0.85 }) });
      const body = new TetMesh(world, [built.tets], { material: material({ color: 0xe07a5f, roughness: 0.45 }), offset: ball.RADIUS });
      let read: ball.BallState | null = null;
      return {
        meshes: [ground, body],
        read: async () => { await world.read(); read = ball.ballState(built.set.positions); },
        state: () => read ? `lowest vertex ${(1e3 * read.low).toFixed(0)} mm up, ${(1e3 * (read.high - read.low)).toFixed(0)} mm tall (300 at rest), volume ×${read.volume.toFixed(3)}, inverted tets ${read.inverted}` : '…',
      };
    },
  },
};

const clothScene = (arm: cloth.Arm): SceneDef => ({
  label: arm === 'off' ? '10K hanging cloth' : '10K hanging cloth, self-collision',
  caption: `Their 10K cloth benchmark: a 1.2 m sheet, ${fmt(cloth.GRID.vertexCount)} vertices and ${fmt(cloth.GRID.triangleCount)} triangles (their generator), pinned at two corners of one edge, cotton (0.2 kg/m², damping ${cloth.THEIRS.dampingRate} /s). `
    + `Their membrane and dihedral bending are springs of ${cloth.CALIBRATED.stretch} N/m and Bergou bending of ${cloth.CALIBRATED.bending.toExponential(2)} N·m here, fitted by scripts/nedo-web-sim-cloth-calibrate.ts (in-plane Poisson ratio 1/3 against their 0.5). `
    + (arm === 'off' ? `No self-contact; ${1e3 * cloth.ARMS.off.thickness} mm particle spheres against the floor (a box). ` : `Vertex-against-vertex self-collision of ${1e3 * cloth.ARMS.on.thickness} mm spheres (theirs: vertex–triangle and edge–edge). `)
    + `${Math.round(1 / cloth.WORLD.dt)} Hz, ${cloth.WORLD.iterations} iterations as theirs. Measured headless on an M4 Max only.`,
  camera: { target: [0, 0.35, 0], position: [1.6, 1.0, 1.9] },
  worldOptions: () => cloth.worldOptions(),
  build(world, material) {
    const built = cloth.buildCloth(world, arm);
    const ground = new BodyMesh(world, { bodies: [built.ground], material: material({ color: 0xd8d0c2, roughness: 0.85 }) });
    const sheet = new ClothMesh(world, built.cloth, { material: material({ color: 0x3d6fc8, roughness: 0.7 }) });
    let read: cloth.ClothState | null = null;
    return {
      meshes: [ground, sheet],
      read: async () => { await world.read(); read = cloth.clothState(built.cloth, cloth.ARMS[arm].thickness); },
      state: () => read ? `lowest point ${(1e3 * read.low).toFixed(0)} mm up, largest edge strain ${(100 * read.maxStrain).toFixed(1)}%, pinned corners off by ${(1e3 * read.pinDrift).toFixed(2)} mm` : '…',
    };
  },
});
SCENES.cloth = clothScene('off');
SCENES['cloth-self'] = clothScene('on');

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
  const camera = new THREE.PerspectiveCamera(45, innerWidth / innerHeight, 0.02, 100);
  const controls = startup.own(new OrbitControls(camera, renderer.domElement), c => c.dispose());
  // Cheap lighting for old GPUs: a hemisphere and one directional light, no shadow map
  scene.add(new THREE.HemisphereLight(0xfffaf0, 0x7a6a58, 1.5));
  const sun = new THREE.DirectionalLight(0xffffff, 2.2);
  sun.position.set(0.5, 1, 0.8);
  scene.add(sun);

  const holder = startup.own({ run: null as SceneRun | null }, h => { if (h.run) teardown(h.run); h.run = null; });
  function teardown(run: SceneRun) {
    for (const mesh of run.meshes) {
      scene.remove(mesh);
      mesh.geometry.dispose();
    }
    run.world.destroy();
    for (const material of run.materials) material.dispose();
  }

  const initial = new URLSearchParams(location.search).get('scene');
  let current = initial && initial in SCENES ? initial : 'ball';
  for (const [id, def] of Object.entries(SCENES)) sceneSelect.append(new Option(def.label, id, id === current, id === current));

  async function build(id: string) {
    if (holder.run) teardown(holder.run);
    holder.run = null;
    const def = SCENES[id];
    const world = await World.create({ renderer, ...def.worldOptions() });
    if (startup.stopped) { world.destroy(); return; }
    world.maxSubsteps = MAX_STEPS;
    const materials: THREE.Material[] = [];
    const material = (options: THREE.MeshStandardNodeMaterialParameters) => {
      const m = new THREE.MeshStandardNodeMaterial(options);
      materials.push(m);
      return m;
    };
    const built = def.build(world, material);
    scene.add(...built.meshes);
    holder.run = { world, materials, ...built, reading: false, lastRead: 0,
      window: { start: performance.now(), frames: 0, steps: 0, cpu: 0 }, shown: { frameMs: 0, stepsPerSecond: 0, speed: 0, cpuMs: 0 } };
    caption.textContent = def.caption;
    controls.target.set(...def.camera.target);
    camera.position.set(...def.camera.position);
  }

  // One rebuild at a time: a request made while one runs replaces the waiting one
  let wanted: string | null = null;
  let rebuilding = false;
  async function drain() {
    rebuilding = true;
    try {
      while (wanted !== null && !startup.stopped) {
        const next = wanted;
        wanted = null;
        await build(next);
      }
    } finally {
      rebuilding = false;
    }
  }
  const request = () => {
    wanted = current;
    if (!rebuilding) startup.guard(drain());
  };
  sceneSelect.addEventListener('change', () => {
    current = sceneSelect.value;
    history.replaceState(null, '', `?scene=${current}`);
    request();
  });
  againButton.addEventListener('click', request);
  againButton.disabled = false;
  sceneSelect.disabled = false;
  request();

  const lines = (run: SceneRun): string => {
    const { world, shown } = run;
    return [
      `World:        ${(1 / world.dt).toFixed(0)} Hz, ${world.iterations} iterations`,
      `Time:         ${(world.stepCount * world.dt).toFixed(2)} s`,
      `State:        ${run.state()}`,
      `Frame time:   ${shown.frameMs.toFixed(1)} ms (${(shown.frameMs > 0 ? 1000 / shown.frameMs : 0).toFixed(0)} fps), drawing included`,
      `Steps/s:      ${shown.stepsPerSecond.toFixed(0)} of ${(1 / world.dt).toFixed(0)}: simulation at ×${shown.speed.toFixed(2)} real time`,
      `update() CPU: ${shown.cpuMs.toFixed(2)} ms (encode and submit)`,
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
      const before = run.world.stepCount;
      const t = performance.now();
      run.world.update(Math.min(real, MAX_STEPS * run.world.dt));
      run.window.cpu += performance.now() - t;
      run.window.steps += run.world.stepCount - before;
      run.window.frames++;
      // Twice a second, a readback for the status line (the drawing needs none)
      if (!run.reading && now - run.lastRead >= 500) {
        run.reading = true;
        run.lastRead = now;
        startup.guard(run.read().then(() => { run.reading = false; }));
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
  Object.assign(window, { nedoWebSim: holder });
} catch (error) {
  await startup.fail(error);
}
