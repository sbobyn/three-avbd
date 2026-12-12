// Marble collapse (STE-3785): a marble block cut at load time into convex Voronoi cells, one hull body each, and
// knocked down by thrown balls, on the public World API. One control picks the break-up: loose cells, cells glued
// to their neighbours by breakable fixed joints, or the same volume as boxes, for the cost of the simplest shape.
// The scene is marble-collapse-scene.ts; this file draws it and handles the controls. Every piece is drawn by one
// merged mesh whose vertices read their piece's pose from the solver's body buffer in the vertex shader
// (three-avbd/advanced's body layout), so nothing is read back to draw. The marble's veins are drawn from where each
// vertex was in the block at rest, so they run on across the cuts; cut faces are matte, the block's own faces
// polished. A count or break-up change rebuilds the World (the old one and its meshes are destroyed first); a cut
// is kept per count, so loose and glued share one. Not yet checked in a browser: its scene runs headless in
// tests-gpu/marble-collapse.gpu.test.ts, and the piece shader has never been compiled by a browser.

import { abs, attribute, cross, mix, mx_fractal_noise_float, normalize, positionGeometry, normalGeometry, sin, smoothstep, storage, transformNormalToView, uint, varying, vec3 } from 'three/tsl';
import * as THREE from 'three/webgpu';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
import { BodyMesh, recommendedLimits, World } from 'three-avbd';
import { B_POS, B_ROT, BODY_FLOATS } from 'three-avbd/advanced';
import { BLOCK, buildMarble, COUNTS, cutBlock, type Cut, gridFor, type MarbleScene, type Mode, MODE_LABELS, MODES, pieceFaces, START, worldOptions } from './marble-collapse-scene.ts';
import { releaseRenderer, requireWebGpu, startExample } from './startup.ts';

const status = document.getElementById('status')!;
const caption = document.getElementById('caption')!;
const modeBox = document.getElementById('modes')!;
const countBox = document.getElementById('counts')!;
const throwButton = document.getElementById('throw') as HTMLButtonElement;
const nudgeButton = document.getElementById('nudge') as HTMLButtonElement;
const resetButton = document.getElementById('reset') as HTMLButtonElement;
const pauseButton = document.getElementById('pause') as HTMLButtonElement;
const startup = startExample(status);

/** Seconds between the step timings (one step timed alone, from submit to the GPU's completion, drawing held back). */
const PROBE_EVERY = 2;
/** Glued: the World reads its joints back this often (steps), so the broken count and the onBreak listener stay current. */
const READ_JOINTS_EVERY = 30;
const fmt = (n: number) => n.toLocaleString('en-US');
/** What the headless runs measured (docs/measurements/marble-collapse-page-2026-12-11.json; M4 Max, a shared GPU). */
const MEASURED = 'Measured headless on an M4 Max with other work on the GPU, ms a step at rest / collapsing (nothing drawn): ' +
  '1,040 pieces: loose 4.8 / 3.5, glued 3.8 / 4.1, bricks 3.5 / 3.7; 3,900: loose 9.6 / 6.9, glued 6.3 / 7.3, bricks 5.2 / 3.6; ' +
  '9,996: loose 12.8 / 9.0, glued 6.9 / 10.0, bricks 7.0 / 6.5. Not measured on older GPUs. Loose at 10,000, about 0.4% of ' +
  'the pieces slide off the block\'s edges in its first 3 s; a ball breaks about an eighth of the glue at 1,000 and most of it at 10,000 ' +
  '(the glue is a multiple of each piece\'s weight, and smaller pieces weigh less).';

type Vec3 = THREE.Node<'vec3'>;
type Vec4 = THREE.Node<'vec4'>;
/** v turned by the unit quaternion q = (u, w). */
function rotate(q: Vec4, v: Vec3): Vec3 {
  const t = cross(q.xyz, v).mul(2);
  return v.add(t.mul(q.w)).add(cross(q.xyz, t));
}

/** The marble: white with grey veins drawn from the rest position; cut faces matte and a little brighter. */
function marbleMaterial(): THREE.MeshStandardNodeMaterial {
  const material = new THREE.MeshStandardNodeMaterial();
  const p = attribute('rest', 'vec3') as unknown as Vec3;
  const cut = attribute('cut', 'float');
  const warp = mx_fractal_noise_float(p.mul(0.9), 4, 2.0, 0.5);
  const band = abs(sin(p.x.mul(1.7).add(p.y.mul(2.3)).add(p.z.mul(0.8)).add(warp.mul(5))));
  const vein = smoothstep(0, 0.12, band).oneMinus().mul(0.75).add(smoothstep(0, 0.35, band).oneMinus().mul(0.15));
  const cloud = mx_fractal_noise_float(p.mul(3.1), 3, 2.0, 0.5).mul(0.06);
  const stone = vec3(0.93, 0.915, 0.88).add(cloud);
  const veined = mix(stone, vec3(0.42, 0.44, 0.47), vein);
  material.colorNode = mix(veined, veined.mul(1.04).add(0.02), cut) as unknown as THREE.Node<'color'>;
  material.roughnessNode = mix(0.22, 0.82, cut);
  return material;
}

/** Every piece in one mesh, placed from the solver's body buffer (positions and normals are in each piece's frame). */
function piecesMesh(world: World, pieces: MarbleScene['pieces'], material: THREE.MeshStandardNodeMaterial): THREE.Mesh {
  const faces = pieceFaces(pieces);
  const geometry = new THREE.BufferGeometry();
  geometry.setAttribute('position', new THREE.BufferAttribute(faces.positions, 3));
  geometry.setAttribute('normal', new THREE.BufferAttribute(faces.normals, 3));
  geometry.setAttribute('slot', new THREE.BufferAttribute(faces.slots, 1));
  geometry.setAttribute('rest', new THREE.BufferAttribute(faces.rest, 3));
  geometry.setAttribute('cut', new THREE.BufferAttribute(faces.cut, 1));
  const perBody = BODY_FLOATS / 4;
  const bodies = storage(world.bodyAttribute!, 'vec4', world.solver.bodyCapacity * perBody).toReadOnly();
  const base = uint(attribute('slot', 'float')).mul(perBody);
  const pos = bodies.element(base.add(B_POS / 4)).xyz as unknown as Vec3;
  const rot = bodies.element(base.add(B_ROT / 4)) as unknown as Vec4;
  material.positionNode = rotate(rot, positionGeometry).add(pos);
  material.normalNode = transformNormalToView(normalize(varying(rotate(rot, normalGeometry))));
  const mesh = new THREE.Mesh(geometry, material);
  mesh.frustumCulled = false;
  return mesh;
}

interface Run {
  world: World;
  scene: MarbleScene;
  meshes: THREE.Mesh[];
  materials: THREE.Material[];
  broken: number;
  /** The measuring window, and the last window's numbers. */
  window: { start: number; frames: number; steps: number };
  shown: { frameMs: number; stepsPerSecond: number };
  /** The last step timed alone (ms), and when the next is due (ms, the loop's clock). */
  stepMs: number | null;
  probeAt: number;
}

try {
  requireWebGpu();
  const limits = await recommendedLimits();
  const renderer = startup.own(new THREE.WebGPURenderer({ antialias: true, requiredLimits: limits }), releaseRenderer);
  await renderer.init();
  renderer.setPixelRatio(Math.min(devicePixelRatio, 2));
  renderer.setSize(innerWidth, innerHeight);
  document.body.append(renderer.domElement);

  const view = new THREE.Scene();
  view.background = new THREE.Color(0x15171b);
  const camera = new THREE.PerspectiveCamera(45, innerWidth / innerHeight, 0.1, 400);
  camera.position.set(7.5, 4.5, 9);
  const controls = startup.own(new OrbitControls(camera, renderer.domElement), c => c.dispose());
  controls.target.set(0, BLOCK[1] * 0.4, 0);
  // Keep the whole block available for picking alongside the controls.
  const panel = document.querySelector<HTMLElement>('.note')!;
  function frameBlock() {
    const narrow = innerWidth < 760;
    const left = narrow ? 0 : panel.getBoundingClientRect().right;
    const top = narrow ? panel.getBoundingClientRect().bottom : 0;
    const aspect = (innerWidth - left) / innerHeight;
    camera.fov = 2 * Math.atan(Math.tan(Math.PI / 8) * Math.max(1, .68 / aspect)) * 180 / Math.PI;
    camera.setViewOffset(innerWidth, innerHeight, -left / 2, -top / 2, innerWidth, innerHeight);
  }
  frameBlock();
  // Cheap lighting for old GPUs: a hemisphere and one directional light, no shadow map
  view.add(new THREE.HemisphereLight(0xf2f4ff, 0x3a342c, 1.6));
  const sun = new THREE.DirectionalLight(0xffffff, 2.4);
  sun.position.set(0.6, 1, 0.45);
  view.add(sun);
  const sphereGeometry = startup.own(new THREE.IcosahedronGeometry(0.5, 2), g => g.dispose());

  let shownText = '';
  /** Cuts already made, by count (loose and glued share one). */
  const cuts = new Map<number, Cut>();
  const state = { mode: START.mode, count: START.count, paused: false };
  const holder = startup.own({ run: null as Run | null }, h => { if (h.run) teardown(h.run); h.run = null; });

  function teardown(run: Run) {
    for (const mesh of run.meshes) {
      view.remove(mesh);
      mesh.geometry.dispose();
    }
    run.world.destroy();
    for (const material of run.materials) material.dispose();
  }

  async function build(mode: Mode, count: number) {
    if (holder.run) teardown(holder.run);
    holder.run = null;
    let cut: Cut | null = null;
    if (mode !== 'bricks') {
      cut = cuts.get(count) ?? null;
      if (!cut) {
        status.textContent = shownText = `Cutting the block into ${fmt(gridFor(count).count)} Voronoi cells…`;
        // Let the status line paint before the cut holds the main thread
        await new Promise(resolve => setTimeout(resolve, 30));
        if (startup.stopped) return;
        cut = cutBlock(count);
        cuts.set(count, cut);
      }
    }
    status.textContent = shownText = `Building ${fmt(gridFor(count).count)} ${mode === 'bricks' ? 'boxes' : 'hulls'}…`;
    const world = await World.create({ renderer, ...worldOptions(count) });
    if (startup.stopped) { world.destroy(); return; }
    // One step a frame at most: slower than 60 fps the simulation slows down instead of spiralling
    world.maxSubsteps = 1;
    const scene = buildMarble(world, mode, count, cut);
    const materials: THREE.Material[] = [marbleMaterial(), new THREE.MeshStandardNodeMaterial({ color: 0x2c3036, roughness: 0.95 }), new THREE.MeshStandardNodeMaterial({ color: 0x8a9099, roughness: 0.3, metalness: 0.8 })];
    const pieces = piecesMesh(world, scene.pieces, materials[0] as THREE.MeshStandardNodeMaterial);
    const floor = new BodyMesh(world, { bodies: [scene.floor], material: materials[1] as THREE.MeshStandardNodeMaterial });
    const balls = new BodyMesh(world, { bodies: scene.balls, geometry: sphereGeometry, material: materials[2] as THREE.MeshStandardNodeMaterial });
    view.add(pieces, floor, balls);
    const run: Run = { world, scene, meshes: [pieces, floor, balls], materials, broken: 0,
      window: { start: performance.now(), frames: 0, steps: 0 }, shown: { frameMs: 0, stepsPerSecond: 0 }, stepMs: null, probeAt: 0 };
    if (scene.joints.length) {
      world.readbackEvery = READ_JOINTS_EVERY;
      world.onBreak(() => { run.broken++; });
    }
    holder.run = run;
    caption.textContent = MEASURED;
  }

  // One rebuild at a time: a request made while one runs replaces the waiting one
  let wanted: { mode: Mode; count: number } | null = null;
  let rebuilding = false;
  async function drain() {
    rebuilding = true;
    try {
      while (wanted !== null && !startup.stopped) {
        const { mode, count } = wanted;
        wanted = null;
        await build(mode, count);
      }
    } finally {
      rebuilding = false;
    }
  }
  const request = () => {
    wanted = { mode: state.mode, count: state.count };
    for (const b of modeButtons) b.button.setAttribute('aria-pressed', String(b.mode === state.mode));
    for (const b of countButtons) b.button.setAttribute('aria-pressed', String(b.count === state.count));
    if (!rebuilding) startup.guard(drain());
  };
  const button = (box: HTMLElement, text: string, onClick: () => void) => {
    const b = document.createElement('button');
    b.type = 'button';
    b.textContent = text;
    b.setAttribute('aria-pressed', 'false');
    b.addEventListener('click', onClick);
    box.append(b);
    return b;
  };
  const modeButtons = MODES.map(mode => ({ mode, button: button(modeBox, MODE_LABELS[mode], () => { state.mode = mode; request(); }) }));
  const countButtons = COUNTS.map(count => ({ count, button: button(countBox, `${count / 1000}k`, () => { state.count = count; request(); }) }));
  const setPaused = (paused: boolean) => {
    state.paused = paused;
    pauseButton.textContent = paused ? 'Resume (P)' : 'Pause (P)';
    pauseButton.setAttribute('aria-pressed', String(paused));
  };
  resetButton.addEventListener('click', () => request());
  pauseButton.addEventListener('click', () => setPaused(!state.paused));
  nudgeButton.addEventListener('click', () => holder.run?.scene.nudge());
  throwButton.disabled = nudgeButton.disabled = resetButton.disabled = pauseButton.disabled = false;
  request();

  // Aim: where the pointer's ray meets the block's box, else the block's front, a third of the way up
  const pointer = new THREE.Vector2();
  let pointed = false;
  const raycaster = new THREE.Raycaster();
  const blockBox = new THREE.Box3(new THREE.Vector3(-BLOCK[0] / 2, 0, -BLOCK[2] / 2), new THREE.Vector3(BLOCK[0] / 2, BLOCK[1], BLOCK[2] / 2));
  const fire = (atPointer: boolean) => {
    const run = holder.run;
    if (!run) return;
    const to = new THREE.Vector3(0, BLOCK[1] / 3, 0);
    if (atPointer && pointed) {
      raycaster.setFromCamera(pointer, camera);
      const hit = new THREE.Vector3();
      if (raycaster.ray.intersectBox(blockBox, hit)) to.copy(hit);
      else if (raycaster.ray.intersectPlane(new THREE.Plane(new THREE.Vector3(0, 1, 0), 0), hit) && hit.length() < 15) to.copy(hit).setY(0.5);
    }
    // From 10 m in front of the target along the view, so the ball is seen arriving
    const from = to.clone().addScaledVector(camera.position.clone().sub(to).normalize(), 10);
    from.y = Math.max(from.y, 0.6);
    run.scene.fire([from.x, from.y, from.z], [to.x, to.y, to.z]);
    if (state.paused) setPaused(false);
  };
  throwButton.addEventListener('click', () => fire(false));
  // A click, not the end of an orbit drag: little movement, little time
  let down: { x: number; y: number; time: number } | null = null;
  const canvas = renderer.domElement;
  const toPointer = (e: PointerEvent) => { pointer.set((e.clientX / innerWidth) * 2 - 1, -(e.clientY / innerHeight) * 2 + 1); pointed = true; };
  const onDown = (e: PointerEvent) => { down = { x: e.clientX, y: e.clientY, time: performance.now() }; };
  const onUp = (e: PointerEvent) => {
    toPointer(e);
    if (down && Math.hypot(e.clientX - down.x, e.clientY - down.y) < 5 && performance.now() - down.time < 350) fire(true);
    down = null;
  };
  canvas.addEventListener('pointerdown', onDown);
  canvas.addEventListener('pointerup', onUp);
  canvas.addEventListener('pointermove', toPointer);
  startup.own(canvas, c => { c.removeEventListener('pointerdown', onDown); c.removeEventListener('pointerup', onUp); c.removeEventListener('pointermove', toPointer); });
  const onKey = (event: KeyboardEvent) => {
    if (event.target instanceof HTMLInputElement || event.repeat) return;
    // Space on a focused button presses that button instead
    if (event.code === 'Space' && !(event.target instanceof HTMLButtonElement)) { event.preventDefault(); fire(true); }
    else if (event.code === 'KeyR') request();
    else if (event.code === 'KeyP') setPaused(!state.paused);
    else if (event.code === 'KeyN') holder.run?.scene.nudge();
  };
  addEventListener('keydown', onKey);
  startup.own(onKey, callback => removeEventListener('keydown', callback));

  const lines = (run: Run): string => {
    const { scene, shown } = run;
    const cut = scene.cut;
    return [
      `Pieces:      ${fmt(scene.pieces.length)} ${scene.mode === 'bricks' ? 'boxes' : 'convex hulls (Voronoi cells)'}${scene.joints.length ? `, ${fmt(scene.joints.length)} glue joints, ${fmt(run.broken)} broken` : ''}`,
      cut ? `Cut:         ${(cut.ms / 1000).toFixed(1)} s at load; ${fmt(cut.simplified)} cells had over 32 corners and were simplified` : '',
      `Step:        ${run.stepMs === null ? 'timing…' : `${run.stepMs.toFixed(1)} ms`} (one step alone, submit to GPU done, every ${PROBE_EVERY} s)`,
      `Frame:       ${shown.frameMs.toFixed(1)} ms, ${shown.stepsPerSecond.toFixed(0)} steps/s${state.paused ? ' (paused)' : ''}`,
      `Balls:       ${scene.balls.length}`,
    ].filter(Boolean).join('\n');
  };

  let previous: number | null = null;
  let probing = false;
  /** Time one step alone: wait for the GPU, step, wait again. The frames meanwhile neither step nor draw. */
  const probe = (run: Run) => {
    probing = true;
    startup.guard((async () => {
      try {
        await run.world.device.queue.onSubmittedWorkDone();
        if (holder.run !== run) return;
        const t = performance.now();
        run.world.step();
        await run.world.device.queue.onSubmittedWorkDone();
        run.stepMs = performance.now() - t;
      } finally {
        probing = false;
      }
    })());
  };
  await startup.animate(renderer, (now) => {
    const dt = previous === null || !Number.isFinite(now) ? 0 : Math.min((now - previous) / 1000, 0.1);
    previous = Number.isFinite(now) ? now : null;
    const run = holder.run;
    if (probing) return;
    if (run) {
      if (run.world.error) throw run.world.error;
      if (!state.paused) {
        if (now >= run.probeAt && run.window.frames > 10) {
          run.probeAt = now + PROBE_EVERY * 1000;
          probe(run);
          return;
        }
        const before = run.world.stepCount;
        run.world.update(dt);
        run.window.steps += run.world.stepCount - before;
      }
      run.window.frames++;
      const elapsed = now - run.window.start;
      if (elapsed >= 500) {
        run.shown = { frameMs: elapsed / run.window.frames, stepsPerSecond: (run.window.steps * 1000) / elapsed };
        run.window = { start: now, frames: 0, steps: 0 };
      }
      const text = lines(run);
      if (text !== shownText) status.textContent = shownText = text;
    }
    controls.update();
    renderer.render(view, camera);
  });

  const resize = () => {
    if (startup.stopped) return;
    frameBlock();
    renderer.setSize(innerWidth, innerHeight);
  };
  addEventListener('resize', resize);
  startup.own(resize, callback => removeEventListener('resize', callback));
  Object.assign(window, { marble: holder });
} catch (error) {
  await startup.fail(error);
}
