// Rope (STE-3785): one rope tied to a heavy crate, a beam, a post and the ground, on the public World API: the
// scene is rope-scene.ts; this file draws it and handles the pointer and the controls. The rope is drawn as a
// round tube along a Catmull-Rom curve through its particles, evaluated in the vertex shader from the solver's
// body buffer (three-avbd/advanced's body layout, as the rope field's ribbons): nothing is read back to draw it.
// The tube is rope-tube.ts. The crate, beam, legs and post are BodyMeshes.
//
// Grabbing needs the particles on the CPU: the World reads back every frame (readbackEvery), and a press picks
// the particle nearest the pointer's ray within PICK m. The held particle follows a point on the plane through it
// that faces the camera, through a hard attachment to a Target (rope-scene.ts); letting go removes the
// attachment, so the rope keeps its speed. Orbiting is off while a particle is held.
//
// The segment and mass buttons rebuild the World (the old one and its meshes are destroyed first); self-contact
// switches live. Not yet checked in a browser: the scene runs headless in tests-gpu/rope-scene.gpu.test.ts, and
// the tube's shader has been compiled only by three's WebGPURenderer on Dawn, never by a browser.

import * as THREE from 'three/webgpu';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
import { BodyMesh, recommendedLimits, World } from 'three-avbd';
import { BEAM, buildRope, POST, RATIOS, ROPE, type RopeScene, ropeMass, SEGMENTS, worldOptions } from './rope-scene.ts';
import { ropeTube } from './rope-tube.ts';
import { releaseRenderer, requireWebGpu, startExample } from './startup.ts';

const status = document.getElementById('status')!;
const caption = document.getElementById('caption')!;
const segmentBox = document.getElementById('segments')!;
const ratioBox = document.getElementById('ratios')!;
const selfBox = document.getElementById('self') as HTMLInputElement;
const resetButton = document.getElementById('reset') as HTMLButtonElement;
const pauseButton = document.getElementById('pause') as HTMLButtonElement;
const startup = startExample(status);

/** Most steps one frame runs (two make a 60 Hz frame): slower frames run the rope in slow motion. */
const MAX_STEPS = 2;
/** A press grabs the particle nearest the pointer's ray within this distance of it (m). */
const PICK = 0.12;
/** One build's world, its meshes and what the status line measures about it. */
interface Run {
  world: World;
  rope: RopeScene;
  /** The crate's mass over the rope's in this build. */
  ratio: number;
  meshes: THREE.Mesh[];
  materials: THREE.Material[];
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
  scene.background = new THREE.Color(0x14171c);
  scene.fog = new THREE.Fog(0x14171c, 12, 40);
  const camera = new THREE.PerspectiveCamera(45, innerWidth / innerHeight, 0.05, 100);
  camera.position.set(0.6, 3.4, 6.4);
  const controls = startup.own(new OrbitControls(camera, renderer.domElement), c => c.dispose());
  controls.target.set(0.3, 0.6, 0);
  controls.maxPolarAngle = Math.PI * 0.49;
  // Cheap lighting for old GPUs: a hemisphere and one directional light, no shadow map
  scene.add(new THREE.HemisphereLight(0xe8eeff, 0x3a3228, 1.5));
  const sun = new THREE.DirectionalLight(0xffffff, 2.2);
  sun.position.set(-0.4, 1, 0.6);
  scene.add(sun);
  const groundGeometry = startup.own(new THREE.PlaneGeometry(12, 12).rotateX(-Math.PI / 2), g => g.dispose());
  const groundMaterial = startup.own(new THREE.MeshStandardNodeMaterial({ color: 0x2a2f36, roughness: 1 }), m => m.dispose());
  scene.add(new THREE.Mesh(groundGeometry, groundMaterial));
  // Where the pointer would grab (or is holding)
  const markerMaterial = startup.own(new THREE.MeshBasicNodeMaterial({ color: 0xffd38a, transparent: true, opacity: 0.55, depthTest: false }), m => m.dispose());
  const markerGeometry = startup.own(new THREE.SphereGeometry(ROPE.radius * 1.8, 16, 12), g => g.dispose());
  const marker = new THREE.Mesh(markerGeometry, markerMaterial);
  marker.renderOrder = 1;
  marker.visible = false;
  scene.add(marker);

  /** The one world on show (null while rebuilding); released before the renderer at shutdown. */
  const holder = startup.own({ run: null as Run | null }, h => { if (h.run) teardown(h.run); h.run = null; });
  let segments: number = SEGMENTS.start;
  let ratio: number = RATIOS.start;
  let selfContact = false;
  let paused = false;

  function teardown(run: Run) {
    run.rope.release();
    for (const mesh of run.meshes) {
      scene.remove(mesh);
      mesh.geometry.dispose();
    }
    run.world.destroy();
    for (const material of run.materials) material.dispose();
  }

  async function build() {
    if (holder.run) teardown(holder.run);
    holder.run = null;
    held = null;
    controls.enabled = true;
    const world = await World.create({ renderer, ...worldOptions(segments) });
    if (startup.stopped) { world.destroy(); return; }
    world.maxSubsteps = MAX_STEPS;
    world.readbackEvery = MAX_STEPS; // about one read a frame, for picking
    const rope = buildRope(world, { segments, ratio, selfContact });
    const ropeMaterial = new THREE.MeshStandardNodeMaterial({ roughness: 0.85 });
    const crateMaterial = new THREE.MeshStandardNodeMaterial({ color: 0x8a5a2b, roughness: 0.8 });
    const woodMaterial = new THREE.MeshStandardNodeMaterial({ color: 0x6b7480, roughness: 0.6, metalness: 0.2 });
    const postMaterial = new THREE.MeshStandardNodeMaterial({ color: 0x6b7480, roughness: 0.6, metalness: 0.2 });
    const materials: THREE.Material[] = [ropeMaterial, crateMaterial, woodMaterial, postMaterial];
    const meshes: THREE.Mesh[] = [
      new BodyMesh(world, { bodies: [rope.crate], material: crateMaterial }),
      new BodyMesh(world, { bodies: rope.legs, material: woodMaterial }),
      new BodyMesh(world, { bodies: [rope.beam, rope.post], parts: 'capsule', material: postMaterial }),
      ropeTube(world, rope, ropeMaterial),
    ];
    scene.add(...meshes);
    holder.run = { world, rope, ratio, meshes, materials,
      window: { start: performance.now(), frames: 0, steps: 0, cpu: 0 }, shown: { frameMs: 0, stepsPerSecond: 0, speed: 0, cpuMs: 0 } };
    caption.textContent = `Drag the rope with the pointer (the red end is free); drag elsewhere to orbit. The beam is ${BEAM.height} m up, the post ${POST.height} m tall. Headless on an M4 Max a step took 1.6 to 1.8 ms of GPU time at best at 60 to 240 segments (up to about 9 ms with other work on the GPU; 2 steps a frame); the public World API has no GPU step timer, so the page shows steps per second and update() CPU (encoding and submitting only). No bending stiffness or twist: a rope of particles bends freely.`;
  }

  // One rebuild at a time: a request made while one runs waits for it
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
  const request = () => {
    wanted = true;
    if (!rebuilding) startup.guard(drain());
  };

  // Controls: segment count and mass ratio as button groups (each rebuilds), self-contact live, reset and pause
  const group = (box: HTMLElement, choices: readonly number[], label: (n: number) => string, initial: number, choose: (n: number) => void) => {
    const buttons = choices.map((n) => {
      const button = document.createElement('button');
      button.type = 'button';
      button.textContent = label(n);
      button.setAttribute('aria-pressed', String(n === initial));
      button.disabled = true;
      button.addEventListener('click', () => {
        for (const b of buttons) b.button.setAttribute('aria-pressed', String(b.n === n));
        choose(n);
        request();
      });
      box.append(button);
      return { n, button };
    });
    return buttons.map((b) => b.button);
  };
  const segmentButtons = group(segmentBox, SEGMENTS.choices, (n) => `${n} (${(n * ROPE.segment).toFixed(0)} m)`, segments, (n) => { segments = n; });
  const ratioButtons = group(ratioBox, RATIOS.choices, (n) => `${n}×`, ratio, (n) => { ratio = n; });
  selfBox.checked = selfContact;
  selfBox.addEventListener('change', () => {
    selfContact = selfBox.checked;
    if (holder.run) holder.run.rope.selfContact = selfContact;
  });
  const reset = () => request();
  const togglePause = () => {
    paused = !paused;
    pauseButton.setAttribute('aria-pressed', String(paused));
  };
  resetButton.addEventListener('click', reset);
  pauseButton.addEventListener('click', togglePause);
  const onKey = (event: KeyboardEvent) => {
    if (event.repeat || event.target instanceof HTMLInputElement) return;
    if (event.code === 'KeyR') reset();
    else if (event.code === 'KeyP') togglePause();
  };
  addEventListener('keydown', onKey);
  startup.own(onKey, callback => removeEventListener('keydown', callback));
  for (const control of [...segmentButtons, ...ratioButtons, selfBox, resetButton, pauseButton]) control.disabled = false;

  // The pointer: hover shows the particle a press would grab; a press on one holds it, elsewhere orbits
  const canvas = renderer.domElement;
  const raycaster = new THREE.Raycaster();
  const pointer = new THREE.Vector2();
  const plane = new THREE.Plane();
  const hit = new THREE.Vector3();
  const goal = new THREE.Vector3();
  let held: { pointerId: number } | null = null;
  let hovered = -1;
  const aim = (event: PointerEvent) => {
    const rect = canvas.getBoundingClientRect();
    pointer.set(((event.clientX - rect.left) / rect.width) * 2 - 1, -((event.clientY - rect.top) / rect.height) * 2 + 1);
    raycaster.setFromCamera(pointer, camera);
  };
  /** The particle nearest the pointer's ray within PICK of it, nearest the camera among those; -1 if none. */
  const pick = (rope: RopeScene): number => {
    const p = rope.set.positions;
    const ray = raycaster.ray;
    const point = new THREE.Vector3();
    let best = -1, bestAlong = Infinity;
    for (let i = 0; i < rope.set.count; i++) {
      point.set(p[3 * i], p[3 * i + 1], p[3 * i + 2]);
      if (ray.distanceSqToPoint(point) > PICK * PICK) continue;
      const along = point.sub(ray.origin).dot(ray.direction);
      if (along > 0 && along < bestAlong) { bestAlong = along; best = i; }
    }
    return best;
  };
  const particle = (rope: RopeScene, i: number) => {
    const p = rope.set.positions;
    return new THREE.Vector3(p[3 * i], p[3 * i + 1], p[3 * i + 2]);
  };
  const onDown = (event: PointerEvent) => {
    const run = holder.run;
    if (!run || event.button !== 0) return;
    aim(event);
    const i = pick(run.rope);
    if (i < 0) return;
    const at = particle(run.rope, i);
    // Drag on the plane through the particle facing the camera
    plane.setFromNormalAndCoplanarPoint(camera.getWorldDirection(new THREE.Vector3()), at);
    goal.copy(at);
    run.rope.grab(i, [at.x, at.y, at.z]);
    held = { pointerId: event.pointerId };
    controls.enabled = false;
    canvas.setPointerCapture(event.pointerId);
    // Ours runs first (capture, below) and OrbitControls never sees the press
    event.preventDefault();
    event.stopImmediatePropagation();
  };
  const onMove = (event: PointerEvent) => {
    aim(event);
    if (held && event.pointerId === held.pointerId && raycaster.ray.intersectPlane(plane, hit)) {
      // Never below the ground or far off
      goal.set(THREE.MathUtils.clamp(hit.x, -5.5, 5.5), THREE.MathUtils.clamp(hit.y, ROPE.radius, 4), THREE.MathUtils.clamp(hit.z, -5.5, 5.5));
    }
    hovered = !held && holder.run ? pick(holder.run.rope) : -1;
  };
  const onUp = (event: PointerEvent) => {
    if (!held || event.pointerId !== held.pointerId) return;
    holder.run?.rope.release();
    held = null;
    controls.enabled = true;
    if (canvas.hasPointerCapture(event.pointerId)) canvas.releasePointerCapture(event.pointerId);
  };
  // In the capture phase: at the canvas a capturing listener runs before OrbitControls' (added when it was made)
  canvas.addEventListener('pointerdown', onDown, { capture: true });
  canvas.addEventListener('pointermove', onMove);
  canvas.addEventListener('pointerup', onUp);
  canvas.addEventListener('pointercancel', onUp);
  startup.own(canvas, c => {
    c.removeEventListener('pointerdown', onDown, { capture: true });
    c.removeEventListener('pointermove', onMove);
    c.removeEventListener('pointerup', onUp);
    c.removeEventListener('pointercancel', onUp);
  });

  request();

  const lines = (run: Run): string => {
    const { rope, world, shown, ratio } = run;
    const mass = ropeMass(rope.segments);
    return [
      `Rope:         ${rope.segments} segments, ${(rope.segments * ROPE.segment).toFixed(0)} m, ${mass.toFixed(2)} kg${rope.selfContact ? ', self-contact' : ''}`,
      `Crate:        ${(ratio * mass).toFixed(0)} kg (${ratio}× the rope)${rope.held ? ` · holding particle ${rope.held.index}` : ''}`,
      `Frame time:   ${shown.frameMs.toFixed(1)} ms (${(shown.frameMs > 0 ? 1000 / shown.frameMs : 0).toFixed(0)} fps), drawing included`,
      `Steps/s:      ${shown.stepsPerSecond.toFixed(0)} of ${(1 / world.dt).toFixed(0)}: simulation at ×${shown.speed.toFixed(2)} real time${paused ? ' (paused)' : ''}`,
      `update() CPU: ${shown.cpuMs.toFixed(2)} ms (encode and submit)`,
    ].join('\n');
  };

  let shownText = '';
  let previous: number | null = null; // seconds between frames, capped, from the timestamp the loop passes
  await startup.animate(renderer, (now) => {
    const dt = previous === null || !Number.isFinite(now) ? 0 : Math.min((now - previous) / 1000, 0.1);
    previous = Number.isFinite(now) ? now : null;
    const run = holder.run;
    if (run) {
      if (run.world.error) throw run.world.error;
      if (run.rope.held) run.rope.moveHand([goal.x, goal.y, goal.z]);
      const before = run.world.stepCount;
      const t = performance.now();
      if (!paused) run.world.update(dt);
      run.window.cpu += performance.now() - t;
      run.window.steps += run.world.stepCount - before;
      run.window.frames++;
      const elapsed = now - run.window.start;
      if (elapsed >= 500 && run.window.frames > 0) {
        const w = run.window;
        run.shown = { frameMs: elapsed / w.frames, stepsPerSecond: (w.steps * 1000) / elapsed, speed: (w.steps * run.world.dt * 1000) / elapsed, cpuMs: w.cpu / w.frames };
        run.window = { start: now, frames: 0, steps: 0, cpu: 0 };
      }
      const shownIndex = run.rope.held?.index ?? hovered;
      marker.visible = shownIndex >= 0 && shownIndex < run.rope.set.count;
      if (marker.visible) marker.position.copy(particle(run.rope, shownIndex));
      const text = lines(run);
      if (text !== shownText) status.textContent = shownText = text;
    } else if (shownText !== 'Rebuilding…') {
      marker.visible = false;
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
  Object.assign(window, { rope: holder });
} catch (error) {
  await startup.fail(error);
}
