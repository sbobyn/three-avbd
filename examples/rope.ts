// Rope (STE-3785): one rope tied to a heavy crate, a beam, a post and the ground, on the public World API: the
// scene is rope-scene.ts; this file draws it and handles the pointer and the controls. The rope is drawn as a
// round tube along a Catmull-Rom curve through its particles, evaluated in the vertex shader from the solver's
// body buffer (three-avbd/advanced's body layout, as the rope field's ribbons): nothing is read back to draw it.
// The tube is rope-tube.ts. The crate, beam, legs and post are BodyMeshes.
//
// Pick against the last readback. A capped velocity servo drives the dynamic crate,
// and a bounded attachment drives a picked particle. Release preserves momentum.

import * as THREE from 'three/webgpu';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
import { BodyMesh, recommendedLimits, World } from 'three-avbd';
import { BEAM, buildRope, CRATE, overBeam, RATIOS, ROPE, type RopeScene, SEGMENTS, worldOptions } from './rope-scene.ts';
import { ropeTube } from './rope-tube.ts';
import { releaseRenderer, requireWebGpu, startExample } from './startup.ts';

const status = document.getElementById('status')!;
const button = (id: string) => document.getElementById(id) as HTMLButtonElement;
const toss = button('toss'), free = button('free'), hoist = button('hoist');
const hint = document.getElementById('hint')!;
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
}

try {
  requireWebGpu();
  const limits = await recommendedLimits();
  const renderer = startup.own(new THREE.WebGPURenderer({ antialias: true, requiredLimits: limits }), releaseRenderer);
  await renderer.init();
  if (!(renderer.backend as unknown as { isWebGPUBackend?: boolean }).isWebGPUBackend) throw new Error('Rope requires WebGPU.');
  renderer.setPixelRatio(Math.min(devicePixelRatio, 2));
  renderer.setSize(innerWidth, innerHeight);
  document.body.append(renderer.domElement);

  const scene = new THREE.Scene();
  scene.background = new THREE.Color(0x14171c);
  scene.fog = new THREE.Fog(0x14171c, 12, 40);
  const camera = new THREE.PerspectiveCamera(45, innerWidth / innerHeight, 0.05, 100);
  camera.position.set(1.35, 3.25, 6.1);
  const controls = startup.own(new OrbitControls(camera, renderer.domElement), c => c.dispose());
  controls.target.set(.05, 1.04, 0);
  controls.minDistance = 1.1;
  controls.maxDistance = 14;
  const frame = () => {
    const narrow = innerWidth <= 720;
    const left = narrow ? 0 : 315, top = narrow ? Math.min(innerHeight * .36, 280) : 0;
    camera.setViewOffset(innerWidth, innerHeight, -left / 2, -top / 2, innerWidth, innerHeight);
    camera.zoom = Math.min(1, (innerWidth - left) / innerHeight * .82, 1 - top / innerHeight);
    camera.updateProjectionMatrix();
  };
  frame();
  controls.maxPolarAngle = Math.PI * 0.49;
  // Cheap lighting for old GPUs: a hemisphere and one directional light, no shadow map
  scene.add(new THREE.HemisphereLight(0xe8eeff, 0x3a3228, 1.5));
  const sun = new THREE.DirectionalLight(0xffffff, 2.2);
  sun.position.set(-0.4, 1, 0.6);
  scene.add(sun);
  // One small shared face texture, reused on every side and across resets.
  const wood = document.createElement('canvas');
  wood.width = wood.height = 256;
  const paint = wood.getContext('2d')!;
  paint.fillStyle = '#67351b';
  paint.fillRect(0, 0, 256, 256);
  for (let i = 0; i < 6; i++) {
    paint.fillStyle = ['#d79450', '#e4a058', '#cc8645'][i % 3];
    paint.fillRect(22 + i * 36, 16, 34, 224);
    paint.fillStyle = '#ffcb83';
    paint.fillRect(22 + i * 36, 16, 2, 224);
  }
  for (const [width, color] of [[30, '#814623'], [24, '#f6b665']] as const) {
    paint.lineWidth = width;
    paint.strokeStyle = color;
    paint.beginPath();
    paint.moveTo(12, 12); paint.lineTo(244, 244);
    paint.moveTo(12, 244); paint.lineTo(244, 12);
    paint.stroke();
    paint.strokeRect(12, 12, 232, 232);
  }
  for (const x of [14, 242]) for (const y of [14, 242]) {
    paint.fillStyle = '#343d49';
    paint.fillRect(x - 14, y - 14, 28, 28);
    paint.fillStyle = '#aab1b8';
    paint.beginPath(); paint.arc(x, y, 5, 0, Math.PI * 2); paint.fill();
  }
  const crateMap = startup.own(new THREE.CanvasTexture(wood), map => map.dispose());
  crateMap.colorSpace = THREE.SRGBColorSpace;
  const groundGeometry = startup.own(new THREE.PlaneGeometry(12, 12).rotateX(-Math.PI / 2), g => g.dispose());
  const groundMaterial = startup.own(new THREE.MeshStandardNodeMaterial({ color: 0x394757, roughness: 1 }), m => m.dispose());
  scene.add(new THREE.Mesh(groundGeometry, groundMaterial));
  const grid = new THREE.GridHelper(12, 24, 0x6d8096, 0x516276);
  grid.position.y = .001;
  grid.material.transparent = true;
  grid.material.opacity = .42;
  startup.own(grid, g => g.dispose());
  scene.add(grid);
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
  let ratio: number = 10;
  let pulley = false;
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
    drop();
    if (holder.run) teardown(holder.run);
    holder.run = null;
    const world = await World.create({ renderer, ...worldOptions(segments) });
    if (startup.stopped) { world.destroy(); return; }
    world.maxSubsteps = MAX_STEPS;
    world.readbackEvery = MAX_STEPS; // about one read a frame, for picking
    const rope = buildRope(world, { segments: pulley ? 60 : segments, ratio, selfContact, ...(pulley ? overBeam() : {}) });
    const ropeMaterial = new THREE.MeshStandardNodeMaterial({ roughness: 0.85 });
    const crateMaterial = new THREE.MeshStandardNodeMaterial({ map: crateMap, roughness: 0.8 });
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
    holder.run = { world, rope, ratio, meshes, materials };
    caption.textContent = 'The crate stays dynamic. The pulley is a fixed low-friction beam with no mechanical advantage. Drag empty space to orbit, scroll to zoom.';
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
  const reset = () => setup(pulley);
  const togglePause = () => {
    paused = !paused;
    pauseButton.textContent = paused ? 'Resume (P)' : 'Pause (P)';
    if (paused) drop();
  };
  resetButton.addEventListener('click', reset);
  pauseButton.addEventListener('click', togglePause);
  const onKey = (event: KeyboardEvent) => {
    if (event.repeat || event.ctrlKey || event.altKey || event.metaKey || event.target instanceof HTMLInputElement) return;
    if (event.code === 'KeyR') reset();
    else if (event.code === 'KeyP') togglePause();
  };
  addEventListener('keydown', onKey);
  startup.own(onKey, callback => removeEventListener('keydown', callback));
  for (const control of [...segmentButtons, ...ratioButtons, selfBox, resetButton, pauseButton]) control.disabled = false;

  const setup = (over: boolean) => {
    pulley = over;
    free.setAttribute('aria-pressed', String(!over));
    hoist.setAttribute('aria-pressed', String(over));
    segmentBox.style.display = over ? 'none' : '';
    hint.textContent = over ? 'Pull the red end down or outward to lift the crate over a smooth fixed beam.' :
      'Drag the crate and flick to throw. Grab any part of the rope or pull its red end.';
    if (paused) togglePause();
    controls.target.set(over ? .88 : .05, 1.04, 0);
    camera.position.set(over ? 3.34 : 1.35, over ? 2.42 : 3.25, over ? 4.45 : 6.1);
    controls.update();
    request();
  };
  free.onclick = () => setup(false);
  hoist.onclick = () => setup(true);
  toss.disabled = false;
  toss.onclick = () => {
    const crate = holder.run?.rope.crate;
    if (!crate || rebuilding) return;
    drop();
    if (paused) togglePause();
    const dir = crate.position[0] > .45 ? -1 : 1;
    crate.set({ velocity: [dir * 3.9, 7.3, -crate.position[2] * .7], angularVelocity: [1, .6, -dir * 3] });
  };

  // The pointer: hover shows the particle a press would grab; a press on one holds it, elsewhere orbits
  const canvas = renderer.domElement;
  const raycaster = new THREE.Raycaster();
  const pointer = new THREE.Vector2();
  const plane = new THREE.Plane();
  const hit = new THREE.Vector3();
  const goal = new THREE.Vector3();
  const CRATE_PICK = -2;
  const offset = new THREE.Vector3(), velocity = new THREE.Vector3(), hand = new THREE.Vector3();
  let held: { pointerId: number; crate: boolean; time: number } | null = null;
  let hovered = -1;
  const half = CRATE.size / 2 + .03;
  const box = new THREE.Box3(new THREE.Vector3().setScalar(-half), new THREE.Vector3().setScalar(half));
  const aim = (event: PointerEvent) => {
    const rect = canvas.getBoundingClientRect();
    pointer.set(((event.clientX - rect.left) / rect.width) * 2 - 1, -((event.clientY - rect.top) / rect.height) * 2 + 1);
    raycaster.setFromCamera(pointer, camera);
  };
  /** Pick the closest projected particle in front of the box, or the box itself. */
  const pick = (rope: RopeScene): number => {
    const p = rope.set.positions;
    const ray = raycaster.ray;
    const point = new THREE.Vector3();
    let best = -1, bestAlong = Infinity;
    const local = ray.clone();
    const inverse = new THREE.Quaternion(...rope.crate.rotation).invert();
    local.origin.sub(new THREE.Vector3(...rope.crate.position)).applyQuaternion(inverse);
    local.direction.applyQuaternion(inverse);
    if (local.intersectBox(box, point)) {
      bestAlong = point.distanceTo(local.origin);
      best = CRATE_PICK;
    }
    let bestDistance = PICK * PICK;
    for (let i = 1; i < rope.set.count; i++) {
      point.set(p[3 * i], p[3 * i + 1], p[3 * i + 2]);
      const distance = ray.distanceSqToPoint(point);
      if (distance > bestDistance) continue;
      const along = point.sub(ray.origin).dot(ray.direction);
      if (along > 0 && along < bestAlong) { bestDistance = distance; best = i; }
    }
    return best;
  };
  const particle = (rope: RopeScene, i: number) => {
    const p = rope.set.positions;
    return new THREE.Vector3(p[3 * i], p[3 * i + 1], p[3 * i + 2]);
  };
  const onDown = (event: PointerEvent) => {
    const run = holder.run;
    if (!run || held || paused || event.button !== 0) return;
    aim(event);
    const i = pick(run.rope);
    if (i === -1) return;
    const crate = i === CRATE_PICK;
    const at = crate ? new THREE.Vector3(...run.rope.crate.position) : particle(run.rope, i);
    // Drag on the plane through the particle facing the camera
    plane.setFromNormalAndCoplanarPoint(camera.getWorldDirection(new THREE.Vector3()), at);
    if (!raycaster.ray.intersectPlane(plane, hit)) return;
    offset.subVectors(at, hit);
    goal.copy(at);
    hand.copy(at);
    velocity.setScalar(0);
    if (!crate) run.rope.grab(i, [at.x, at.y, at.z]);
    held = { pointerId: event.pointerId, crate, time: event.timeStamp };
    canvas.style.cursor = 'grabbing';
    controls.enabled = false;
    canvas.setPointerCapture(event.pointerId);
    // Ours runs first (capture, below) and OrbitControls never sees the press
    event.preventDefault();
    event.stopImmediatePropagation();
  };
  const onMove = (event: PointerEvent) => {
    aim(event);
    if (held && event.pointerId === held.pointerId && raycaster.ray.intersectPlane(plane, hit)) {
      hit.add(offset).clamp(new THREE.Vector3(-5.5, held.crate ? .25 : ROPE.radius, -5.5), new THREE.Vector3(5.5, 4, 5.5));
      // In the hoist the guide allows the tail to travel in the pulley plane.
      // Leave enough line on the load side even at the pointer's furthest reach.
      if (pulley && !held.crate && holder.run?.rope.held) {
        const remaining = (holder.run.rope.segments - holder.run.rope.held.index) * ROPE.segment;
        const axle = new THREE.Vector3(BEAM.x, BEAM.height, 0);
        hit.z = THREE.MathUtils.clamp(hit.z, -.18, .18);
        if (remaining < .85) hit.sub(axle).clampLength(0, 1.94 - remaining).add(axle);
      }
      const seconds = Math.max(.008, (event.timeStamp - held.time) / 1000);
      if (seconds > .1) velocity.setScalar(0);
      velocity.lerp(hit.clone().sub(goal).divideScalar(seconds).clampLength(0, 9), .55);
      held.time = event.timeStamp;
      goal.copy(hit);
    }
    hovered = !held && !paused && holder.run ? pick(holder.run.rope) : -1;
    canvas.style.cursor = held ? 'grabbing' : hovered !== -1 ? 'grab' : '';
  };
  function drop() {
    const id = held?.pointerId;
    holder.run?.rope.release();
    held = null;
    hovered = -1;
    controls.enabled = true;
    canvas.style.cursor = '';
    if (id !== undefined && canvas.hasPointerCapture(id)) canvas.releasePointerCapture(id);
  }
  const onUp = (event: PointerEvent) => {
    if (!held || event.pointerId !== held.pointerId) return;
    if (held.crate && event.type === 'pointerup') {
      const flick = velocity.multiplyScalar(Math.max(0, 1 - (event.timeStamp - held.time) / 100));
      holder.run?.rope.crate.set({ velocity: [flick.x, flick.y, flick.z] });
    }
    drop();
  };
  addEventListener('blur', drop);
  canvas.addEventListener('lostpointercapture', onUp);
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
    c.removeEventListener('lostpointercapture', onUp);
    removeEventListener('blur', drop);
  });

  request();

  const lines = (run: Run): string => {
    const state = paused ? 'Paused' : held?.crate ? 'Holding crate' : held ? 'Pulling rope' : 'Live';
    return state + ' · ' + run.rope.segments + ' segments · ' + run.ratio + '× mass';
  };

  let shownText = '';
  let previous: number | null = null; // seconds between frames, capped, from the timestamp the loop passes
  await startup.animate(renderer, (now) => {
    const dt = previous === null || !Number.isFinite(now) ? 0 : Math.min((now - previous) / 1000, 0.1);
    previous = Number.isFinite(now) ? now : null;
    const run = holder.run;
    if (run) {
      if (run.world.error) throw run.world.error;
      if (held?.crate) {
        const v = goal.clone().sub(new THREE.Vector3(...run.rope.crate.position)).multiplyScalar(14).clampLength(0, 7);
        run.rope.crate.set({ velocity: [v.x, v.y + .12, v.z] });
      } else if (run.rope.held) {
        hand.add(goal.clone().sub(hand).clampLength(0, Math.min(dt, MAX_STEPS * run.world.dt) * (pulley ? 2.3 : 5)));
        run.rope.moveHand([hand.x, hand.y, hand.z]);
      }
      if (!paused) run.world.update(dt);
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
    frame();
    renderer.setSize(innerWidth, innerHeight);
  };
  addEventListener('resize', resize);
  startup.own(resize, callback => removeEventListener('resize', callback));
  Object.assign(window, { rope: holder });
} catch (error) {
  await startup.fail(error);
}
