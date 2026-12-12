// Hair (STE-3657): a head with a full head of hair you can drag and shake. The guides are simulated by the per-strand
// Stable Cosserat Rods kernel (src/hair/, docs/RODS_DESIGN.md §8.12), or, by the Method switch, by the library's particle
// rods in a World (the hair evaluation's arm A); 20,000 hairs are drawn between the guides in the vertex shader, shaded
// and shadowed (examples/hair-look-*.ts, §8.10). The scene is examples/hair-scene.ts, the two methods hair-arms.ts. A
// polished, single-purpose page; the research viewer (examples/hair-eval.html) stays apart from it and off the gallery.
//
// Stepping: one 1/120 s step at a time, at most two a frame and two frames of steps on the GPU (hair-eval-pacing.ts), so
// a GPU slower than real time gives slow motion, never bigger steps. Each step advances the bust's motion (the drag
// spring, the lean, a shake or nod) and the wind by 1/120 s, so the motion is the same at any frame rate.
// Dragging: a press within the head's reach (the head and its hair, seen from the camera) grabs the bust on the plane
// through the head facing the camera; anywhere else the camera orbits. The drawn hairs are pushed out of the head sphere
// and the neck, shoulder and torso capsules in the vertex shader (only the guides collide in the simulation).
// The stats line: the method's GPU time a step (timestamps: the kernel's pass, or the World's step by phase), the
// render passes' GPU time a frame (three's render timestamps), the frame time and the speed against real time. Without
// 'timestamp-query' it says so.

import { clamp, dot, float, length, max, select, uniform } from 'three/tsl';
import * as THREE from 'three/webgpu';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
import { recommendedLimits } from '../src/lib/index.ts';
import { StepPacer } from './hair-eval-pacing.ts';
import { buildHairRun, type HairRun, type HairStage } from './hair-arms.ts';
import { SKIN } from './hair-look-head.ts';
import { createHairLook, createLookShared, type HairInput, type HairLook } from './hair-look-strands.ts';
import { A_MAX_GUIDES, BustMotion, DRAWN_STRANDS, DT, formatSettings, gravityWith, GUIDE_CHOICES, headCentreAt, type Method, NECK_CAPSULE, parseSettings, type Pose, R, REST_POSE, type Settings, SHOULDERS, STRAND_STEPS, STYLE_ORDER, STYLES, TORSO, type V3, windAt, worldShapes, WORLD_ITERATIONS } from './hair-scene.ts';
import { releaseRenderer, requireWebGpu, startExample } from './startup.ts';

type F = THREE.Node<'float'>;
type V = THREE.Node<'vec3'>;

const status = document.getElementById('status')!;
const caption = document.getElementById('caption')!;
const stylesRow = document.getElementById('styles')!;
const methodsRow = document.getElementById('methods')!;
const guidesSelect = document.getElementById('guides') as HTMLSelectElement;
const windInput = document.getElementById('wind') as HTMLInputElement;
const windText = document.getElementById('windText') as HTMLOutputElement;
const shakeButton = document.getElementById('shake') as HTMLButtonElement;
const nodButton = document.getElementById('nod') as HTMLButtonElement;
const resetButton = document.getElementById('reset') as HTMLButtonElement;
const pauseButton = document.getElementById('pause') as HTMLButtonElement;
const startup = startExample(status);

const METHOD_LABEL: Record<Method, string> = { S: 'Strand kernel', A: 'Library rods (AVBD)' };
const STAGES: Record<HairStage, string> = {
  groom: 'laying out the groom', neighbours: 'finding neighbouring guides', records: 'making the strands\' rest frames', solver: 'making the strand kernel',
  world: 'creating the World', particles: 'adding particles, pins and stretch rows', rods: 'adding rod elements',
};
/** How far from the head's centre a press still grabs it (m): the head and the hair on it. */
const GRAB_RADIUS = R + 0.07;
/** How far out of each collider the drawn hairs are kept (m). */
const DRAW_MARGIN = 0.0015;
const fmt = (n: number) => n.toLocaleString('en-US');
const message = (error: unknown) => (error instanceof Error ? error.message : String(error));
/** Resolves after the page has drawn a frame. */
const nextPaint = () => new Promise<void>((resolve) => requestAnimationFrame(() => setTimeout(resolve, 0)));

/** The push-out the drawn hairs get: uniforms for the bust's colliders, set from the pose after each step. */
function pushOut() {
  const v = () => uniform(new THREE.Vector3());
  const head = v(), neck = [v(), v()], shoulders = [v(), v()], torso = [v(), v()];
  const outOfSphere = (p: V, c: V, r: number): V => {
    const d = p.sub(c), len = length(d);
    return select(len.lessThan(r), c.add(d.mul(float(r).div(max(len, 1e-6)))), p);
  };
  const outOfCapsule = (p: V, a: V, b: V, r: number): V => {
    const ab = b.sub(a);
    const t = clamp(dot(p.sub(a), ab).div(max(dot(ab, ab), 1e-12)), 0, 1) as F;
    return outOfSphere(p, a.add(ab.mul(t)), r);
  };
  const collide = (p: V): V => {
    let q = outOfSphere(p, head, R + DRAW_MARGIN);
    q = outOfCapsule(q, neck[0], neck[1], NECK_CAPSULE.r + DRAW_MARGIN);
    q = outOfCapsule(q, shoulders[0], shoulders[1], SHOULDERS.r + DRAW_MARGIN);
    return outOfCapsule(q, torso[0], torso[1], TORSO.r + DRAW_MARGIN);
  };
  const set = (pose: Pose) => {
    const s = worldShapes(pose);
    head.value.set(...s.head);
    for (const [pair, c] of [[neck, s.neck], [shoulders, s.shoulders], [torso, s.torso]] as const) { pair[0].value.set(...c.a); pair[1].value.set(...c.b); }
  };
  set(REST_POSE);
  return { collide, set };
}

/** The bust's neck, shoulders and torso as plain meshes (the sculpted head comes with the hair), posed by `update`. */
function bustMeshes() {
  const skin = new THREE.MeshStandardNodeMaterial({ color: SKIN, roughness: 0.75 });
  const cloth = new THREE.MeshStandardNodeMaterial({ color: 0x39424f, roughness: 0.9 });
  const capsule = (c: { a: V3; b: V3; r: number }, material: THREE.Material) => {
    const geometry = new THREE.CapsuleGeometry(c.r, Math.hypot(c.b[0] - c.a[0], c.b[1] - c.a[1], c.b[2] - c.a[2]), 12, 32);
    const mesh = new THREE.Mesh(geometry, material);
    mesh.position.set((c.a[0] + c.b[0]) / 2, (c.a[1] + c.b[1]) / 2, (c.a[2] + c.b[2]) / 2);
    if (c.a[0] !== c.b[0]) mesh.rotation.z = Math.PI / 2;
    return mesh;
  };
  const neck = capsule(NECK_CAPSULE, skin), shoulders = capsule(SHOULDERS, cloth), torso = capsule(TORSO, cloth);
  const group = new THREE.Group();
  group.add(shoulders, torso);
  const update = (pose: Pose) => {
    group.position.set(...pose.offset);
    const s = worldShapes(pose);
    neck.position.set((s.neck.a[0] + s.neck.b[0]) / 2, (s.neck.a[1] + s.neck.b[1]) / 2, (s.neck.a[2] + s.neck.b[2]) / 2);
    neck.quaternion.set(...pose.rotation);
  };
  update(REST_POSE);
  return { objects: [group, neck], update, disposables: [skin, cloth, neck.geometry, shoulders.geometry, torso.geometry] };
}

try {
  requireWebGpu();
  const renderer = startup.own(new THREE.WebGPURenderer({ antialias: true, requiredLimits: await recommendedLimits(), trackTimestamp: true }), releaseRenderer);
  await renderer.init();
  renderer.setPixelRatio(Math.min(devicePixelRatio, 2));
  renderer.setSize(innerWidth, innerHeight);
  document.body.append(renderer.domElement);
  const gpuDevice = (renderer.backend as unknown as { device?: GPUDevice }).device;
  if (gpuDevice) startup.guard(gpuDevice.lost.then((info) => { if (!startup.stopped) throw new Error(`the GPU device was lost (${info.reason}${info.message ? `: ${info.message}` : ''})`); }));
  const drawTimed = (renderer.backend as unknown as { trackTimestamp?: boolean }).trackTimestamp === true;

  const scene = new THREE.Scene();
  scene.background = new THREE.Color(0x15181d);
  const camera = new THREE.PerspectiveCamera(35, innerWidth / innerHeight, 0.02, 50);
  camera.position.set(0.42, 1.55, 1.25);
  scene.add(new THREE.HemisphereLight(0xe8eeff, 0x3a3228, 1.4));
  const sun = new THREE.DirectionalLight(0xffffff, 2);
  scene.add(sun);
  // The hair's look (shared uniforms, light maps, noise); the light at 35° round from the front, 50° up (the viewer's)
  const lookShared = startup.own(createLookShared(), (s) => s.dispose());
  {
    const a = (35 * Math.PI) / 180, e = (50 * Math.PI) / 180;
    lookShared.look.toLight.value.set(Math.cos(e) * Math.sin(a), Math.sin(e), Math.cos(e) * Math.cos(a)).normalize();
    sun.position.copy(lookShared.look.toLight.value);
  }
  const push = pushOut();
  const bust = startup.own(bustMeshes(), (b) => { for (const d of b.disposables) d.dispose(); });
  scene.add(...bust.objects);

  // ---- dragging the bust (registered before the camera controls, so a grab can turn them off first) ----
  const motion = new BustMotion();
  let pose: Pose = REST_POSE;
  let controls: OrbitControls | null = null;
  const pointer = new THREE.Vector2();
  const raycaster = new THREE.Raycaster();
  let grab: { id: number; plane: THREE.Plane; offset: THREE.Vector3 } | null = null;
  const rayAt = (event: PointerEvent) => {
    const rect = renderer.domElement.getBoundingClientRect();
    pointer.set(((event.clientX - rect.left) / rect.width) * 2 - 1, -((event.clientY - rect.top) / rect.height) * 2 + 1);
    raycaster.setFromCamera(pointer, camera);
    return raycaster.ray;
  };
  const headPoint = () => new THREE.Vector3(...headCentreAt(pose));
  const onHead = (ray: THREE.Ray) => ray.distanceSqToPoint(headPoint()) < GRAB_RADIUS ** 2;
  const onDown = (event: PointerEvent) => {
    if (grab || !holder.run || event.button !== 0) return;
    const ray = rayAt(event);
    if (!onHead(ray)) return;
    // Grab: the bust follows the pointer on the plane through the head facing the camera
    const normal = camera.getWorldDirection(new THREE.Vector3());
    const plane = new THREE.Plane().setFromNormalAndCoplanarPoint(normal, headPoint());
    const hit = ray.intersectPlane(plane, new THREE.Vector3());
    if (!hit) return;
    grab = { id: event.pointerId, plane, offset: new THREE.Vector3(...motion.offset).sub(hit) };
    if (controls) controls.enabled = false;
    renderer.domElement.setPointerCapture(event.pointerId);
    renderer.domElement.style.cursor = 'grabbing';
  };
  const onMove = (event: PointerEvent) => {
    const ray = rayAt(event);
    if (!grab) { renderer.domElement.style.cursor = holder.run && onHead(ray) ? 'grab' : ''; return; }
    if (event.pointerId !== grab.id) return;
    const hit = ray.intersectPlane(grab.plane, new THREE.Vector3());
    if (hit) motion.hold(hit.add(grab.offset).toArray() as V3);
  };
  const onUp = (event: PointerEvent) => {
    if (!grab || event.pointerId !== grab.id) return;
    grab = null;
    motion.release();
    if (controls) controls.enabled = true;
    renderer.domElement.style.cursor = '';
  };
  const canvas = renderer.domElement;
  canvas.addEventListener('pointerdown', onDown);
  canvas.addEventListener('pointermove', onMove);
  canvas.addEventListener('pointerup', onUp);
  canvas.addEventListener('pointercancel', onUp);
  controls = startup.own(new OrbitControls(camera, canvas), (c) => c.dispose());
  controls.target.set(0, 1.4, 0);
  controls.minDistance = 0.4;
  controls.maxDistance = 4;

  // ---- the run: one method's simulation and its hair ----
  let settings: Settings = parseSettings(location.search);
  let paused = false;
  let generation = 0;
  /** The run on show, released before the renderer at shutdown. */
  const holder = startup.own({ run: null as HairRun | null, look: null as HairLook | null, note: '' }, (h) => teardown(h));
  function teardown(h: { run: HairRun | null; look: HairLook | null }) {
    if (h.look) { scene.remove(...h.look.objects); h.look.dispose(); }
    h.run?.destroy();
    h.run = null;
    h.look = null;
  }
  const pacer = new StepPacer({ dt: DT, maxSteps: 2, maxInFlight: 2 });
  let steps = 0;
  const costs = { physicsMs: null as number | null, drawMs: null as number | null, encode: 0, encodes: 0, encodeMs: null as number | null };

  async function build() {
    generation++;
    pacer.reset();
    teardown(holder);
    motion.reset();
    pose = REST_POSE;
    push.set(pose);
    bust.update(pose);
    steps = 0;
    costs.physicsMs = costs.drawMs = costs.encodeMs = null;
    costs.encode = costs.encodes = 0;
    const label = `Building ${STYLES[settings.style].label.toLowerCase()} hair, ${fmt(settings.guides)} guides (${METHOD_LABEL[settings.method]})`;
    const started = performance.now();
    const stage = async (name: HairStage, detail = '') => {
      status.textContent = `${label}: ${STAGES[name]}${detail}… ${((performance.now() - started) / 1000).toFixed(1)} s`;
      await nextPaint();
    };
    const run = await buildHairRun(renderer, { method: settings.method, style: settings.style, guides: settings.guides }, stage);
    if (startup.stopped) { run.destroy(); return; }
    const input: HairInput = { ...run.input!, collide: push.collide };
    const look = createHairLook(input, { kind: 'guides' }, lookShared.look, lookShared.rig, lookShared.noise);
    look.setStrands(DRAWN_STRANDS, false);
    look.setHead(true);
    scene.add(...look.objects);
    holder.run = run;
    holder.look = look;
    holder.note = `built in ${((performance.now() - started) / 1000).toFixed(1)} s`;
    window_ = { start: performance.now(), frames: 0, steps: 0 };
  }
  let wanted: Settings | null = null;
  let rebuilding = false;
  async function drain() {
    rebuilding = true;
    try {
      while (wanted !== null && !startup.stopped) {
        settings = wanted;
        wanted = null;
        reflect();
        try {
          await build();
        } catch (error) {
          teardown(holder);
          status.textContent = `Could not build: ${message(error)}\nPick another setting or Reset (R).`;
        }
      }
    } finally {
      rebuilding = false;
    }
  }
  const request = (next: Settings) => {
    wanted = next;
    if (!rebuilding) startup.guard(drain());
  };

  // ---- controls ----
  const styleButtons = STYLE_ORDER.map((style) => {
    const b = document.createElement('button');
    b.type = 'button';
    b.textContent = STYLES[style].label;
    b.addEventListener('click', () => request({ ...settings, style }));
    stylesRow.append(b);
    return [style, b] as const;
  });
  const methodButtons = (['S', 'A'] as Method[]).map((method) => {
    const b = document.createElement('button');
    b.type = 'button';
    b.textContent = METHOD_LABEL[method];
    b.addEventListener('click', () => request({ ...settings, method, guides: method === 'A' ? Math.min(settings.guides, A_MAX_GUIDES) : settings.guides }));
    methodsRow.append(b);
    return [method, b] as const;
  });
  for (const g of GUIDE_CHOICES) guidesSelect.add(new Option(fmt(g), String(g)));
  guidesSelect.addEventListener('change', () => request({ ...settings, guides: Number(guidesSelect.value) }));
  const showWind = () => { windText.value = settings.wind > 0 ? `${Math.round(settings.wind * 100)}%, gusting` : 'off'; };
  windInput.addEventListener('input', () => {
    settings = { ...settings, wind: Number(windInput.value) / 100 };
    if (wanted) wanted = { ...wanted, wind: settings.wind };
    showWind();
    history.replaceState(null, '', `${location.pathname}${formatSettings(settings)}`);
  });
  const reflect = () => {
    for (const [style, b] of styleButtons) b.setAttribute('aria-pressed', String(style === settings.style));
    for (const [method, b] of methodButtons) b.setAttribute('aria-pressed', String(method === settings.method));
    guidesSelect.value = String(settings.guides);
    for (const option of guidesSelect.options) {
      const over = settings.method === 'A' && Number(option.value) > A_MAX_GUIDES;
      option.disabled = over;
      option.textContent = `${fmt(Number(option.value))}${over ? ' (strand kernel only)' : ''}`;
    }
    windInput.value = String(Math.round(settings.wind * 100));
    showWind();
    caption.textContent = settings.method === 'S'
      ? `Strand kernel: ${STRAND_STEPS.substeps} substeps × ${STRAND_STEPS.iterations} iterations a 1/120 s step in one dispatch; collisions with the head, neck, shoulders and torso, one-way. Uses the World.addStrands kernel directly for isolated timing.`
      : `Library rods: World particles with hard stretch rows and rod elements, one 1/120 s step of ${WORLD_ITERATIONS} iterations. At this step the hair holds its shape stiffly and stretches several percent (docs/RODS_DESIGN.md §8.12); its World holds about 100 MB a 1,000 guides, so it stops at ${fmt(A_MAX_GUIDES)}.`;
    history.replaceState(null, '', `${location.pathname}${formatSettings(settings)}`);
  };
  const setPaused = (on: boolean) => {
    paused = on;
    pauseButton.setAttribute('aria-pressed', String(on));
    pauseButton.textContent = on ? 'Resume (P)' : 'Pause (P)';
  };
  shakeButton.addEventListener('click', () => motion.play('shake'));
  nodButton.addEventListener('click', () => motion.play('nod'));
  resetButton.addEventListener('click', () => request({ ...settings }));
  pauseButton.addEventListener('click', () => setPaused(!paused));
  const onKey = (event: KeyboardEvent) => {
    if (event.repeat || event.target instanceof HTMLInputElement || event.target instanceof HTMLSelectElement) return;
    if (event.code === 'KeyS') motion.play('shake');
    if (event.code === 'KeyN') motion.play('nod');
    if (event.code === 'KeyP') setPaused(!paused);
    if (event.code === 'KeyR') request({ ...settings });
  };
  addEventListener('keydown', onKey);
  startup.own(onKey, (callback) => removeEventListener('keydown', callback));
  reflect();
  for (const el of [guidesSelect, windInput, shakeButton, nodButton, resetButton, pauseButton]) el.disabled = false;

  // ---- the loop ----
  let window_ = { start: performance.now(), frames: 0, steps: 0 };
  let rate = { frameMs: 0, speed: 0 };
  let drawFrames = 0, drawResolving = false;
  let shownText = '';
  let previous: number | null = null;
  request(settings);
  await startup.animate(renderer, (now) => {
    const dt = previous === null || !Number.isFinite(now) ? 0 : Math.min((now - previous) / 1000, 0.1);
    previous = Number.isFinite(now) ? now : null;
    const run = holder.run;
    if (run && !rebuilding && run.error) {
      const reason = message(run.error);
      teardown(holder);
      status.textContent = `Stopped the run: ${reason}\nPick a setting or Reset (R) to build again.`;
    }
    if (holder.run && !rebuilding) {
      const r = holder.run;
      if (!paused) {
        const due = pacer.frame(dt);
        for (let s = 0; s < due; s++) {
          pose = motion.advance(DT);
          steps++;
          const t0 = performance.now();
          r.step(pose, gravityWith(windAt(steps * DT, settings.wind)));
          costs.encode += performance.now() - t0;
          costs.encodes++;
        }
        if (due > 0) {
          window_.steps += due;
          push.set(pose);
          bust.update(pose);
          pacer.submitted();
          const gen = generation;
          r.queue.onSubmittedWorkDone().then(() => { if (gen === generation) pacer.landed(); }, () => undefined);
        }
      }
      window_.frames++;
      const elapsed = now - window_.start;
      if (elapsed >= 500) {
        rate = { frameMs: elapsed / window_.frames, speed: (window_.steps * DT * 1000) / elapsed };
        window_ = { start: now, frames: 0, steps: 0 };
        const gen = generation;
        r.timeSteps((ms) => { if (gen === generation) costs.physicsMs = ms; });
        if (costs.encodes) costs.encodeMs = costs.encode / costs.encodes;
        costs.encode = costs.encodes = 0;
      }
      const preset = STYLES[settings.style];
      const physics = !r.timestamped ? 'physics GPU – (no timestamp-query)' : `physics ${costs.physicsMs === null ? '–' : costs.physicsMs.toFixed(2)} ms GPU a step`;
      const draw = !drawTimed ? 'drawing GPU – (no timestamp-query)' : `drawing ${costs.drawMs === null ? '–' : costs.drawMs.toFixed(2)} ms GPU a frame`;
      const text = [
        `${paused ? 'Paused' : grab ? 'Dragging' : motion.playing ? (motion.playing === 'shake' ? 'Shaking' : 'Nodding') : 'Running'} · ${METHOD_LABEL[settings.method]} · ${holder.note}`,
        `${fmt(r.guides)} guides × ${preset.verts} vertices (${preset.length.toFixed(2)} m) · ${fmt(DRAWN_STRANDS)} hairs drawn`,
        `${physics} (CPU ${costs.encodeMs === null ? '–' : costs.encodeMs.toFixed(2)} ms) · ${draw}`,
        `frame ${rate.frameMs.toFixed(1)} ms · ×${rate.speed.toFixed(2)} real time${settings.wind > 0 ? ` · wind ${Math.round(settings.wind * 100)}%` : ''}`,
      ].join('\n');
      if (text !== shownText) status.textContent = shownText = text;
    }
    controls!.update();
    if (holder.look) {
      // The light's hair depth and head maps first, round the bust as it stands
      lookShared.rig.render(renderer, scene, new THREE.Vector3(pose.offset[0], 1.38 + pose.offset[1], pose.offset[2]), 0.5);
    }
    renderer.render(scene, camera);
    if (drawTimed && holder.look) {
      // Every frame's render passes since the last reading, averaged
      drawFrames++;
      if (!drawResolving) {
        const frames = drawFrames, gen = generation;
        drawFrames = 0;
        drawResolving = true;
        renderer.resolveTimestampsAsync(THREE.TimestampQuery.RENDER).then((ms) => { drawResolving = false; if (gen === generation && typeof ms === 'number' && frames > 0) costs.drawMs = ms / frames; }, () => { drawResolving = false; });
      }
    }
  });

  const resize = () => {
    if (startup.stopped) return;
    camera.aspect = innerWidth / innerHeight;
    camera.updateProjectionMatrix();
    renderer.setSize(innerWidth, innerHeight);
  };
  addEventListener('resize', resize);
  startup.own(resize, (callback) => removeEventListener('resize', callback));
} catch (error) {
  await startup.fail(error);
}
