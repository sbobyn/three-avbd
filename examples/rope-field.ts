// Rope field (STE-3657): thousands of hanging ropes, a bar sweeping through them and balls thrown through
// them, on the public World API as it is: particles, strain-limited distance constraints, a fixed capsule
// moved by moveTo and dynamic spheres. The scene is rope-field-scene.ts; this file draws it and handles the
// controls. Every rope is drawn as a ribbon turned to the camera, all of them one mesh whose vertices read
// their particle's position (and its two neighbours', for the rope's direction) from the solver's body
// buffer in the vertex shader (three-avbd/advanced's body layout): nothing is read back to draw. The bar
// and the balls are two BodyMeshes. The count control rebuilds the World (the old one and its meshes are
// destroyed first). The damping slider sets the ropes' velocity damping rate live (ParticleSet.damping); the
// thick-ropes switch rebuilds with spheres that touch along each rope and collide with each other
// (World.setSelfCollision), the only build in which ropes stop passing through one another
// (tests-gpu/rope-field-contact.gpu.test.ts). Not yet checked in a browser: its scene runs headless in
// tests-gpu/rope-field.gpu.test.ts, and the ribbon's shader has never been compiled by a browser.

import { attribute, cameraPosition, cross, normalize, storage, transformNormalToView, uint, varying } from 'three/tsl';
import * as THREE from 'three/webgpu';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
import { BodyMesh, recommendedLimits, World } from '../src/lib/index.ts';
import { B_POS, BODY_FLOATS } from '../src/lib/advanced.ts';
import { BALL, BAR, buildRopeField, COUNTS, countAt, DAMPING, FIELD, GROUND_BEYOND, particleAt, positionOf, PRESETS, ROPE, ROPE_PARTICLES, type RopeField, SLIDER_STEPS, THICK, worldOptions } from './rope-field-scene.ts';
import { releaseRenderer, requireWebGpu, startExample } from './startup.ts';

const status = document.getElementById('status')!;
const caption = document.getElementById('caption')!;
const slider = document.getElementById('count') as HTMLInputElement;
const countText = document.getElementById('countText') as HTMLOutputElement;
const presetBox = document.getElementById('presets')!;
const sweepBox = document.getElementById('sweep') as HTMLInputElement;
const dampingSlider = document.getElementById('damping') as HTMLInputElement;
const dampingText = document.getElementById('dampingText') as HTMLOutputElement;
const thickBox = document.getElementById('thick') as HTMLInputElement;
const throwButton = document.getElementById('throw') as HTMLButtonElement;
const startup = startExample(status);

/** Most steps one frame runs (two make a 60 Hz frame): slower frames run the ropes in slow motion. */
const MAX_STEPS = 2;
/** A thin rope's ribbon is drawn this many rope radii wide, so it stays visible from across the field; a thick rope's is its own width. */
const RIBBON_WIDTH = 1.6;
const COLORS: readonly number[] = [0xd9c9a3, 0xc9b182, 0xe6dcc0, 0xbfa26b];
const fmt = (n: number) => n.toLocaleString('en-US');

/**
 * Every rope as one mesh of ribbons: two vertices a particle, each holding its particle's slot in the body
 * buffer, the slots before and after it along the rope (itself at an end) and which edge it is. The vertex
 * shader places it half a width to that side, across the rope's direction as the camera sees it, and tilts
 * its normal the same way, so a flat ribbon is lit like a round rope.
 */
function ribbons(world: World, field: RopeField, material: THREE.MeshStandardNodeMaterial): THREE.Mesh {
  const ropes = field.counts.ropes;
  const n = 2 * ropes * ROPE_PARTICLES;
  const slots = new Float32Array(3 * n); // own, before, after: exact as f32 below 2^24
  const sides = new Float32Array(n);
  const colors = new Float32Array(3 * n);
  const index = new Uint32Array(6 * ropes * ROPE.segments);
  const color = new THREE.Color();
  const top = field.set.slot(field.set.count - 1);
  if (!(top < 2 ** 24)) throw new RangeError(`rope field: slot ${top} does not fit a vertex attribute exactly`);
  let t = 0;
  for (let k = 0; k < ropes; k++) {
    color.setHex(COLORS[k % COLORS.length]);
    for (let i = 0; i < ROPE_PARTICLES; i++) {
      const at = (j: number) => field.set.slot(particleAt(k, Math.min(Math.max(j, 0), ROPE.segments)));
      for (let s = 0; s < 2; s++) {
        const v = 2 * particleAt(k, i) + s;
        slots.set([at(i), at(i - 1), at(i + 1)], 3 * v);
        sides[v] = s === 0 ? -1 : 1;
        color.toArray(colors, 3 * v);
      }
      if (i < ROPE.segments) {
        const a = 2 * particleAt(k, i);
        index.set([a, a + 1, a + 2, a + 1, a + 3, a + 2], t);
        t += 6;
      }
    }
  }
  const geometry = new THREE.BufferGeometry();
  geometry.setAttribute('position', new THREE.Float32BufferAttribute(new Float32Array(3 * n), 3));
  geometry.setAttribute('ropeSlots', new THREE.Float32BufferAttribute(slots, 3));
  geometry.setAttribute('ropeSide', new THREE.Float32BufferAttribute(sides, 1));
  geometry.setAttribute('ropeColor', new THREE.Float32BufferAttribute(colors, 3));
  geometry.setIndex(new THREE.BufferAttribute(index, 1));
  const perBody = BODY_FLOATS / 4;
  const bodies = storage(world.bodyAttribute!, 'vec4', world.solver.bodyCapacity * perBody).toReadOnly();
  const at = (slot: THREE.Node<'float'>) => bodies.element(uint(slot).mul(perBody).add(B_POS / 4)).xyz;
  const s = attribute('ropeSlots', 'vec3');
  const side = attribute('ropeSide', 'float');
  const own = at(s.x);
  const toCamera = normalize(cameraPosition.sub(own));
  // Across the rope as seen: a rope pointing straight at the camera has no such direction and draws thin
  const across = normalize(cross(at(s.z).sub(at(s.y)), toCamera));
  // The set's radius: the thin ropes' or the thick ones'
  material.positionNode = own.add(across.mul(side.mul((field.set.radius === ROPE.radius ? RIBBON_WIDTH : 1) * field.set.radius)));
  material.normalNode = transformNormalToView(normalize(varying(toCamera.add(across.mul(side.mul(0.9))))));
  material.colorNode = attribute('ropeColor', 'vec3');
  material.side = THREE.DoubleSide;
  const mesh = new THREE.Mesh(geometry, material);
  mesh.frustumCulled = false;
  return mesh;
}

/** One count's world, its meshes and what the status line measures about it. */
interface Run {
  world: World;
  field: RopeField;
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
  const fog = new THREE.Fog(0x14171c, 30, 90);
  scene.fog = fog;
  const camera = new THREE.PerspectiveCamera(45, innerWidth / innerHeight, 0.05, 400);
  const controls = startup.own(new OrbitControls(camera, renderer.domElement), c => c.dispose());
  controls.maxPolarAngle = Math.PI * 0.49;
  // Cheap lighting for old GPUs: a hemisphere and one directional light, no shadow map
  scene.add(new THREE.HemisphereLight(0xe8eeff, 0x3a3228, 1.5));
  const sun = new THREE.DirectionalLight(0xffffff, 2.2);
  sun.position.set(-0.4, 1, 0.6);
  scene.add(sun);

  const planeGeometry = startup.own(new THREE.PlaneGeometry(1, 1).rotateX(-Math.PI / 2), g => g.dispose());

  /** The one world on show (null while rebuilding); released before the renderer at shutdown. */
  const holder = startup.own({ run: null as Run | null }, h => { if (h.run) teardown(h.run); h.run = null; });
  let sweeping = true;
  /** The ropes' damping rate (1/s): live on the set, and what the next build starts with. */
  let damping: number = DAMPING.start;
  /** Thick ropes that collide with each other (THICK), from the next build. */
  let thick = false;
  let wantedCount: number = COUNTS.start;

  function teardown(run: Run) {
    for (const mesh of run.meshes) {
      scene.remove(mesh);
      // The planes' geometry is shared between runs; the ribbons' and the BodyMesh's are their own
      if (mesh.geometry !== planeGeometry) mesh.geometry.dispose();
    }
    run.world.destroy();
    for (const material of run.materials) material.dispose();
  }

  async function build(count: number) {
    if (holder.run) teardown(holder.run);
    holder.run = null;
    const world = await World.create({ renderer, ...worldOptions(count) });
    if (startup.stopped) { world.destroy(); return; }
    world.maxSubsteps = MAX_STEPS;
    const field = buildRopeField(world, count, { damping, ...(thick ? THICK : {}) });
    field.sweeping = sweeping;
    const ropeMaterial = new THREE.MeshStandardNodeMaterial({ roughness: 0.9 });
    const materials: THREE.Material[] = [
      ropeMaterial,
      new THREE.MeshStandardNodeMaterial({ color: 0x8fa3b8, roughness: 0.5, metalness: 0.3 }),
      new THREE.MeshStandardNodeMaterial({ color: 0x2a2f36, roughness: 1 }),
      new THREE.MeshStandardNodeMaterial({ color: 0x3a4048, roughness: 0.8 }),
      new THREE.MeshStandardNodeMaterial({ color: 0xc8553d, roughness: 0.6 }),
    ];
    // The bar and the balls, as they come and go (the ground is a plane here)
    const bar = new BodyMesh(world, { bodies: 'capsule', material: materials[1] as THREE.NodeMaterial });
    const balls = new BodyMesh(world, { bodies: 'sphere', material: materials[4] as THREE.NodeMaterial });
    const [hx, hz] = field.layout.half;
    const ground = new THREE.Mesh(planeGeometry, materials[2]);
    // As long as the scene's ground along the bar's path (a ball rolls on it until it is removed)
    ground.scale.set(2 * (hx + BAR.clear + BAR.radius + GROUND_BEYOND), 1, 2 * hz + 20);
    // What the ropes hang from: drawn only (their top particles are pinned)
    const ceiling = new THREE.Mesh(planeGeometry, materials[3]);
    ceiling.scale.set(2 * hx + 2 * FIELD.spacing, 1, 2 * hz + 2 * FIELD.spacing);
    ceiling.position.y = FIELD.top + 0.01;
    ceiling.rotation.x = Math.PI;
    const meshes: THREE.Mesh[] = [ground, ceiling, bar, balls, ribbons(world, field, ropeMaterial)];
    scene.add(...meshes);

    // Frame the field, keeping the direction the visitor has orbited to
    const distance = Math.max(4, 2.2 * Math.max(hx, hz) + 3.5);
    const target = new THREE.Vector3(0, BAR.height, 0);
    const offset = camera.position.lengthSq() === 0 ? new THREE.Vector3(0.75, 0.25, 0.6) : camera.position.clone().sub(controls.target);
    camera.position.copy(target).addScaledVector(offset.normalize(), distance);
    controls.target.copy(target);
    camera.far = distance * 8;
    camera.updateProjectionMatrix();
    fog.near = distance * 1.5;
    fog.far = distance * 5;

    holder.run = { world, field, meshes, materials,
      window: { start: performance.now(), frames: 0, steps: 0, cpu: 0 }, shown: { frameMs: 0, stepsPerSecond: 0, speed: 0, cpuMs: 0 } };
    caption.textContent = 'The first step builds its shaders and buffers and can take a second. The public World API has no GPU step timer, so the step cost is shown as steps per second and simulation speed (steps × dt ÷ time); update() CPU is encoding and submitting only. Thin ropes pass through each other (their particles are too far apart along the rope to stop it); thick ropes collide. Neither has bending stiffness or twist.';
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
    wanted = wantedCount = count;
    if (!rebuilding) startup.guard(drain());
  };

  // Controls: a log slider and presets for the count, the bar's sweep, and a throw
  slider.max = String(SLIDER_STEPS);
  const presetButtons = PRESETS.map((count) => {
    const button = document.createElement('button');
    button.type = 'button';
    button.textContent = fmt(count);
    button.setAttribute('aria-pressed', 'false');
    button.addEventListener('click', () => choose(count));
    presetBox.append(button);
    return { count, button };
  });
  const show = (count: number) => {
    countText.value = `${fmt(count)} (${fmt(count * ROPE.segments)} segments)`;
    for (const p of presetButtons) p.button.setAttribute('aria-pressed', String(p.count === count));
  };
  const choose = (count: number) => {
    slider.value = String(positionOf(count));
    show(count);
    request(count);
  };
  slider.addEventListener('input', () => show(countAt(Number(slider.value))));
  slider.addEventListener('change', () => { request(countAt(Number(slider.value))); slider.blur(); });
  dampingSlider.min = String(DAMPING.min);
  dampingSlider.max = String(DAMPING.max);
  dampingSlider.step = '0.05';
  dampingSlider.value = String(damping);
  const showDamping = () => { dampingText.value = damping === 0 ? 'none' : `${damping.toFixed(2)} /s`; };
  showDamping();
  // Live: the set takes the rate from the next step, with no rebuild
  dampingSlider.addEventListener('input', () => {
    damping = Number(dampingSlider.value);
    showDamping();
    if (holder.run) holder.run.field.set.damping = damping;
  });
  thickBox.checked = thick;
  thickBox.addEventListener('change', () => {
    thick = thickBox.checked;
    request(wantedCount);
  });
  sweepBox.checked = sweeping;
  sweepBox.addEventListener('change', () => {
    sweeping = sweepBox.checked;
    if (holder.run) holder.run.field.sweeping = sweeping;
  });
  const throwBall = () => { holder.run?.field.throwBall(); };
  throwButton.addEventListener('click', throwBall);
  const onKey = (event: KeyboardEvent) => {
    if (event.code !== 'Space' || event.repeat || event.target instanceof HTMLInputElement || event.target instanceof HTMLButtonElement) return;
    event.preventDefault();
    throwBall();
  };
  addEventListener('keydown', onKey);
  startup.own(onKey, callback => removeEventListener('keydown', callback));
  slider.disabled = sweepBox.disabled = throwButton.disabled = dampingSlider.disabled = thickBox.disabled = false;
  choose(COUNTS.start);

  const lines = (run: Run): string => {
    const { field, world, shown } = run;
    const { ropes, segments, particles } = field.counts;
    return [
      `Ropes:        ${fmt(ropes)} (${fmt(segments)} segments, ${fmt(particles)} particles)${field.set.radius === ROPE.radius ? '' : ', thick, colliding with each other'}`,
      `Bodies:       the bar${field.sweeping ? '' : ' (stopped)'} and ${field.balls.length} of ${BALL.keep} balls`,
      `Frame time:   ${shown.frameMs.toFixed(1)} ms (${(shown.frameMs > 0 ? 1000 / shown.frameMs : 0).toFixed(0)} fps), drawing included`,
      `Steps/s:      ${shown.stepsPerSecond.toFixed(0)} of ${(1 / world.dt).toFixed(0)}: simulation at ×${shown.speed.toFixed(2)} real time`,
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
      const before = run.world.stepCount;
      const t = performance.now();
      // The bar moves by the time this frame's steps will cover (moveTo spreads the move over them)
      run.field.advance(Math.min(MAX_STEPS, Math.floor(dt / run.world.dt + 0.5)) * run.world.dt);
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
  Object.assign(window, { ropeField: holder });
} catch (error) {
  await startup.fail(error);
}
