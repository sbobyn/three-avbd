// Jelly pour (STE-3658 / STE-3785). Moulds follow cubical tet lattices at every batch size.
// Larger pours use fewer facets and a simpler glaze.
// Views (the buttons, or `?debug=particles|tets|strain`): the jelly; the particles (ParticleMesh); every tet's edges
// (lines between the particles, read at their slots in the vertex shader); and the surface coloured by volume
// change, J − 1 of one tet at each surface particle (its current volume over its rest volume, computed in the vertex
// shader from the four particles' positions: no readback). Blue is compressed, red expanded.
// Parameters: the sliders of jelly-pour-params.ts, each mirrored in the URL. E, ν, β and friction are live
// (TetElements.setMaterial and ParticleSet.friction on every cube poured, once a frame at most; the first β above
// 0 compiles the World's damping variant, a pause of a shader compile), as are solver iterations, opacity and the
// colour range. Density, particle radius and contact margin are fixed at creation and apply on Pour again, which
// rebuilds the World. At the defaults the scene is given no option at all.
// A live material change is one buffer write a cube for its tets and one small compute pass a cube for its
// friction: about 1,000 queue calls for 512 cubes each frame a slider moves, measured headless at 38 to 108 ms an
// application on an M4 Max under load (tests-gpu/tet-setters-writes.gpu.test.ts), so a drag at 512 cubes may still
// drop frames; not measured in a browser.
// A wave is placed after a readback of where the cubes are; picking reads once per press.
//
import { attribute, clamp, color, cross, dot, float, length, max, mix, normalize, positionLocal, smoothstep, storage, uint, uniform, uv, varying } from 'three/tsl';
import * as THREE from 'three/webgpu';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
import { jellyDrag } from './jelly-pick.ts';
import { addHelp, settings, views } from './jelly-controls.ts';
import { type Target, BodyMesh, ParticleMesh, recommendedLimits, TET_ATTRIBUTES, TetMesh, World } from 'three-avbd';
import { B_POS, BODY_FLOATS } from 'three-avbd/advanced';
import { batchDefaults, facesHold, FLAVOURS, formatParam, PARAMS, type ParamKey, type ParamSpec, type ParamValues, paramValue, parseParams, parseView, pendingParams, sceneOptions, tetEdges, vertexTets, type View, VIEWS, writeParams, writeView } from './jelly-pour-params.ts';
import { advanceTray, COUNTS, JellyPour, LATTICE, PARTICLES_PER_CUBE, POUR, START, TRAY, TRAY_PULSE, readWave, worldOptions } from './jelly-pour-scene.ts';
import { usesDenseMoulds } from './jelly-mould.ts';
import { mouldGeometry, mouldMaterial, trayStage } from './jelly-surface.ts';
import { releaseRenderer, requireWebGpu, startExample } from './startup.ts';

type Vec3 = THREE.Node<'vec3'>;
type Cube = JellyPour['cubes'][number];
type Drawn = THREE.Mesh | THREE.LineSegments;

const status = document.getElementById('status')!;
const presetBox = document.getElementById('presets')!;
const viewBox = document.getElementById('views')!;
const paramBox = document.getElementById('params')!;
const pourButton = document.getElementById('pour') as HTMLButtonElement;
const shakeButton = document.getElementById('jiggle') as HTMLButtonElement;

const resetButton = document.getElementById('reset') as HTMLButtonElement;
const startup = startExample(status);

/** Most simulation time a frame runs (four tray steps or two pour steps): slower frames run the pour in slow motion. */
const MAX_FRAME = 1 / 60;
const fmt = (n: number) => n.toLocaleString('en-US');
const query = new URLSearchParams(location.search);
const presets = [TRAY, ...COUNTS];

const requested = (() => {
  if (!query.has('cubes')) return TRAY;
  const n = Number(query.get('cubes'));
  return presets.includes(n) ? n : START;
})();
/** The controls' values, from the URL (`?damping=` in ms as before) and then the sliders. */
const values: ParamValues = parseParams(query, requested);
/** What is drawn: `?debug=particles` (as before), `tets` or `strain`, then the buttons. */
let view: View = parseView(query);
/** `?shadows=0` leaves the shadow map out (read once, at load). */
const shadows = query.get('shadows') !== '0';

const EDGES = tetEdges(LATTICE.tets);
const VERTEX_TETS = vertexTets(LATTICE.positions, LATTICE.tets);

interface Wave {
  /** The index of its first cube among all poured. */
  first: number;
  cubes: Cube[];
  /** What draws it in each view, made when the view is first shown. */
  drawn: Partial<Record<Exclude<View, 'particles'>, Drawn>>;
}

interface Run {
  world: World;
  pour: JellyPour;
  /** The controls' values the World and its cubes were made with. */
  built: ParamValues;
  compact: boolean;
  hand: Target;
  releaseAt: number | null;
  gravity: [number, number, number];
  /** The box, and everything else drawn (each owns its geometry and material). */
  meshes: Drawn[];
  waves: Wave[];
  particles: ParticleMesh | null;
  /** Step count at the last wave, and whether a readback for the next is in flight. */
  lastWave: number;
  reading: boolean;
  window: { start: number; frames: number; steps: number };
  shown: { frameMs: number; stepsPerSecond: number; speed: number };
}

/**
 * What the jelly reflects and is lit by (scene.environment, never drawn), made in code as src/app3d/look.ts makes
 * its own (y up here): a warm floor below, a pale sky above and three bright panels up high for the highlights,
 * prefiltered once (PMREM).
 */
function jellyEnvironment(renderer: THREE.WebGPURenderer): THREE.RenderTarget {
  const env = new THREE.Scene();
  const dome = new THREE.MeshBasicNodeMaterial({ side: THREE.BackSide });
  const y = normalize(positionLocal).y;
  const sky = mix(color(0xf4efe6), color(0xbcd0e6), smoothstep(0.02, 0.7, y));
  dome.colorNode = mix(color(0x8c8073), sky, smoothstep(-0.12, 0.02, y)) as unknown as THREE.Node<'color'>;
  env.add(new THREE.Mesh(new THREE.SphereGeometry(10, 48, 24), dome));
  for (const [azimuth, elevation, width, height, strength] of [
    [0.6, 0.9, 6, 4, 3.2],
    [2.6, 0.7, 5, 3, 2],
    [4.4, 0.35, 8, 2, 1.4],
  ]) {
    const panel = new THREE.Mesh(new THREE.PlaneGeometry(width, height), new THREE.MeshBasicNodeMaterial({ side: THREE.DoubleSide }));
    const edge = smoothstep(.19, .5, length(uv().sub(.5)));
    panel.material.colorNode = mix(color(0xfff8ef).mul(strength), sky, edge) as unknown as THREE.Node<'color'>;
    panel.position.set(8 * Math.cos(elevation) * Math.cos(azimuth), 8 * Math.sin(elevation), 8 * Math.cos(elevation) * Math.sin(azimuth));
    panel.lookAt(0, 0, 0);
    env.add(panel);
  }
  const generator = new THREE.PMREMGenerator(renderer);
  try {
    return generator.fromScene(env, .045);
  } finally {
    generator.dispose();
    env.traverse((o) => {
      if (o instanceof THREE.Mesh) {
        o.geometry.dispose();
        (o.material as THREE.Material).dispose();
      }
    });
  }
}

try {
  requireWebGpu();
  const renderer = startup.own(new THREE.WebGPURenderer({ antialias: true, requiredLimits: await recommendedLimits() }), releaseRenderer);
  await renderer.init();
  if (!('isWebGPUBackend' in renderer.backend && renderer.backend.isWebGPUBackend)) throw new Error('WebGPU required');
  renderer.setPixelRatio(Math.min(devicePixelRatio, 2));
  renderer.setSize(innerWidth, innerHeight);
  renderer.shadowMap.enabled = shadows;
  document.body.append(renderer.domElement);

  const scene = new THREE.Scene();
  scene.background = new THREE.Color(0xe9e4da);
  scene.environment = startup.own(jellyEnvironment(renderer), t => t.dispose()).texture;
  scene.environmentIntensity = 0.7;
  const camera = new THREE.PerspectiveCamera(45, innerWidth / innerHeight, 0.05, 50);
  camera.position.set(1.8, 1.6, 2.2);
  const controls = startup.own(new OrbitControls(camera, renderer.domElement), c => c.dispose());
  controls.target.set(0, 0.3, 0);
  controls.maxPolarAngle = Math.PI * 0.49;
  // Centre the tray in the visible area beside (or below) the control panel.
  function frameTray(tray: boolean) {
    // Longer lens, same rest framing. A short fall toward the plate should
    // not look like a uniform shrink as the sweets recede from the camera.
    camera.fov = tray ? 24 : 45;
    camera.clearViewOffset();
    const width = Math.max(1, innerWidth), height = Math.max(1, innerHeight);
    const panel = document.querySelector('aside')!.getBoundingClientRect();
    const left = width > 780 ? panel.right : 0;
    const top = left ? 0 : panel.bottom;
    camera.setViewOffset(width, height, -left/2, -top/2, width, height);
    if (!tray) {
      const distance = Math.hypot(1.8, 1.3, 2.2) * Math.max(1, height / Math.max(1, Math.min(width-left,height-top)));
      camera.position.sub(controls.target).setLength(distance).add(controls.target);
      return;
    }
    const distance = .68 * Math.tan(Math.PI / 8) / Math.tan(camera.fov * Math.PI / 360) * Math.max(1, height / Math.max(1, Math.min(width-left, height-top)));
    camera.position.sub(controls.target).setLength(distance).add(controls.target);
  }
  // A hemisphere and one directional light with one shadow map (the environment adds the reflections)
  const fill = new THREE.HemisphereLight(0xfffaf0, 0x7a6a58, .9);
  scene.add(fill);
  const sun = new THREE.DirectionalLight(0xffffff, 2.2);
  sun.position.set(2, 4, 1.6);
  sun.castShadow = shadows;
  sun.shadow.mapSize.set(2048, 2048);
  scene.add(sun, sun.target);

  /** Live drawing controls, shared by every material. */
  const opacity = uniform(values.opacity);
  const strainRange = uniform(values.strain / 100);

  /** A particle's position, read at its slot in the World's body buffer (as TetMesh and the cape crowd's capes do). */
  const particleAt = (world: World) => {
    const perBody = BODY_FLOATS / 4;
    const bodies = storage(world.bodyAttribute!, 'vec4', world.solver.bodyCapacity * perBody).toReadOnly();
    return (slot: THREE.Node<'float'>) => bodies.element(uint(slot).mul(perBody).add(B_POS / 4)).xyz as unknown as Vec3;
  };

  /** A cube's colour (linear): one of the flavours, a little lighter or darker from cube to cube. */
  const cubeColour = (index: number) => {
    const h = Math.imul(index + 1, 2654435761) >>> 0;
    return new THREE.Color(FLAVOURS[h % FLAVOURS.length]).multiplyScalar(0.85 + 0.25 * ((h >>> 8) % 256) / 255);
  };

  /** The surface coloured by volume change: J − 1 of one tet at each surface particle, over the range, blue to red. */
  function strainMaterial(world: World): THREE.MeshStandardNodeMaterial {
    const material = new THREE.MeshStandardNodeMaterial({ roughness: 0.9, metalness: 0 });
    const at = particleAt(world);
    const tet = attribute('jellyTet', 'vec4');
    const own = at(attribute(TET_ATTRIBUTES.slot, 'float'));
    const volume = dot(at(tet.x).sub(own), cross(at(tet.y).sub(own), at(tet.z).sub(own))).mul(tet.w);
    const t = clamp(varying(volume).sub(1).div(strainRange), -1, 1);
    const expanded = mix(color(0xd8d8d8), color(0xd62728), max(t, float(0)));
    material.colorNode = mix(expanded, color(0x1f5fd0), max(t.negate(), float(0))) as unknown as THREE.Node<'color'>;
    return material;
  }

  /** One TetMesh per wave, with a tet at each vertex for the volume inspector. */
  function surface(run: Run, wave: Wave, material: THREE.NodeMaterial): TetMesh {
    const mesh = new TetMesh(run.world, wave.cubes.map((c) => c.tets), { material, offset: run.pour.radius });
    const slots = mesh.geometry.getAttribute(TET_ATTRIBUTES.slot).array;
    // A cube's particles are at consecutive slots
    const firsts = wave.cubes.map((c) => c.set.slot(0));

    const tets = new Float32Array(4 * slots.length);
    for (let v = 0; v < slots.length; v++) {
      const k = firsts.findIndex((first) => slots[v] >= first && slots[v] < first + PARTICLES_PER_CUBE);
      if (k < 0) throw new Error(`jelly pour: slot ${slots[v]} is none of the wave's cubes'`);
      const p = slots[v] - firsts[k];

      for (let c = 0; c < 3; c++) tets[4 * v + c] = firsts[k] + VERTEX_TETS.others[3 * p + c];
      tets[4 * v + 3] = VERTEX_TETS.inverse[p];
    }

    mesh.geometry.setAttribute('jellyTet', new THREE.Float32BufferAttribute(tets, 4));
    return mesh;
  }

  function sweets(run: Run, wave: Wave) {
    const geometry = mouldGeometry(wave.cubes.map(c => c.set.slot(0)), wave.first, run.pour.radius, run.pour.count === TRAY, run.compact);
    let mesh;
    try {
      mesh = new THREE.Mesh(geometry, mouldMaterial(particleAt(run.world), opacity, run.compact));
    } catch (error) {
      geometry.dispose();
      throw error;
    }
    mesh.frustumCulled = false;
    mesh.onBeforeRender = () => {
      run.world.flushCommands();
      if (wave.cubes.some(c => !c.tets.holding)) geometry.setDrawRange(0, 0);
    };
    return mesh;
  }

  /** A wave's tets as lines: every edge of every tet once, each end a particle read at its slot. */
  function edges(run: Run, wave: Wave): THREE.LineSegments {
    const n = PARTICLES_PER_CUBE;
    const slots = new Float32Array(wave.cubes.length * n);
    const colours = new Float32Array(3 * slots.length);
    const index = new Uint32Array(wave.cubes.length * EDGES.length);
    wave.cubes.forEach((cube, k) => {
      const colour = cubeColour(wave.first + k).multiplyScalar(0.55);
      for (let i = 0; i < n; i++) {
        slots[k * n + i] = cube.set.slot(i);
        colour.toArray(colours, 3 * (k * n + i));
      }
      for (let e = 0; e < EDGES.length; e++) index[k * EDGES.length + e] = k * n + EDGES[e];
    });
    const geometry = new THREE.BufferGeometry();
    // Placed in the vertex shader; the attribute only gives the vertex count
    geometry.setAttribute('position', new THREE.Float32BufferAttribute(new Float32Array(3 * slots.length), 3));
    geometry.setAttribute('jellySlot', new THREE.Float32BufferAttribute(slots, 1));
    geometry.setAttribute('jellyColor', new THREE.Float32BufferAttribute(colours, 3));
    geometry.setIndex(new THREE.BufferAttribute(index, 1));
    const material = new THREE.LineBasicNodeMaterial();
    material.positionNode = particleAt(run.world)(attribute('jellySlot', 'float'));
    material.colorNode = attribute('jellyColor', 'vec3') as unknown as THREE.Node<'color'>;
    const lines = new THREE.LineSegments(geometry, material);
    lines.frustumCulled = false;
    // Particles added since the last step are uploaded before they are drawn (as TetMesh does)
    lines.onBeforeRender = () => run.world.flushCommands();
    return lines;
  }

  /** Make what the view needs that is not made yet, and show it alone (the box is always drawn). */
  function show(run: Run) {
    if (view === 'particles') {
      if (!run.particles) {
        run.particles = new ParticleMesh(run.world, { material: new THREE.MeshStandardNodeMaterial({ color: 0x6fbf73, roughness: 0.35 }) });
        run.particles.castShadow = run.particles.receiveShadow = shadows;
        run.meshes.push(run.particles);
        scene.add(run.particles);
      }
    } else {
      run.waves.forEach((wave, w) => {
        if (wave.drawn[view as keyof Wave['drawn']]) return;
        const drawn = view === 'tets' ? edges(run, wave)
          : view === 'surface' ? sweets(run, wave)
          : surface(run, wave, strainMaterial(run.world));
        if (view === 'surface') {
          drawn.castShadow = drawn.receiveShadow = shadows;
          // Lower waves first, so the upper ones blend over them; the box's glass after all of them
          drawn.renderOrder = 1 + w;
        }
        wave.drawn[view as keyof Wave['drawn']] = drawn;
        run.meshes.push(drawn);
        scene.add(drawn);
      });
    }
    if (run.particles) run.particles.visible = view === 'particles';
    for (const wave of run.waves) for (const [name, drawn] of Object.entries(wave.drawn)) drawn.visible = name === view;
  }

  const holder = startup.own({ run: null as Run | null }, h => { if (h.run) teardown(h.run); h.run = null; });

  const drag = startup.own(jellyDrag(renderer.domElement, camera, controls,
    () => rebuilding ? null : holder.run, () => view === 'surface', task => startup.guard(task)), d => d.dispose());

  /** The cubes just poured (the last `count`) as a wave, drawn in the current view. */
  function addWave(run: Run, count: number) {
    if (count === 0) return;
    const first = run.pour.cubes.length - count;
    run.waves.push({ first, cubes: run.pour.cubes.slice(first), drawn: {} });
    show(run);
  }

  function teardown(run: Run) {
    for (const mesh of run.meshes) {
      scene.remove(mesh);
      mesh.geometry.dispose();
    }
    run.world.destroy();
    for (const mesh of run.meshes) (mesh.material as THREE.Material).dispose();
  }

  let trayCamera = false;
  async function build(count: number) {
    drag.release();
    if (holder.run) teardown(holder.run);
    holder.run = null;
    const built = { ...values };
    const options = sceneOptions(built, count);
    const world = await World.create({ renderer, maxTargets: 1, ...worldOptions(count, options.world) });
    if (startup.stopped) { world.destroy(); return; }
    world.maxSubsteps = Math.round(MAX_FRAME / world.dt);
    // The slider may have moved while the World was made
    if (world.iterations !== values.iterations) world.iterations = values.iterations;
    let pour;
    try {
      pour = new JellyPour(world, count, options.jelly);
    } catch (error) {
      world.destroy();
      throw error;
    }
    const hand = world.addTarget({ position: [0,0,0] });
    if (!hand) { world.destroy(); throw new Error('Cannot reserve a jelly drag target'); }
    const run: Run = { hand, world, pour, built, meshes: [], compact: !usesDenseMoulds(count), releaseAt: null, gravity: world.gravity, waves: [], particles: null, lastWave: world.stepCount, reading: false, window: { start: performance.now(), frames: 0, steps: 0 }, shown: { frameMs: 0, stepsPerSecond: 0, speed: 0 } };
    holder.run = run;
    const first = pour.pourWave(0);
    const tray = count === TRAY;
    const meshes = run.meshes;
    if (tray) {
      const stage = trayStage();
      for (const mesh of stage) mesh.receiveShadow = shadows;
      stage[1].castShadow = shadows;
      meshes.push(...stage);
    } else {
      const floor = new BodyMesh(world, { bodies: [pour.walls[0]], material: new THREE.MeshStandardNodeMaterial({ color: 0xd8d0c2, roughness: 0.85 }) });
      floor.receiveShadow = shadows;
      meshes.push(floor);
      const glass = new BodyMesh(world, { bodies: pour.walls.slice(1), material: new THREE.MeshStandardNodeMaterial({ color: 0xb9ada0, roughness: 0.4, transparent: true, opacity: 0.22, depthWrite: false }) });
      glass.renderOrder = 1000;
      meshes.push(glass);
    }
    scene.add(...meshes);
    scene.environmentIntensity = tray ? .40 : .7;
    fill.intensity = tray ? .36 : .9;
    sun.intensity = tray ? 2.75 : 2.2;
    if (tray) sun.position.set(-2.5, 4, 1.2);
    else sun.position.set(2, 4, 1.6);
    sun.shadow.normalBias = tray ? .00065 : 0;
    if (trayCamera !== tray || !camera.view?.enabled) {
      trayCamera = tray;
      controls.target.set(0, tray ? .075 : .30, 0);
      if (tray) camera.position.set(.295, .42, .55);
      else camera.position.set(1.8, 1.6, 2.2);
      frameTray(tray);
      controls.update();
    }
    // The shadow map covers the box and the pile in it
    const reach = tray ? .41 : pour.layout.inner / 2 + .9;
    const s = sun.shadow.camera;
    s.left = s.bottom = -reach;
    s.right = s.top = reach;
    s.near = 0.5;
    s.far = 12;
    s.updateProjectionMatrix();
    addWave(run, first);
  }

  // One rebuild at a time: a request made while one runs replaces the waiting one
  let wanted: number | null = null;
  let current = requested;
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
  const presetButtons = presets.map((count) => {
    const button = document.createElement('button');
    button.type = 'button';
    button.textContent = count === TRAY ? 'Tray · 4' : fmt(count);
    addHelp(button, count === TRAY ? 'Four nearly incompressible sweets on a plate. Try Jiggle or drag one up.'
      : `Pour ${count} sweets in waves into a glass box. ${count > 64 ? 'Lighter glaze and fewer facets. Large pours can run in slow motion.' : 'Full gloss and refraction.'}`);
    button.setAttribute('aria-pressed', 'false');
    button.addEventListener('click', () => request(count));
    presetBox.append(button);
    return { count, button };
  });
  /** The count, every control off its default and the view, in the page's URL (so a setting can be shared). */
  const syncUrl = () => {
    const url = new URL(location.href);
    url.searchParams.set('cubes', String(current));
    url.searchParams.delete('skin');
    writeParams(url.searchParams, values, current);
    writeView(url.searchParams, view);
    history.replaceState(null, '', url);
  };
  const request = (count: number) => {
    // Follow the preset material when switching batches. Preserve a custom ratio.
    if (values.poisson === batchDefaults(current).poisson) values.poisson = batchDefaults(count).poisson;
    current = count;
    for (const slider of sliders) slider.showValue();
    wanted = count;

    shakeButton.hidden = count !== TRAY;
    shakeButton.disabled = count !== TRAY;
    for (const p of presetButtons) p.button.setAttribute('aria-pressed', String(p.count === count));
    syncUrl();
    if (!rebuilding) startup.guard(drain());
  };

  const viewButtons = VIEWS.map((name) => {
    const button = document.createElement('button');
    button.type = 'button';
    button.textContent = { surface:'Jelly', particles:'Particles', tets:'Edges', strain:'Volume' }[name];
    addHelp(button, views[name]);
    button.addEventListener('click', () => setView(name));
    viewBox.append(button);
    return { name, button };
  });
  const setView = (name: View) => {
    drag.release();
    view = name;
    document.getElementById('explain')!.textContent = views[name];
    document.getElementById('viewparams')!.hidden = name !== 'strain';
    document.getElementById('opacity')!.parentElement!.hidden = name !== 'surface';
    for (const v of viewButtons) v.button.setAttribute('aria-pressed', String(v.name === name));
    syncUrl();
    if (holder.run) show(holder.run);
  };

  /** Whether a material slider has moved since the cubes were last given the material (applied once a frame). */
  let materialMoved = false;
  /** The sliders' E, ν, β and friction onto every cube poured and those still to pour. */
  const applyMaterial = (run: Run) => {
    materialMoved = false;
    run.pour.setMaterial({ youngs: values.youngs * 1000, poisson: values.poisson, damping: values.damping / 1000, friction: values.friction });
    Object.assign(run.built, { youngs: values.youngs, poisson: values.poisson, damping: values.damping, friction: values.friction });
  };
  /** A live control's value to what it drives (the others wait for the next pour). */
  const applyLive = (key: ParamKey) => {
    if (key === 'youngs' || key === 'poisson' || key === 'damping' || key === 'friction') materialMoved = true;
    else if (key === 'iterations' && holder.run) holder.run.world.iterations = values.iterations;
    else if (key === 'opacity') opacity.value = values.opacity;
    else if (key === 'strain') strainRange.value = values.strain / 100;
  };
  const unit = (spec: ParamSpec) => (spec.unit ? ` ${spec.unit}` : '');
  // Group by when the change takes effect.
  const sliders = PARAMS.map((spec) => {
    const row = document.createElement('div');
    row.className = 'row param';
    const label = document.createElement('label');
    label.htmlFor = spec.key;
    label.textContent = settings[spec.key][0];
    const output = document.createElement('output');
    output.htmlFor.add(spec.key);
    const input = document.createElement('input');
    input.type = 'range';
    input.id = spec.key;
    input.min = String(spec.min);
    input.max = String(spec.max);
    input.step = String(spec.step);
    const showValue = () => {
      input.value = String(values[spec.key]);
      output.textContent = `${formatParam(spec, values[spec.key])}${unit(spec)}`;
    };
    input.addEventListener('input', () => {
      values[spec.key] = paramValue(spec, input.value);
      output.textContent = `${formatParam(spec, values[spec.key])}${unit(spec)}`;
      applyLive(spec.key);
      syncUrl();
    });
    showValue();
    row.append(label, input, output);
    addHelp(row, settings[spec.key][1] + (spec.apply === 'pour' ? ' Applies on the next pour.' : ' Updates live.'));
    const group = spec.apply === 'pour' ? document.getElementById('next')!
      : spec.key === 'strain' ? document.getElementById('viewparams')! : paramBox;
    group.append(row);
    return { spec, showValue, row };
  });
  resetButton.addEventListener('click', () => {
    Object.assign(values, batchDefaults(current));
    for (const s of sliders) {
      s.showValue();
      applyLive(s.spec.key);
    }
    syncUrl();
  });
  resetButton.disabled = false;
  pourButton.addEventListener('click', () => request(current));
  pourButton.disabled = false;
  addHelp(shakeButton, 'Give the tray a short upward pulse. Wait for the sweets to settle between pulses.');
  addHelp(pourButton, 'Start over with the selected batch and all current settings.');
  addHelp(resetButton, 'Restore the settings for this batch. Pour again to apply any pending changes.');
  document.querySelector('aside')!.addEventListener('scroll', () => { document.getElementById('tooltip')!.hidden = true; });
  shakeButton.addEventListener('click', () => {
    const run = holder.run;
    if (!run || rebuilding || run.pour.count !== TRAY || run.releaseAt !== null) return;
    // An upward pulse for 1/15 s. Bound the cadence with a
    // recovery period so repeated clicks cannot launch the jellies off the tray.
    run.world.gravity = [0, 10, 0];
    run.releaseAt = run.world.stepCount + TRAY_PULSE;
    shakeButton.disabled = true;
  });
  setView(view);
  request(current);

  /** The next wave once POUR.every seconds have passed since the last: read where the cubes are, then place it above them. */
  const nextWave = (run: Run) => {
    if (run.reading || run.pour.remaining === 0 || (run.world.stepCount - run.lastWave) * run.world.dt < POUR.every) return;
    startup.guard(readWave(run, () => holder.run === run, () => {
      addWave(run, run.pour.pourWave(run.pour.top()));
      run.lastWave = run.world.stepCount;
    }));
  };

  const pending = document.getElementById('pending')!;
  let lastPending = '';
  const lines = ({ pour, shown, built }: Run): string => {
    const waiting = pendingParams(built, values);
    const message = waiting.length ? 'Pour again to apply ' + waiting.map(p => settings[p.key as ParamKey][0]).join(', ') + '.'
      : 'These settings apply when you pour again.';
    if (lastPending !== message) {
      pending.textContent = lastPending = message;
      for (const s of sliders) s.row.classList.toggle('pending', waiting.includes(s.spec));
    }
    return `${pour.cubes.length} / ${pour.count} poured · ${shown.stepsPerSecond.toFixed(0)} steps/s · ${shown.speed.toFixed(2)}× speed`
      + (facesHold(values.radius, values.margin) ? '' : ' · Particles may slip through gaps at these contact settings.');
  };

  let shownText = '';
  let previous: number | null = null;
  await startup.animate(renderer, (now) => {
    const real = previous === null || !Number.isFinite(now) ? 0 : (now - previous) / 1000;
    previous = Number.isFinite(now) ? now : null;
    const run = holder.run;
    if (run) {
      if (run.world.error) throw run.world.error;
      if (materialMoved) applyMaterial(run);
      const before = run.world.stepCount;
      const seconds = Math.min(real, MAX_FRAME);
      drag.advance(seconds);
      if (run.releaseAt === null) run.world.update(seconds);
      else {
        advanceTray(run.world, seconds, run.releaseAt, run.gravity);
        if (run.world.stepCount >= run.releaseAt + 140) {
          run.releaseAt = null;
          shakeButton.disabled = false;
        }
      }
      run.window.steps += run.world.stepCount - before;
      run.window.frames++;
      nextWave(run);
      const elapsed = now - run.window.start;
      if (elapsed >= 500 && run.window.frames > 0) {
        const w = run.window;
        run.shown = { frameMs: elapsed / w.frames, stepsPerSecond: (w.steps * 1000) / elapsed, speed: (w.steps * run.world.dt * 1000) / elapsed };
        run.window = { start: now, frames: 0, steps: 0 };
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
    frameTray(trayCamera);
    camera.updateProjectionMatrix();
    renderer.setSize(innerWidth, innerHeight);
  };
  addEventListener('resize', resize);
  startup.own(resize, callback => removeEventListener('resize', callback));
  Object.assign(window, { jellyPour: holder });
} catch (error) {
  await startup.fail(error);
}
