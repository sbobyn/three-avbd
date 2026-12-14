import * as T from 'three/webgpu';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
import { BodyMesh, ClothMesh, TetMesh, DebugColliders, World } from 'three-avbd';
import { addCollider, bodyMeshGeometry, colliderGeometry, cookCollider, cookConvexVolume } from 'three-avbd/cook';
import { releaseRenderer, requireWebGpu, startExample } from './startup.ts';
import { armPose, buildFold, finishStep, foldOptions, releaseStep } from './towel-fold-scene.ts';
import { buildGrip, gripOptions, gripPlayback, gripSteps, padPose, padSize, type GripMode } from './cloth-grip-scene.ts';
import { buildTableGrip, tableGripSteps, tableGripStartHeight, tablePadPose, tablePadSize, tablePosition, tableSize } from './table-grip-scene.ts';
import { armClothOptions, armClothSteps, buildArmCloth } from './arm-cloth-scene.ts';
import { buildFlatCloth, flatClothOptions, flatClothSteps } from './flat-cloth-scene.ts';
import { buildPickPlace, pickPlaceOptions, pickPlaceSteps } from './pick-place-scene.ts';
import { buildReach, reachOptions } from './reach-scene.ts';
import { maxBytes, readProps } from './mesh-import.ts';
import { meshPanel } from './mesh-panel.ts';
import { presetBytes, readPreset, validateTuning, type Part, type Tuning } from './mesh-settings.ts';

const el = (id: string) => document.getElementById(id)!;
const play = el('play') as HTMLButtonElement, reset = el('restart') as HTMLButtonElement;
const file = el('file') as HTMLInputElement, wire = el('wire') as HTMLInputElement;
const status = el('status'), startup = startExample(status);
const mode = new URLSearchParams(location.search).get('mode');
const pickup = mode === 'pickup', reaching = mode === 'reach', placing = mode === 'pick-place';
const flatCloth = mode === 'flat-cloth';
const armCloth = flatCloth ? { build: buildFlatCloth, options: flatClothOptions, steps: flatClothSteps }
  : mode === 'arm-cloth' ? { build: buildArmCloth, options: armClothOptions, steps: armClothSteps } : undefined;
const gripping = mode === 'grip' || pickup || armCloth !== undefined, folding = !placing && !gripping && !reaching && mode !== 'mesh';
const goal = el('goal') as HTMLSelectElement;
const targets = [[.45,.5], [.25,.28], [.5,.22]] as const;
const conditions = el(placing ? 'place-conditions' : 'conditions') as HTMLFieldSetElement;
const trial = () => conditions.querySelector<HTMLInputElement>('input:checked')!.value as GripMode;
const material = (color: number) => new T.MeshStandardNodeMaterial({ color, roughness: .71 });

function robot(group: T.Group, side: -1 | 1) {
  const add = (geometry: T.BufferGeometry, color: number) => {
    const m = new T.Mesh(geometry, material(color));
    group.add(m);
    return m;
  };
  const joint = () => add(new T.SphereGeometry(.065, 24, 16), 0x293241);
  const base = add(new T.CylinderGeometry(.085, .115, .18), 0x293241);
  base.position.set(.86 * side, .09, 0);
  const shoulder = joint(), elbow = joint();
  const link = () => add(new T.CylinderGeometry(.036, .05, .51), 0xf4aa52);
  const upper = link(), lower = link();
  const grip = add(new T.BoxGeometry(.10, .055, .055), 0x293241);
  const up = new T.Vector3(0, 1, 0), end = new T.Vector3(), delta = new T.Vector3();
  function connect(m: T.Mesh, a: T.Vector3, b: T.Vector3) {
    m.position.lerpVectors(a, b, .5);
    m.quaternion.setFromUnitVectors(up, delta.subVectors(b, a).normalize());
  }
  return (step: number) => {
    const pose = armPose(side, step);
    shoulder.position.fromArray(pose.base);
    elbow.position.fromArray(pose.elbow);
    end.fromArray(pose.hand);
    grip.position.copy(end);
    grip.position.y += .026;
    connect(upper, shoulder.position, elbow.position);
    connect(lower, elbow.position, end);
  };
}

try {
  requireWebGpu();
  const adapter = await navigator.gpu.requestAdapter();
  const info = adapter?.info;
  if (!adapter || !info || info.isFallbackAdapter || ![info.vendor, info.architecture, info.device, info.description].some(Boolean) ||
      /swiftshader|llvmpipe|softpipe|software|lavapipe/i.test([info.vendor, info.architecture, info.device, info.description].join(' '))) {
    throw new Error('A recognized hardware WebGPU adapter is required');
  }
  const device = startup.own(await adapter.requestDevice({
    requiredLimits: { maxStorageBuffersPerShaderStage: adapter.limits.maxStorageBuffersPerShaderStage },
  }), d => d.destroy());
  const renderer = startup.own(new T.WebGPURenderer({ antialias: true, device }), releaseRenderer);
  await renderer.init();
  if (!(renderer.backend as { isWebGPUBackend?: boolean }).isWebGPUBackend) throw new Error('Hardware WebGPU required');
  document.body.append(renderer.domElement);
  startup.guard(device.lost.then(loss => {
    if (!startup.stopped) throw new Error('Graphics device lost: ' + loss.message);
  }));
  const scene = new T.Scene();
  scene.background = new T.Color(0x121923);
  const camera = new T.PerspectiveCamera(42, 1, .02, 100);
  const controls = startup.own(new OrbitControls(camera, renderer.domElement), c => c.dispose());
  const resize = () => {
    renderer.setPixelRatio(Math.min(2, devicePixelRatio));
    renderer.setSize(innerWidth, innerHeight);
    camera.aspect = innerWidth / innerHeight;
    if (placing || armCloth) camera.zoom = innerWidth <= 680 ? Math.min(.61, camera.aspect) : Math.min(1, (innerWidth-360)/innerHeight);
    else if (gripping) camera.zoom = innerWidth <= 680 ? .72 : 1;
    camera.updateProjectionMatrix();
    camera.setViewOffset(innerWidth, innerHeight, innerWidth > 850 || ((gripping || placing) && innerWidth > 680) ? -160 : 0, innerWidth <= 680 ? innerHeight * (gripping || placing ? .20 : .16) : 0, innerWidth, innerHeight);
  };
  resize();
  addEventListener('resize', resize);
  startup.own(resize, fn => removeEventListener('resize', fn));
  camera.position.set(1.35, 1.95, 2.65).multiplyScalar(Math.max(1, 1 / camera.aspect));
  controls.target.y = folding ? .23 : .65;
  if (gripping) {
    camera.position.set(.55, .78, .56);
    controls.target.y = .59;
  }
  if (pickup) {
    camera.position.set(.36,.32,.52);
    controls.target.set(.04,.14,0);
  } else if (armCloth) {
    controls.target.set(.36,.25,0);
    camera.position.set(.95,.63,1.2);
  } else if (placing) {
    controls.target.set(.36,.29,0);
    camera.position.set(1.06,.71,.85);
  } else if (reaching) {
    controls.target.set(.3,.32,0);
    camera.position.set(.3,.32,1.1 * Math.max(1,1/camera.aspect));
  }
  controls.update();
  const sun = new T.DirectionalLight(0xffeedc, 2.6);
  sun.position.set(3, 6, 2);
  scene.add(sun, new T.HemisphereLight(0xe9f4ff, 0xb9b0ca, 1.65));
  const start = reaching ? 'Start' : gripping || placing ? 'Run trial' : folding ? 'Fold towel' : 'Drop parts';
  let parts: Part[] = [];
  let active: ReturnType<typeof createRun> | undefined, busy = false, playing = false, previous = 0;
  let reading = false, dirty = false;
  const panel = mode === 'mesh' ? startup.own(meshPanel(() => {
    dirty = true;
    playing = false;
    play.textContent = start;
    status.textContent = 'Reset to inspect edits or drop to replay';
  }), p => p.dispose()) : undefined;
  function createRun(world: World, models: Part[], tuning: Tuning[]) {
    const group = new T.Group();
    let grip: ReturnType<typeof buildGrip | typeof buildTableGrip | typeof buildArmCloth | typeof buildFlatCloth> | undefined;
    let fold: ReturnType<typeof buildFold> | undefined;
    let grid: T.GridHelper | undefined, statics: DebugColliders | undefined;
    const dispose = () => {
      grid?.dispose();
      statics?.dispose();
      scene.remove(group);
      group.traverse(m => { if (m instanceof T.Mesh) { m.geometry.dispose(); m.material.dispose(); } });
      grip?.geometry.dispose();
      fold?.geometry.dispose();
      world.destroy();
    };
    try {
      if (placing) {
        const { arm, beam, fingers, payload, rail, advance } = buildPickPlace(world, trial());
        for (const [body,color] of [
          [arm.base,0x617688], [arm.upper,0xffcc75], [arm.fore,0xe58034], [beam,0x849bad],
          [fingers[0].jaw,0xe18035], [fingers[1].jaw,0xffb451], [payload,0x45c8bf], [rail,0x435564],
        ] as const) {
          group.add(new BodyMesh(world, { bodies: [body], material: material(color) }));
        }
        const marker = new T.Mesh(new T.BoxGeometry(.006,.19,.046), material(0xffcc75));
        marker.position.set(.5,.095,0);
        group.add(marker);
        let owed = 0;
        return { group, dispose, tick(dt: number) {
          if (!dt || reading || world.stepCount >= pickPlaceSteps) return;
          owed += dt;
          // Stop exactly on each measurement, even when a frame spans several steps.
          while (owed >= world.dt) {
            advance();
            owed -= world.dt;
            const step = world.stepCount;
            if (step !== 144 && step !== pickPlaceSteps) continue;
            reading = play.disabled = reset.disabled = conditions.disabled = true;
            startup.guard(world.read().then(() => {
              if (startup.stopped || active?.group !== group) return;
              reading = play.disabled = reset.disabled = conditions.disabled = false;
              const [x,y,z] = payload.position;
              if (step === 144) {
                el('box-lift').textContent = ((y-.23)*100).toFixed(1) + ' cm';
                status.textContent = 'Lowering and opening jaws';
              } else {
                el('travel').textContent = ((.64-x)*100).toFixed(1) + ' cm';
                el('miss').textContent = (Math.hypot(x-.5,z)*1000).toFixed(1) + ' mm';
                playing = false;
                play.disabled = true;
                play.textContent = 'Complete';
                status.textContent = 'Trial complete · reset or choose another trial';
              }
            }));
            break;
          }
        } };
      }
      if (reaching) {
        const arm = buildReach(world);
        for (const [body, color] of [[arm.base,0x617688],[arm.upper,0xffcc75],[arm.fore,0xe58034]] as const) {
          group.add(new BodyMesh(world, { bodies: [body], material: material(color) }));
        }
        const ring = new T.Mesh(new T.TorusGeometry(.029,.004,10,40), material(0x45e9cc));
        group.add(ring);
        let owed = 0;
        return { group, dispose, tick(dt: number) {
          const [x,y] = targets[goal.selectedIndex];
          ring.position.set(x,y,.065);
          owed += dt;
          while (owed >= world.dt) {
            arm.advance(x,y);
            owed -= world.dt;
          }
        } };
      }
      if (gripping) {
        const choice = trial();
        const steps = armCloth?.steps ?? (pickup ? tableGripSteps : gripSteps);
        const pads: (() => void)[] = [];
        let initial: number;
        if (armCloth) {
          const run = grip = armCloth.build(world, choice);
          initial = run.height();
          const { arm, beam, fingers, table } = run;
          for (const [body, color] of [
            [arm.base,0x617688], [arm.upper,0xffcc75], [arm.fore,0xe58034], [beam,0x849bad],
            [fingers[0].jaw,0xe18035], [fingers[1].jaw,0xffb451], [table,0x435564],
          ] as const) {
            group.add(new BodyMesh(world, { bodies: [body], material: material(color) }));
          }
        } else {
          if (pickup) {
            const bench = new T.Mesh(new T.BoxGeometry(...tableSize), material(0x435564));
            bench.position.fromArray(tablePosition);
            group.add(bench);
          }
          const run = grip = pickup ? buildTableGrip(world, choice) : buildGrip(world, choice);
          initial = pickup ? tableGripStartHeight : .5;
          for (const side of [-1, 1] as const) {
            const pad = new T.Mesh(new T.BoxGeometry(...(pickup ? tablePadSize : padSize)), material(side === 1 ? 0xffb451 : 0xe18035));
            group.add(pad);
            pads.push(() => pad.position.fromArray((pickup ? tablePadPose : padPose)(choice, run.step, side)));
          }
        }
        const run = grip;
        const playback = gripPlayback(world, run, steps);
        group.add(new ClothMesh(world, run.cloth, { material: material(0x45c8bf) }));
        const cm = (m: number) => (100 * m).toFixed(1) + ' cm';
        return { group, dispose, tick(dt: number) {
          if (reading) return;
          const sample = playback.tick(dt);
          for (const update of pads) update();
          if (!sample) return;
          reading = play.disabled = reset.disabled = conditions.disabled = true;
          startup.guard(sample.then(() => {
            if (startup.stopped || active?.group !== group) return;
            reading = play.disabled = reset.disabled = conditions.disabled = false;
            const value = playback.samples.get(run.step)!;
            if (run.step === steps.lifted) {
              el('lift').textContent = cm(value - initial);
              status.textContent = armCloth ? 'Holding arm at lift height' : 'Holding · pads stationary';
            } else if (run.step === steps.release) {
              el('hold').textContent = cm(value - initial);
              status.textContent = armCloth ? 'Opening jaws' : 'Opening pads';
            } else {
              el('drop').textContent = cm(playback.samples.get(steps.release)! - value);
              playing = false;
              play.disabled = true;
              play.textContent = 'Complete';
              status.textContent = 'Trial complete · reset or choose another trial';
            }
          }));
        } };
      }
      const table = new T.Mesh(new T.BoxGeometry(folding ? 2.1 : 4, .1, folding ? 1.5 : 4), material(0x435564));
      table.position.y = -.05;
      group.add(table);
      if (folding) {
        fold = buildFold(world);
        const arms = [robot(group, -1), robot(group, 1)];
        const fabric = material(0x45c8bf);
        const cloth = new ClothMesh(world, fold.cloth, { material: fabric });
        group.add(cloth);
        const detail = new T.PlaneGeometry(.96, .96, 96, 96).rotateX(-Math.PI / 2).translate(0, .025, 0);
        const fine = new ClothMesh(world, fold.cloth, {
          material: material(0x45c8bf), surface: { geometry: detail, maxDistance: .00001 },
        });
        detail.dispose();
        group.add(fine);
        const clamps = [-1, 1].map(s => {
          const m = new T.Mesh(new T.BoxGeometry(.06, .045, .06), material(0xffce70));
          m.position.set(s * .48, .05, -.48);
          group.add(m);
          return m;
        });
        let owed = 0, detailed = true;
        const run = fold;
        return { group, dispose, tick(dt: number) {
          owed += dt;
          while (owed >= world.dt && run.step < finishStep) { run.advance(); owed -= world.dt; }
          for (const arm of arms) arm(run.step);
          for (const m of clamps) m.visible = run.step <= releaseStep;
          // Render LOD only. The same particle slots and pins stay live at any distance.
          const distance = camera.position.distanceTo(group.position);
          if (distance > 6) detailed = false;
          if (distance < 5) detailed = true;
          fine.visible = detailed && !wire.checked;
          cloth.visible = !fine.visible;
          if (fabric.wireframe !== wire.checked) {
            fabric.wireframe = wire.checked;
            fabric.needsUpdate = true;
          }
          if (run.step === finishStep && playing) {
            playing = false;
            play.disabled = true;
            play.textContent = 'Complete';
            status.textContent = 'Reading released edge…';
            reading = reset.disabled = true;
            startup.guard(world.read().then(() => {
              reading = reset.disabled = false;
              if (active?.group === group) status.textContent = 'Maximum edge gap · ' + (100 * Math.max(...run.edgeGaps())).toFixed(1) + ' cm · final crossings ' + run.crossings();
            }));
          } else if (playing) status.textContent = (run.step <= releaseStep ? 'Assisted fold' : 'Released') + ' · step ' + run.step;
        } };
      }
      world.addBox({ fixed: true, size: [4, .1, 4], position: [0, -.05, 0] });
      grid = new T.GridHelper(4, 40, 0x869fb2, 0x54697c);
      grid.position.y = .001;
      group.add(grid);
      const overlays = new T.Group();
      group.add(overlays);
      const reports = models.map(({ geometry }, i) => {
        const { mode, friction, density } = tuning[i];
        const color = [0xffbc68, 0x45c8bf, 0xec846f, 0xb9a1ef][i % 4];
        const mass = (kg: number) => Number(kg.toPrecision(4)) + ' kg';
        if (mode === 'skip') return 'Excluded from the simulation';
        if (mode === 'static') {
          const body = world.addStaticMesh(geometry, { friction });
          if (!body) throw new Error('Static mesh capacity exceeded');
          group.add(new T.Mesh(geometry.clone(), material(color)));
          return body.mesh!.cooked.triangleCount + ' triangles · fixed';
        } else if (mode === 'soft') {
          const cage = cookConvexVolume(geometry, density);
          geometry.computeBoundingSphere();
          const radius = Math.min(.015, geometry.boundingSphere!.radius * .08);
          const set = world.addParticles({ positions: cage.positions, masses: cage.masses, radius, friction });
          if (!set) throw new Error('Soft cage capacity exceeded');
          const elements = world.addTets(set, cage.tets, { youngs: 80000, poisson: .35, damping: .003, collide: true });
          group.add(new TetMesh(world, elements, { material: material(color) }));
          return mass(cage.volume * density) + ' · ' + cage.masses.length + ' particles';
        } else if (mode === 'cloth') {
          const cloth = world.addCloth(geometry, { density, friction, bending: .0001, selfCollision: true });
          if (!cloth) throw new Error('Cloth capacity exceeded');
          group.add(new ClothMesh(world, cloth, { material: material(color) }));
          return mass(cloth.totalMass) + ' · ' + cloth.masses.length + ' particles';
        } else {
          const collider = cookCollider(geometry, { level: mode });
          const body = addCollider(world, collider, { density, friction });
          if (!body) throw new Error('Rigid capacity exceeded');
          const render = bodyMeshGeometry(collider, geometry);
          group.add(new BodyMesh(world, { bodies: [body], geometry: render, material: material(color) }));
          // Same slot and vertex transform as the visible mesh, with no readback lag.
          const surface = colliderGeometry(collider);
          const shape = bodyMeshGeometry(collider, surface);
          surface.dispose();
          const outline = new T.MeshBasicNodeMaterial({ color: 0x76ffec, wireframe: true, depthWrite: false, depthTest: false });
          const proxy = new BodyMesh(world, { bodies: [body], geometry: shape, material: outline });
          proxy.renderOrder = 2;
          overlays.add(proxy);
          const { volume, simplified } = collider.report;
          const kg = density * (collider.massProperties?.volume ?? volume.collider);
          return mass(kg) + (volume.ratio === null ? ' · open mesh' : ' · proxy volume ' + volume.ratio.toFixed(2) + '× mesh') +
            (simplified ? ' · hull simplified to ' + simplified.to + ' vertices' : '');
        }
      });
      const hasStatic = tuning.some(s => s.mode === 'static');
      panel!.applied(reports);
      return { group, dispose, tick(dt: number) {
        if (dt > 0) world.update(dt);
        overlays.visible = panel!.colliders.checked;
        if (overlays.visible && hasStatic && !statics) {
          // These bodies never move. Generate their actual cooked edges only on demand.
          statics = new DebugColliders(world, { include: ['mesh'], color: 0x76ffec });
          statics.material.depthTest = statics.material.depthWrite = false;
          statics.renderOrder = 2;
          statics.update();
          overlays.add(statics);
        }
      } };
    } catch (e) { dispose(); throw e; }
  }

  const lock = (yes: boolean) => {
    busy = yes;
    conditions.disabled = yes;
    play.disabled = reset.disabled = file.disabled = yes;
    if (panel) panel.tools.disabled = yes;
  };
  async function rebuild(drop: boolean) {
    if (busy || reading || startup.stopped) return;
    lock(true);
    playing = false;
    if (placing) for (const id of ['box-lift', 'travel', 'miss']) el(id).textContent = '—';
    if (gripping) for (const id of ['lift', 'hold', 'drop']) el(id).textContent = '—';
    status.textContent = 'Preparing physics…';
    try {
      const tuning = panel?.settings() ?? [];
      if (panel) validateTuning(tuning);
      const modes = tuning.map(s => s.mode);
      const particles = parts.reduce((n, p, i) => {
        const count = p.geometry.attributes.position.count;
        return n + (modes[i] === 'cloth' ? count : modes[i] === 'soft' ? count + 1 : 0);
      }, 0);
      if (particles > 8192) throw new Error('Use coarser soft or cloth meshes (8,192 vertices total)');
      const options = placing ? pickPlaceOptions : reaching ? reachOptions : armCloth ? armCloth.options
        : gripping ? gripOptions : folding ? foldOptions
        : { maxBodies: 40, requireHulls: modes.includes('hull'), maxParticles: particles, dt: 1 / 120, ...(particles ? { particlePairMarginFraction: .1 } : {}) };
      const world = await World.create({ renderer, ...options });
      if (startup.stopped) { world.destroy(); return; }
      const next = createRun(world, parts, tuning);
      active?.dispose();
      active = next;
      dirty = false;
      scene.add(next.group);
      playing = drop;
      play.textContent = drop ? 'Pause' : start;
      status.textContent = placing || armCloth ? 'Ready · five motors · 120 Hz' : reaching ? 'Ready · two position motors' : pickup ? 'Ready · 77 particles · 120 Hz' : gripping ? 'Ready · 91 particles · 120 Hz' : folding ? '625 particles · 120 Hz' : parts.length + ' parts · ' + particles + ' particle slots';
    } catch (e) {
      if (startup.stopped) return;
      if (gripping || placing) { active?.dispose(); active = undefined; }
      status.textContent = String(e);
      play.textContent = start;
    } finally { if (!startup.stopped) lock(false); }
  }
  function setParts(models: Part[]) {
    active?.dispose();
    active = undefined;
    dirty = true;
    parts.forEach(p => p.geometry.dispose());
    parts = models;
    panel!.set(parts);
  }
  startup.own(scene, () => { active?.dispose(); parts.forEach(p => p.geometry.dispose()); });
  if (gripping || placing) {
    el('fold').hidden = true;
    el(placing ? 'place-link' : flatCloth ? 'flat-cloth-link' : armCloth ? 'arm-cloth-link' : pickup ? 'pickup-link' : 'grip-link').hidden = true;
    el(placing ? 'place' : 'grip').hidden = false;
    el('title').textContent = placing ? 'Pick and place' : flatCloth ? 'Flat cloth pickup' : armCloth ? 'Arm cloth pickup' : pickup ? 'Table pickup' : 'Friction grip';
    if (armCloth) {
      el('grip-intro').textContent = flatCloth
        ? 'The swatch starts flat on the table. Run the programmed pickup, lift and release, then compare open jaws and zero jaw friction.'
        : 'Five torque-limited motors move the arm, wrist and jaws. Run the programmed lift and release with a grip, open jaws or zero jaw friction.';
      el('grip-choice').textContent = 'Grip and lift';
      el('open-choice').textContent = 'Keep jaws open during lift';
      el('frictionless-choice').textContent = 'Close without jaw friction';
      const seconds = (steps: number) => (steps * armCloth.options.dt).toFixed(2) + ' s';
      el('lift-label').textContent = 'Lift · ' + seconds(armCloth.steps.lifted);
      el('release-label').textContent = 'Before release · ' + seconds(armCloth.steps.release);
      el('drop-label').textContent = 'Drop after release · ' + seconds(armCloth.steps.end);
      el('grip-limit').textContent = flatCloth
        ? '120 Hz · programmed motion. The surface shows particle centres.'
        : '120 Hz · no pins. The swatch starts on the table with a prepared edge between the jaws. The programmed motion has no slip feedback. The surface shows particle centres.';
    } else if (pickup) {
      el('grip-intro').textContent = 'The teal cloth rests on the table with an 8 cm edge folded up. Squeeze that edge, lift and release. Try open pads or zero pad friction.';
      el('release-label').textContent = 'Before release · 1.5 s';
      el('drop-label').textContent = 'Drop after release · 2.5 s';
      el('grip-limit').textContent = 'Prescribed pad motion, no pins. The edge starts upright between the pads. A flat side squeeze buckled the cloth in this setup. Cloth centres can dip below the surface on landing.';
    }
    el('switch').textContent = 'Try the towel fold';
    el('switch').setAttribute('href', './physics-lab.html');
    conditions.onchange = () => void rebuild(false);
    startup.own(conditions, field => { field.disabled = true; field.onchange = null; });
  } else if (reaching) {
    el('fold').hidden = true;
    el('reach-link').hidden = true;
    el('reach').hidden = false;
    el('title').textContent = 'Servo arm';
  } else if (!folding) {
    el('fold').hidden = true;
    el('mesh').hidden = false;
    el('title').textContent = 'Mesh physics lab';
    el('switch').textContent = 'Try the towel fold';
    el('switch').setAttribute('href', './physics-lab.html');
    setParts([{ name: 'Block', mode: 'box', geometry: new T.BoxGeometry(.55, .35, .45).translate(0, .5, 0) },
      { name: 'Fabric', mode: 'cloth', geometry: new T.PlaneGeometry(1.2, 1.2, 20, 20).rotateX(-Math.PI / 2).translate(0, 1.15, 0) }]);
  }
  let openCargo: (() => Promise<void>) | undefined;
  if (panel) {
    const abort = startup.own(new AbortController(), c => c.abort());
    const listen = (id: string, action: () => void) => el(id).addEventListener('click', action, { signal: abort.signal });
    const preset = el('preset') as HTMLInputElement;
    async function load(source: 'cargo' | 'glb' | 'settings', input?: File) {
      if (busy || startup.stopped || (!input && source !== 'cargo')) return;
      lock(true);
      playing = false;
      play.textContent = start;
      status.textContent = 'Loading…';
      try {
        if (source === 'settings') {
          if (input!.size > presetBytes) throw new Error('Choose a mesh lab preset up to 32 KiB');
          const text = await input!.text();
          if (startup.stopped) return;
          panel!.set(parts, readPreset(parts, text));
        } else {
          if (input && input.size > maxBytes) throw new Error('Choose a file up to 16 MiB');
          const resource = input ?? await fetch(new URL('../samples/cargo.glb', document.baseURI), { signal: abort.signal });
          if ('ok' in resource && !resource.ok) throw new Error('Sample cargo unavailable');
          const bytes = await resource.arrayBuffer();
          if (startup.stopped) return;
          const next = await readProps(bytes);
          if (startup.stopped) { next.forEach(p => p.geometry.dispose()); return; }
          setParts(next);
          if (source === 'cargo') panel!.select(2);
          el('asset-hint').textContent = source === 'cargo'
            ? 'Drop, then change Crate density from 1 to 4 and drop again. Compare travel on the 10 cm grid.'
            : 'Scaled to a 1.5 m diagonal · parts move independently';
        }
        lock(false);
        await rebuild(false);
      } catch (e) {
        if (!startup.stopped) { status.textContent = String(e); lock(false); }
      }
    }
    openCargo = () => load('cargo');
    listen('cargo', openCargo);
    listen('open-glb', () => file.click());
    listen('read-settings', () => preset.click());
    preset.addEventListener('change', () => { void load('settings', preset.files?.[0]); preset.value = ''; }, { signal: abort.signal });
    file.onchange = () => { void load('glb', file.files?.[0]); file.value = ''; };
  }
  startup.own(file, () => {
    play.disabled = reset.disabled = file.disabled = true;
    file.onchange = play.onclick = reset.onclick = null;
  });
  reset.onclick = () => void rebuild(false);
  play.textContent = start;
  play.onclick = () => {
    if (!folding && dirty) { void rebuild(true); return; }
    if (!active) { void rebuild(true); return; }
    playing = !playing;
    if (gripping || reaching || placing) status.textContent = playing ? 'Running · 120 Hz' : 'Paused';
    play.textContent = playing ? 'Pause' : 'Resume';
  };
  if (openCargo && new URLSearchParams(location.search).get('sample') === 'cargo') await openCargo();
  else await rebuild(false);
  await startup.animate(renderer, now => {
    const dt = previous && !document.hidden && !busy && playing ? Math.min(.05, (now - previous) / 1000) : 0;
    previous = now;
    active?.tick(dt);
    renderer.render(scene, camera);
  });
} catch (e) { await startup.fail(e); }
