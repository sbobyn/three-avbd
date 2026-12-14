// The AVBD paper's stiffness-ratio cases with an AVBD / VBD switch, on the 3D CPU reference
// (src/avbd3d/ref/), not the GPU World: the GPU solver has no plain-VBD mode. The cases are in
// paper-cases-scene.ts (tested in tests/paper-cases.test.ts); this file draws them with plain
// Three.js meshes from the reference's state and shows what each case measures beside the view.
// The reference is z-up; it is drawn y-up: (x, y, z) → (x, z, −y).

import * as THREE from 'three/webgpu';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
import type { Rigid } from '../src/avbd3d/ref/body.ts';
import type { Solver } from '../src/avbd3d/ref/solver.ts';
import { compareCase, CASES, type CaseId, type CaseRun, SETTLE, WINDOW } from './paper-cases-scene.ts';
import { releaseRenderer, startExample } from './startup.ts';

const status = document.getElementById('status')!;
const readout = document.getElementById('readout')!;
const measure = document.getElementById('measure')!;
const caseSelect = document.getElementById('case') as HTMLSelectElement;
const modeInputs = [...document.querySelectorAll<HTMLInputElement>('input[name="mode"]')];
const restartButton = document.getElementById('restart') as HTMLButtonElement;
const skipButton = document.getElementById('skip') as HTMLButtonElement;
const pauseButton = document.getElementById('pause') as HTMLButtonElement;
const startup = startExample(status);

/** Where the camera looks from and at for each case (y-up). */
const VIEWS: Record<CaseId, { from: [number, number, number]; at: [number, number, number] }> = {
  fig2: { from: [9, 7, 13], at: [0, 6, 0] },
  fig4: { from: [0, 12, 36], at: [0, 10.5, 0] },
  chain: { from: [4, 7.5, 9], at: [0, 6.8, 0] },
};
const toThree = (v: ArrayLike<number>, out: THREE.Vector3) => out.set(v[0], v[2], -v[1]);
const toThreeQuat = (q: ArrayLike<number>, out: THREE.Quaternion) => out.set(q[0], q[2], -q[1], q[3]);
const fmt = (v: number) => (v === 0 ? '0' : Math.abs(v) >= 1e-2 && Math.abs(v) < 1e3 ? v.toPrecision(4) : v.toExponential(2));

try {
  // Physics is on the CPU: WebGPU draws when the browser has it, else Three.js falls back to WebGL 2
  const renderer = startup.own(new THREE.WebGPURenderer({ antialias: true }), releaseRenderer);
  await renderer.init();
  renderer.setPixelRatio(devicePixelRatio);
  renderer.setSize(innerWidth, innerHeight);
  document.body.append(renderer.domElement);

  const scene = new THREE.Scene();
  scene.background = new THREE.Color(0x101216);
  const camera = new THREE.PerspectiveCamera(45, innerWidth / innerHeight, 0.1, 200);
  const controls = startup.own(new OrbitControls(camera, renderer.domElement), c => c.dispose());
  scene.add(new THREE.HemisphereLight(0xdde8ff, 0x302820, 1.6));
  const sun = new THREE.DirectionalLight(0xffffff, 2);
  sun.position.set(5, 12, 8);
  scene.add(sun);

  const materials = {
    fixed: new THREE.MeshStandardNodeMaterial({ color: 0x5c6670, roughness: 0.8 }),
    moving: new THREE.MeshStandardNodeMaterial({ color: 0xd9c9a8, roughness: 0.6 }),
    particle: new THREE.MeshStandardNodeMaterial({ color: 0xc8553d, roughness: 0.4 }),
    reference: new THREE.LineBasicNodeMaterial({ color: 0xffd24a }),
    soft: new THREE.LineBasicNodeMaterial({ color: 0x5fc7c0 }),
    stiff: new THREE.LineBasicNodeMaterial({ color: 0xe0904a }),
  };
  const unitBox = new THREE.BoxGeometry(1, 1, 1);
  const unitEdges = new THREE.EdgesGeometry(unitBox);
  const unitSphere = new THREE.IcosahedronGeometry(1, 2);

  /** What draws one case run: a mesh per body (outlines for the reference), and its springs as lines. */
  let drawn: { group: THREE.Group; bodies: [Rigid, THREE.Object3D][]; soft: THREE.LineSegments; stiff: THREE.LineSegments } | null = null;
  const segments = (material: THREE.LineBasicNodeMaterial, count: number) => {
    const geometry = new THREE.BufferGeometry();
    geometry.setAttribute('position', new THREE.BufferAttribute(new Float32Array(6 * Math.max(count, 1)), 3));
    return new THREE.LineSegments(geometry, material);
  };
  function draw(run: CaseRun) {
    if (drawn) {
      scene.remove(drawn.group);
      drawn.soft.geometry.dispose();
      drawn.stiff.geometry.dispose();
    }
    const group = new THREE.Group();
    const bodies: [Rigid, THREE.Object3D][] = [];
    const add = (solver: Solver, outline: boolean) => {
      for (const body of solver.bodies) {
        const object = body.particle
          ? new THREE.Mesh(unitSphere, materials.particle)
          : outline ? new THREE.LineSegments(unitEdges, materials.reference) : new THREE.Mesh(unitBox, body.mass > 0 ? materials.moving : materials.fixed);
        if (body.particle) object.scale.setScalar(body.radius);
        else object.scale.set(body.size[0], body.size[2], body.size[1]);
        group.add(object);
        bodies.push([body, object]);
      }
    };
    add(run.solver, false);
    if (run.reference) add(run.reference, true);
    const links = run.links();
    const soft = segments(materials.soft, links.filter(l => !l.stiff).length);
    const stiff = segments(materials.stiff, links.filter(l => l.stiff).length);
    group.add(soft, stiff);
    scene.add(group);
    drawn = { group, bodies, soft, stiff };
    const view = VIEWS[run.id];
    camera.position.set(...view.from);
    controls.target.set(...view.at);
  }
  const p = new THREE.Vector3();
  function sync(run: CaseRun) {
    for (const [body, object] of drawn!.bodies) {
      toThree(body.positionLin, object.position);
      toThreeQuat(body.positionAng, object.quaternion);
    }
    const fill = (lines: THREE.LineSegments, stiff: boolean) => {
      const attribute = lines.geometry.getAttribute('position') as THREE.BufferAttribute;
      let k = 0;
      for (const link of run.links()) {
        if (link.stiff !== stiff) continue;
        attribute.setXYZ(k++, ...toThree(link.a, p).toArray());
        attribute.setXYZ(k++, ...toThree(link.b, p).toArray());
      }
      attribute.needsUpdate = true;
    };
    fill(drawn!.soft, false);
    fill(drawn!.stiff, true);
  }

  function show(run: CaseRun) {
    const info = CASES.find(c => c.id === run.id)!;
    const seconds = run.steps / 60;
    const lines = [
      `${run.vbd ? 'VBD' : 'AVBD'}, ${info.iterations} iterations, t = ${seconds.toFixed(1)} s`,
      `Means over the last ${seconds < WINDOW / 60 ? `${seconds.toFixed(1)} s` : '1 s'}:`,
      ...run.readings().map(r => `${r.label}\n  ${fmt(r.value)}${r.against === null ? '' : `  (against ${fmt(r.against)}, error ${fmt(r.error!)}${run.id === 'chain' ? ' relative' : ''})`}`),
    ];
    if (run.steps < SETTLE) lines.push(`Still settling: the tests read these at ${SETTLE / 60} s.`);
    readout.textContent = lines.join('\n');
  }

  let run: CaseRun;
  let paused = false;
  let skipping = false;
  let carry = 0; // seconds not yet stepped
  const mode = () => modeInputs.find(i => i.checked)?.value === 'vbd';
  const pairButton = document.querySelector<HTMLButtonElement>('#pair')!;
  const saveButton = document.querySelector<HTMLButtonElement>('#save-pair')!;
  const paired = document.getElementById('paired')!;
  let pair: ReturnType<typeof compareCase> | undefined;
  const setPaused = (value: boolean) => {
    paused = value;
    pauseButton.textContent = paused ? 'Play' : 'Pause';
    pauseButton.setAttribute('aria-pressed', String(paused));
  };
  const startCase = (compare: boolean) => {
    if (pair) {
      setPaused(false);
      status.textContent = 'Running on the CPU reference. Drag to orbit, scroll to zoom.';
    }
    pairButton.disabled = false;
    pair = undefined;
    paired.textContent = '';
    saveButton.disabled = true;
    skipButton.disabled = pauseButton.disabled = false;
    const info = CASES.find(c => c.id === caseSelect.value) ?? CASES[0];
    if (compare) {
      pair = compareCase(info.id);
      run = mode() ? pair.vbd : pair.avbd;
      paired.textContent = 'Comparing both solvers…';
      skipButton.disabled = pauseButton.disabled = pairButton.disabled = true;
    } else {
      run = info.build(mode());
    }
    measure.textContent = info.measure;
    skipping = false;
    carry = 0;
    draw(run);
    sync(run);
    show(run);
  };
  const restart = () => startCase(false);
  for (const c of CASES) caseSelect.append(new Option(c.title, c.id));
  caseSelect.addEventListener('change', restart);
  for (const input of modeInputs) input.addEventListener('change', restart);
  restartButton.addEventListener('click', restart);
  skipButton.addEventListener('click', () => { skipping = true; });
  pauseButton.addEventListener('click', () => setPaused(!paused));
  pairButton.addEventListener('click', () => startCase(true));
  saveButton.addEventListener('click', () => {
    if (!pair) return;
    const report = pair.report();
    const a = document.createElement('a');
    a.download = 'three-avbd-' + report.case + '.json';
    a.href = URL.createObjectURL(new Blob([JSON.stringify(report, null, 2)], { type: 'application/json' }));
    a.click();
    setTimeout(() => URL.revokeObjectURL(a.href), 1000);
  });
  restart();
  for (const control of [caseSelect, restartButton, skipButton, pauseButton, pairButton, ...modeInputs]) control.disabled = false;
  status.textContent = 'Running on the CPU reference. Drag to orbit, scroll to zoom.';

  let previous: number | null = null;
  let frames = 0;
  await startup.animate(renderer, (now) => {
    const dt = previous === null || !Number.isFinite(now) ? 0 : Math.min((now - previous) / 1000, 0.1);
    previous = Number.isFinite(now) ? now : null;
    if (pair && run.steps < SETTLE) {
      for (let k = 0; k < 12; k++) pair.advance();
      paired.textContent = `Comparing both solvers · ${run.steps} / ${SETTLE} steps`;
      if (run.steps === SETTLE) {
        const r = pair.report();
        paired.textContent = `Largest error at 20 s (${r.errorUnit}) · AVBD ${fmt(r.avbd.maxError)} · VBD ${fmt(r.vbd.maxError)}`;
        saveButton.disabled = false;
        setPaused(true);
        status.textContent = 'Comparison complete. Restart to resume the selected solver.';
        show(run);
      }
    } else if (skipping) {
      // 60 steps a frame (Fig. 4 steps its 100-iteration reference too) until the tests' 20 s
      for (let k = 0; k < 60 && run.steps < SETTLE; k++) run.step();
      if (run.steps >= SETTLE) skipping = false;
      carry = 0;
    } else if (!paused) {
      // One reference step per 1/60 s of real time, at most 4 a frame
      carry = Math.min(carry + dt, 4 / 60);
      while (carry >= 1 / 60) { run.step(); carry -= 1 / 60; }
    }
    sync(run);
    if (frames++ % 6 === 0 || skipping) show(run);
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
} catch (error) {
  await startup.fail(error);
}
