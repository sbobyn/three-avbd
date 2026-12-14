// The AVBD paper's stiffness-ratio cases with an AVBD / VBD switch, on the 3D CPU reference
// (src/avbd3d/ref/), not the GPU World: the GPU solver has no plain-VBD mode. The cases are in
// paper-cases-scene.ts (tested in tests/paper-cases.test.ts); this file draws them with plain
// Three.js meshes from the reference's state and shows what each case measures beside the view.
// The reference is z-up; it is drawn y-up: (x, y, z) → (x, z, −y).

import * as THREE from 'three/webgpu';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
import type { Rigid } from '../src/avbd3d/ref/body.ts';
import type { Solver } from '../src/avbd3d/ref/solver.ts';
import { caseSettings, compareCase, CASES, ITERATIONS, startRun, type CaseId, type CaseRun, SETTLE, WINDOW } from './paper-cases-scene.ts';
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
  fig2: { from: [10, 7, 16], at: [0, 5.4, 0] },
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
  const stage = document.getElementById('stage')!;
  renderer.setPixelRatio(Math.min(devicePixelRatio, 2));
  stage.append(renderer.domElement);

  const scene = new THREE.Scene();
  renderer.setClearColor(0x101216, 1);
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
  const views: { run: CaseRun; group: THREE.Group; bodies: [Rigid, THREE.Object3D][]; soft: THREE.LineSegments; stiff: THREE.LineSegments }[] = [];
  function clearViews() {
    for (const view of views) {
      scene.remove(view.group);
      view.soft.geometry.dispose();
      view.stiff.geometry.dispose();
    }
    views.length = 0;
  }
  startup.own(materials, m => {
    clearViews();
    for (const material of Object.values(m)) material.dispose();
    unitBox.dispose();
    unitEdges.dispose();
    unitSphere.dispose();
  });
  const segments = (material: THREE.LineBasicNodeMaterial, count: number) => {
    const geometry = new THREE.BufferGeometry();
    geometry.setAttribute('position', new THREE.BufferAttribute(new Float32Array(6 * Math.max(count, 1)), 3));
    const lines = new THREE.LineSegments(geometry, material);
    lines.frustumCulled = false; // Endpoints move outside the first frame's bounds.
    return lines;
  };
  function draw(run: CaseRun) {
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
    views.push({ run, group, bodies, soft, stiff });
  }
  const p = new THREE.Vector3();
  function sync(view: typeof views[number]) {
    for (const [body, object] of view.bodies) {
      toThree(body.positionLin, object.position);
      toThreeQuat(body.positionAng, object.quaternion);
    }
    const links = view.run.links();
    const fill = (lines: THREE.LineSegments, stiff: boolean) => {
      const attribute = lines.geometry.getAttribute('position') as THREE.BufferAttribute;
      let k = 0;
      for (const link of links) {
        if (link.stiff !== stiff) continue;
        toThree(link.a, p);
        attribute.setXYZ(k++, p.x, p.y, p.z);
        toThree(link.b, p);
        attribute.setXYZ(k++, p.x, p.y, p.z);
      }
      attribute.needsUpdate = true;
    };
    fill(view.soft, false);
    fill(view.stiff, true);
  }

  const iterations = document.querySelector<HTMLSelectElement>('#iterations')!;
  const stepButton = document.querySelector<HTMLButtonElement>('#step')!;
  const pairButton = document.querySelector<HTMLButtonElement>('#pair')!;
  const saveButton = document.querySelector<HTMLButtonElement>('#save-pair')!;
  const analysis = document.getElementById('analysis')!;
  const paired = document.getElementById('paired')!;
  const labels = document.getElementById('labels')!;
  const ui = startup.own(new AbortController(), c => c.abort());
  const { signal } = ui;

  let run: CaseRun;
  let pair: ReturnType<typeof compareCase> | undefined;
  let paused = false, skipping = false, carry = 0;
  let width = 0, height = 0;
  let lastSampleCount = 0;
  let baseDistance = 0;
  const chosen = () => CASES.find(c => c.id === caseSelect.value)!;
  const mode = () => modeInputs.find(i => i.checked)!.value;
  function resize() {
    if (startup.stopped) return;
    width = Math.max(2, stage.clientWidth);
    height = Math.max(1, stage.clientHeight);
    renderer.setSize(width, height, false);
    camera.aspect = width / views.length / height;
    // Leave room for the horizontal chain in each narrow viewport without changing the orbit.
    const span = run.id === 'fig4' ? 39 : 4;
    camera.zoom = Math.min(1, 2 * Math.tan(camera.fov * Math.PI / 360) * baseDistance * camera.aspect / span);
    camera.updateProjectionMatrix();
  }
  function render() {
    controls.update();
    // Both passes share one camera, canvas and buffer clear.
    for (const [i, view] of views.entries()) {
      for (const other of views) other.group.visible = other === view;
      renderer.autoClear = i === 0;
      renderer.setViewport(i * width / views.length, 0, width / views.length, height);
      renderer.render(scene, camera);
    }
  }

  function plot(comparison: ReturnType<typeof compareCase>) {
    const samples = comparison.history;
    if (lastSampleCount === samples.length) return;
    lastSampleCount = samples.length;
    const bottom = -8;
    const top = Math.max(0, Math.ceil(Math.log10(Math.max(...samples.map(s => Math.max(s.avbd, s.vbd))))));
    document.getElementById('peak')!.textContent = String(10 ** top);
    document.getElementById('floor')!.textContent = '1e-8';
    for (const method of ['avbd', 'vbd'] as const) {
      const points = samples.map(s => {
        const value = Math.max(bottom, Math.log10(s[method]));
        return (300 * s.step / SETTLE).toFixed(2) + ',' + (100 * (top - value) / (top - bottom)).toFixed(2);
      });
      document.getElementById(method + '-trace')!.setAttribute('points', points.join(' '));
    }
  }
  function show() {
    const lines = [
      'Step ' + run.steps + ' · ' + (run.steps / 60).toFixed(3) + ' s · ' + run.solver.iterations + ' iterations',
      'Mean of latest ' + Math.min(run.steps + 1, WINDOW) + ' samples',
    ];
    for (const { run: current } of views) {
      const method = current.vbd ? 'VBD' : 'AVBD';
      lines.push('', method);
      for (const r of current.readings()) {
        lines.push(r.label, '  ' + fmt(r.value) + (r.against === null ? '' : ' vs ' + fmt(r.against) +
          ' · error ' + fmt(r.error!) + (run.id === 'chain' ? ' relative' : ' m')));
      }
      if (pair) document.getElementById(method.toLowerCase())!.textContent = method + ' ' + fmt(current.headline());
    }
    readout.textContent = lines.join('\n');
    if (pair) plot(pair);
    if (skipping) status.textContent = 'Advancing · ' + run.steps + ' / ' + SETTLE + ' steps';
  }

  function playback(pause: boolean, fast = false) {
    paused = pause;
    skipping = fast;
    carry = 0;
    const finished = !!pair && run.steps >= SETTLE;
    pauseButton.textContent = paused ? 'Play' : 'Pause';
    pauseButton.setAttribute('aria-pressed', String(paused));
    stepButton.disabled = pauseButton.disabled = finished;
    skipButton.disabled = run.steps >= SETTLE || skipping;
    saveButton.disabled = !finished;
    status.textContent = finished ? 'Comparison complete. Restart for a fresh run.' :
      skipping ? 'Advancing to 20 s…' : paused ? 'Paused · Step advances 1/60 s.' : 'Drag to orbit · Scroll to zoom';
    paired.textContent = finished ? 'Final second · 1,200 steps at 60 Hz' : '';
  }
  function restart() {
    const info = chosen();
    const n = Number(iterations.value);
    pair = mode() === 'both' ? compareCase(info.id, n) : undefined;
    run = pair?.avbd ?? startRun(info, mode() === 'vbd', n);
    clearViews();
    draw(run);
    if (pair) draw(pair.vbd);
    analysis.hidden = !pair;
    lastSampleCount = 0;
    document.getElementById('unit')!.textContent = run.id === 'chain' ? '(relative)' : '(m)';
    labels.replaceChildren(...views.map(({ run: current }) => {
      const label = document.createElement('span');
      label.textContent = current.vbd ? 'VBD' : 'AVBD';
      label.className = current.vbd ? 'vbd' : 'avbd';
      return label;
    }));
    const view = VIEWS[run.id];
    camera.position.set(...view.from);
    controls.target.set(...view.at);
    baseDistance = camera.position.distanceTo(controls.target);
    resize();
    measure.textContent = info.title + '. ' + info.measure + ' Default: ' + info.iterations + ' iterations.';
    for (const view of views) sync(view);
    playback(false);
    show();
    const url = new URL(location.href);
    url.searchParams.set('case', info.id);
    url.searchParams.set('mode', mode());
    url.searchParams.set('iterations', String(n));
    history.replaceState(null, '', url);
  }
  function advance() {
    if (pair) pair.advance();
    else run.step();
    if (run.steps === SETTLE) {
      skipButton.disabled = true;
      if (pair || skipping) playback(true);
    }
  }
  const initial = caseSettings(location.search);
  const caseLabels = {
    fig2: 'Fig. 2 · Spring chain',
    fig4: 'Fig. 4 · Suspended chain',
    chain: 'Hanging particles',
  };
  for (const c of CASES) caseSelect.append(new Option(caseLabels[c.id], c.id));
  for (const n of ITERATIONS) iterations.append(new Option(String(n), String(n)));
  caseSelect.value = initial.info.id;
  iterations.value = String(initial.iterations);
  for (const input of modeInputs) input.checked = initial.mode === input.value;
  caseSelect.addEventListener('change', () => {
    iterations.value = String(chosen().iterations);
    restart();
  }, { signal });
  for (const input of [...modeInputs, iterations]) input.addEventListener('change', restart, { signal });
  restartButton.addEventListener('click', restart, { signal });
  skipButton.addEventListener('click', () => playback(false, true), { signal });
  pauseButton.addEventListener('click', () => { playback(!paused); show(); }, { signal });
  stepButton.addEventListener('click', () => {
    playback(true);
    advance();
    for (const view of views) sync(view);
    show();
  }, { signal });
  pairButton.addEventListener('click', () => {
    modeInputs.find(i => i.value === 'both')!.checked = true;
    restart();
    playback(false, true);
  }, { signal });
  saveButton.addEventListener('click', () => {
    if (!pair) return;
    const report = pair.report();
    const a = document.createElement('a');
    a.download = 'three-avbd-' + report.case + '-' + report.iterations + 'it.json';
    a.href = URL.createObjectURL(new Blob([JSON.stringify(report, null, 2)], { type: 'application/json' }));
    a.click();
    setTimeout(() => URL.revokeObjectURL(a.href), 1000);
  }, { signal });
  restart();
  for (const c of [caseSelect, iterations, restartButton, pairButton, ...modeInputs]) c.disabled = false;
  const observer = startup.own(new ResizeObserver(resize), ob => ob.disconnect());
  observer.observe(stage);
  let previous: number | null = null;
  let frames = 0;
  await startup.animate(renderer, (now) => {
    const dt = previous === null || !Number.isFinite(now) ? 0 : Math.min((now - previous) / 1000, 0.1);
    previous = Number.isFinite(now) ? now : null;
    const before = run.steps;
    if (skipping) {
      for (let k = 0; k < (pair ? 12 : 60) && skipping; k++) advance();
    } else if (!paused) {
      carry = Math.min(carry + dt, 4 / 60);
      while (carry >= 1 / 60 && !paused) { carry -= 1 / 60; advance(); }
    }
    if (run.steps !== before) {
      for (const view of views) sync(view);
      if (frames++ % 6 === 0 || paused || skipping) show();
    }
    render();
  });
} catch (error) {
  await startup.fail(error);
}
