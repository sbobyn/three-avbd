// Rapier's own 3D demos in Rapier and in three-avbd at the same time (STE-3787): one scene description
// (rapier-demos-scenes.ts), built by both engines, drawn alike and seen by one camera. Rapier runs in a worker, so
// neither engine waits for the other: each plays at real time while it can and in slow motion when it can't.
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
import * as THREE from 'three/webgpu';
import { recommendedLimits } from 'three-avbd';
import { AvbdSide } from './rapier-demos-avbd.ts';
import { Pace } from './rapier-demos-pace.ts';
import type { BodySpec, Demo, Stage } from './rapier-demos-scenes.ts';
import { DEMOS, WAITING } from './rapier-demos-scenes.ts';
import { StageView } from './rapier-demos-view.ts';
import type { FromWorker, ToWorker } from './rapier-demos-worker.ts';

const DT = 1 / 60;
/** Balls a visitor may throw into one run. */
const SPARE = 48;
/** Frames the GPU may be behind before a frame steps nothing. */
const BEHIND = 2;
const $ = <T extends HTMLElement>(id: string) => document.getElementById(id) as T;
const status = $('status'), play = $<HTMLButtonElement>('play'), size = $<HTMLInputElement>('size'), sleep = $<HTMLInputElement>('sleep'), pick = $<HTMLSelectElement>('pick');
const say = (text: string) => { status.textContent = text; };

interface Side { canvas: HTMLCanvasElement; renderer: THREE.WebGPURenderer; camera: THREE.PerspectiveCamera; controls: OrbitControls; view: StageView | null }
const query = new URLSearchParams(location.search);
let current: Demo = DEMOS.find(d => d.id === query.get('demo')) ?? DEMOS.find(d => d.id === 'washer')!;
let n = current.counts.includes(Number(query.get('n'))) ? Number(query.get('n')) : current.own;
let playing = query.get('paused') !== '1', run = 0, bodies = 0;
sleep.checked = query.get('sleep') !== '0';

async function makeSide(id: string): Promise<Side> {
  const canvas = $<HTMLCanvasElement>(id);
  const renderer = new THREE.WebGPURenderer({ canvas, antialias: true, requiredLimits: await recommendedLimits() });
  await renderer.init();
  renderer.shadowMap.enabled = true;
  renderer.toneMapping = THREE.NeutralToneMapping;
  const camera = new THREE.PerspectiveCamera(38, 1, 0.1, 4000), controls = new OrbitControls(camera, canvas);
  controls.enableDamping = true;
  return { canvas, renderer, camera, controls, view: null };
}

async function start(): Promise<void> {
  if (!navigator.gpu) throw new Error('This page needs WebGPU: a recent Chrome, Edge or Safari');
  say('Starting…');
  const [left, right] = [await makeSide('rapier'), await makeSide('avbd')], sides = [left, right];

  // --- One camera for both
  let syncing = false;
  for (const [i, s] of sides.entries()) s.controls.addEventListener('change', () => {
    if (syncing) return;
    syncing = true;
    const other = sides[1 - i];
    other.camera.position.copy(s.camera.position);
    other.controls.target.copy(s.controls.target);
    other.controls.update();
    syncing = false;
  });
  const resize = () => {
    for (const { canvas, renderer, camera } of sides) {
      const w = canvas.parentElement!.clientWidth, h = canvas.parentElement!.clientHeight;
      if (!w || !h) continue;
      renderer.setPixelRatio(Math.min(devicePixelRatio, 2));
      renderer.setSize(w, h, false);
      camera.aspect = w / h;
      // A narrow view keeps the width a square one sees
      camera.fov = w < h ? 2 * THREE.MathUtils.radToDeg(Math.atan(Math.tan(THREE.MathUtils.degToRad(19)) * (h / w))) : 38;
      camera.updateProjectionMatrix();
    }
  };
  new ResizeObserver(resize).observe(document.querySelector('main')!);
  resize();

  /** From where the scene says, or as much further back as it takes to see everything that moves. */
  function frameAll({ camera, controls }: Side, stage: Stage): void {
    const [eye, look] = stage.view, to = new THREE.Vector3(...look), from = new THREE.Vector3(...eye).sub(to), away = from.length();
    const box = new THREE.Box3();
    for (const b of stage.bodies) if ((b.type ?? 'dynamic') === 'dynamic') box.expandByPoint(new THREE.Vector3(...b.at));
    camera.position.copy(from).add(to);
    camera.lookAt(to);
    camera.updateMatrixWorld();
    const up = Math.tan(THREE.MathUtils.degToRad(camera.fov / 2)) * 0.92, across = up * camera.aspect;
    let back = 0;
    for (let i = 0; i < 8; i++) {
      const p = new THREE.Vector3(i & 1 ? box.max.x : box.min.x, i & 2 ? box.max.y : box.min.y, i & 4 ? box.max.z : box.min.z).applyMatrix4(camera.matrixWorldInverse);
      back = Math.max(back, Math.abs(p.y) / up + p.z, Math.abs(p.x) / across + p.z);
    }
    camera.position.copy(from.multiplyScalar((away + Math.max(0, back)) / away)).add(to);
    controls.target.copy(to);
    controls.update();
  }

  // --- Rapier, in its worker
  const worker = new Worker(new URL('./rapier-demos-worker.ts', import.meta.url), { type: 'module' });
  const tell = (m: ToWorker, move: Transferable[] = []) => worker.postMessage(m, move);
  let rapierPoses: THREE.StorageInstancedBufferAttribute | null = null, rapier = { steps: 0, ms: NaN, pace: NaN };
  let waited = { steps: Infinity, done: () => {} };
  let built: { run: number; done: () => void; failed: (e: Error) => void } | null = null;
  worker.onmessage = ({ data }: MessageEvent<FromWorker>) => {
    if (data.type === 'error') { const e = new Error(`Rapier: ${data.message}`); if (built?.run === data.run) built.failed(e); else say(e.message); return; }
    if (data.run !== run) return;
    if (data.type === 'built') { built?.done(); return; }
    if (rapierPoses && rapierPoses.array.length === data.buffer.length) { (rapierPoses.array as Float32Array).set(data.buffer); rapierPoses.needsUpdate = true; }
    rapier = data;
    if (data.steps >= waited.steps) waited.done();
    tell({ type: 'poses', buffer: data.buffer }, [data.buffer.buffer]);
  };

  // --- three-avbd, on this thread and the GPU
  let avbd: AvbdSide | null = null, pace = new Pace(DT), behind = 0, thrown = 0;
  const queue = (right.renderer.backend as unknown as { device: GPUDevice }).device.queue;
  function stepAvbd(): void {
    const mine = avbd!, clock = pace;
    // Time one step in eight: the timer splits the step into passes, which costs a little
    if (mine.steps % 8 === 4) mine.world.solver.profileNextStep(p => clock.took(p.total));
    mine.step();
    clock.stepped(null);
  }

  // --- Building a demo in both
  let building: Promise<void> = Promise.resolve();
  function build(): Promise<void> {
    const mine = ++run;
    building = building.then(async () => {
      if (mine !== run) return;
      say(`Building ${current.name}…`);
      for (const s of sides) { s.view?.dispose(); s.view = null; }
      avbd?.destroy();
      avbd = null;
      rapierPoses = null;
      thrown = 0;
      rapier = { steps: 0, ms: NaN, pace: NaN };
      const stage = current.build(n), room = stage.bodies.length + SPARE;
      bodies = stage.bodies.filter(b => (b.type ?? 'dynamic') === 'dynamic').length;
      label();
      rapierPoses = new THREE.StorageInstancedBufferAttribute(new Float32Array(room * 8), 4);
      const ready = new Promise<void>((done, failed) => { built = { run: mine, done, failed }; });
      tell({ type: 'build', run: mine, id: current.id, n, dt: DT, sleep: sleep.checked, spare: SPARE });
      const made = await AvbdSide.create(stage, { renderer: right.renderer, dt: DT, sleep: sleep.checked, spare: SPARE });
      await ready.catch(e => { made.destroy(); throw e; });
      if (mine !== run) { made.destroy(); return; }
      const stay = { at: [0, 0, 0] as [number, number, number], turn: [0, 0, 0, 1] as [number, number, number, number] };
      left.view = new StageView(stage, stage.bodies.map((b, slot) => [{ slot, ...stay, parts: b.parts }]), { attribute: rapierPoses, stride: 2, turn: 1 }, SPARE);
      const record = made.world.bodyAttribute!, stride = record.count / made.world.solver.bodyCapacity;
      right.view = new StageView(stage, made.bodies.map(b => b.map(p => ({ slot: p.body.index, at: p.at, turn: p.turn, parts: p.parts }))), { attribute: record, stride, turn: 1 }, SPARE);
      for (const s of sides) frameAll(s, stage);
      await Promise.all(sides.map(s => s.renderer.compileAsync(s.view!.scene, s.camera)));
      await made.world.read(); // the pipelines are ready before the clock starts
      avbd = made;
      pace = new Pace(DT);
      behind = 0;
      say('');
      resume();
    }).catch((e: unknown) => { say(e instanceof Error ? e.message : String(e)); console.error(e); });
    return building;
  }
  function resume(): void {
    pace.restart(performance.now());
    tell({ type: 'play', on: playing });
    play.textContent = playing ? 'Pause' : 'Play';
  }

  // --- Throw a ball into both: a click, not a drag
  function throwBall(from: Side, x: number, y: number): void {
    if (!avbd || thrown >= SPARE) return;
    thrown++;
    const box = from.canvas.getBoundingClientRect(), ray = new THREE.Raycaster();
    ray.setFromCamera(new THREE.Vector2(((x - box.left) / box.width) * 2 - 1, 1 - ((y - box.top) / box.height) * 2), from.camera);
    const reach = from.camera.position.distanceTo(from.controls.target), radius = reach * 0.022, d = ray.ray.direction;
    const at = ray.ray.at(reach * 0.25, new THREE.Vector3()), speed = Math.min(reach * 1.1, 60);
    // Aimed at the point under the pointer: up by what it falls on the way there
    const { gravity: g, bodies: all } = current.build(current.counts[0]), late = (reach * 0.75) / speed / 2;
    const heaviest = all.reduce((m, b) => Math.max(m, b.density ?? 1), 0);
    const body: BodySpec = { parts: [{ shape: { kind: 'ball', radius } }], at: at.toArray(), velocity: [d.x * speed - g[0] * late, d.y * speed - g[1] * late, d.z * speed - g[2] * late], density: heaviest * 4, color: 0x2b2f36 };
    const [piece] = avbd.add(body), index = avbd.bodies.length - 1;
    right.view!.add(body, [{ slot: piece.body.index, at: piece.at, turn: piece.turn, parts: piece.parts }], index);
    left.view!.add(body, [{ slot: index, at: [0, 0, 0], turn: [0, 0, 0, 1], parts: body.parts }], index);
    tell({ type: 'add', body });
  }
  for (const s of sides) {
    let down: { x: number; y: number } | null = null;
    s.canvas.addEventListener('pointerdown', e => { down = e.button === 0 ? { x: e.clientX, y: e.clientY } : null; });
    s.canvas.addEventListener('pointerup', e => { if (down && Math.hypot(e.clientX - down.x, e.clientY - down.y) < 4) throwBall(s, e.clientX, e.clientY); down = null; });
  }

  // --- Words
  const whole = (v: number) => v.toLocaleString('en-US');
  function label(): void {
    const own = n === current.own;
    $('count').textContent = `${whole(bodies)} bodies${own ? ", Rapier's own size" : ''}`;
    $('size-row').hidden = current.counts.length < 2;
    size.max = String(current.counts.length - 1);
    size.value = String(current.counts.indexOf(n));
    size.setAttribute('aria-valuetext', `${n} ${current.unit}`);
    $('note').textContent = current.note ?? '';
    pick.value = current.id;
    for (const b of document.querySelectorAll<HTMLButtonElement>('#demos button')) b.setAttribute('aria-current', String(b.value === current.id));
    const q = new URLSearchParams({ demo: current.id, ...(own ? {} : { n: String(n) }), ...(sleep.checked ? {} : { sleep: '0' }) });
    history.replaceState(null, '', `${location.pathname}?${q}`);
  }
  const speed = (id: string, ms: number, rate: number) => {
    $(`${id}-ms`).textContent = Number.isFinite(ms) ? `${ms < 10 ? ms.toFixed(1) : Math.round(ms)} ms a step` : '–';
    const slow = rate < 0.95;
    $(`${id}-pace`).textContent = !playing || !Number.isFinite(rate) ? '' : slow ? `${rate.toFixed(2)}× real time` : 'real time';
    $(`${id}-pace`).className = slow ? 'slow' : '';
  };

  // --- Controls
  const choose = (id: string) => { current = DEMOS.find(d => d.id === id)!; n = current.own; void build(); };
  for (const group of new Set(DEMOS.map(d => d.group))) {
    const title = document.createElement('h2'), options = document.createElement('optgroup');
    title.textContent = options.label = group;
    $('demos').append(title);
    for (const d of DEMOS.filter(x => x.group === group)) {
      const b = document.createElement('button');
      b.type = 'button'; b.value = d.id; b.textContent = d.name;
      b.onclick = () => choose(d.id);
      $('demos').append(b);
      options.append(new Option(d.name, d.id));
    }
    pick.append(options);
  }
  $('waiting').append(...WAITING.map(w => { const li = document.createElement('li'), b = document.createElement('b'); b.textContent = w.name; li.append(b, `Needs ${w.needs}`); return li; }));
  pick.onchange = () => choose(pick.value);
  size.onchange = () => { n = current.counts[Number(size.value)]; void build(); };
  size.oninput = () => { $('count').textContent = `${whole(current.counts[Number(size.value)])} ${current.unit}`; };
  sleep.onchange = () => void build();
  $('again').onclick = () => void build();
  play.onclick = () => { playing = !playing; resume(); };
  addEventListener('keydown', e => {
    if (e.target instanceof HTMLInputElement || e.target instanceof HTMLSelectElement || e.metaKey || e.ctrlKey) return;
    if (e.key === ' ') { e.preventDefault(); play.click(); } else if (e.key === 'r') void build();
  });

  // --- Every frame
  let shown = 0, manual = false;
  const draw = () => { for (const s of sides) if (s.view) { s.controls.update(); s.renderer.render(s.view.scene, s.camera); } };
  function frame(now: number): void {
    requestAnimationFrame(frame);
    if (manual) return;
    if (avbd && playing && behind < BEHIND) {
      const steps = Math.min(pace.due(now), 4);
      for (let i = 0; i < steps; i++) stepAvbd();
      if (steps) { behind++; void queue.onSubmittedWorkDone().then(() => { behind--; }); }
      if (avbd.world.error) { say(`three-avbd: ${avbd.world.error.message}`); playing = false; resume(); }
    }
    draw();
    if (now - shown > 250) { shown = now; speed('rapier', rapier.ms, rapier.pace); speed('avbd', pace.ms, pace.rate); }
  }
  requestAnimationFrame(frame);

  // For the checks and the film (scripts and the console)
  Object.assign(window, { demos: {
    DEMOS, sides, build, draw,
    choose: (id: string, count?: number) => { current = DEMOS.find(d => d.id === id)!; n = count ?? current.own; return build(); },
    get state() { return { demo: current.id, n, bodies, rapier: { steps: rapier.steps, ms: rapier.ms, pace: rapier.pace }, avbd: { steps: avbd?.steps ?? 0, ms: pace.ms, pace: pace.rate }, status: status.textContent }; },
    get avbd() { return avbd; },
    get rapierPoses() { return rapierPoses?.array; },
    /** Take the frame loop: the caller steps and draws. */
    set manual(on: boolean) { manual = on; if (on) tell({ type: 'play', on: false }); },
    /** Both engines, `count` steps; resolves when both have their poses. */
    async step(count: number) {
      const steps = rapier.steps + count, arrived = new Promise<void>(done => { waited = { steps, done }; });
      tell({ type: 'steps', count });
      for (let i = 0; i < count; i++) stepAvbd();
      await Promise.all([arrived, queue.onSubmittedWorkDone()]);
    },
    throwBall,
  } });
  await build();
}
start().catch((e: unknown) => { say(e instanceof Error ? e.message : String(e)); console.error(e); });
