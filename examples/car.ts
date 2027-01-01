// The page for examples/car.html: input, the clock, the chase camera. Physics: car-scene.ts. Drawing: car-view.ts.
import * as THREE from 'three/webgpu';
import { type QuerySnapshot, recommendedLimits, World } from 'three-avbd';
// @ts-expect-error plain JavaScript
import { createLook } from './car/look.mjs';
import { CarFx } from './car-fx.ts';
import { CarSound, type Levels } from './car-sound.ts';
import { OnFoot, type Stride } from './car-walk.ts';
import { blockMesh, bridgeView, CarView, ground, hills, lapse, loadSkin, poses } from './car-view.ts';
import { BRIDGE, buildRoad, buildYard, Car, type Controls } from './car-scene.ts';

const RATE = 240, DT = 1 / RATE;
const $ = <T extends HTMLElement>(id: string) => document.getElementById(id) as T;
const params = new URLSearchParams(location.search);
const road = params.get('road');
const surface = road === 'mesh' || road === 'heightfield' || road === 'bridge' ? road : 'flat';
for (const link of document.querySelectorAll<HTMLAnchorElement>('#links a[data-road]')) {
  const url = new URL(location.href);
  url.searchParams.set('road', link.dataset.road!);
  link.href = url.href;
  if (link.dataset.road === surface) link.setAttribute('aria-current', 'page');
}

async function main() {
  const canvas = $<HTMLCanvasElement>('view');
  const renderer = new THREE.WebGPURenderer({ canvas, antialias: false, requiredLimits: await recommendedLimits() });
  await renderer.init();
  const camera = new THREE.PerspectiveCamera(50, 1, 0.1, 900), skin = await loadSkin();
  let scene: THREE.Scene, world: World, car: Car, view: CarView, fx: CarFx, foot: OnFoot, seen: QuerySnapshot | null = null, look: { render(): void; focus(p: THREE.Vector3): void; dispose(): void; uniforms: { toSun: { value: THREE.Vector3 } } };
  const at = new THREE.Vector3(), forward = new THREE.Vector3(), eye = new THREE.Vector3(), aim = new THREE.Vector3();

  async function build() {
    look?.dispose();
    fx?.dispose();
    world?.destroy();
    scene = new THREE.Scene();
    world = await World.create({ renderer, maxBodies: 1400, dt: DT, iterations: Number(params.get('its') ?? 5), bodyFrameInertia: true, sharedFrictionPenalty: true, startAtRestHeldUp: true });
    const track = buildRoad(world, surface);
    car = new Car(world, [0, 0.01, 0]);
    const yard = buildYard(world), of = poses(world);
    view = await CarView.create(world, car);
    if (track?.kind === 'bridge') scene.add(bridgeView(of, track));
    scene.add(ground(700, track), hills(), view.group, ...yard.sets.filter((s) => s.bodies.length).map((s) => blockMesh(of, s, skin)));
    look = createLook({ renderer, scene, camera, look: { look: params.get('look') ?? 'golden', hour: Number(params.get('hour') ?? 16.7), bearing: Number(params.get('sun') ?? 2.5) }, center: [0, 0, 20], radius: 26 });
    fx = new CarFx(renderer, car, yard.sets, look.uniforms.toSun.value, track);
    scene.add(fx.group);
    world.onBreak((joint) => fx.gave(joint));
    foot = new OnFoot(world, car, yard.sets);
    leaving = false;
    seen?.dispose();
    seen = null;
    await read();
    place(1);
    hint('drive');
  }

  /** What the walker sees of the scene, and every pose drawn. */
  async function read() {
    const of = world;
    if (!foot.out && !leaving) { await of.read(); return; }
    const scene = await of.querySnapshot();
    if (of !== world) return scene.dispose();
    seen?.dispose();
    seen = scene;
  }

  const KEYS = {
    drive: 'W A S D or arrows to drive   Space brakes   E get out   T slow motion   R again   M sound',
    walk: 'W A S D to walk   Shift runs   Space jumps   Drag or click to look   T slow motion   R again',
  };
  let shown = 0;
  function hint(which: keyof typeof KEYS) {
    $('keys').textContent = KEYS[which];
    document.body.classList.toggle('walking', which === 'walk');
    document.body.classList.remove('quiet');
    shown = performance.now();
  }

  let leaving = false;
  /** Out of the truck once it has stopped, or back into it. */
  function swap() {
    if (!foot.out) { leaving = !leaving; seen?.dispose(); seen = null; }
    else if (foot.near) { foot.enter(); document.exitPointerLock?.(); hint('drive'); }
  }
  function alight() {
    if (!leaving || !seen || Math.abs(car.speed) > 0.6) return;
    leaving = false;
    if (foot.leave(seen)) { blend = 0; from.copy(camera.position); facing.copy(camera.quaternion); hint('walk'); }
  }

  /** From behind the truck into the walker's eyes: 0 to 1. */
  let blend = 1;
  const from = new THREE.Vector3(), facing = new THREE.Quaternion();
  function eyes(dt: number) {
    foot.view(camera, dt);
    if (blend < 1) {
      blend = Math.min(1, blend + dt / 0.9);
      const s = blend * blend * (3 - 2 * blend);
      camera.position.lerpVectors(from, camera.position, s);
      camera.quaternion.slerpQuaternions(facing, camera.quaternion, s);
    }
    camera.updateMatrixWorld();
    // Getting back in, the chase camera starts from here
    eye.copy(camera.position);
    aim.set(0, 0, -6).applyQuaternion(camera.quaternion).add(camera.position);
    look.focus(at.set(...foot.who.position));
  }

  /** The camera behind the car. `ease` 1 puts it there at once. */
  function place(ease: number) {
    at.set(...car.chassis.position);
    forward.set(...car.forward).setY(0).normalize();
    const speed = Math.abs(car.speed);
    // See the fulcrum ahead and keep the deck in view as the nose lifts.
    const crossing = surface === 'bridge' ? THREE.MathUtils.smoothstep(26 - Math.abs(at.z - BRIDGE.z), 0, 14) : 0;
    const rise = crossing * Math.max(0, at.y - 0.78);
    const want = at.clone().addScaledVector(forward, -(7.2 + speed * 0.06)).setY(2.5 + speed * 0.012 + crossing + rise);
    eye.lerp(want, ease);
    aim.lerp(at.clone().addScaledVector(forward, 3.2).setY(1.25 + rise), Math.min(1, ease * 1.6));
    camera.position.copy(eye);
    // Eased as well: a wall takes a quarter of the speed at once
    camera.fov += (50 + Math.min(14, speed * 0.45) - camera.fov) * ease;
    camera.lookAt(aim);
    camera.updateProjectionMatrix();
    look.focus(at);
  }

  /** What sounds all the time, as last read. */
  function levels(rate: number): Levels {
    const speed = Math.abs(car.speed), right = new THREE.Vector3().setFromMatrixColumn(camera.matrixWorld, 0);
    // Gears: the note climbs, and drops back at each
    const gear = speed < 7 ? speed / 7 : speed < 14 ? 0.45 + ((speed - 7) / 7) * 0.5 : 0.55 + Math.min(0.5, (speed - 14) / 16);
    const load = Math.abs(input.throttle);
    return { at: [...car.chassis.position], velocity: [...car.chassis.velocity], rev: Math.max(0.07, gear * 0.8 + load * 0.16), load, speed, slide: fx.slide, rate, ear: { at: camera.position.toArray(), right: right.toArray() } };
  }
  let sound: CarSound | null = null;
  function hear() {
    if (sound) return;
    const ctx = new AudioContext();
    sound = new CarSound(ctx);
    void sound.load();
  }

  const held = new Set<string>(), input: Controls = { throttle: 0, brake: 0, steer: 0 }, stride: Stride = { forward: 0, right: 0, run: false, jump: false };
  const down = (...codes: string[]) => codes.some((c) => held.has(c));
  function steer() {
    const go = down('KeyW', 'ArrowUp'), back = down('KeyS', 'ArrowDown');
    // S brakes a car that is rolling forward, then backs it up
    const stopping = (back && car.speed > 1) || (go && car.speed < -1);
    input.throttle = stopping ? 0 : go ? 1 : back ? -1 : 0;
    input.brake = down('Space') || stopping ? 1 : 0;
    input.steer = (down('KeyD', 'ArrowRight') ? 1 : 0) - (down('KeyA', 'ArrowLeft') ? 1 : 0);
    if (leaving) Object.assign(input, { throttle: 0, brake: 1 });
  }
  function walk() {
    Object.assign(input, { throttle: 0, brake: 1, steer: 0 });
    stride.forward = (down('KeyW', 'ArrowUp') ? 1 : 0) - (down('KeyS', 'ArrowDown') ? 1 : 0);
    stride.right = (down('KeyD') ? 1 : 0) - (down('KeyA') ? 1 : 0);
    stride.run = down('ShiftLeft', 'ShiftRight');
    stride.jump = down('Space');
  }
  const manual = params.has('manual');
  let slow = false, busy = false;
  addEventListener('keydown', (e) => {
    if (e.ctrlKey || e.metaKey) return;
    if (['ArrowUp', 'ArrowDown', 'ArrowLeft', 'ArrowRight', 'Space'].includes(e.code)) e.preventDefault();
    if (e.repeat) return;
    held.add(e.code);
    if (!manual) hear();
    if (e.code === 'KeyM' && sound) sound.out.gain.value = sound.out.gain.value ? 0 : 1;
    if (e.code === 'KeyT') slow = !slow;
    if (e.code === 'KeyE' && !busy) swap();
    if (e.code === 'KeyR' && !busy) { busy = true; void build().finally(() => { busy = false; owed = 0; }); }
    if (['KeyW', 'ArrowUp'].includes(e.code) && !foot.out) document.body.classList.add('quiet');
  });
  // Looking around: the locked pointer after a click, or a drag
  const turn = (x: number, y: number) => { foot.yaw -= x; foot.pitch = Math.max(-1.45, Math.min(1.45, foot.pitch - y)); };
  canvas.addEventListener('click', () => { if (foot?.out && !manual) void Promise.resolve(canvas.requestPointerLock?.()).catch(() => {}); });
  addEventListener('pointermove', (e) => { if (foot?.out && (document.pointerLockElement === canvas || e.buttons & 1)) turn(e.movementX * 0.0022, e.movementY * 0.0022); });
  addEventListener('keyup', (e) => held.delete(e.code));
  addEventListener('blur', () => held.clear());
  const fit = () => { renderer.setPixelRatio(Math.min(devicePixelRatio, 2)); renderer.setSize(innerWidth, innerHeight, false); camera.aspect = innerWidth / innerHeight; camera.updateProjectionMatrix(); };
  addEventListener('resize', fit);
  fit();

  function advance(steps: number, given?: Controls) {
    if (given) Object.assign(input, given); else if (foot.out) walk(); else steer();
    view.braking.value = foot.out ? 0 : input.brake;
    for (let i = 0; i < steps; i++) {
      car.drive(input, DT);
      if (foot.out && seen) foot.step(seen, DT, stride);
      world.step();
    }
    lapse.value += steps * DT;
  }
  function render() {
    look.render();
    lapse.value = 0;
  }

  let last = 0, owed = 0, felt = 0;
  await build();
  // The first frames compile every material: before the page says it is ready, not during the drive
  for (let i = 0; i < 2; i++) render();
  await world!.device.queue.onSubmittedWorkDone();
  $('status').textContent = '';
  if (!manual) renderer.setAnimationLoop((now: number) => {
    if (busy) { last = now; return; }
    owed += Math.min(0.05, (now - last) / 1000) * (slow ? 0.2 : 1);
    const dt = Math.min(0.05, (now - last) / 1000);
    last = now;
    const steps = Math.floor(owed / DT);
    owed -= steps * DT;
    advance(steps);
    felt += steps * DT;
    // A restart drops the World with its last read still on the way
    void read().catch((e: unknown) => { if (!busy) throw e; });
    fx.update(felt);
    felt = 0;
    alight();
    if (foot.out) {
      turn((down('ArrowRight') ? dt * 2 : 0) - (down('ArrowLeft') ? dt * 2 : 0), 0);
      eyes(dt);
      if (now - shown > 7000) document.body.classList.add('quiet');
    } else place(1 - Math.exp(-dt * 7));
    $('near').hidden = !foot.near;
    $('speed').firstElementChild!.textContent = String(Math.round(Math.abs(car.speed) * 3.6));
    if (sound) {
      const ctx = sound.ctx, at = ctx.currentTime + 0.01;
      sound.set(levels(slow ? 0.2 : 1), at);
      for (const cue of [...fx.cues, ...foot.cues]) sound.cue(cue, at);
    }
    foot.cues.length = 0;
    render();
  });
  if (import.meta.env.DEV && ['localhost', '127.0.0.1'].includes(location.hostname) && params.has('review')) {
    Object.assign(window, { __review: () => ({
      step: world.stepCount, speed: car.speed, wheel: car.corners[0].wheel.shape, road: surface, camera: camera.position.toArray(),
    }) });
    const review = document.createElement('script');
    review.type = 'module';
    review.src = 'http://127.0.0.1:4100/review.js';
    document.head.append(review);
  }

  // For films and checks: step by hand
  Object.assign(window, { drive: { get car() { return car; }, get world() { return world; }, get fx() { return fx; }, get foot() { return foot; }, CarSound, levels, renderer, camera, stride, advance, place, eyes, swap, alight, build, read, render, eye, aim } });
}

main().catch((e: unknown) => { console.error(e); $('status').textContent = e instanceof Error ? e.message : String(e); });
