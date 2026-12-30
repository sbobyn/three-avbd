// The page for examples/car.html: input, the clock, the chase camera. Physics: car-scene.ts. Drawing: car-view.ts.
import * as THREE from 'three/webgpu';
import { recommendedLimits, World } from 'three-avbd';
// @ts-expect-error plain JavaScript
import { createLook } from './car/look.mjs';
import { CarFx } from './car-fx.ts';
import { CarSound, type Levels } from './car-sound.ts';
import { blockMesh, CarView, ground, hills, lapse, loadSkin, poses } from './car-view.ts';
import { buildYard, Car, type Controls } from './car-scene.ts';

const RATE = 240, DT = 1 / RATE;
const $ = <T extends HTMLElement>(id: string) => document.getElementById(id) as T;
const params = new URLSearchParams(location.search);

async function main() {
  const canvas = $<HTMLCanvasElement>('view');
  const renderer = new THREE.WebGPURenderer({ canvas, antialias: false, requiredLimits: await recommendedLimits() });
  await renderer.init();
  const camera = new THREE.PerspectiveCamera(50, 1, 0.1, 900), skin = await loadSkin();
  let scene: THREE.Scene, world: World, car: Car, view: CarView, fx: CarFx, look: { render(): void; focus(p: THREE.Vector3): void; dispose(): void; uniforms: { toSun: { value: THREE.Vector3 } } };
  const at = new THREE.Vector3(), forward = new THREE.Vector3(), eye = new THREE.Vector3(), aim = new THREE.Vector3();

  async function build() {
    look?.dispose();
    fx?.dispose();
    world?.destroy();
    scene = new THREE.Scene();
    world = await World.create({ renderer, maxBodies: 1400, dt: DT, iterations: Number(params.get('its') ?? 5), bodyFrameInertia: true, sharedFrictionPenalty: true, startAtRestHeldUp: true });
    world.addBox({ size: [400, 1, 400], position: [0, -0.5, 0], fixed: true, friction: 1 });
    car = new Car(world, [0, 0.01, 0], 'sphere');
    const yard = buildYard(world), of = poses(world);
    view = await CarView.create(world, car);
    scene.add(ground(700), hills(), view.group, ...yard.sets.filter((s) => s.bodies.length).map((s) => blockMesh(of, s, skin)));
    look = createLook({ renderer, scene, camera, look: { look: params.get('look') ?? 'golden', hour: Number(params.get('hour') ?? 16.7), bearing: Number(params.get('sun') ?? 2.5) }, center: [0, 0, 20], radius: 26 });
    fx = new CarFx(renderer, car, yard.sets, look.uniforms.toSun.value);
    scene.add(fx.group);
    world.onBreak((joint) => fx.gave(joint));
    await world.read();
    place(1);
  }

  /** The camera behind the car. `ease` 1 puts it there at once. */
  function place(ease: number) {
    at.set(...car.chassis.position);
    forward.set(...car.forward).setY(0).normalize();
    const speed = Math.abs(car.speed);
    const want = at.clone().addScaledVector(forward, -(7.2 + speed * 0.06)).setY(2.5 + speed * 0.012);
    eye.lerp(want, ease);
    aim.lerp(at.clone().addScaledVector(forward, 3.2).setY(1.25), Math.min(1, ease * 1.6));
    camera.position.copy(eye);
    camera.fov = 50 + Math.min(14, speed * 0.45);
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

  const held = new Set<string>(), input: Controls = { throttle: 0, brake: 0, steer: 0 };
  const down = (...codes: string[]) => codes.some((c) => held.has(c));
  function read() {
    const go = down('KeyW', 'ArrowUp'), back = down('KeyS', 'ArrowDown');
    // S brakes a car that is rolling forward, then backs it up
    const stopping = (back && car.speed > 1) || (go && car.speed < -1);
    input.throttle = stopping ? 0 : go ? 1 : back ? -1 : 0;
    input.brake = down('Space') || stopping ? 1 : 0;
    input.steer = (down('KeyD', 'ArrowRight') ? 1 : 0) - (down('KeyA', 'ArrowLeft') ? 1 : 0);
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
    if (e.code === 'KeyR' && !busy) { busy = true; void build().finally(() => { busy = false; owed = 0; }); }
    if (['KeyW', 'ArrowUp'].includes(e.code)) document.body.classList.add('quiet');
  });
  addEventListener('keyup', (e) => held.delete(e.code));
  addEventListener('blur', () => held.clear());
  const fit = () => { renderer.setPixelRatio(Math.min(devicePixelRatio, 2)); renderer.setSize(innerWidth, innerHeight, false); camera.aspect = innerWidth / innerHeight; camera.updateProjectionMatrix(); };
  addEventListener('resize', fit);
  fit();

  function advance(steps: number, given?: Controls) {
    if (given) Object.assign(input, given); else read();
    view.braking.value = input.brake;
    for (let i = 0; i < steps; i++) { car.drive(input, DT); world.step(); }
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
  await world.device?.queue.onSubmittedWorkDone();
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
    void world.read().catch((e: unknown) => { if (!busy) throw e; });
    fx.update(felt);
    felt = 0;
    place(1 - Math.exp(-dt * 7));
    $('speed').firstElementChild!.textContent = String(Math.round(Math.abs(car.speed) * 3.6));
    if (sound) {
      const ctx = sound.ctx, at = ctx.currentTime + 0.01;
      sound.set(levels(slow ? 0.2 : 1), at);
      for (const cue of fx.cues) sound.cue(cue, at);
    }
    render();
  });
  // For films and checks: step by hand
  Object.assign(window, { drive: { get car() { return car; }, get world() { return world; }, get fx() { return fx; }, CarSound, levels, renderer, camera, advance, place, build, read: () => world.read(), render, eye, aim } });
}

main().catch((e: unknown) => { console.error(e); $('status').textContent = e instanceof Error ? e.message : String(e); });
