// Two synchronized WebGPU runs. In both the blade is a prescribed
// kinematic collider. Only the second World sweeps its orientation.
import * as T from 'three/webgpu';
import { RoundedBoxGeometry } from 'three/addons/geometries/RoundedBoxGeometry.js';
import { convexHull, recommendedLimits, World, type Vec3 } from 'three-avbd';
// @ts-expect-error Shared studio lighting from the car example.
import { createLook } from './car/look.mjs';
import knock from './car/sounds/metal-dent-1.mp3';
import strike from './car/sounds/metal-dent-3.mp3';

const params = new URLSearchParams(location.search);
const manual = params.has('manual');
const round = params.has('round');
const el = (id: string) => document.getElementById(id)!;
const time = el('time') as HTMLInputElement;
const axis = new T.Vector3(0, 1, 0);
const angle = 0.8;
const slug: Vec3 = [0.14, 0.16, 0.16];
const arm: Vec3 = [2, 0.16, 0.09];
const yToX = new T.Quaternion().setFromAxisAngle(new T.Vector3(0, 0, 1), -Math.PI / 2);
const xToY = yToX.clone().invert();
const orbit = 0.87, ball = 0.085, cap = 0.07;
function radii(split: boolean) {
  if (round) return split ? [orbit, 1.11] : [0.5, 0.67, 0.835, 1.11];
  return split ? [0.68, 0.835, 0.99, 1.145] : [0.825, 1.145];
}
const block = ([x, y, z]: Vec3) => convexHull([-x / 2, x / 2].flatMap(a =>
  [-y / 2, y / 2].flatMap(b => [a, b, -z / 2, a, b, z / 2])))!;
const target = block(slug), blade = block(arm), part = block([0.88, arm[1], arm[2]]);

async function run(renderer: T.WebGPURenderer, split: boolean, rotation: boolean) {
  const world = await World.create({ renderer, maxBodies: 12, gravity: [0, 0, 0], dt: 1 / 60,
    ccd: { minSpeed: 1 }, ccdRotation: rotation, contactMargin: 0.001, iterations: 16, requireHulls: !round });
  try {
    // qadd advances by 2 atan(w dt / 2). Both endpoints are clear.
    const pose = { fixed: true, friction: 0, rotation: new T.Quaternion().setFromAxisAngle(axis, -angle).toArray(),
      angularVelocity: [0, 120 * Math.tan(angle), 0] as Vec3 };
    const rotor = round
      ? split ? world.addCompound({ ...pose, parts: [-orbit, orbit].map(x =>
        ({ shape: 'sphere', radius: ball, position: [x, 0, 0] as Vec3 })) })!
        : world.addCapsule({ ...pose, halfLength: 1 - cap, radius: cap,
          rotation: new T.Quaternion(...pose.rotation).multiply(yToX).toArray() })!
      : split ? world.addCompound({ ...pose, parts: [-0.56, 0.56].map(x =>
        ({ shape: 'hull', hull: part, position: [x, 0, 0] as Vec3 })) })! : world.addHull({ ...pose, shape: blade })!;
    const reach = round ? (split ? ball : cap) : arm[2] / 2;
    const loads = [-1, 1].flatMap(s => radii(split).map(r => {
      const load = { position: [s * r, 0, -s * (reach + slug[2] / 2)] as Vec3, friction: 0, density: 500 };
      return round ? world.addBox({ ...load, size: slug })! : world.addHull({ ...load, shape: target })!;
    }));
    const bodies = [rotor, ...loads];
    const read = () => bodies.map(b => {
      const q = new T.Quaternion(...b.rotation);
      // The capsule's local Y runs along the shaft. Draw all rotors along X.
      if (b === rotor && round && !split) q.multiply(xToY);
      return { p: new T.Vector3(...b.position), q };
    });
    const start = read();
    world.step();
    await world.read();
    const hit = read();
    rotor.set({ angularVelocity: [0, 0, 0] });
    world.step();
    await world.read();
    if ((await world.readContactStorage()).overflowSteps) throw new Error('Contact storage overflowed');
    return [start, hit, read()];
  } finally { world.destroy(); }
}

function surface(color: number, metalness = 0.55, roughness = 0.32) {
  return new T.MeshStandardMaterial({ color, metalness, roughness });
}
const base = surface(0x303c40), steel = surface(0xc2c6bf, 0.84, 0.24), black = surface(0x11191c, 0.2, 0.55);
const paint = surface(0xeb5a12, 0.42, 0.23), blue = surface(0x048783, 0.52, 0.21), ivory = surface(0xe7ded0, 0.35);
const green = surface(0x7eedb9, 0.16), grey = surface(0x929b9a);
const shapes = new Map<string, T.BufferGeometry>();
function place(g: T.Object3D, geo: T.BufferGeometry, mat: T.Material, x: number, y: number, z: number) {
  const m = new T.Mesh(geo, mat);
  m.position.set(x, y, z);
  m.castShadow = m.receiveShadow = true;
  g.add(m);
  return m;
}
function box(g: T.Object3D, size: Vec3, mat: T.Material, x: number, y: number, z: number, bevel = 0.008) {
  const key = [...size, bevel].join();
  if (!shapes.has(key)) shapes.set(key, new RoundedBoxGeometry(...size, 2, bevel));
  return place(g, shapes.get(key)!, mat, x, y, z);
}
function disc(g: T.Object3D, r: number, y: number, h: number, mat: T.Material, x = 0, z = 0, count = 128) {
  const key = [r, h, count].join();
  if (!shapes.has(key)) shapes.set(key, new T.CylinderGeometry(r, r, h, count));
  return place(g, shapes.get(key)!, mat, x, y, z);
}
function dial(tint: T.Material) {
  const g = new T.Group();
  disc(g, 1.285, -0.165, 0.12, steel);
  disc(g, 1.264, -0.12, 0.048, black);
  disc(g, 1.195, -0.103, 0.026, base);
  const face = document.createElement('canvas');
  face.width = face.height = 2048;
  const c = face.getContext('2d')!;
  c.translate(1024, 1024);
  const shade = c.createRadialGradient(-200, -300, 20, 0, 0, 1090);
  shade.addColorStop(0, '#435257'); shade.addColorStop(1, '#1f292e');
  c.fillStyle = shade; c.fillRect(-1024, -1024, 2048, 2048);
  for (const r of [215, 360, 553, 760, 800, 930, 954, 992]) {
    c.beginPath(); c.arc(0, 0, r, 0, Math.PI * 2);
    c.lineWidth = r === 800 ? 4 : 2; c.strokeStyle = r === 800 ? '#849496' : '#627277'; c.stroke();
  }
  for (let i = 0; i < 180; i++) {
    c.fillStyle = i % 5 === 0 ? '#edf0dd' : '#8a989c';
    const h = i % 15 === 0 ? 68 : i % 5 === 0 ? 43 : 22;
    c.fillRect(-2, -922, i % 5 === 0 ? 6 : 3, h);
    c.rotate(Math.PI / 90);
  }
  const map = new T.CanvasTexture(face);
  map.colorSpace = T.SRGBColorSpace;
  const faceMat = new T.MeshStandardMaterial({ map, metalness: 0.3, roughness: 0.45 });
  const plate = place(g, new T.CircleGeometry(1.19, 160), faceMat, 0, -0.088, 0);
  plate.rotation.x = -Math.PI / 2;
  for (let i = 0; i < 12; i++) {
    const x = 1.23 * Math.cos(i * Math.PI / 6), z = 1.23 * Math.sin(i * Math.PI / 6);
    disc(g, 0.021, -0.094, 0.009, steel, x, z, 24);
    disc(g, 0.01, -0.088, 0.004, black, x, z, 6);
  }
  for (const sign of [-1, 1]) box(g, [0.23, 0.005, 0.019], tint, 0, -0.088, sign * 1.22, 0.002);
  return g;
}
function mechanism(split: boolean) {
  const g = new T.Group(), rotor = new T.Group();
  g.add(rotor);
  if (round && !split) place(rotor, new T.CapsuleGeometry(cap, 2 * (1 - cap), 16, 48), ivory, 0, 0, 0).quaternion.copy(yToX);
  for (const sign of [-1, 1]) {
    if (round) {
      if (split) {
        // The carrier sits above the targets. Only the two weights collide.
        box(rotor, [orbit, 0.036, 0.057], steel, sign * orbit / 2, 0.111, 0);
        disc(rotor, 0.029, 0.095, 0.071, black, sign * orbit, 0);
        place(rotor, new T.SphereGeometry(ball, 48, 28), ivory, sign * orbit, 0, 0);
      } else {
        for (let j = 0; j < 3; j++) disc(rotor, cap + 0.001, 0, 0.018, black, sign * (0.82 + 0.04 * j)).quaternion.copy(yToX);
      }
      continue;
    }
    const l = split ? 0.88 : 1;
    box(rotor, [l, arm[1], arm[2]], ivory, sign * (1 - l / 2), 0, 0);
    box(rotor, [0.55, 0.008, 0.031], steel, sign * 0.54, 0.081, 0, 0.003);
    for (let i = 0; i < 3; i++) box(rotor, [0.022, 0.006, 0.077], black, sign * (0.865 + i * 0.04), 0.081, 0, 0.002);
  }
  disc(rotor, 0.214, 0, 0.16, black);
  disc(rotor, 0.192, 0.079, 0.039, steel);
  disc(rotor, 0.154, 0.105, 0.025, base);
  disc(rotor, 0.093, 0.135, 0.042, steel, 0, 0, 6);
  disc(rotor, 0.05, 0.159, 0.01, black, 0, 0, 6);
  for (let i = 0; i < 6; i++) disc(rotor, 0.012, 0.12, 0.008, steel, 0.13 * Math.cos(i * Math.PI / 3), 0.13 * Math.sin(i * Math.PI / 3), 16);
  const loads = [-1, 1].flatMap(s => radii(split).map(r => {
    const m = new T.Group();
    g.add(m);
    box(m, slug, r > 1 ? grey : s < 0 ? blue : paint, 0, 0, 0, 0.013);
    disc(m, 0.049, 0.08, 0.008, black, 0, 0, 48);
    disc(m, 0.039, 0.086, 0.009, steel, 0, 0, 36);
    disc(m, 0.018, 0.091, 0.002, black, 0, 0, 6);
    return m;
  }));
  return { g, pieces: [rotor, ...loads] };
}

async function main() {
  const renderer = new T.WebGPURenderer({ canvas: el('view') as HTMLCanvasElement, requiredLimits: await recommendedLimits() });
  await renderer.init();
  const scene = new T.Scene(), camera = new T.PerspectiveCamera(25, 1, 0.05, 38);
  const look = createLook({ renderer, scene, camera, look: { look: 'studio', haze: 0.001, bearing: -0.62, grain: 0.004, contact: 0.7 },
    center: [0, 0, 0], radius: 3.2 });
  box(scene, [22, 0.18, 22], black, 0, -0.316, 0);
  const dials = [dial(ivory), dial(green)];
  type Run = ReturnType<typeof mechanism> & { poses: Awaited<ReturnType<typeof run>>; rotation: boolean };
  const sets: Run[][] = [];
  for (const split of [false, true]) {
    const runs = [];
    for (const rotation of [false, true]) {
      const poses = await run(renderer, split, rotation);
      const model = mechanism(split);
      dials[Number(rotation)].add(model.g);
      runs.push({ ...model, poses, rotation });
    }
    sets.push(runs);
  }
  scene.add(...dials);
  const portrait = matchMedia('(max-aspect-ratio: 1/1)');
  let redraw = 12;
  function resize() {
    el('linear').textContent = portrait.matches ? 'TOP · LINEAR' : 'LEFT · LINEAR';
    el('angular').textContent = portrait.matches ? 'BOTTOM · ROTATION' : 'RIGHT · ROTATION';
    camera.aspect = innerWidth / innerHeight;
    camera.updateProjectionMatrix();
    renderer.setPixelRatio(manual ? 1 : Math.min(2, devicePixelRatio));
    renderer.setSize(innerWidth, innerHeight, false);
    for (const [i, g] of dials.entries()) {
      // Leave space for a displaced outer block between the two dials.
      const d = (i ? 1 : -1) * (round && !portrait.matches ? 1.5 : 1.35);
      g.position.set(portrait.matches ? 0 : d, 0, portrait.matches ? d : 0);
    }
    redraw = 12;
  }
  resize();
  addEventListener('resize', resize);
  const inv = new T.Quaternion(), v = new T.Vector3();
  function draw(t: number, split: boolean) {
    const step = Math.min(1, Math.floor(t)), f = t - step;
    for (const [k, runs] of sets.entries()) for (const { g, pieces, poses, rotation } of runs) {
      g.visible = k === Number(split);
      if (!g.visible) continue;
      const a = poses[step], b = poses[step + 1];
      const arm = pieces[0];
      arm.quaternion.slerpQuaternions(a[0].q, b[0].q, f);
      for (let j = 1; j < pieces.length; j++) {
        const part = pieces[j];
        // These targets first touch halfway through the step. A face or
        // shaft carries the load around the arc. A ball sends it along
        // the tangent. Both replays land on the measured GPU poses.
        if (step === 0 && rotation && a[j].p.distanceToSquared(b[j].p) > 1e-6) {
          const u = Math.max(0, 2 * f - 1);
          if (round && split) part.position.lerpVectors(a[j].p, b[j].p, u);
          else {
            inv.copy(b[0].q).invert();
            v.copy(b[j].p).applyQuaternion(inv);
            part.position.lerpVectors(a[j].p, v, u);
            if (u > 0) part.position.applyQuaternion(arm.quaternion);
          }
          part.quaternion.slerpQuaternions(a[j].q, b[j].q, u);
        } else {
          part.position.lerpVectors(a[j].p, b[j].p, f);
          part.quaternion.slerpQuaternions(a[j].q, b[j].q, f);
        }
      }
    }
    const tilt = Math.sin(t * Math.PI / 2);
    const short = !manual && innerHeight <= 530;
    const distance = portrait.matches ? Math.max(16.2, 6.8 / camera.aspect) : Math.max(short ? 8.25 : 7.05, (round ? 14.1 : 12.85) / camera.aspect);
    const height = 1 + 0.33 * Math.max(0, t - 1.1) ** 2;
    camera.position.set(0.045 * Math.cos(t * Math.PI / 2), distance * height, distance * (portrait.matches ? 0.08 : split ? 0.43 - 0.14 * tilt : 0.15));
    camera.lookAt(0, 0, 0.04);
    look.render();
  }
  let playing = !matchMedia('(prefers-reduced-motion: reduce)').matches;
  let split = false, sound = false, t = playing ? 0 : 1;
  const other = el('other') as HTMLAnchorElement;
  const url = new URL(location.href);
  if (round) url.searchParams.delete('round');
  else url.searchParams.set('round', '1');
  other.href = url.href;
  other.textContent = round ? 'Blades' : 'Round rotors';
  const samples = [new Audio(knock), new Audio(strike)];
  const update = () => {
    redraw = 12;
    time.value = String(t);
    const names = round ? ['Capsule', 'Orbiting spheres'] : ['Solid rotor', 'Split rotor'];
    el('title').textContent = names[Number(split)] + ' · 92° per step';
    el('play').textContent = playing ? 'Pause' : 'Play';
    el('switch').textContent = names[Number(!split)];
  };
  el('play').onclick = () => { playing = !playing; update(); };
  el('switch').onclick = () => { split = !split; t = 0; update(); };
  time.oninput = () => { playing = false; t = time.valueAsNumber; update(); };
  el('audio').onclick = () => {
    sound = !sound;
    el('audio').textContent = sound ? 'Sound on' : 'Sound off';
    el('audio').setAttribute('aria-pressed', String(sound));
    if (!sound) for (const sample of samples) sample.pause();
  };
  update();
  el('error').textContent = '';
  if (manual) {
    Object.assign(window, { rotor: { draw, renderer, sets } });
  } else {
    let last = 0;
    renderer.setAnimationLoop((now: number) => {
      if (playing) {
        const before = t;
        t += Math.min(0.05, (now - last) / 1000) / 3;
        if (t > 2) { t -= 2; split = !split; update(); }
        if (sound && before < 0.5 && t >= 0.5) {
          const sample = samples[Number(split)];
          sample.currentTime = 0;
          void sample.play().catch(() => {});
        }
        time.value = String(t);
      }
      last = now;
      if (!playing && redraw === 0) return;
      if (redraw > 0) redraw--;
      el('ms').textContent = (t * 1000 / 60).toFixed(1) + ' ms';
      draw(t, split);
    });
  }
  if (import.meta.env.DEV && ['localhost', '127.0.0.1'].includes(location.hostname) && params.has('review')) {
    const review = document.createElement('script');
    review.type = 'module';
    review.src = 'http://127.0.0.1:4100/review.js';
    document.head.append(review);
  }
}
main().catch((e: Error) => { el('error').textContent = e.message; console.error(e); });
