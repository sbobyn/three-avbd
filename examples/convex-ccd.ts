// Two identical runs, one with continuous collision detection. Keep four GPU
// poses for each carriage so a single 1/60 s step can be inspected in detail.
import * as T from 'three/webgpu';
import { RoundedBoxGeometry } from 'three/addons/geometries/RoundedBoxGeometry.js';
import { convexHull, recommendedLimits, World, type Vec3 } from 'three-avbd';
// @ts-expect-error The studio lighting shared with the car and Any Size.
import { createLook } from './car/look.mjs';
import gateSound from './car/sounds/metal-dent-1.mp3';
import pairSound from './car/sounds/metal-dent-3.mp3';

const params = new URLSearchParams(location.search);
const manual = params.has('manual');
const el = (id: string) => document.getElementById(id)!;
const time = el('time') as HTMLInputElement;
const lane = 0.66, offset = 0.178;
const outline = (depth: number, b: number) => {
  const z = depth / 2, h = 0.18;
  return [[-h, z - b], [-h + b, z], [h - b, z], [h, z - b], [h, -z + b], [h - b, -z], [-h + b, -z], [-h, -z + b]];
};
const block = (depth: number, b: number) => convexHull(outline(depth, b).flatMap(([x, z]) => [x, -0.095, z, x, 0.095, z]))!;
const sled = block(0.61, 0.05), shoe = block(0.265, 0.04);
const plate = convexHull([-0.01, 0.01].flatMap(x => [-0.16, 0.16].flatMap(y => [x, y, -0.43, x, y, 0.43])))!;

async function run(renderer: T.WebGPURenderer, swept: boolean) {
  const world = await World.create({
    renderer, requireHulls: true, maxBodies: 8, dt: 1 / 60, gravity: [0, 0, 0],
    contactMargin: 0.002, ccd: swept ? true : null, ccdDynamic: swept,
  });
  try {
    const material = { density: 1000, friction: 0 };
    const carriage = world.addHull({ ...material, shape: sled, position: [-2.5, 0, 0], velocity: [100, 0, 0] })!;
    world.addHull({ shape: plate, fixed: true });
    // A second test on its own track, each body with two separate hulls.
    const pair = [-1, 1].map(s => world.addCompound({
      ...material, parts: [-offset, offset].map(z => ({ shape: 'hull', hull: shoe, position: [0, 0, z] as Vec3 })),
      position: [1.8 * s, 0, 3], velocity: [-72 * s, 0, 0],
    })!);
    const tracks = [carriage, ...pair].map(body => ({ body, inverse: new T.Quaternion(...body.rotation).invert() }));
    const read = () => tracks.map(({ body, inverse }, i) => ({
      p: new T.Vector3(...body.position).sub(new T.Vector3(0, 0, i ? 3 : 0)),
      q: new T.Quaternion(...body.rotation).multiply(inverse),
    }));
    const poses = [read()];
    for (let i = 0; i < 3; i++) {
      world.step();
      await world.read();
      poses.push(read());
    }
    if ((await world.readContactStorage()).overflowSteps) throw new Error('Contact storage overflowed');
    return poses;
  } finally { world.destroy(); }
}

function metal(color: number, metalness = 0.65, roughness = 0.32) {
  return new T.MeshStandardMaterial({ color, metalness, roughness });
}
const base = metal(0x343b40), steel = metal(0xb7c2c5, 0.86, 0.27), rubber = metal(0x121719, 0.12, 0.55);
const paint = metal(0xf1680d, 0.45, 0.25), blue = metal(0x087d8a, 0.46, 0.25), ivory = metal(0xf6e8c9, 0.18);
const meshes = new Map<string, T.BufferGeometry>();
function place(parent: T.Object3D, geometry: T.BufferGeometry, surface: T.Material, x: number, y: number, z: number) {
  const mesh = new T.Mesh(geometry, surface);
  mesh.castShadow = mesh.receiveShadow = true;
  mesh.position.set(x, y, z);
  parent.add(mesh);
  return mesh;
}
function box(parent: T.Object3D, size: Vec3, surface: T.Material, x: number, y: number, z: number, bevel = 0.006) {
  const key = [...size, bevel].join();
  if (!meshes.has(key)) meshes.set(key, new RoundedBoxGeometry(...size, 2, bevel));
  return place(parent, meshes.get(key)!, surface, x, y, z);
}

const head = new T.CylinderGeometry(0.014, 0.014, 0.006, 24), hex = new T.CylinderGeometry(0.007, 0.007, 0.002, 6);
function bolt(parent: T.Object3D, x: number, y: number, z: number) {
  place(parent, head, steel, x, y, z);
  place(parent, hex, rubber, x, y + 0.003, z);
}

function carriage(pair: boolean, surface: T.Material) {
  const group = new T.Group();
  const depth = pair ? 0.265 : 0.61;
  const shape = new T.Shape(outline(depth, pair ? 0.04 : 0.05).map(([x, z]) => new T.Vector2(x, -z)));
  const body = new T.ExtrudeGeometry(shape, { depth: 0.173, bevelSegments: 4, bevelThickness: 0.0085, bevelSize: 0.008, bevelOffset: -0.008 });
  body.rotateX(-Math.PI / 2);
  for (const z of pair ? [-offset, offset] : [0]) {
    place(group, body, surface, 0, -0.0865, z);
    box(group, [0.22, 0.012, depth - 0.08], rubber, 0, 0.095, z);
    box(group, [0.197, 0.012, depth - 0.1], steel, 0, 0.103, z);
    for (const x of [-0.065, 0.065]) for (const d of [-1, 1]) bolt(group, x, 0.11, z + d * (depth / 2 - 0.074));
    for (let i = -2; i <= 2; i++) box(group, [0.014, 0.003, depth - 0.19], rubber, i * 0.029, 0.11, z);
  }
  if (pair) for (const x of [-0.09, 0.09]) box(group, [0.04, 0.05, 0.12], steel, x, 0, 0);
  return group;
}

function bed(scene: T.Scene, z: number, swept: boolean) {
  box(scene, [8, 0.09, 1.26], base, 0, -0.18, z, 0.024);
  for (const sign of [-1, 1]) {
    box(scene, [8, 0.044, 0.097], rubber, 0, -0.12, z + sign * offset);
    box(scene, [8, 0.027, 0.06], steel, 0, -0.11, z + sign * offset);
    box(scene, [8, 0.084, 0.05], steel, 0, -0.108, z + sign * 0.465);
    for (let i = -5; i <= 5; i++) bolt(scene, 0.5 * i, -0.133, z + sign * 0.565);
  }
  const canvas = document.createElement('canvas');
  canvas.width = 4096; canvas.height = 1024;
  const ctx = canvas.getContext('2d')!;
  const shade = ctx.createLinearGradient(0, 0, 0, 1024);
  for (const [edge, color] of [[0, '#292f34'], [0.15, '#37434c'], [0.48, '#232d34'], [0.86, '#37434c'], [1, '#292f34']] as const) shade.addColorStop(edge, color);
  const map = new T.CanvasTexture(canvas);
  map.colorSpace = T.SRGBColorSpace;
  map.anisotropy = 8;
  let last: boolean | undefined;
  const labels = (labelled: boolean) => {
    if (last === labelled) return;
    last = labelled;
    ctx.resetTransform();
    ctx.fillStyle = shade; ctx.fillRect(0, 0, 4096, 1024);
    ctx.setTransform(5 / 8, 0, 0, 1, 768, 0);
    ctx.textAlign = 'center'; ctx.fillStyle = '#e6e5d8'; ctx.font = '600 38px monospace';
    for (let i = -80; i <= 80; i++) {
      const x = 2048 + i * 40.96;
      ctx.fillRect(x - 2, 13, 4, i % 10 === 0 ? 51 : i % 5 === 0 ? 36 : 23);
      if (labelled && i % 10 === 0) ctx.fillText(String(i * 5), x, 107);
    }
    ctx.font = 'bold 78px system-ui'; ctx.textAlign = 'left';
    ctx.fillStyle = swept ? '#98f3cc' : '#f2eadd';
    if (labelled) ctx.fillText(swept ? 'CCD ON' : 'CCD OFF', 524, 790);
    ctx.fillRect(478, 737, labelled ? 16 : 212, 53);
    ctx.textAlign = 'right'; ctx.font = '500 46px monospace';
    ctx.fillStyle = '#b1bbc1';
    if (labelled) ctx.fillText('60 Hz', 3595, 788);
    map.needsUpdate = true;
  };
  const pad = place(scene, new T.PlaneGeometry(8, 1.25), new T.MeshStandardMaterial({ map, roughness: 0.52 }), 0, -0.133, z);
  pad.rotation.x = -Math.PI / 2;
  pad.castShadow = false;
  const gate = new T.Group();
  box(gate, [0.02, 0.32, 0.86], ivory, 0, 0, 0, 0.003);
  for (const s of [-1, 1]) {
    box(gate, [0.13, 0.25, 0.09], steel, 0, -0.011, s * 0.421);
    box(gate, [0.076, 0.05, 0.095], rubber, 0, 0.11, s * 0.421);
    bolt(gate, 0, 0.136, s * 0.421);
  }
  const carts = [carriage(false, paint), carriage(true, paint), carriage(true, blue)];
  scene.add(gate, ...carts);
  gate.position.z = z;
  return { gate, carts, labels };
}

async function main() {
  const renderer = new T.WebGPURenderer({ canvas: el('view') as HTMLCanvasElement, requiredLimits: await recommendedLimits() });
  await renderer.init();
  const scene = new T.Scene(), camera = new T.PerspectiveCamera(26, 1, 0.15, 35);
  const look = createLook({ renderer, scene, camera, look: { look: 'studio', haze: 0.001, bearing: -0.45, grain: 0.005, contact: 0.7 }, center: [0, 0, 0], radius: 3 });
  box(scene, [14, 0.3, 13], rubber, 0, -0.42, 0);
  const beds = [bed(scene, -lane, false), bed(scene, lane, true)];
  const runs = [await run(renderer, false), await run(renderer, true)];
  // Both launches travel freely until impact in step two. Replaying that
  // whole step with a single lerp visibly slows the lower track too soon.
  // Divide the distance it covered by the free-flight distance measured
  // on the upper track. Keep the solver's exact poses at every step.
  const fraction = (k: number) => {
    const start = runs[1][1][k].p.x;
    return (runs[1][2][k].p.x - start) / (runs[0][2][k].p.x - runs[0][1][k].p.x);
  };
  const impact = [(1 + fraction(0)) / 3, (1 + (fraction(1) + fraction(2)) / 2) / 3];
  // Temporal antialiasing needs a few stationary frames after a scrub or
  // switch. Then stop submitting frames while paused.
  const settle = 12;
  let redraw = settle;
  const portrait = matchMedia('(max-aspect-ratio: 4/5)');
  const resize = () => {
    renderer.setPixelRatio(manual ? 1 : Math.min(2, devicePixelRatio));
    renderer.setSize(innerWidth, innerHeight, false);
    camera.aspect = innerWidth / innerHeight;
    camera.updateProjectionMatrix();
    for (const b of beds) b.labels(!portrait.matches && !manual);
    redraw = settle;
  };
  resize();
  window.addEventListener('resize', resize);

  const sounds = [new Audio(gateSound), new Audio(pairSound)];
  let play = !matchMedia('(prefers-reduced-motion: reduce)').matches;
  let sound = false, pair = false, t = play ? 0 : 0.66;
  function draw(phase: number, two: boolean) {
    const step = Math.min(2, Math.floor(phase * 3)), f = phase * 3 - step;
    for (const [i, { gate, carts }] of beds.entries()) {
      gate.visible = !two;
      const u = i === 1 && step === 1 ? Math.min(1, f / (3 * impact[Number(two)] - 1)) : f;
      for (const [k, cart] of carts.entries()) {
        cart.visible = (k > 0) === two;
        const a = runs[i][step][k], b = runs[i][step + 1][k];
        cart.position.lerpVectors(a.p, b.p, u);
        cart.position.z += gate.position.z;
        cart.quaternion.slerpQuaternions(a.q, b.q, u);
      }
    }
    const a = Math.sin(Math.PI * phase);
    if (portrait.matches) {
      // Along the rails, with the swept track at the right.
      camera.up.set(1, 0, 0);
      const distance = Math.max(7.45 - 0.48 * a, 2.86 / camera.aspect) / (2 * Math.tan(T.MathUtils.degToRad(camera.fov / 2)));
      camera.position.set(-2, distance, 0);
      camera.lookAt(0.1, 0, 0);
    } else {
      camera.up.set(0, 1, 0);
      camera.position.set((two ? -1 : 1) * 0.34 * Math.cos(phase * Math.PI * 2), 6.05 - 0.7 * a, 3.7 + 0.12 * a);
      camera.position.multiplyScalar(Math.max(1, 1.7 / camera.aspect));
      camera.lookAt(0, 0, 0.075);
    }
    look.render();
  }
  const update = () => {
    redraw = settle;
    time.value = String(50 * t);
    el('title').textContent = pair ? 'Two moving compounds · 72 m/s each' : 'A 20 mm plate · 100 m/s';
    el('switch').textContent = pair ? 'Fixed plate' : 'Moving pair';
    el('play').textContent = play ? 'Pause' : 'Play';
  };
  el('play').onclick = () => { play = !play; update(); };
  el('switch').onclick = () => { pair = !pair; t = 0; update(); };
  time.oninput = () => { play = false; t = time.valueAsNumber / 50; update(); };
  el('audio').onclick = () => {
    sound = !sound;
    el('audio').textContent = sound ? 'Sound on' : 'Sound off';
    el('audio').setAttribute('aria-pressed', String(sound));
    if (!sound) for (const s of sounds) s.pause();
  };
  update();
  el('error').textContent = '';
  if (manual) {
    Object.assign(window, { track: { draw, renderer, runs, impact } });
  } else {
    let last = 0;
    renderer.setAnimationLoop((now: number) => {
      if (play) {
        const was = t;
        t += Math.min(0.05, (now - last) / 1000) / 6;
        if (t > 1) { pair = !pair; t -= 1; update(); }
        const hit = impact[Number(pair)];
        if (sound && was < hit && t >= hit) {
          const s = sounds[Number(pair)];
          s.currentTime = 0;
          void s.play().catch(() => {});
        }
        time.value = String(50 * t);
      }
      last = now;
      if (!play && redraw === 0) return;
      if (redraw > 0) redraw--;
      el('ms').textContent = (t * 50).toFixed(1) + ' ms';
      draw(t, pair);
    });
  }
  if (import.meta.env.DEV && ['localhost', '127.0.0.1'].includes(location.hostname) && params.has('review')) {
    const review = document.createElement('script');
    review.type = 'module';
    review.src = 'http://127.0.0.1:4100/review.js';
    document.head.append(review);
  }
}

main().catch(e => { el('error').textContent = e.message; console.error(e); });
