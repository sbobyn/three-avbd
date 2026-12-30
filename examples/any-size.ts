// The page for examples/any-size.html: one tower twice, side by side, at the size the slider says. The right World is told
// that size (`units`), the left one is not. Both are drawn as if a block were a metre wide. Physics: any-size-scene.ts.
import * as THREE from 'three/webgpu';
import { abs, cross, float, Fn, hash, instanceIndex, min, mix, mx_noise_float, normalGeometry, normalize, positionGeometry, positionPrevious, positionWorld, select, smoothstep, storage, transformNormalToView, uniform, varying, vec3 } from 'three/tsl';
import { RoundedBoxGeometry } from 'three/addons/geometries/RoundedBoxGeometry.js';
import { type Body, recommendedLimits, World } from 'three-avbd';
// @ts-expect-error plain JavaScript
import { createLook } from './car/look.mjs';
import { BALL, BLOCK, BODIES, buildTower, MARBLE, pace, RATE, throwBall, type Tower, type V3 } from './any-size-scene.ts';

type Vec3 = THREE.Node<'vec3'>;
type Vec4 = THREE.Node<'vec4'>;
type Float = THREE.Node<'float'>;
const $ = <T extends HTMLElement>(id: string) => document.getElementById(id) as T;
const params = new URLSearchParams(location.search), manual = params.has('manual');
/** How far each tower stands from the middle, in block widths. */
const APART = 7;

const rotate = (q: Vec4, v: Vec3): Vec3 => { const t = cross(q.xyz, v).mul(2); return v.add(t.mul(q.w)).add(cross(q.xyz, t)); };
/** Seconds the Worlds ran since the last picture, for the anti-aliasing. */
const lapse = uniform(0);

/** `bodies` of one World, instanced: read from the solver's own buffer, and drawn 1/size as large, `aside` along x. */
function draw(world: World, bodies: Body[], count: number, geometry: THREE.BufferGeometry, size: number, aside: number, paint: (local: Vec3, normal: Vec3, seed: Float) => { colour: Vec3; rough: Float; metal?: number; coat?: number }) {
  const record = world.bodyAttribute!, stride = record.count / world.solver.bodyCapacity, all = storage(record, 'vec4', record.count).toReadOnly();
  const list = new THREE.StorageInstancedBufferAttribute(new Uint32Array(count), 1);
  const g = new THREE.InstancedBufferGeometry();
  g.index = geometry.index;
  for (const name of ['position', 'normal']) g.setAttribute(name, geometry.getAttribute(name));
  const slot = storage(list, 'uint', count).toReadOnly().element(instanceIndex), at = (k: number) => all.element(slot.toUint().mul(stride).add(k));
  const turn = at(1) as unknown as Vec4;
  const m = new THREE.MeshPhysicalNodeMaterial();
  m.positionNode = Fn(() => {
    const arm = rotate(turn, positionGeometry).toVar();
    const place = arm.add(at(0).xyz.div(size)).add(vec3(aside, 0, 0)).toVar();
    positionPrevious.assign(place.sub(at(8).xyz.div(size).add(cross(at(9).xyz as unknown as Vec3, arm)).mul(lapse)));
    return place;
  })() as unknown as Vec3;
  // The coat has a normal of its own
  m.normalNode = m.clearcoatNormalNode = transformNormalToView(normalize(rotate(varying(turn) as unknown as Vec4, varying(normalGeometry) as unknown as Vec3)));
  const look = paint(varying(positionGeometry) as unknown as Vec3, varying(normalGeometry) as unknown as Vec3, varying(hash(instanceIndex)) as unknown as Float);
  m.colorNode = look.colour as unknown as THREE.Node<'color'>;
  m.roughnessNode = look.rough;
  m.metalness = look.metal ?? 0;
  m.clearcoat = look.coat ?? 0;
  m.clearcoatRoughness = 0.12;
  const mesh = new THREE.Mesh(g, m);
  mesh.frustumCulled = false;
  mesh.castShadow = mesh.receiveShadow = true;
  /** Take the list again: balls come and go. */
  const refresh = () => { bodies.forEach((b, i) => { list.array[i] = b.index; }); list.needsUpdate = true; g.instanceCount = bodies.length; mesh.visible = bodies.length > 0; };
  refresh();
  return { mesh, refresh };
}

const pick = (seed: Float, colours: string[]): Vec3 => colours.slice(1).reduce((c, hex, i) => { const k = new THREE.Color(hex); return select(seed.greaterThan((i + 1) / colours.length), vec3(k.r, k.g, k.b), c) as unknown as Vec3; }, (() => { const k = new THREE.Color(colours[0]); return vec3(k.r, k.g, k.b) as unknown as Vec3; })());
/** Beech, some of it stained: long grain along the block, end grain at its ends, worn edges. */
const wood = (local: Vec3, normal: Vec3, seed: Float) => {
  const p = local.add(seed.mul(vec3(37, 71, 53))) as unknown as Vec3, end = smoothstep(0.7, 0.9, abs(normal.x)) as unknown as Float;
  const bow = mx_noise_float(p.mul(vec3(0.5, 1.6, 1.6))).mul(0.5) as unknown as Float;
  const rings = mx_noise_float(vec3(p.x.mul(0.35), p.y.mul(7).add(bow.mul(5)), p.z.mul(7))).mul(0.5).add(0.5) as unknown as Float;
  const fibre = mx_noise_float(vec3(p.x.mul(2.2), p.y.mul(60), p.z.mul(60))).mul(0.5).add(0.5) as unknown as Float;
  const fleck = smoothstep(0.66, 0.8, mx_noise_float(vec3(p.x.mul(9), p.y.mul(42), p.z.mul(42)).add(5)).mul(0.5).add(0.5)) as unknown as Float;
  const bare = mix(vec3(0.6, 0.4, 0.23), vec3(0.76, 0.56, 0.36), rings.mul(0.75).add(fibre.mul(0.25)));
  const stain = pick(seed, ['#ffffff', '#ffffff', '#ffffff', '#c8553d', '#ffffff', '#3f7d8c', '#e0a83a', '#ffffff']);
  const half = vec3(...BLOCK).mul(0.5).sub(abs(local)).add(abs(normal).mul(9)), edge = smoothstep(0.05, 0.02, min(half.x, min(half.y, half.z)).add(fibre.mul(0.02)));
  const colour = bare.mul(mix(stain as unknown as Vec3, vec3(1), edge.mul(0.55))).mul(fleck.mul(0.16).oneMinus()).mul(end.mul(0.16).oneMinus()).mul(mix(float(0.92), float(1.06), hash(seed.mul(9000)))) as unknown as Vec3;
  return { colour, rough: mix(float(0.52), float(0.68), fibre) as unknown as Float };
};
const glass = (local: Vec3, _normal: Vec3, seed: Float) => {
  const swirl = mx_noise_float(local.mul(vec3(3.2, 1.3, 3.2)).add(seed.mul(90))).add(mx_noise_float(local.mul(7).add(seed.mul(31))).mul(0.35)) as unknown as Float;
  const deep = pick(seed, ['#1a78b8', '#12917a', '#c8351c', '#e58a12', '#4b50cf', '#f2ede2']), light = pick(seed, ['#c4e6f5', '#bfeedd', '#f6b98d', '#fbe6a8', '#cdd2fb', '#d4442f']);
  return { colour: mix(deep, light, smoothstep(0.02, 0.2, swirl)) as unknown as Vec3, rough: float(0.16) as unknown as Float, coat: 1 };
};
const steel = (local: Vec3) => ({ colour: vec3(0.72, 0.72, 0.73) as unknown as Vec3, rough: mix(float(0.16), float(0.3), mx_noise_float(local.mul(5)).mul(0.5).add(0.5)) as unknown as Float, metal: 1 });

function table(): THREE.Mesh {
  const m = new THREE.MeshStandardNodeMaterial(), p = positionWorld;
  const weave = mx_noise_float(vec3(p.x.mul(30), 0, p.z.mul(30))).mul(0.5).add(0.5);
  m.colorNode = mix(vec3(0.56, 0.52, 0.45), vec3(0.62, 0.58, 0.51), weave) as unknown as THREE.Node<'color'>;
  m.roughness = 0.9;
  const mesh = new THREE.Mesh(new THREE.PlaneGeometry(900, 900).rotateX(-Math.PI / 2), m);
  mesh.receiveShadow = true;
  return mesh;
}

interface Side { world: World; tower: Tower; aside: number; balls: { mesh: THREE.Mesh; refresh(): void } }

async function main() {
  const renderer = new THREE.WebGPURenderer({ canvas: $<HTMLCanvasElement>('view'), antialias: false, requiredLimits: await recommendedLimits() });
  await renderer.init();
  const camera = new THREE.PerspectiveCamera(30, 1, 0.5, 400), scene = new THREE.Scene();
  const look = createLook({ renderer, scene, camera, look: { look: 'studio', haze: 0.0075, contact: 0.85 }, center: [0, 2, 0], radius: 19 });
  scene.add(table());
  const block = new RoundedBoxGeometry(...BLOCK, 3, 0.045), marble = new THREE.SphereGeometry(MARBLE, 40, 24), ball = new THREE.SphereGeometry(BALL, 72, 48);
  let sides: Side[] = [], shown = new THREE.Group(), size = 0;
  scene.add(shown);

  async function build(next: number) {
    const made = await Promise.all([false, true].map(async (units, i): Promise<Side> => {
      const world = await World.create({ renderer, maxBodies: BODIES, dt: 1 / (RATE * pace(next)), ...(units ? { units: { length: next } } : {}) });
      const tower = buildTower(world, next), aside = i ? APART : -APART;
      return { world, tower, aside, balls: draw(world, tower.balls, 8, ball, next, aside, steel) };
    }));
    const group = new THREE.Group();
    for (const { world, tower, aside, balls } of made) {
      group.add(balls.mesh, draw(world, tower.blocks, tower.blocks.length, block, next, aside, wood).mesh, draw(world, tower.marbles, tower.marbles.length, marble, next, aside, glass).mesh);
    }
    scene.remove(shown);
    scene.add(group);
    for (const mesh of shown.children as THREE.Mesh[]) { mesh.geometry.dispose(); (mesh.material as THREE.Material).dispose(); }
    for (const { world } of sides) world.destroy();
    shown = group;
    sides = made;
    size = next;
    const say = size < 0.0095 ? `${+(size * 1000).toFixed(1)} mm` : size < 0.95 ? `${+(size * 100).toFixed(1)} cm` : `${+size.toFixed(1)} m`, speed = pace(size);
    $('says').textContent = `${say}${speed > 1.05 ? `, ${+speed.toFixed(1)}× slow motion` : speed < 0.95 ? `, ${+(1 / speed).toFixed(1)}× speed` : ''}`;
  }

  /** The same throw at both towers. */
  function toss(from: V3, velocity: V3) {
    for (const { world, tower, balls } of sides) { throwBall(world, tower, size, from, velocity); balls.refresh(); }
  }
  function advance(steps: number) {
    for (const { world } of sides) for (let i = 0; i < steps; i++) world.step();
    lapse.value += steps / (RATE * pace(size));
  }
  function render() { look.render(); lapse.value = 0; }

  const orbit = { yaw: 0, pitch: 0.2, far: 1 };
  function place() {
    // Both towers in view, whatever the shape of the window
    const wide = Math.max(1, 1.7 / camera.aspect), far = 32 * wide * orbit.far, middle = new THREE.Vector3(0, 2.7, 0);
    camera.position.set(Math.sin(orbit.yaw) * Math.cos(orbit.pitch), Math.sin(orbit.pitch), Math.cos(orbit.yaw) * Math.cos(orbit.pitch)).multiplyScalar(far).add(middle);
    camera.lookAt(middle);
    camera.updateMatrixWorld();
    // As much haze between the eye and the towers from any distance
    look.uniforms.haze.value = 0.24 / far;
  }
  const fit = () => { if (!manual) renderer.setPixelRatio(Math.min(devicePixelRatio, 2)); renderer.setSize(innerWidth, innerHeight, false); camera.aspect = innerWidth / innerHeight; camera.updateProjectionMatrix(); place(); };
  addEventListener('resize', fit);
  fit();

  let busy = false;
  const wanted = () => 10 ** Number($<HTMLInputElement>('size').value);
  async function change(next: number) {
    if (busy) return;
    busy = true;
    try { await build(next); } finally { busy = false; }
    // The slider went on while this was building
    if (wanted() !== next) await change(wanted());
  }
  $('size').addEventListener('input', () => void change(wanted()));
  addEventListener('keydown', (e) => { if (e.code === 'KeyR' && !e.repeat && !e.metaKey && !e.ctrlKey) void change(wanted()); });
  // A drag looks round, a click throws a ball at what is under it
  let down: { x: number; y: number; moved: boolean } | null = null;
  const canvas = renderer.domElement;
  canvas.addEventListener('pointerdown', (e) => { down = { x: e.clientX, y: e.clientY, moved: false }; canvas.setPointerCapture(e.pointerId); });
  canvas.addEventListener('pointermove', (e) => {
    if (!down) return;
    if (!down.moved && Math.hypot(e.clientX - down.x, e.clientY - down.y) < 5) return;
    orbit.yaw -= (e.clientX - down.x) * 0.005;
    orbit.pitch = Math.min(1.4, Math.max(0.03, orbit.pitch + (e.clientY - down.y) * 0.004));
    down = { x: e.clientX, y: e.clientY, moved: true };
    place();
  });
  canvas.addEventListener('pointerup', (e) => {
    const click = down && !down.moved;
    down = null;
    if (!click || busy) return;
    const ray = new THREE.Raycaster();
    ray.setFromCamera(new THREE.Vector2((e.clientX / innerWidth) * 2 - 1, 1 - (e.clientY / innerHeight) * 2), camera);
    const aside = ray.ray.direction.x * 32 + ray.ray.origin.x < 0 ? -APART : APART;
    const start = ray.ray.at(18, new THREE.Vector3()).sub(new THREE.Vector3(aside, 0, 0)), go = ray.ray.direction.clone().multiplyScalar(24);
    start.y = Math.max(start.y, BALL + 0.05);
    toss(start.toArray(), [go.x, go.y + 3, go.z]);
  });
  canvas.addEventListener('wheel', (e) => { e.preventDefault(); orbit.far = Math.min(2, Math.max(0.35, orbit.far * Math.exp(e.deltaY * 0.001))); place(); }, { passive: false });

  await build(wanted());
  for (let i = 0; i < 2; i++) render();
  await sides[0].world.device.queue.onSubmittedWorkDone();
  $('status').textContent = '';
  let last = 0, owed = 0;
  if (!manual) renderer.setAnimationLoop((now: number) => {
    owed = Math.min(owed + (now - last) / 1000, 0.05);
    last = now;
    const steps = Math.floor(owed * RATE);
    owed -= steps / RATE;
    if (!busy) advance(steps);
    render();
  });
  // For films and checks: step by hand
  Object.assign(window, { tower: { renderer, scene, camera, orbit, place, build, toss, advance, render, get sides() { return sides; } } });
}

main().catch((e: unknown) => { console.error(e); $('status').textContent = e instanceof Error ? e.message : String(e); });
