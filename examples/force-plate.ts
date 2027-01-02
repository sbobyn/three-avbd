import * as THREE from 'three/webgpu';
import { RoundedBoxGeometry } from 'three/addons/geometries/RoundedBoxGeometry.js';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
import { World, recommendedLimits, type Vec3 } from 'three-avbd';
// @ts-expect-error shared studio lighting is JavaScript
import { createLook } from './car/look.mjs';
import { buildPress, CAP, DT, PERIOD, PLATE, SHOE, stroke, type Sample } from './force-plate-scene.ts';
import { releaseRenderer, requireWebGpu, startExample } from './startup.ts';

const view = document.querySelector<HTMLCanvasElement>('#view')!;
const chart = document.querySelector<HTMLCanvasElement>('#chart')!;
const travel = document.querySelector<HTMLInputElement>('#travel')!;
const auto = document.querySelector<HTMLButtonElement>('#auto')!;
const status = document.getElementById('status')!;
const startup = startExample(status);
const params = new URLSearchParams(location.search);
const manual = params.has('manual');

// One turn of the paper takes ten seconds. Both traces use exactly the same step positions.
const history: Sample[] = [];
const frames = Math.round(PERIOD / DT);
function plot(sample: Sample) {
  const ctx = chart.getContext('2d')!;
  const w = chart.width, h = chart.height;
  ctx.fillStyle = '#f5f3ed';
  ctx.fillRect(0, 0, w, h);
  const s = Math.min(w / 900, h / 1080);
  ctx.setTransform(s, 0, 0, s, (w - 900 * s) / 2, (h - 1080 * s) * 0.42);
  const ink = '#1f302e', dim = '#586660', green = '#05786b', orange = '#b84c16';
  const label = (text: string, x: number, y: number, size: number, color = ink, weight = 500, align: CanvasTextAlign = 'left') => {
    ctx.textAlign = align;
    ctx.font = weight + ' ' + size + 'px system-ui, sans-serif';
    ctx.fillStyle = color;
    ctx.fillText(text, x, y);
  };
  const line = (x: number, y: number, end: number, c = '#d7d8ce') => {
    ctx.fillStyle = c;
    ctx.fillRect(x, y, end - x, 2);
  };
  const dot = (x: number, y: number, r: number, color: string) => {
    ctx.beginPath(); ctx.arc(x, y, r, 0, 2 * Math.PI); ctx.fillStyle = color; ctx.fill();
  };
  const left = 82, right = 817, at = (i: number) => left + (right - left) * i / frames;
  const level = (n: number) => 846 - Math.min(80, n) * 4;
  const last = at(history.length - 1);
  label('Force plate', left, 133, 67, ink, 680);
  label('60 Hz', right, 127, 29, dim, 520, 'right');
  line(left, 172, right);
  label('Before', left, 246, 32, orange, 680);
  label('Touch events', left + 156, 246, 32);
  line(left, 326, right);
  for (let i = 0; i < history.length; i++) {
    const edge = history[i].edge;
    if (!edge) continue;
    dot(at(i), 326, 10, orange);
    label(edge === 'begin' ? 'Begin' : 'End', at(i), 382, 26, orange, 560, 'center');
  }
  label('Now', left, 478, 32, green, 680);
  label('Normal force', left + 156, 478, 32);
  label(sample.load.toFixed(1) + ' N', right, 478, 54, green, 660, 'right');
  for (const n of [0, 20, 40, 60, 80]) {
    line(left, level(n), right);
    label(String(n), left - 17, level(n) + 9, 23, dim, 500, 'right');
  }
  ctx.strokeStyle = '#969f95'; ctx.lineWidth = 2;
  ctx.setLineDash([5, 7]); ctx.beginPath(); ctx.moveTo(last, 279); ctx.lineTo(last, 846); ctx.stroke(); ctx.setLineDash([]);
  ctx.beginPath();
  history.forEach((p, i) => ctx.lineTo(at(i), level(p.load)));
  ctx.strokeStyle = green; ctx.lineWidth = 5; ctx.lineJoin = 'round'; ctx.stroke();
  ctx.lineTo(last, 846); ctx.lineTo(left, 846); ctx.fillStyle = '#05786b16'; ctx.fill();
  dot(last, level(sample.load), 9, green);
  for (let i = 0; i <= 10; i += 2) label(i + ' s', at(i / DT), 895, 24, dim, 500, 'center');
  ctx.resetTransform();
}

function instrument(scene: THREE.Scene) {
  const finish = (color: number, metalness = 0.18, roughness = 0.32) => new THREE.MeshStandardMaterial({ color, metalness, roughness });
  const paint = finish(0x234a4c), iron = finish(0x243032, 0.44), steel = finish(0xb8c3c1, 0.87, 0.21);
  const brass = finish(0xc69950, 0.72, 0.24), gold = finish(0xff9e1b, 0.25), pad = finish(0x178f7c, 0.32);
  const rig = new THREE.Group();
  scene.add(rig);
  const add = (geometry: THREE.BufferGeometry, material: THREE.Material, x: number, y: number, z: number, parent: THREE.Object3D) => {
    const mesh = new THREE.Mesh(geometry, material);
    mesh.position.set(x, y, z);
    mesh.castShadow = mesh.receiveShadow = true;
    parent.add(mesh);
    return mesh;
  };
  const block = (size: Vec3, material: THREE.Material, y: number, radius = 0.045, parent: THREE.Object3D = rig) =>
    add(new RoundedBoxGeometry(...size, 4, radius), material, 0, y, 0, parent);
  const cylinder = (x: number, y: number, z: number, r: number, h: number, mat: THREE.Material, parent: THREE.Object3D = rig) =>
    add(new THREE.CylinderGeometry(r, r, h, 64), mat, x, y, z, parent);
  block([100, 0.1, 100], finish(0xcfcac1, 0, 0.82), -0.62, 0);
  block([3.04, 0.34, 2.17], paint, -0.31, 0.085);
  block([2.93, 0.23, 1.22], paint, 2.98, 0.07);
  block(PLATE, pad, -PLATE[1] / 2, 0.025);
  for (const x of [-1.16, 1.16]) {
    for (const z of [-0.76, 0.76]) cylinder(x, -0.525, z, 0.17, 0.09, iron);
    cylinder(x, 1.35, 0, 0.09, 3.03, steel);
    for (const y of [-0.075, 2.8]) {
      cylinder(x, y, 0, 0.168, 0.13, iron);
      cylinder(x, y, 0, 0.171, 0.032, brass);
    }
    cylinder(x, 3.145, 0, 0.126, 0.1, steel);
    cylinder(x, 3.2, 0, 0.06, 0.012, iron);
    for (const z of [-0.75, 0.75]) {
      cylinder(x, -0.13, z, 0.067, 0.02, steel);
      cylinder(x, -0.116, z, 0.03, 0.009, iron);
    }
  }
  cylinder(0, 3.26, 0, 0.316, 0.33, iron);
  cylinder(0, 3.422, 0, 0.265, 0.025, brass);
  cylinder(0, 2.79, 0, 0.26, 0.15, iron);
  const cap = block(CAP, gold, 0);
  const shoe = block(SHOE, gold, 0, 0.053);
  block([1.188, 0.063, 1.188], iron, -0.12, 0.024, shoe);
  cylinder(0, 0.145, 0, 0.245, 0.11, iron, shoe);
  cylinder(0, -0.11, 0, 0.245, 0.057, iron, cap);
  // The shaft telescopes into its overhead housing. The two collars bound the spring.
  const rod = cylinder(0, 0, 0, 0.151, 1, steel);
  const coils = 6, segments = 240, sides = 12;
  const path = new THREE.CatmullRomCurve3(Array.from({ length: segments + 1 }, (_, i) => {
    const a = i * 2 * Math.PI * coils / segments;
    return new THREE.Vector3(0.386 * Math.sin(a), i / segments, 0.386 * Math.cos(a));
  }));
  const spring = new THREE.TubeGeometry(path, segments, 0.045, sides, false);
  const points = spring.getAttribute('position'), rest = points.clone();
  const coil = add(spring, steel, 0, 0, 0, rig);
  coil.frustumCulled = false;
  return (p: Sample) => {
    cap.position.y = p.cap;
    shoe.position.y = p.shoe;
    rod.position.y = (2.79 + p.cap) / 2;
    rod.scale.y = 2.79 - p.cap;
    coil.position.y = p.shoe + SHOE[1] / 2 + 0.045;
    const gap = p.cap - CAP[1] / 2 - 0.045 - coil.position.y;
    for (let i = 0; i < points.count; i++) points.setY(i, rest.getY(i) + (gap - 1) * Math.floor(i / (sides + 1)) / segments);
    points.needsUpdate = true;
    spring.computeVertexNormals();
  };
}

try {
  requireWebGpu();
  const renderer = startup.own(new THREE.WebGPURenderer({ canvas: view, requiredLimits: await recommendedLimits() }), releaseRenderer);
  await renderer.init();
  const world = startup.own(await World.create({ renderer, maxBodies: 8, dt: DT, gravity: [0, -9.81, 0], contactMargin: 0.001, maxContactPairs: 4, maxContactEvents: 8 }), w => w.destroy());
  const press = startup.own(buildPress(world), p => p.dispose());
  const scene = new THREE.Scene();
  const camera = new THREE.PerspectiveCamera(30, 1, 0.05, 100);
  const controls = startup.own(new OrbitControls(camera, view), c => c.dispose());
  controls.target.set(0, 1.37, 0);
  controls.maxPolarAngle = Math.PI / 2;
  controls.minDistance = 4;
  controls.maxDistance = 20;
  const fit = () => {
    const ratio = manual ? 1 : Math.min(devicePixelRatio, 2);
    renderer.setPixelRatio(ratio);
    renderer.setSize(view.clientWidth, view.clientHeight, false);
    chart.width = Math.round(chart.clientWidth * ratio);
    chart.height = Math.round(chart.clientHeight * ratio);
    camera.aspect = view.clientWidth / view.clientHeight;
    camera.position.set(3.9, 3.85, 8.6).sub(controls.target).multiplyScalar(Math.max(1, 0.88 / camera.aspect)).add(controls.target);
    camera.updateProjectionMatrix();
    controls.update();
  };
  fit();
  window.addEventListener('resize', fit);
  const place = instrument(scene);
  const look = startup.own(createLook({ renderer, scene, camera, look: { look: 'studio', contact: 0.75, haze: 0, vignette: 0.14 },
    center: [0, 1.35, 0], radius: 4 }), l => l.dispose());
  let position = 0, automatic = true, time = 0;
  const setAuto = (on: boolean) => { automatic = on; auto.setAttribute('aria-pressed', String(on)); };
  travel.oninput = () => setAuto(false);
  auto.onclick = () => setAuto(!automatic);
  const advance = async () => {
    time += DT;
    const target = automatic ? stroke(time) : travel.valueAsNumber / 1000;
    position += THREE.MathUtils.clamp(target - position, -DT, DT);
    if (automatic) travel.valueAsNumber = Math.round(position * 1000);
    const sample = await press.advance(position);
    if (world.error) throw world.error;
    if (world.droppedContactEvents) throw new Error('The force plate lost a sample');
    return sample;
  };
  const draw = (sample: Sample) => {
    if (history.length === frames) history.length = 0;
    history.push(sample);
    place(sample);
    look.render();
    plot(sample);
  };
  if (manual) Object.assign(window, { press: { advance, draw, renderer, camera, world } });
  else {
    let busy = false, last = 0;
    await startup.animate(renderer, now => {
      if (busy || now - last < DT * 1000 - 0.5) return;
      last = Math.max(now - 50, last + DT * 1000);
      busy = true;
      startup.guard(advance().then(draw).finally(() => { busy = false; }));
    });
  }
  if (import.meta.env.DEV && ['localhost', '127.0.0.1'].includes(location.hostname) && params.has('review')) {
    const review = document.createElement('script');
    review.type = 'module';
    review.src = 'http://127.0.0.1:4100/review.js';
    document.head.append(review);
  }
  status.textContent = '';
} catch (error) { await startup.fail(error); }
