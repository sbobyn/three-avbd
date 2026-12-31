// The page for examples/sweets.html: a glass jar of jelly beans and cut-sugar gems that tips out onto a tray, at true size and
// speed. Drawn at 1 unit = 1 cm. Physics: sweets-scene.ts. The gems are drawn by following the light through their own
// planes, the ones they collide with.
import * as THREE from 'three/webgpu';
import { abs, cameraPosition, cross, dot, exp, float, Fn, hash, instanceIndex, max, min, mix, mx_noise_float, normalGeometry, normalize, normalWorld, pmremTexture, positionGeometry, positionPrevious, positionWorld, pow, reflect, refract, select, smoothstep, storage, transformNormalToView, uniform, varying, vec3 } from 'three/tsl';
import { mergeVertices } from 'three/addons/utils/BufferGeometryUtils.js';
import { type Body, type HullShape, recommendedLimits, World } from 'three-avbd';
// @ts-expect-error plain JavaScript
import { createLook } from './car/look.mjs';
import { SweetSound } from './sweets-sound.ts';
import { BEAN, BODIES, buildSweets, JAR, jarPose, makeGems, RATE, TRAY, WORLD } from './sweets-scene.ts';

type Vec3 = THREE.Node<'vec3'>;
type Vec4 = THREE.Node<'vec4'>;
type Float = THREE.Node<'float'>;
const $ = <T extends HTMLElement>(id: string) => document.getElementById(id) as T;
const params = new URLSearchParams(location.search), manual = params.has('manual');
const CM = 0.01;

const rotate = (q: Vec4, v: Vec3): Vec3 => { const t = cross(q.xyz, v).mul(2); return v.add(t.mul(q.w)).add(cross(q.xyz, t)); };
const unrotate = (q: Vec4, v: Vec3): Vec3 => { const t = cross(q.xyz, v).mul(-2); return v.add(t.mul(q.w)).sub(cross(q.xyz, t)); };
/** Seconds the World ran since the last picture, for the anti-aliasing. */
const lapse = uniform(0);
const rgb = (hex: string): Vec3 => { const k = new THREE.Color(hex); return vec3(k.r, k.g, k.b) as unknown as Vec3; };
const pick = (seed: Float, colours: string[]): Vec3 => colours.slice(1).reduce((c, hex, i) => select(seed.greaterThan((i + 1) / colours.length), rgb(hex), c) as unknown as Vec3, rgb(colours[0]));

interface Surface { local: Vec3; normal: Vec3; seed: Float; turn: Vec4 }
type Paint = (m: THREE.MeshPhysicalNodeMaterial, s: Surface) => Vec3 | null;

/** `bodies`, instanced: read from the solver's own buffer. `paint` sets the material and may give another normal (the body's frame). */
function draw(world: World, bodies: Body[], geometry: THREE.BufferGeometry, paint: Paint): THREE.Mesh {
  const record = world.bodyAttribute!, stride = record.count / world.solver.bodyCapacity, all = storage(record, 'vec4', record.count).toReadOnly();
  const list = new THREE.StorageInstancedBufferAttribute(Uint32Array.from(bodies, (b) => b.index), 1);
  const g = new THREE.InstancedBufferGeometry();
  g.index = geometry.index;
  for (const name of ['position', 'normal']) g.setAttribute(name, geometry.getAttribute(name));
  g.instanceCount = bodies.length;
  const slot = storage(list, 'uint', bodies.length).toReadOnly().element(instanceIndex), at = (k: number) => all.element(slot.toUint().mul(stride).add(k));
  const turn = at(1) as unknown as Vec4, m = new THREE.MeshPhysicalNodeMaterial();
  m.positionNode = Fn(() => {
    const arm = rotate(turn, positionGeometry).toVar();
    const place = arm.add(at(0).xyz.div(CM)).toVar();
    positionPrevious.assign(place.sub(at(8).xyz.div(CM).add(cross(at(9).xyz as unknown as Vec3, arm)).mul(lapse)));
    return place;
  })() as unknown as Vec3;
  const surface: Surface = { local: varying(positionGeometry) as unknown as Vec3, normal: varying(normalGeometry) as unknown as Vec3, seed: varying(hash(slot.toUint().mul(7).add(17))) as unknown as Float, turn: varying(turn) as unknown as Vec4 };
  const normal = paint(m, surface) ?? surface.normal;
  // The coat has a normal of its own
  m.normalNode = m.clearcoatNormalNode = transformNormalToView(normalize(rotate(surface.turn, normal)));
  const mesh = new THREE.Mesh(g, m);
  mesh.frustumCulled = false;
  mesh.castShadow = mesh.receiveShadow = true;
  return mesh;
}

/** Jelly beans: a sugar shell with a gloss, some of them speckled. */
const bean: Paint = (m, { local, seed }) => {
  const p = local.add(seed.mul(vec3(61, 23, 47))) as unknown as Vec3;
  const base = pick(seed, ['#d3202f', '#f2b705', '#f47a1c', '#3f9b3a', '#f6efe0', '#e85d8a', '#5b2a86', '#1f7fc0', '#f4d9a8', '#8a1538']);
  const spots = smoothstep(0.28, 0.4, mx_noise_float(p.mul(5.5))).mul(select(hash(seed.mul(7000)).greaterThan(0.72), 0.8, 0)) as unknown as Float;
  const mottle = mx_noise_float(p.mul(2.2)).mul(0.08).add(1) as unknown as Float;
  m.colorNode = mix(base.mul(mottle), pick(hash(seed.mul(900)) as unknown as Float, ['#7a2a12', '#ffffff', '#c22a3a']), spots) as unknown as THREE.Node<'color'>;
  m.roughnessNode = float(0.42);
  m.clearcoat = 0.85;
  m.clearcoatRoughness = 0.14;
  return null;
};

/** A jelly bean inside its capsule: dented along one side, one end slimmer than the other. */
function beanGeometry(): THREE.BufferGeometry {
  const { radius: r, half: h } = BEAN, g = new THREE.CapsuleGeometry(r, 2 * h, 20, 48, 6), p = g.getAttribute('position') as THREE.BufferAttribute;
  for (let i = 0; i < p.count; i++) {
    const y = p.getY(i) / (h + r), slim = 1 - 0.07 * (0.5 + 0.5 * y) - 0.03 * y * y, x = p.getX(i) * slim;
    p.setXYZ(i, x - 0.2 * r * Math.exp(-((y / 0.5) ** 2)) * Math.max(0, x / r) ** 1.5, p.getY(i), p.getZ(i) * slim);
  }
  // Normals across the seam as well
  const one = mergeVertices(g.deleteAttribute('uv').deleteAttribute('normal'), 1e-5);
  one.computeVertexNormals();
  return one;
}

/** The tray's colour, for the light that leaves a gem downwards. */
const WALNUT = vec3(0.2, 0.105, 0.055);

/** Clear coloured sugar: the ray bends in, meets the hull's planes up to three times, and leaves for the room or the tray. */
const gem = (shape: HullShape, room: () => THREE.Texture): Paint => (m, { local, seed, turn }) => {
  const planes = shape.faces.map((f) => ({ n: vec3(...f.normal) as unknown as Vec3, d: f.d / CM }));
  // Worn edges: near one, the two faces' normals blend
  const soft = Fn(() => {
    const sum = vec3(0).toVar();
    for (const { n, d } of planes) sum.addAssign(n.mul(exp(max(float(d).sub(dot(n, local)), 0).mul(-26))));
    return normalize(sum);
  })() as unknown as Vec3;
  // How much each colour is dimmed by a centimetre of it
  const dim = pick(seed, ['#ff1030', '#ff9c10', '#18cc74', '#2a74ff', '#a848ff', '#ff58a4', '#c4f2ff']).oneMinus().mul(1.9).add(0.02) as unknown as Vec3;
  const seen = (d: Vec3): Vec3 => {
    const w = normalize(rotate(turn, d)) as unknown as Vec3;
    // Below: other sweets and the tray, some lit and some in shadow
    const patch = mx_noise_float(w.mul(3.1).add(seed.mul(50))).mul(0.5).add(0.5) as unknown as Float, glint = smoothstep(0.62, 0.72, patch) as unknown as Float;
    const under = mix(WALNUT.mul(0.35), vec3(0.62, 0.5, 0.42), smoothstep(0.34, 0.62, patch)).add(glint.mul(1.3));
    return mix(under, pmremTexture(room(), w, float(0.03)).rgb.mul(1.7), smoothstep(-0.12, 0.04, w.y)) as unknown as Vec3;
  };
  m.emissiveNode = Fn(() => {
    const eye = normalize(unrotate(turn, positionWorld.sub(cameraPosition) as unknown as Vec3)) as unknown as Vec3;
    const p = local.toVar(), d = (refract(eye, soft, float(1 / 1.52)) as unknown as Vec3).toVar();
    const left = vec3(1).toVar(), out = vec3(0).toVar();
    for (let bounce = 0; bounce < 3; bounce++) {
      const t = float(1e3).toVar(), n = vec3(0, 1, 0).toVar();
      for (const { n: face, d: far } of planes) {
        const speed = dot(face, d).toVar(), at = float(far).sub(dot(face, p)).div(max(speed, 1e-4)).toVar(), nearer = speed.greaterThan(1e-4).and(at.lessThan(t));
        n.assign(select(nearer, face, n));
        t.assign(select(nearer, at, t));
      }
      const step = max(t, 0).toVar();
      p.addAssign(d.mul(step));
      left.mulAssign(exp(dim.mul(step).negate()));
      const cos = dot(d, n).toVar(), sin2 = float(1.52 * 1.52).mul(cos.mul(cos).oneMinus()).toVar(), leaves = sin2.lessThan(1);
      const stays = select(leaves, pow(cos.oneMinus(), 5).mul(0.96).add(0.04), 1).toVar();
      const away = normalize(d.mul(1.52).add(n.mul(sin2.oneMinus().max(0).sqrt().sub(cos.mul(1.52))))) as unknown as Vec3;
      out.addAssign(left.mul(stays.oneMinus()).mul(seen(away)));
      left.mulAssign(stays);
      d.assign(d.sub(n.mul(cos.mul(2))));
    }
    // What is still inside after that comes out all round
    out.addAssign(left.mul(0.45));
    return out.mul(1.45);
  })() as unknown as THREE.Node<'color'>;
  m.colorNode = vec3(0.02) as unknown as THREE.Node<'color'>;
  m.roughnessNode = float(0.07);
  m.ior = 1.52;
  return soft;
};

const facets = (shape: HullShape): THREE.BufferGeometry => {
  const p: number[] = [], n: number[] = [];
  for (const { verts, normal } of shape.faces) for (let k = 1; k + 1 < verts.length; k++) for (const i of [verts[0], verts[k], verts[k + 1]]) { p.push(shape.vertices[3 * i] / CM, shape.vertices[3 * i + 1] / CM, shape.vertices[3 * i + 2] / CM); n.push(...normal); }
  const g = new THREE.BufferGeometry();
  g.setAttribute('position', new THREE.Float32BufferAttribute(p, 3));
  g.setAttribute('normal', new THREE.Float32BufferAttribute(n, 3));
  return g;
};

/** The jar as clear glass: only its reflections cover what is behind it. */
function glassJar(room: () => THREE.Texture): THREE.Mesh {
  const { radius: r, wall: w, height: h, floor: f } = JAR, o = r + w, v = (x: number, y: number) => new THREE.Vector2(x, y);
  const arc = (cx: number, cy: number, rad: number, from: number, to: number, n = 8) => Array.from({ length: n + 1 }, (_, i) => { const a = from + ((to - from) * i) / n; return v(cx + rad * Math.cos(a), cy + rad * Math.sin(a)); });
  const outline = [v(0.001, 0.12), v(o - 1.1, 0.12), ...arc(o - 0.5, 0.5, 0.5, -Math.PI / 2, 0), ...arc(o - 0.05, h - 0.35, 0.24, -Math.PI / 2, Math.PI / 2, 12), ...arc(r + 0.18, h - 0.18, 0.18, Math.PI / 2, Math.PI, 6), ...arc(r - 0.7, f + 0.7, 0.7, 0, -Math.PI / 2, 8), v(0.001, f)];
  const m = new THREE.MeshBasicNodeMaterial({ transparent: true, depthWrite: false, side: THREE.DoubleSide });
  const eye = normalize(positionWorld.sub(cameraPosition)) as unknown as Vec3, n = normalWorld as unknown as Vec3, facing = abs(dot(eye, n)) as unknown as Float;
  const fresnel = pow(facing.oneMinus(), 5).mul(0.96).add(0.04) as unknown as Float, edge = pow(facing.oneMinus(), 3) as unknown as Float;
  m.colorNode = mix(pmremTexture(room(), reflect(eye, n), float(0.03)).rgb.mul(1.25), vec3(0.42, 0.55, 0.5), edge.mul(0.45)) as unknown as THREE.Node<'color'>;
  m.opacityNode = min(fresnel.add(edge.mul(0.15)), 1);
  const mesh = new THREE.Mesh(new THREE.LatheGeometry(outline, 160), m);
  mesh.userData.overlay = true;
  mesh.renderOrder = 2;
  return mesh;
}

/** Oiled walnut boards along x. */
function board(size: [number, number, number], at: [number, number, number], grain: 'x' | 'z'): THREE.Mesh {
  const m = new THREE.MeshPhysicalNodeMaterial(), w = positionWorld, p = (grain === 'x' ? vec3(w.x, w.y, w.z) : vec3(w.z, w.y, w.x)).add(vec3(at[0] * 3.1, 0, at[2] * 5.7)) as unknown as Vec3;
  // Growth rings cut lengthwise: lines that wander along the board and close up here and there, pores drawn out along them
  const wander = mx_noise_float(p.mul(vec3(0.045, 0.3, 0.16))).mul(2.6).add(mx_noise_float(p.mul(vec3(0.14, 0.5, 0.5))).mul(0.5)) as unknown as Float;
  const line = p.z.add(p.y).mul(0.62).mul(1.35).add(wander).mul(1.5).fract() as unknown as Float, ring = smoothstep(0, 0.75, line).mul(smoothstep(1, 0.86, line)) as unknown as Float;
  const fibre = mx_noise_float(vec3(p.x.mul(0.9), p.y.mul(26), p.z.mul(26))).mul(0.5).add(0.5) as unknown as Float;
  const pores = smoothstep(0.62, 0.78, mx_noise_float(vec3(p.x.mul(1.7), p.y.mul(38), p.z.mul(38)).add(9)).mul(0.5).add(0.5)).mul(ring.mul(0.7).add(0.3)) as unknown as Float;
  // Some rings are dark, some hardly show
  const depth = smoothstep(-0.5, 0.45, mx_noise_float(p.mul(vec3(0.02, 0.4, 0.4)).add(17))).mul(0.9).add(0.1) as unknown as Float;
  const tone = mx_noise_float(p.mul(vec3(0.03, 0.12, 0.12)).add(4)).mul(0.22).add(1) as unknown as Float;
  m.colorNode = mix(WALNUT.mul(1.06), WALNUT.mul(0.8), ring.mul(depth)).mul(mix(float(0.84), float(1.14), fibre)).mul(pores.mul(0.42).oneMinus()).mul(tone) as unknown as THREE.Node<'color'>;
  m.roughnessNode = mix(float(0.4), float(0.56), fibre);
  m.clearcoat = 0.12;
  m.clearcoatRoughness = 0.35;
  const mesh = new THREE.Mesh(rounded(size), m);
  mesh.position.set(...at);
  mesh.castShadow = mesh.receiveShadow = true;
  return mesh;
}
const rounded = ([x, y, z]: [number, number, number]): THREE.BufferGeometry => {
  const r = Math.min(0.16, y / 3), s = new THREE.Shape(), a = x / 2 - r, b = z / 2 - r;
  s.moveTo(-a, -b).lineTo(a, -b).lineTo(a, b).lineTo(-a, b).closePath();
  const g = new THREE.ExtrudeGeometry(s, { depth: y - 2 * r, bevelThickness: r, bevelSize: r, bevelSegments: 4 });
  g.rotateX(-Math.PI / 2).translate(0, r - y / 2, 0);
  return g;
};

function cloth(): THREE.Mesh {
  const m = new THREE.MeshStandardNodeMaterial(), p = positionWorld;
  const weave = mx_noise_float(vec3(p.x.mul(9), 0, p.z.mul(9))).mul(0.5).add(0.5);
  m.colorNode = mix(vec3(0.56, 0.52, 0.45), vec3(0.62, 0.58, 0.51), weave) as unknown as THREE.Node<'color'>;
  m.roughness = 0.9;
  const mesh = new THREE.Mesh(new THREE.PlaneGeometry(1500, 1500).rotateX(-Math.PI / 2), m);
  mesh.position.y = -TRAY.board;
  mesh.receiveShadow = true;
  return mesh;
}

async function main() {
  const renderer = new THREE.WebGPURenderer({ canvas: $<HTMLCanvasElement>('view'), antialias: false, requiredLimits: await recommendedLimits() });
  await renderer.init();
  const camera = new THREE.PerspectiveCamera(26, 1, 2, 900), scene = new THREE.Scene();
  const look = createLook({ renderer, scene, camera, look: { look: 'studio', haze: 0.002, contact: 0.85 }, center: [0, 4, 0], radius: 30 });
  const room = () => scene.environment!;
  const { long, wide, rim, edge, board: thick } = TRAY;
  // The rims stand on the cloth, round the board
  const tall = rim + thick, mid = (rim - thick) / 2;
  scene.add(cloth(), board([long + 0.4, thick, wide + 0.4], [0, -thick / 2, 0], 'x'));
  for (const s of [-1, 1]) scene.add(board([long + 2 * edge, tall, edge], [0, mid, (s * (wide + edge)) / 2], 'x'), board([edge, tall, wide], [(s * (long + edge)) / 2, mid, 0], 'z'));
  const jar = glassJar(room);
  scene.add(jar);

  const shapes = makeGems(), beanShape = beanGeometry(), gemShapes = shapes.map(facets);
  const world = await World.create({ renderer, maxBodies: BODIES, ...WORLD }), sweets = await buildSweets(world, shapes);
  scene.add(draw(world, sweets.beans, beanShape, bean), ...sweets.gems.map(({ shape, bodies }, i) => draw(world, bodies, gemShapes[i], gem(shape, room))));
  let angle = 0;
  const pose = () => { const { at, turn } = jarPose(angle); jar.position.set(...at); jar.quaternion.set(...turn); };
  pose();
  const all = [...sweets.beans, ...sweets.gems.flatMap((g) => g.bodies)];
  let sound: SweetSound | null = null, quiet = false;
  function refill() { sweets.refill(); angle = 0; pose(); sound?.forget(); }
  /** Run for `steps`, the jar on its way to `to` (radians) at no more than 100° a second. */
  function advance(steps: number, to: number) {
    if (!steps) return;
    const seconds = steps / RATE, most = 1.75 * seconds;
    angle += Math.min(most, Math.max(-most, to - angle));
    sweets.tip(angle);
    world.update(seconds);
    lapse.value += seconds;
    pose();
  }
  function render() { look.render(); lapse.value = 0; }

  const orbit = { yaw: 0.16, pitch: 0.36, far: 1, middle: new THREE.Vector3(0.5, 5.6, 0) };
  function place() {
    const far = 76 * Math.max(1, 1.7 / camera.aspect) * orbit.far;
    camera.position.set(Math.sin(orbit.yaw) * Math.cos(orbit.pitch), Math.sin(orbit.pitch), Math.cos(orbit.yaw) * Math.cos(orbit.pitch)).multiplyScalar(far).add(orbit.middle);
    camera.lookAt(orbit.middle);
    camera.updateMatrixWorld();
    look.uniforms.haze.value = 0.2 / far;
  }
  const fit = () => { if (!manual) renderer.setPixelRatio(Math.min(devicePixelRatio, 2)); renderer.setSize(innerWidth, innerHeight, false); camera.aspect = innerWidth / innerHeight; camera.updateProjectionMatrix(); place(); };
  addEventListener('resize', fit);
  fit();

  const slider = $<HTMLInputElement>('tip');
  let touched = false;
  slider.addEventListener('input', () => { touched = true; });
  addEventListener('keydown', (e) => { if (e.code === 'KeyR' && !e.repeat && !e.metaKey && !e.ctrlKey) { touched = true; slider.value = '0'; refill(); } if (e.code === 'KeyM') { quiet = !quiet; if (sound) sound.out.gain.value = quiet ? 0 : 1; } });
  // A drag looks round, a click flicks the sweet under it
  let down: { x: number; y: number; moved: boolean } | null = null;
  const canvas = renderer.domElement;
  canvas.addEventListener('pointerdown', (e) => { down = { x: e.clientX, y: e.clientY, moved: false }; canvas.setPointerCapture(e.pointerId); });
  canvas.addEventListener('pointermove', (e) => {
    if (!down || (!down.moved && Math.hypot(e.clientX - down.x, e.clientY - down.y) < 5)) return;
    orbit.yaw -= (e.clientX - down.x) * 0.005;
    orbit.pitch = Math.min(1.45, Math.max(0.06, orbit.pitch + (e.clientY - down.y) * 0.004));
    down = { x: e.clientX, y: e.clientY, moved: true };
    place();
  });
  canvas.addEventListener('pointerup', async (e) => {
    const click = down && !down.moved;
    down = null;
    if (!click) return;
    const ray = new THREE.Raycaster();
    ray.setFromCamera(new THREE.Vector2((e.clientX / innerWidth) * 2 - 1, 1 - (e.clientY / innerHeight) * 2), camera);
    const d = ray.ray.direction, hit = await world.raycast(ray.ray.origin.toArray().map((x) => x * CM) as [number, number, number], d.toArray(), { ignore: sweets.jar });
    if (!hit?.body?.alive || ![sweets.beans, ...sweets.gems.map((g) => g.bodies)].some((list) => list.includes(hit.body!))) return;
    const push = hit.body.mass * 0.9;
    hit.body.applyImpulse([d.x * push, 1.1 * push, d.z * push], hit.point);
  });
  canvas.addEventListener('wheel', (e) => { e.preventDefault(); orbit.far = Math.min(2.2, Math.max(0.25, orbit.far * Math.exp(e.deltaY * 0.001))); place(); }, { passive: false });

  for (let i = 0; i < 2; i++) render();
  await world.device.queue.onSubmittedWorkDone();
  $('status').textContent = '';
  // Browsers allow sound only after a press
  const unmute = () => { if (!sound && !manual) { const ctx = new AudioContext(); sound = new SweetSound(ctx); if (quiet) sound.out.gain.value = 0; void ctx.resume(); } };
  addEventListener('pointerdown', unmute);
  addEventListener('keydown', unmute);
  let reading = false, heard = 0, clock = 0;
  /** Read how the sweets move, and play the blows since the last time. */
  async function listen() {
    if (!sound || reading) return;
    reading = true;
    const at = clock;
    try {
      await world.read();
      const now = sound.clicks(all, angle, at - heard, new THREE.Vector3().setFromMatrixColumn(camera.matrixWorld, 0).toArray()), ctx = sound.out.context;
      heard = at;
      if (ctx.state === 'running') sound.play(now, ctx.currentTime + 0.01, 1 / 60);
    } finally { reading = false; }
  }
  let last = performance.now(), owed = 0, ran = 0;
  if (!manual) renderer.setAnimationLoop((now: number) => {
    const passed = Math.min((now - last) / 1000, 0.05);
    last = now;
    owed += passed;
    ran += passed;
    // It tips by itself until somebody takes the slider
    if (!touched && ran > 1.2) slider.value = String(Math.min(118, (ran - 1.2) * 34));
    const steps = Math.floor(owed * RATE);
    owed -= steps / RATE;
    advance(steps, (Number(slider.value) * Math.PI) / 180);
    clock += steps / RATE;
    render();
    void listen();
  });
  // For films and checks: step by hand
  Object.assign(window, { sweets: { renderer, scene, camera, orbit, place, refill, advance, render, world, sweets, all, SweetSound, get angle() { return angle; } } });
}

main().catch((e: unknown) => { console.error(e); $('status').textContent = e instanceof Error ? e.message : String(e); });
