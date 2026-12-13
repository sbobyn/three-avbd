// Hair (STE-3657): a head with a full head of hair you can drag and shake. The guides are simulated by the per-strand
// Stable Cosserat Rods kernel (src/hair/, docs/RODS_DESIGN.md §8.12), or, by the Method switch, by the library's particle
// rods in a World (the hair evaluation's arm A); 20,000 hairs are drawn between the guides in the vertex shader, shaded
// and shadowed (examples/hair-look-*.ts, §8.10). The scene is examples/hair-scene.ts, the two methods hair-arms.ts. A
// polished, single-purpose page; the research viewer (examples/hair-eval.html) stays apart from it and off the gallery.
//
// Stepping: one 1/120 s step at a time, at most two a frame and two frames of steps on the GPU (hair-eval-pacing.ts), so
// a GPU slower than real time gives slow motion, never bigger steps. Each step advances the bust's motion (the drag
// spring, the lean, a shake or nod) and the wind by 1/120 s, so the motion is the same at any frame rate.
// Dragging: a press within the head's reach (the head and its hair, seen from the camera) grabs the bust on the plane
// through the head facing the camera; anywhere else the camera orbits. The drawn hairs are pushed out of the head sphere
// and the neck, shoulder and torso capsules in the vertex shader (only the guides collide in the simulation).
// The stats line: the method's GPU time a step (timestamps: the kernel's pass, or the World's step by phase), the
// render passes' GPU time a frame (three's render timestamps), the frame time and the speed against real time. Without
// 'timestamp-query' it says so.

import { clamp, dot, float, length, max, mix, select, smoothstep, uniform, vec3 } from 'three/tsl';
import * as THREE from 'three/webgpu';
import { GLTFLoader } from 'three/addons/loaders/GLTFLoader.js';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
import { hairTurn, readHairShape, type HairShape } from './hair-glb.ts';
import { maxBytes } from '../src/cook/glb.ts';
import { collections, textures, salonCuts } from './hair-collection.ts';
import { layeredCuts, selectedCut, type LayeredCut } from './hair-layered.ts';
import { buildLayeredRun, type LayeredRun } from './hair-quiff-run.ts';
import { recommendedLimits } from '../src/lib/index.ts';
import { StepPacer } from './hair-eval-pacing.ts';
import { buildHairRun, type HairRun, type HairStage } from './hair-arms.ts';
import { HAIR_COLOURS } from './hair-look-shading.ts';
import { hairTools } from './hair-tools.ts';
import type { HairBrush } from './hair-brush.ts';
import { hairFrame, nextHairSettings } from './hair-panel.ts';
import { hairMotion, takeLabels, type Take } from './hair-motion.ts';
import { tied, tiedCrown } from './hair-tied.ts';
import { portraitScalp } from './hair-scalp.ts';
import { fitPortrait } from './hair-portrait.ts';
import { createHairLook, createLookShared, type HairInput, type HairLook } from './hair-look-strands.ts';
import { A_MAX_GUIDES, BustMotion, DRAWN_STRANDS, DT, formatSettings, gravityWith, GUIDE_CHOICES, HEAD, PIVOT, headCentreAt, type Method, NECK_CAPSULE, parseSettings, type Pose, R, REST_POSE, scalpEdge, type Settings, SHOULDERS, STRAND_STEPS, CUTS, STYLES, TORSO, type V3, windAt, worldShapes, WORLD_ITERATIONS } from './hair-scene.ts';
import { releaseRenderer, requireWebGpu, startExample } from './startup.ts';

type F = THREE.Node<'float'>;
type V = THREE.Node<'vec3'>;

const status = document.getElementById('status')!;
const caption = document.getElementById('caption')!;
const stylesRow = document.getElementById('styles')!;
const methodsRow = document.getElementById('methods')!;
const guidesSelect = document.getElementById('guides') as HTMLSelectElement;
const windInput = document.getElementById('wind') as HTMLInputElement;
const windText = document.getElementById('windText') as HTMLOutputElement;
const shakeButton = document.getElementById('shake') as HTMLButtonElement;
const nodButton = document.getElementById('nod') as HTMLButtonElement;
const resetButton = document.getElementById('reset') as HTMLButtonElement;
const pauseButton = document.getElementById('pause') as HTMLButtonElement;
const timing = document.getElementById('timing')!;
const colour = document.getElementById('colour') as HTMLSelectElement;
const cage = document.getElementById('cage') as HTMLInputElement;
const toggle = document.getElementById('toggle') as HTMLButtonElement;
const panel = document.getElementById('panel')!;
const card = document.querySelector('aside')!;
const front = document.getElementById('front') as HTMLButtonElement;
const crown = document.getElementById('crown') as HTMLButtonElement;
const back = document.getElementById('back') as HTMLButtonElement;
const startup = startExample(status);

const METHOD_LABEL: Record<Method, string> = { S: 'Strand kernel', A: 'Library rods (AVBD)' };
const STAGES: Record<HairStage, string> = {
  groom: 'laying out the groom', neighbours: 'finding neighbouring guides', records: 'making the strands\' rest frames', solver: 'making the strand kernel',
  world: 'creating the World', particles: 'adding particles, pins and stretch rows', rods: 'adding rod elements',
};
/** How far from the head's centre a press still grabs it (m): the head and the hair on it. */
const GRAB_RADIUS = R + 0.07;
/** How far out of each collider the drawn hairs are kept (m). */
const DRAW_MARGIN = 0.0015;
const fmt = (n: number) => n.toLocaleString('en-US');
const message = (error: unknown) => (error instanceof Error ? error.message : String(error));
/** Resolves after the page has drawn a frame. */
const nextPaint = () => new Promise<void>((resolve) => requestAnimationFrame(() => setTimeout(resolve, 0)));

/** The push-out the drawn hairs get: uniforms for the bust's colliders, set from the pose after each step. */
function pushOut() {
  const v = () => uniform(new THREE.Vector3());
  const head = v(), neck = [v(), v()], shoulders = [v(), v()], torso = [v(), v()];
  const outOfSphere = (p: V, c: V, r: number): V => {
    const d = p.sub(c), len = length(d);
    return select(len.lessThan(r), c.add(d.mul(float(r).div(max(len, 1e-6)))), p);
  };
  const outOfCapsule = (p: V, a: V, b: V, r: number): V => {
    const ab = b.sub(a);
    const t = clamp(dot(p.sub(a), ab).div(max(dot(ab, ab), 1e-12)), 0, 1) as F;
    return outOfSphere(p, a.add(ab.mul(t)), r);
  };
  const collide = (p: V, fallSide?: F): V => {
    // The long cut falls either in front of or behind the knit. Keep the
    // whole lock on its authored side through the gap between capsules.
    if (fallSide) {
      const drop = shoulders[0].y.sub(p.y);
      const clearance = smoothstep(-.063,.052,drop).mul(.065).add(.067);
      const z = p.z.sub(shoulders[0].z);
      const fitted = max(z.mul(fallSide),clearance).mul(fallSide);
      p = vec3(p.x,p.y,shoulders[0].z.add(mix(z,fitted,smoothstep(-.148,-.049,drop))));
    }
    let q = outOfSphere(p, head, R + DRAW_MARGIN);
    q = outOfCapsule(q, neck[0], neck[1], NECK_CAPSULE.r + DRAW_MARGIN);
    q = outOfCapsule(q, shoulders[0], shoulders[1], SHOULDERS.r + DRAW_MARGIN);
    return outOfCapsule(q, torso[0], torso[1], TORSO.r + DRAW_MARGIN);
  };
  const set = (pose: Pose) => {
    const s = worldShapes(pose);
    head.value.set(...s.head);
    for (const [pair, c] of [[neck, s.neck], [shoulders, s.shoulders], [torso, s.torso]] as const) { pair[0].value.set(...c.a); pair[1].value.set(...c.b); }
  };
  set(REST_POSE);
  return { collide, set };
}

/** Fit a knit shell over the existing CC0 shoulders and arms. Cut the
 * neck inside a raised collar, well below the moving jaw. */
function bustMeshes(body: THREE.BufferGeometry) {
  const cloth = new THREE.MeshStandardNodeMaterial({ color: 0x354457, roughness: .93, side: THREE.DoubleSide });
  const pos = body.getAttribute('position'), index = body.index!;
  const faces: number[] = [];
  for (let i=0;i<index.count;i+=3) {
    const a=index.getX(i), b=index.getX(i+1), c=index.getX(i+2);
    if (Math.max(pos.getY(a),pos.getY(b),pos.getY(c)) <= 1.485 &&
        Math.min(pos.getY(a),pos.getY(b),pos.getY(c)) >= 1.075) faces.push(a,b,c);
  }
  const shell = new THREE.BufferGeometry();
  const points = new Float32Array(pos.count*3);
  for (let i=0;i<pos.count;i++) {
    const x=pos.getX(i), y=pos.getY(i), z=pos.getZ(i);
    // Ease over the sternum and bridge the fabric between the chest and waist.
    const chest = THREE.MathUtils.smoothstep(z,.025,.075) * (1-THREE.MathUtils.smoothstep(Math.abs(x),.09,.16));
    const ease = .103-.023*THREE.MathUtils.smoothstep(y,1.26,1.39);
    const front = THREE.MathUtils.lerp(z,Math.max(z,ease),chest*(1-THREE.MathUtils.smoothstep(y,1.34,1.405)));
    // Shape the shoulder slope into a circular neckline under the ribbing.
    const w = THREE.MathUtils.smoothstep(y,1.395,1.46);
    const az = Math.atan2(x,z+.019);
    points.set([THREE.MathUtils.lerp(x*1.035,.059*Math.sin(az),w),
      Math.max(1.038,y-.037),THREE.MathUtils.lerp(front*1.06,.056*Math.cos(az),w)],3*i);
  }
  // Smooth the knit across the underlying anatomy. Preserve the neck opening
  // and the lower rim of the sweater.
  const rings = new Map<number,Set<number>>();
  for (let i=0;i<faces.length;i+=3) for (let j=0;j<3;j++) {
    const a=faces[i+j], b=faces[i+(j+1)%3];
    if (!rings.has(a)) rings.set(a,new Set());
    rings.get(a)!.add(b);
  }
  const previous = new Float32Array(points.length);
  for (let pass=0;pass<6;pass++) {
    previous.set(points);
    for (const [i,ring] of rings) {
      const y=previous[3*i+1];
      if (y<=1.04 || y>1.385) continue;
      for (let axis=0;axis<3;axis++) {
        let mean=0;
        for (const k of ring) mean+=previous[3*k+axis];
        points[3*i+axis]=.45*previous[3*i+axis]+.55*mean/ring.size;
      }
    }
  }
  // Finish the three open contours independently. Duplicate the bottom
  // vertices for flat underside normals, without bridging the arms to the waist.
  const boundary = new Map<string,[number,number]>();
  for (let i=0;i<faces.length;i+=3) for(let j=0;j<3;j++) {
    const a=faces[i+j], b=faces[i+(j+1)%3];
    if (!boundary.delete(b+':'+a)) boundary.set(a+':'+b,[a,b]);
  }
  const next = new Map([...boundary.values()].filter(([a])=>points[3*a+1]<1.18));
  const vertices = Array.from(points);
  while (next.size) {
    const loop:number[]=[];
    let i=next.keys().next().value!;
    while (next.has(i)) {
      loop.push(i);
      const b=next.get(i)!;
      next.delete(i);
      i=b;
    }
    if (i!==loop[0]) throw new Error('Open knit contour');
    const contour=loop.map(k=>new THREE.Vector2(points[3*k],points[3*k+2]));
    const start=vertices.length/3;
    for (const v of contour) vertices.push(v.x,1.038,v.y);
    for(let k=0;k<loop.length;k++) {
      const l=(k+1)%loop.length;
      faces.push(loop[l],loop[k],start+k,loop[l],start+k,start+l);
    }
    const cap=vertices.length/3;
    for (const v of contour) vertices.push(v.x,1.038,v.y);
    for(const [a,b,c] of THREE.ShapeUtils.triangulateShape(contour,[])) faces.push(cap+a,cap+b,cap+c);
  }
  shell.setAttribute('position',new THREE.Float32BufferAttribute(vertices,3));
  shell.setIndex(faces);
  shell.computeVertexNormals();
  const torso = new THREE.Mesh(shell,cloth);
  const collar = new THREE.LatheGeometry([[.056,1.409],[.063,1.421],[.064,1.427],
    [.063,1.447],[.061,1.451],[.056,1.452],[.051,1.448],[.049,1.432]].map(([r,y]) => new THREE.Vector2(r,y)),64);
  collar.scale(1,1,.95);
  const trim = new THREE.MeshStandardNodeMaterial({ color:0x2b394c, roughness:.95, side:THREE.DoubleSide });
  torso.add(new THREE.Mesh(collar,trim));
  const update = (pose: Pose) => {
    torso.position.set(...pose.offset);
  };
  update(REST_POSE);
  return { objects: [torso], update, disposables: [cloth, shell, trim, collar] };
}

try {
  requireWebGpu();
  const renderer = startup.own(new THREE.WebGPURenderer({ antialias: true, requiredLimits: await recommendedLimits(), trackTimestamp: true }), releaseRenderer);
  await renderer.init();
  if (!(renderer.backend as unknown as { isWebGPUBackend?: boolean }).isWebGPUBackend) throw new Error('Hair requires a WebGPU renderer.');
  renderer.setPixelRatio(Math.min(devicePixelRatio, 2));
  renderer.setSize(innerWidth, innerHeight);
  document.body.append(renderer.domElement);
  const gpuDevice = (renderer.backend as unknown as { device?: GPUDevice }).device;
  if (gpuDevice) startup.guard(gpuDevice.lost.then((info) => { if (!startup.stopped) throw new Error(`the GPU device was lost (${info.reason}${info.message ? `: ${info.message}` : ''})`); }));
  const drawTimed = (renderer.backend as unknown as { trackTimestamp?: boolean }).trackTimestamp === true;

  const scene = new THREE.Scene();
  scene.background = new THREE.Color(0x15181d);
  const camera = new THREE.PerspectiveCamera(35, innerWidth / innerHeight, 0.02, 50);
  let cut = selectedCut(location.search);
  const startTied = !cut && tied(parseSettings(location.search).style);
  if (cut) camera.position.fromArray(cut.camera);
  else if (startTied) camera.position.set(-.84,1.64,.34);
  else camera.position.set(-.46,1.62,.83);
  scene.add(new THREE.HemisphereLight(0xe8eeff, 0x3a3228, 1.4));
  const sun = new THREE.DirectionalLight(0xffffff, 2);
  scene.add(sun);
  // The hair's look (shared uniforms, light maps, noise); the light at 35° round from the front, 50° up (the viewer's)
  const lookShared = startup.own(createLookShared(), (s) => s.dispose());
  {
    const a = (35 * Math.PI) / 180, e = (50 * Math.PI) / 180;
    lookShared.look.toLight.value.set(Math.cos(e) * Math.sin(a), Math.sin(e), Math.cos(e) * Math.cos(a)).normalize();
    sun.position.copy(lookShared.look.toLight.value);
  }
  const portrait = document.getElementById('portrait') as HTMLSelectElement;
  const requested = new URLSearchParams(location.search).get('model');
  if (requested === 'male' || requested === 'female') portrait.value = requested;
  const modelName = () => portrait.value === 'male' || portrait.value === 'female' ? portrait.value :
    cut && 'collection' in cut && cut.collection === 'Men' ? 'male' : 'female';
  const avatar = await new GLTFLoader().loadAsync('/mannequins/hair-head.glb');
  const face = avatar.scene.children[0] as THREE.Mesh;
  for (const material of [face.material].flat()) material.dispose();
  const template = startup.own(face.geometry, geometry => geometry.dispose());
  async function makePortrait(name: 'male' | 'female') {
    const base = await new GLTFLoader().loadAsync('/mannequins/'+name+'-hero.glb');
    const body = base.scene.getObjectByProperty('isMesh', true) as THREE.SkinnedMesh;
    try {
      if (startup.stopped) throw new Error('Hair viewer stopped');
      const bust = startup.own(bustMeshes(body.geometry), b => { for (const d of b.disposables) d.dispose(); });
      const head = startup.own(template.clone(), g => g.dispose());
      fitPortrait(head,name);
      const pos = head.getAttribute('position'), colours = head.getAttribute('color');
      for (let i = 0; i < pos.count; i++) {
        const x = pos.getX(i), y = pos.getY(i), z = pos.getZ(i);
        const edge = scalpEdge(Math.atan2(x, -z)) - Math.atan2(Math.hypot(x, z), y);
        const shade = 1 - .965 * THREE.MathUtils.smoothstep(edge, .015, .115);
        colours.setXYZ(i, colours.getX(i) * shade, colours.getY(i) * shade, colours.getZ(i) * shade);
      }
      return { bust, head, scalp: portraitScalp(head) };
    } finally {
      body.geometry.dispose();
      body.skeleton.dispose();
      for (const m of [body.material].flat()) m.dispose();
    }
  }
  const portraits: Partial<Record<'male' | 'female', Awaited<ReturnType<typeof makePortrait>>>> = {};
  let bust: ReturnType<typeof bustMeshes> | undefined;
  lookShared.look.sky.value.set(.52, .53, .59);
  lookShared.look.light.value.set(2.7, 2.55, 2.4);
  lookShared.look.curl.value = .008;
  lookShared.look.lengthVar.value = .24;
  const push = pushOut();
  // Show the torso only when the matching head and groom are ready.

  // ---- dragging the bust (registered before the camera controls, so a grab can turn them off first) ----
  const motion = new BustMotion();
  const neckRotation = uniform(new THREE.Vector4(0,0,0,1));
  let takes: ReturnType<typeof hairMotion> | undefined;
  // Animation clips are optional and never bundled. Use the built-in gestures by default.
  if (import.meta.env.DEV && import.meta.env.VITE_HAIR_TAKES_BASE64) {
    try {
      const bytes = Uint8Array.from(atob(import.meta.env.VITE_HAIR_TAKES_BASE64), c => c.charCodeAt(0)).buffer;
      if (bytes) {
        const glb = await new GLTFLoader().parseAsync(bytes,'');
        takes = startup.own(hairMotion(glb.scene,glb.animations,1.14), t => t.dispose());
      }
    } catch (error) { console.warn('Using fallback gestures because the optional motion could not load',error); }
  }
  let pose: Pose = REST_POSE;
  let controls: OrbitControls | null = null;
  const pointer = new THREE.Vector2();
  const raycaster = new THREE.Raycaster();
  let stroke = 0;
  let brush: HairBrush | undefined;
  let grab: { start: THREE.Vector3; last: THREE.Vector3; time: number; id: number; plane: THREE.Plane; offset: THREE.Vector3 } | null = null;
  const rayAt = (event: PointerEvent) => {
    const rect = renderer.domElement.getBoundingClientRect();
    pointer.set(((event.clientX - rect.left) / rect.width) * 2 - 1, -((event.clientY - rect.top) / rect.height) * 2 + 1);
    raycaster.setFromCamera(pointer, camera);
    return raycaster.ray;
  };
  const headPoint = () => new THREE.Vector3(...headCentreAt(pose));
  const onHead = (ray: THREE.Ray) => ray.distanceSqToPoint(headPoint()) < GRAB_RADIUS ** 2;
  const radius = () => tools.tool === 'wind' ? .085 : tools.tool === 'comb' ? .044 : .037;
  const ring = (event: PointerEvent) => {
    const scale = camera.projectionMatrix.elements[5] * canvas.clientHeight / (2 * headPoint().distanceTo(camera.position));
    tools.cursor(event.clientX, event.clientY, radius() * scale, !!grab);
  };
  const onDown = (event: PointerEvent) => {
    if (grab || paused || !holder.run || event.button !== 0) return;
    const ray = rayAt(event);
    if (tools.tool === 'head' && !onHead(ray)) return;
    // Grab: the bust follows the pointer on the plane through the head facing the camera
    const normal = camera.getWorldDirection(new THREE.Vector3());
    const plane = new THREE.Plane().setFromNormalAndCoplanarPoint(normal, headPoint());
    const hit = ray.intersectPlane(plane, new THREE.Vector3());
    if (!hit) return;
    grab = { start: hit, last: hit.clone(), time: event.timeStamp, id: event.pointerId, plane, offset: new THREE.Vector3(...motion.offset).sub(hit) };
    if (controls) controls.enabled = false;
    renderer.domElement.setPointerCapture(event.pointerId);
    if (tools.tool !== 'head') {
      brush = { kind: tools.tool, stroke: ++stroke, origin: ray.origin.toArray(), ray: ray.direction.toArray(),
        travel: [0,0,0], velocity: [0,0,0], radius: radius(), head: headCentreAt(pose), headRadius: R };
      ring(event);
    }
    renderer.domElement.style.cursor = brush ? 'crosshair' : 'grabbing';
  };
  const onMove = (event: PointerEvent) => {
    const ray = rayAt(event);
    if (tools.tool !== 'head' && holder.run && !paused && (!grab || grab.id === event.pointerId)) {
      ring(event);
      canvas.style.cursor = 'crosshair';
      if (!grab) return;
    }
    if (!grab) { renderer.domElement.style.cursor = holder.run && !paused && onHead(ray) ? 'grab' : ''; return; }
    if (event.pointerId !== grab.id) return;
    const hit = ray.intersectPlane(grab.plane, new THREE.Vector3());
    if (!hit) return;
    if (brush) {
      if (brush.kind !== 'grab') {
        brush.origin = ray.origin.toArray();
        brush.ray = ray.direction.toArray();
      }
      brush.travel = hit.clone().sub(grab.start).clampLength(0, .23).toArray();
      brush.velocity = hit.clone().sub(grab.last).multiplyScalar(1000 / Math.max(8, event.timeStamp - grab.time)).clampLength(0, 1.8).toArray();
      grab.time = event.timeStamp;
      grab.last.copy(hit);
    } else motion.hold(hit.add(grab.offset).toArray() as V3);
  };
  const releaseGrab = () => {
    tools.hide();
    canvas.style.cursor = '';
    brush = undefined;
    if (!grab) return;
    const id = grab.id;
    grab = null;
    if (canvas.hasPointerCapture(id)) canvas.releasePointerCapture(id);
    motion.release();
    if (controls) controls.enabled = true;
    renderer.domElement.style.cursor = '';
  };
  const onUp = (event: PointerEvent) => { if (grab?.id === event.pointerId) releaseGrab(); };
  const canvas = renderer.domElement;
  const tools = startup.own(hairTools(releaseGrab), t => t.dispose());
  const { signal } = startup.own(new AbortController(), controller => { releaseGrab(); controller.abort(); });
  canvas.addEventListener('pointerdown', onDown, { signal });
  canvas.addEventListener('pointermove', onMove, { signal });
  canvas.addEventListener('pointerup', onUp, { signal });
  canvas.addEventListener('pointercancel', onUp, { signal });
  canvas.addEventListener('lostpointercapture', onUp, { signal });
  canvas.addEventListener('pointerleave', tools.hide, { signal });
  window.addEventListener('blur', releaseGrab, { signal });
  controls = startup.own(new OrbitControls(camera, canvas), (c) => c.dispose());
  controls.target.set(0, cut ? ('collection' in cut ? 1.58-.025*cut.length : 1.59) : 1.50, startTied ? -.052 : 0);
  controls.update();
  const frame = () => {
    const { w, h, left, top, zoom } = hairFrame(innerWidth, innerHeight, card.getBoundingClientRect(), !panel.hidden);
    camera.zoom = zoom;
    camera.setViewOffset(w, h, -left / 2, -top / 2, w, h);
  };
  const setPanel = (open: boolean) => {
    panel.hidden = !open;
    card.classList.toggle('compact', !open);
    toggle.setAttribute('aria-expanded', String(open));
    toggle.textContent = open ? 'Hide controls' : 'Show controls';
    frame();
  };
  const observer = startup.own(new ResizeObserver(frame), o => o.disconnect());
  observer.observe(card);
  frame();
  toggle.addEventListener('click', () => setPanel(panel.hidden));
  const spin = document.getElementById('spin') as HTMLButtonElement;
  const left = document.getElementById('left') as HTMLButtonElement;
  const right = document.getElementById('right') as HTMLButtonElement;
  function turntable(on: boolean) {
    controls!.autoRotate = on;
    spin.setAttribute('aria-pressed',String(on));
  }
  controls.autoRotateSpeed = 4;
  controls.addEventListener('start', () => turntable(false));
  spin.onclick = () => turntable(!controls!.autoRotate);
  const view = (x: number,z: number) => {
    turntable(false);
    const distance = cut ? Math.hypot(cut.camera[0],cut.camera[2]) : 1.12;
    const y = cut ? ('collection' in cut ? 1.58-.025*cut.length : 1.59) : 1.49;
    controls!.target.set(0,y,0);
    camera.position.set(x*distance,y+.015,z*distance);
    controls!.update();
  };
  crown.addEventListener('click', () => {
    turntable(false);
    controls!.target.set(0, 1.585, 0);
    camera.position.set(.04, 2.23, .10);
    controls!.update();
  });
  front.onclick = () => view(0,1);
  left.onclick = () => view(-1,0);
  right.onclick = () => view(1,0);
  back.onclick = () => view(0,-1);
  controls.minDistance = 0.4;
  controls.maxDistance = 4;

  // ---- the run: one method's simulation and its hair ----
  let settings: Settings = parseSettings(location.search);
  if (cut) settings = { ...settings, method: 'S', style: 'swept' };
  let layer: LayeredRun | undefined;
  let shape: HairShape | undefined, turn = 0, fileGeneration = 0;
  const url = () => {
    const params = new URLSearchParams(formatSettings(settings));
    if (cut) params.set('groom',cut.id);
    if (portrait.value !== 'auto') params.set('model',portrait.value);
    return location.pathname + (params.size ? '?' + params : '');
  };
  let paused = false;
  let generation = 0;
  /** The run on show, released before the renderer at shutdown. */
  let crownMesh: ReturnType<typeof tiedCrown> | undefined;
  const holder = startup.own({ run: null as HairRun | null, look: null as HairLook | null, note: '' }, (h) => teardown(h));
  function teardown(h: { run: HairRun | null; look: HairLook | null }) {
    releaseGrab();
    if (layer) { scene.remove(layer.layer); layer = undefined; }
    if (crownMesh) { scene.remove(crownMesh.group); crownMesh.dispose(); crownMesh = undefined; }
    const { look, run } = h;
    h.run = null;
    h.look = null;
    timing.textContent = '';
    try {
      if (look) { scene.remove(...look.objects); look.dispose(); }
    } finally { run?.destroy(); }
  }
  const pacer = new StepPacer({ dt: DT, maxSteps: 2, maxInFlight: 2 });
  let steps = 0;
  const costs = { physicsMs: null as number | null, drawMs: null as number | null, encode: 0, encodes: 0, encodeMs: null as number | null };

  async function build() {
    generation++;
    pacer.reset();
    if (bust) scene.remove(...bust.objects);
    teardown(holder);
    motion.reset();
    takes?.reset();
    neckRotation.value.set(0,0,0,1);
    pose = REST_POSE;
    push.set(pose);
    const name = modelName();
    const character = portraits[name] ??= await makePortrait(name);
    if (startup.stopped || wanted) return;
    const { head, scalp } = character;
    bust = character.bust;
    bust.update(pose);
    steps = 0;
    costs.physicsMs = costs.drawMs = costs.encodeMs = null;
    costs.encode = costs.encodes = 0;
    const label = cut ? `Building ${cut.label}` : `Building ${STYLES[settings.style].label.toLowerCase()} hair, ${fmt(settings.guides)} guides (${METHOD_LABEL[settings.method]})`;
    const started = performance.now();
    const stage = async (name: HairStage, detail = '') => {
      if (startup.stopped) throw new Error('Hair viewer stopped');
      status.textContent = `${label}: ${STAGES[name]}${detail}… ${((performance.now() - started) / 1000).toFixed(1)} s`;
      await nextPaint();
      if (startup.stopped) throw new Error('Hair viewer stopped');
    };
    const run = cut ? await buildLayeredRun(renderer, cut, scalp, shape, turn) : await buildHairRun(renderer, { method: settings.method, style: settings.style, guides: settings.guides }, stage);
    if (startup.stopped) { run.destroy(); return; }
    // Own resources as soon as each one exists, including when look setup fails.
    holder.run = run;
    if ('layer' in run) {
      layer = run as LayeredRun;
      layer.colour(colour.value);
      scene.add(layer.layer);
    }
    const style = settings.style;
    const waves = style === 'waves', swept = style === 'swept';
    if (tied(style)) {
      crownMesh = tiedCrown(style,scalp);
      crownMesh.colour(colour.value);
      crownMesh.update(pose);
      scene.add(crownMesh.group);
    }
    const params = lookShared.look;
    params.curl.value = cut ? cut.curl : swept ? .0045 : waves ? .009 : tied(style) ? .006 : .0035;
    params.curlFreq.value = waves ? 15 : 10;
    params.frizz.value = cut ? cut.frizz : swept ? .0018 : .0012;
    params.lengthVar.value = swept ? .29 : waves ? .18 : style==='short' ? .2 : tied(style) ? .26 : .18;
    const dense = swept || style==='short' || style==='shoulder';
    params.width.value = layer ? .00048 : swept ? .00083 : dense ? .00105 : .00052;
    params.clumpShare.value = swept ? .73 : dense ? .58 : .85;
    const scalpRadii = tied(style) || layer ? run.input!.scalpRadii : scalp(run.rest,run.verts);
    const input: HairInput = { ...run.input!, male: name === 'male', scalpRadii, dense, tied:tied(style), waves, cutLength:STYLES[style].length, collide: push.collide, skullOffset: HEAD[1]-PIVOT[1], neckRotation: takes ? neckRotation : undefined };
    const look = createHairLook(input, { kind: 'guides' }, lookShared.look, lookShared.rig, lookShared.noise, head);
    holder.look = look;
    look.setCage(cage.checked);
    look.setStrands(shape ? 0 : DRAWN_STRANDS, true);
    look.setHead(true);
    scene.add(...bust.objects, ...look.objects);
    rate = { frameMs: 0, speed: 0 };
    shownText = '';
    holder.note = `built in ${((performance.now() - started) / 1000).toFixed(1)} s`;
    window_ = { start: performance.now(), frames: 0, steps: 0 };
  }
  let wanted: Settings | null = null;
  let rebuilding = false;
  async function drain() {
    rebuilding = true;
    try {
      while (wanted !== null && !startup.stopped) {
        settings = wanted;
        wanted = null;
        reflect();
        try {
          await build();
        } catch (error) {
          teardown(holder);
          if (startup.stopped) return;
          setPanel(true);
          status.textContent = `Could not build: ${message(error)}\nPick another setting or Reset (R).`;
        }
      }
    } finally {
      rebuilding = false;
    }
  }
  const request = (patch: Partial<Settings>) => {
    if (startup.stopped) return;
    wanted = nextHairSettings(settings, wanted, patch);
    if (!rebuilding) startup.guard(drain());
  };

  // ---- controls ----
  portrait.onchange = () => request({});
  for (const [key, preset] of Object.entries(HAIR_COLOURS)) colour.add(new Option(preset.label, key));
  colour.value = 'brown';
  colour.addEventListener('change', () => { lookShared.look.hair.load(colour.value); crownMesh?.colour(colour.value); layer?.colour(colour.value); });
  cage.checked = false;
  cage.addEventListener('change', () => holder.look?.setCage(cage.checked));
  const styleButtons = CUTS.map((style) => {
    const b = document.createElement('button');
    b.type = 'button';
    b.textContent = STYLES[style].label;
    b.addEventListener('click', () => {
      if (cut || tied(style) !== tied(settings.style)) {
        camera.position.set(...(tied(style) ? [-.84,1.64,.34] : [-.46,1.62,.83]) as V3);
        controls!.target.set(0,1.50,tied(style) ? -.052 : 0);
        controls!.update();
      }
      clearShape();
      cut = undefined;
      request({ style });
    });
    stylesRow.append(b);
    return [style, b] as const;
  });
  const chooseCut = (preset: LayeredCut) => {
    cut = preset;
    camera.position.fromArray(preset.camera);
    controls!.target.set(0,'collection' in preset ? 1.58-.025*preset.length : 1.59,0);
    controls!.update();
    request({ style: 'swept', method: 'S' });
  };
  const salon = () => cut && 'collection' in cut ? cut : undefined;
  const chooseVariant = (collection: string, texture: string) => {
    const length = salon()?.length ?? 1;
    chooseCut(salonCuts.find(c => c.collection === collection && c.texture === texture && c.length === length)!);
  };
  function choices(id: string, names: readonly string[], choose: (name: string) => void) {
    const row = document.getElementById(id)!;
    return names.map(name => {
      const b = document.createElement('button');
      b.type = 'button';
      b.textContent = name;
      b.addEventListener('click', () => choose(name));
      row.append(b);
      return b;
    });
  }
  const collectionButtons = choices('collection',['Showcase', ...collections],name => {
    if (name === 'Showcase') chooseCut(layeredCuts[0]);
    else chooseVariant(name,salon()?.texture ?? 'Straight');
  });
  const textureButtons = choices('texture',textures,name => chooseVariant(salon()?.collection ?? "Men",name));
  const layeredButtons = layeredCuts.map(preset => {
    const button = document.createElement('button');
    button.type = 'button';
    button.textContent = preset.label;
    button.addEventListener('click', () => chooseCut(preset));
    stylesRow.append(button);
    return button;
  });
  const file = document.getElementById('hair-file') as HTMLInputElement;
  const clear = document.getElementById('clear-hair') as HTMLButtonElement;
  const rotateHair = document.getElementById('turn-hair') as HTMLButtonElement;
  const meshNote = document.getElementById('mesh-note')!;
  function clearShape() {
    fileGeneration++;
    shape = undefined;
    turn = 0;
    file.value = '';
    meshNote.textContent = '';
    clear.disabled = rotateHair.disabled = true;
  }
  file.onchange = () => startup.guard((async () => {
    const input = file.files?.[0];
    if (!input) return;
    const generation = ++fileGeneration;
    meshNote.textContent = 'Reading geometry…';
    try {
      if (input.size > maxBytes) throw new Error('Choose a GLB up to 16 MiB');
      const imported = await readHairShape(await input.arrayBuffer());
      if (generation !== fileGeneration || startup.stopped) return;
      shape = imported;
      turn = hairTurn(imported);
      clear.disabled = rotateHair.disabled = false;
      meshNote.textContent = input.name+' · fitted by nape direction. Rotate if needed.';
      chooseCut(cut ?? salonCuts[1]);
    } catch (error) {
      if (generation === fileGeneration && !startup.stopped) meshNote.textContent = message(error);
    }
  })());
  clear.onclick = () => { clearShape(); request({}); };
  rotateHair.onclick = () => { turn = (turn+Math.PI/2)%(2*Math.PI); request({}); };
  startup.own(file, () => {
    clearShape();
    file.disabled = true;
    file.onchange = clear.onclick = rotateHair.onclick = null;
  });
  const methodButtons = (['S', 'A'] as Method[]).map((method) => {
    const b = document.createElement('button');
    b.type = 'button';
    b.textContent = METHOD_LABEL[method];
    b.addEventListener('click', () => request({ method }));
    methodsRow.append(b);
    return [method, b] as const;
  });
  for (const g of GUIDE_CHOICES) guidesSelect.add(new Option(fmt(g), String(g)));
  const fixedGuides = new Option('864 · authored','864');
  fixedGuides.disabled = true;
  guidesSelect.addEventListener('change', () => request({ guides: Number(guidesSelect.value) }));
  const showWind = () => { windText.value = settings.wind > 0 ? `${Math.round(settings.wind * 100)}%, gusting` : 'off'; };
  windInput.addEventListener('input', () => {
    settings = { ...settings, wind: Number(windInput.value) / 100 };
    if (wanted) wanted = { ...wanted, wind: settings.wind };
    showWind();
    history.replaceState(null, '', url());
  });
  const reflect = () => {
    tools.setEnabled(!cut && settings.method === 'S');
    const active = salon();
    collectionButtons.forEach(b => b.setAttribute('aria-pressed',String(b.textContent === (active?.collection ?? 'Showcase'))));
    document.getElementById('texture')!.hidden = !active;
    textureButtons.forEach(b => b.setAttribute('aria-pressed',String(b.textContent === active?.texture)));
    for (const [,b] of styleButtons) b.hidden = !!active;
    layeredButtons.forEach((b,i) => {
      const preset = layeredCuts[i];
      b.hidden = 'collection' in preset ? preset.collection !== active?.collection || preset.texture !== active.texture : !!active;
      b.setAttribute('aria-pressed', String(cut === preset));
    });
    guidesSelect.disabled = !!cut;
    for (const [, b] of methodButtons) b.disabled = !!cut;
    if (cut) document.getElementById('hair-tool-help')!.textContent = `Drag to turn the head. ${cut.label} uses 864 guides. Choose a loose cut for brush tools.`;
    for (const [style, b] of styleButtons) b.setAttribute('aria-pressed', String(!cut && style === settings.style));
    for (const [method, b] of methodButtons) b.setAttribute('aria-pressed', String(method === settings.method));
    if (cut) guidesSelect.add(fixedGuides); else fixedGuides.remove();
    guidesSelect.value = cut ? '864' : String(settings.guides);
    for (const option of guidesSelect.options) {
      if (option === fixedGuides) continue;
      const over = settings.method === 'A' && Number(option.value) > A_MAX_GUIDES;
      option.disabled = over;
      option.textContent = `${fmt(Number(option.value))}${over ? ' (strand kernel only)' : ''}`;
    }
    windInput.value = String(Math.round(settings.wind * 100));
    showWind();
    caption.textContent = shape ? 'Local mesh follows the selected guides. Inspect the fit from all sides. Removing the mesh restores the procedural fibres.' : cut ? `${cut.label} · Ribbons and fine fibres share simulated guides. No brush or mutual strand collision.` : settings.method === 'S'
      ? `Strand kernel: ${STRAND_STEPS.substeps} substeps × ${STRAND_STEPS.iterations} iterations per 1/120 s step. Nearby guides repel gently. One-way collisions with the head, neck, shoulders and torso. Runs the World.addStrands kernel directly.`
      : `Library rods: World particles with hard stretch rows and rod elements, one 1/120 s step of ${WORLD_ITERATIONS} iterations. At this step the hair holds its shape stiffly and stretches several percent (docs/RODS_DESIGN.md §8.12); its World holds about 100 MB a 1,000 guides, so it stops at ${fmt(A_MAX_GUIDES)}.`;
    history.replaceState(null, '', url());
  };
  const setPaused = (on: boolean) => {
    paused = on;
    if (on) releaseGrab();
    pauseButton.textContent = on ? 'Resume (P)' : 'Pause (P)';
  };
  const play = (kind: Take) => {
    setPaused(false);
    if (takes) takes.play(kind);
    else if (kind === 'shake' || kind === 'nod') motion.play(kind);
  };
  const takeButtons: HTMLButtonElement[] = [];
  if (takes) {
    const row = document.createElement('div');
    row.className = 'row';
    const label = document.createElement('label');
    label.textContent = 'Clips';
    row.append(label);
    for (const key of ['glance','scan'] as const) {
      const button = document.createElement('button');
      button.textContent = takeLabels[key];
      button.onclick = () => play(key);
      row.append(button);
      takeButtons.push(button);
    }
    shakeButton.parentElement!.after(row);
  }
  shakeButton.addEventListener('click', () => play('shake'));
  nodButton.addEventListener('click', () => play('nod'));
  resetButton.addEventListener('click', () => request({}));
  pauseButton.addEventListener('click', () => setPaused(!paused));
  const onKey = (event: KeyboardEvent) => {
    if (event.repeat || event.ctrlKey || event.metaKey || event.altKey || event.target instanceof HTMLInputElement || event.target instanceof HTMLSelectElement) return;
    if (event.code === 'KeyS') play('shake');
    if (event.code === 'KeyN') play('nod');
    if (event.code === 'KeyP') setPaused(!paused);
    if (event.code === 'KeyR') request({});
  };
  addEventListener('keydown', onKey);
  startup.own(onKey, (callback) => removeEventListener('keydown', callback));
  reflect();
  const inputs = [portrait,spin,left,right,...collectionButtons, ...textureButtons, ...layeredButtons, ...takeButtons, guidesSelect, windInput, shakeButton, nodButton, resetButton, pauseButton, front, crown, back, colour, cage,
    ...styleButtons.map(([, b]) => b), ...methodButtons.map(([, b]) => b)];
  for (const el of inputs) el.disabled = false;
  startup.own(inputs, buttons => {
    for (const el of buttons) el.disabled = true;
    setPanel(true);
  });

  // ---- the loop ----
  let window_ = { start: performance.now(), frames: 0, steps: 0 };
  let rate = { frameMs: 0, speed: 0 };
  let drawFrames = 0, drawResolving = false;
  let shownText = '';
  let previous: number | null = null;
  request(settings);
  await startup.animate(renderer, (now) => {
    const dt = previous === null || !Number.isFinite(now) ? 0 : Math.min((now - previous) / 1000, 0.1);
    previous = Number.isFinite(now) ? now : null;
    const run = holder.run;
    if (run && !rebuilding && run.error) {
      const reason = message(run.error);
      teardown(holder);
      setPanel(true);
      status.textContent = `Stopped the run: ${reason}\nPick a setting or Reset (R) to build again.`;
    }
    if (holder.run && !rebuilding) {
      const r = holder.run;
      if (!paused) {
        const due = pacer.frame(dt);
        for (let s = 0; s < due; s++) {
          pose = motion.advance(DT);
          if (takes) neckRotation.value.fromArray(takes.advance(DT,pose).toArray());
          steps++;
          const t0 = performance.now();
          if (brush) brush.head = headCentreAt(pose);
          r.step(pose, gravityWith(windAt(steps * DT, settings.wind)), brush);
          if (brush?.kind === 'comb') brush.velocity = brush.velocity.map(v => v * .82) as V3;
          costs.encode += performance.now() - t0;
          costs.encodes++;
        }
        if (due > 0) {
          window_.steps += due;
          push.set(pose);
          bust?.update(pose);
          crownMesh?.update(pose);
          layer?.update();
          pacer.submitted();
          const gen = generation;
          r.queue.onSubmittedWorkDone().then(() => { if (gen === generation) pacer.landed(); }, () => undefined);
        }
      }
      window_.frames++;
      const elapsed = now - window_.start;
      if (elapsed >= 500) {
        rate = { frameMs: elapsed / window_.frames, speed: (window_.steps * DT * 1000) / elapsed };
        window_ = { start: now, frames: 0, steps: 0 };
        const gen = generation;
        r.timeSteps((ms) => { if (gen === generation) costs.physicsMs = ms; });
        if (costs.encodes) costs.encodeMs = costs.encode / costs.encodes;
        costs.encode = costs.encodes = 0;
      }
      const preset = STYLES[settings.style];
      const physics = layer ? 'physics GPU – (untimed)' : !r.timestamped ? 'physics GPU – (no timestamp-query)' : `physics ${costs.physicsMs === null ? '–' : costs.physicsMs.toFixed(2)} ms GPU a step`;
      const draw = !drawTimed ? 'drawing GPU – (no timestamp-query)' : `drawing ${costs.drawMs === null ? '–' : costs.drawMs.toFixed(2)} ms GPU a frame`;
      const text = [
        `${METHOD_LABEL[settings.method]} · ${holder.note}`,
        layer ? `${fmt(r.guides)} guides × ${r.verts} · ${layer.detail}${shape ? '' : ' + '+fmt(DRAWN_STRANDS)+' fibres'}` : `${fmt(r.guides)} guides × ${preset.verts} vertices (${preset.length.toFixed(2)} m) · ${fmt(DRAWN_STRANDS)} hairs drawn`,
        `${physics} (CPU ${costs.encodeMs === null ? '–' : costs.encodeMs.toFixed(2)} ms) · ${draw}`,
        `frame ${rate.frameMs.toFixed(1)} ms · ×${rate.speed.toFixed(2)} real time${settings.wind > 0 ? ` · wind ${Math.round(settings.wind * 100)}%` : ''}`,
      ].join('\n');
      const state = paused ? 'Paused' : grab ? 'Dragging' : takes?.playing ? takeLabels[takes.playing] : motion.playing ? (motion.playing === 'shake' ? 'Shaking' : 'Nodding') : 'Running';
      const summary = `${state} · ${fmt(r.guides)} guides · ${shape ? "Imported mesh" : fmt(DRAWN_STRANDS)+" hairs"}`;
      if (status.textContent !== summary) status.textContent = summary;
      if (text !== shownText) timing.textContent = shownText = text;
    }
    controls!.update(dt);
    if (holder.look) {
      // The light's hair depth and head maps first, round the bust as it stands
      lookShared.rig.render(renderer, scene, new THREE.Vector3(pose.offset[0], 1.38 + pose.offset[1], pose.offset[2]), 0.5);
    }
    renderer.render(scene, camera);
    if (drawTimed && holder.look) {
      // Every frame's render passes since the last reading, averaged
      drawFrames++;
      if (!drawResolving) {
        const frames = drawFrames, gen = generation;
        drawFrames = 0;
        drawResolving = true;
        renderer.resolveTimestampsAsync(THREE.TimestampQuery.RENDER).then((ms) => { drawResolving = false; if (gen === generation && typeof ms === 'number' && frames > 0) costs.drawMs = ms / frames; }, () => { drawResolving = false; });
      }
    }
  });

  const resize = () => {
    if (startup.stopped) return;
    frame();
    renderer.setSize(innerWidth, innerHeight);
  };
  addEventListener('resize', resize);
  startup.own(resize, (callback) => removeEventListener('resize', callback));
} catch (error) {
  await startup.fail(error);
}
