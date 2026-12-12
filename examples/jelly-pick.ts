import type { Attachment, Target, World } from 'three-avbd';
import type { JellyPour } from './jelly-pour-scene.ts';
import { Box3, Ray, Vector3, Plane, Raycaster, Vector2, type PerspectiveCamera } from 'three/webgpu';
import type { OrbitControls } from 'three/addons/controls/OrbitControls.js';

// On press only, evaluate the same eight-corner skin as jelly-surface.ts.
// A box rejects distant pieces, but only a visible triangle can grab a mould.
import { mould, MOULDS } from './jelly-mould.ts';
import { JELLY, TRAY } from './jelly-pour-scene.ts';

const n = JELLY.cells + 1;
const offsets = [0, 1, n, n+1, n*n, n*n+1, n*n+n, n*n+n+1];

export function pickJelly(ray: Ray, pieces: Float32Array[], radius: number, moulded: boolean, tray: boolean, compact = false) {
  const bounds = new Box3(), point = new Vector3();
  let nearest = Infinity;
  let hit: { piece: number; point: Vector3 } | null = null;
  const shapes = new Map<number, ReturnType<typeof mould>>();
  for (const [piece, positions] of pieces.entries()) {
    bounds.setFromArray(positions).expandByScalar(radius * 2);
    if (!ray.intersectBox(bounds, point)) continue;
    const consider = () => {
      const d = ray.origin.distanceToSquared(point);
      if (d < nearest) { nearest = d; hit = { piece, point: point.clone() }; }
    };
    if (!moulded) {
      bounds.expandByScalar(-radius);
      if (ray.intersectBox(bounds, point)) consider();
      continue;
    }
    const kind = piece % MOULDS.length;
    const shape = shapes.get(kind) ?? mould(kind, radius, tray, compact);
    shapes.set(kind, shape);
    const vertices: Vector3[] = [];
    for (let i = 0; i < shape.binding.length; i += 4) {
      const [base,x,y,z] = shape.binding.slice(i, i+4);
      const v = new Vector3();
      for (let j = 0; j < 8; j++) {
        const weight = (j&1 ? x : 1-x) * (j&2 ? y : 1-y) * (j&4 ? z : 1-z);
        v.addScaledVector(point.fromArray(positions, 3*(base+offsets[j])), weight);
      }
      vertices.push(v);
    }
    const idx = shape.index;
    for (let j = 0; j < idx.length; j += 3) {
      if (ray.intersectTriangle(vertices[idx[j]], vertices[idx[j+1]], vertices[idx[j+2]], false, point)) consider();
    }
  }
  return hit as { piece: number; point: Vector3 } | null;
}

/** Spread the force across a patch. Preserve its shape at pickup and keep
 * the approximate static extension under gravity independent of density. */
export function springPatch(positions: Float32Array, at: Vector3, density: number) {
  const offsets = Array.from({ length: positions.length / 3 }, (_, index) => ({
    index, offset: new Vector3().fromArray(positions, 3*index).sub(at),
  })).sort((a,b) => a.offset.lengthSq() - b.offset.lengthSq()).slice(0, 8);
  return {
    indices: offsets.map(p => p.index),
    local: offsets.flatMap(p => p.offset.toArray()),
    stiffness: density * JELLY.side ** 3 * 650 / offsets.length,
  };
}

interface PickRun { world: World; pour: JellyPour; built: { density: number }; hand: Target; compact: boolean }

/** Press reads one snapshot. Remember motion during that read, and drop stale
 * completions. A background press orbits without another readback. */
export function jellyDrag(canvas: HTMLCanvasElement, camera: PerspectiveCamera, controls: OrbitControls,
  current: () => PickRun | null, surface: () => boolean, guard: (task: Promise<void>) => void) {
  const caster = new Raycaster();
  const rayAt = (x: number, y: number) => {
    const b = canvas.getBoundingClientRect();
    caster.setFromCamera(new Vector2(2*(x-b.left)/b.width-1, 1-2*(y-b.top)/b.height), camera);
    return caster.ray;
  };
  interface Grab {
    run: PickRun; id: number; x: number; y: number; orbit: boolean;
    spring?: Attachment; plane: Plane; goal: Vector3; anchor: Vector3; speed: Vector3;
  }
  let active: Grab | null = null;
  function release() {
    const g = active;
    if (!g) return;
    active = null;
    g.spring?.remove();
    controls.enabled = true;
    canvas.style.cursor = '';
    if (canvas.hasPointerCapture(g.id)) canvas.releasePointerCapture(g.id);
  }
  function move(g: Grab, x: number, y: number) {
    if (g.orbit) {
      const scale = 2 * Math.PI / canvas.clientHeight;
      controls.rotateLeft((x-g.x)*scale);
      controls.rotateUp((y-g.y)*scale);
    } else if (g.spring && rayAt(x,y).intersectPlane(g.plane, g.goal)) {
      const half = g.run.pour.layout.inner/2 - JELLY.side/2 - g.run.pour.radius;
      g.goal.clamp(new Vector3(-half,.018,-half), new Vector3(half,g.run.pour.count === TRAY ? .29 : 1.3,half));
    }
    g.x = x; g.y = y;
  }
  function down(e: PointerEvent) {
    const run = current();
    if (!run || e.button !== 0 || active || !e.isPrimary) return;
    e.stopImmediatePropagation();
    e.preventDefault();
    canvas.setPointerCapture(e.pointerId);
    controls.enabled = false;
    const x = e.clientX, y = e.clientY;
    const ray = rayAt(x,y).clone();
    const g: Grab = { run, id:e.pointerId, x, y, orbit:false, plane:new Plane(), goal:new Vector3(), anchor:new Vector3(), speed:new Vector3() };
    active = g;
    guard(run.world.read().then(() => {
      if (active !== g || current() !== run) return;
      const poses = run.pour.cubes.map(c => c.set.positions);
      const hit = pickJelly(ray, poses, run.pour.radius, surface(), run.pour.count === TRAY, run.compact);
      if (hit) {
        const at = hit.point;
        const { indices, local, stiffness } = springPatch(poses[hit.piece], at, run.built.density);
        run.hand.set({ position: [at.x,at.y,at.z] }, { teleport: true });
        g.spring = run.world.attach(run.pour.cubes[hit.piece].set, indices, run.hand, {local, stiffness});
        g.plane.setFromNormalAndCoplanarPoint(camera.getWorldDirection(new Vector3()), at);
        g.goal.copy(at);
        g.anchor.copy(at);
        canvas.style.cursor = 'grabbing';
      } else {
        g.orbit = true;
        canvas.style.cursor = 'grabbing';
      }
      const lastX = g.x, lastY = g.y;
      g.x = x; g.y = y;
      if (x !== lastX || y !== lastY) move(g, lastX, lastY);
    }).catch(error => { if (active === g) { release(); throw error; } }));
  }
  function drag(e: PointerEvent) {
    if (active?.id === e.pointerId) move(active, e.clientX, e.clientY);
  }
  function up(e: PointerEvent) { if (active?.id === e.pointerId) release(); }
  const abort = new AbortController();
  const options = { signal: abort.signal };
  canvas.addEventListener('pointerdown', down, { ...options, capture:true });
  canvas.addEventListener('pointermove', drag, options);
  for (const event of ['pointercancel','pointerup','lostpointercapture'] as const) canvas.addEventListener(event,up,options);
  window.addEventListener('blur',release,options);
  return {
    release,
    dispose() { release(); abort.abort(); },
    advance(dt: number) {
      const g = active;
      if (!g?.spring || dt <= 0) return;
      // Damped cursor motion plus finite-stiffness attachments. Never teleport a particle.
      const delta = g.goal.clone().sub(g.anchor);
      g.speed.addScaledVector(delta, 900*dt).multiplyScalar(Math.exp(-45*dt)).clampLength(0, 1.2);
      g.anchor.addScaledVector(g.speed, dt);
      const {x,y,z} = g.anchor;
      g.run.hand.set({ position:[x,y,z] });
    },
  };
}
