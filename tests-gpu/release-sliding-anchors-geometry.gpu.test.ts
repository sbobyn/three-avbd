// releaseSlidingAnchors on the geometry path (STE-3764 slice 2, 2026-12-05; src/avbd3d/gpu/wgsl-release-sliding-anchors.ts
// releaseSlidingAnchorsEmitStagedWGSL): meshes, heightfields and compounds, whose contacts emitStaged writes. Headless
// Dawn, M4 Max only. Module texts: tests/release-sliding-anchors-variant.test.ts (bounds 4 and 5). The pour's release
// count and the 10,000 pour: scripts/release-sliding-anchors-geometry.ts (items 7 and 8).
//
// A scratch rewrite of emitStaged's text through a createShaderModule hook (design note, 2026-12-05; docs/FINDINGS.md
// "`releaseSlidingAnchors` on the geometry path") was run first, with its expectations and bounds stated before it
// ran. Its G1 ("under 1 mm in every cell") MISSED in 3 of 36 cells: the L at density 500, dt 1/60, 10 iterations, on
// all three floors, 2.70 mm with and without the rewrite, unexplained. The bounds below were fixed by the lead after
// those figures were seen; bound 1 is defined by the mechanism, not by a figure from that run.
//
// World level (Y up), g 9.81, sleep off. Bodies: a 0.3 m box, density 1, μ 0.5; the compounds page's L-block
// (examples/compounds-scene.ts KINDS.lBlock) at the pour's density 500 and at density 1, μ 0.6. Floors, friction 0.5:
// a flat 64 × 64 m heightfield of 129² samples (0.5 m cells, the pour's terrain's spacing) with solidHeightfields true
// (the default) and 'columns'; a flat static mesh of the same 0.5 m triangle grid. Rested 60 steps, then 2 m/s along
// +x with the contact history kept (patchBody, freshContacts false). The stop: the first step with velocity along the
// push ≤ 0 (within 200 steps).
//   1. Pull-back, 36 cells (3 floors × 3 bodies × dt 1/30 and 1/60 × 10 and 40 iterations):
//      (a) in every cell, the move along the push from the stop over the next 300 steps with the option is at most the
//          default's + 0.1 mm;
//      (b) in every cell where the default's contacts at its stop step still carry a stick bit and a floor-side anchor
//          from before the push (bitwise equal to one read after step 60; stated per cell), the move with the option
//          is under 1 mm.
//   2. Incline: the box on a static mesh of the same grid tilted 20° about z, 2 m/s up the slope, dt 1/60, 10 and 40
//      iterations: with the option, at most 10 mm along the slope over the 300 steps after the stop (#351's bound 2).
//   3. The compounds page's pour of 2,000 for 10 s (tests-gpu/compounds-page.gpu.test.ts's run and its "lost"): with
//      the option 0 lost; the deepest part point at most max(1.1×, +1 mm) of the default's; bodies moving faster than
//      0.5 m/s at the end at most 1.1 × the default's + 2; every overflowing step held.
//   6. Still scenes unchanged: a box resting on the 20° mesh (360 steps) and a stack of 10 1 m boxes (density 1, μ 0.5)
//      on the flat heightfield (600 steps), dt 1/60, 10 iterations: every body within 0.1 mm of the default's pose at
//      every 10th step, and stick bits equal on every contact whose body pair and feature key match the default's
//      (#351's bound 6 as ruled); contacts under other keys counted and logged.
//   9. Logged: the L at density 1 on the mesh, dt 1/30, 10 iterations: per step, each contact of its pair as the same key
//      as last step (k), a new key with its floor-side anchor carried from last step's contacts (c: matched by nearest
//      or as a lone contact), or fresh (f); with and without the option. Expected (stated before the run): keys change
//      as its corners cross triangle edges, and without the option every changed key carries its anchor (c), as the
//      scratch's 6 of 6; with it those are fresh while the L slides.
// Expected: 1 the default's pull-back on the box and the light L at 1/30 (72-353 mm) and at 1/60 40 iterations (338
// mm, the light L), none with the option; the heavy L and the box at 1/60 equal in both (the scratch); 2 ≤ 0.02 mm
// (default 113 / 221 mm); 3 as the default (scratch: deepest 22.0 against 22.2 mm, 0 lost, 0 moving); 6 within 0.01 mm.

import assert from 'node:assert/strict';
import { buildCompounds, COUNTS, groundHeights, KINDS, pileLayout, worldOptions } from '../examples/compounds-scene.ts';
import type { BodyField } from '../src/avbd3d/gpu/layout.ts';
import type { GpuContact } from '../src/avbd3d/gpu/solver.ts';
import type { Rigid } from '../src/avbd3d/ref/body.ts';
import { transform, vec3 } from '../src/avbd3d/ref/math.ts';
import { heightfieldCorners, type Heightfield } from '../src/queries/heightfield.ts';
import { type Body, type Quat, World } from '../src/lib/index.ts';
import { gpuTest } from './device.ts';

const G = 9.81;
const f = (x: number, d = 2) => x.toFixed(d);
const dot = (a: ArrayLike<number>, b: ArrayLike<number>) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];

type Raw = { index: number; state: { velocity: number[] } };
const raw = (b: Body) => b as unknown as Raw;
/** A velocity with the contact history kept: patchBody, freshContacts false. */
function pushKeep(world: World, b: Body, v: number[]): void {
  raw(b).state = { ...raw(b).state, velocity: v };
  const rigid = (world as unknown as { rigid(b: Body): Rigid }).rigid(b);
  world.solver.patchBody(raw(b).index, new Set<BodyField>(['velocity']), rigid, { freshContacts: false });
}

/** A size × size grid of `cell` triangles in the xz plane, wound to face +y. */
function gridMesh(size: number, cell: number) {
  const n = Math.round(size / cell), positions: number[] = [], indices: number[] = [];
  for (let i = 0; i <= n; i++) for (let j = 0; j <= n; j++) positions.push(-size / 2 + j * cell, 0, -size / 2 + i * cell);
  for (let i = 0; i < n; i++) for (let j = 0; j < n; j++) {
    const a = i * (n + 1) + j, b = a + 1, c = a + n + 1, d = c + 1;
    indices.push(a, c, b, b, c, d);
  }
  return { positions, indices };
}

type Floor = 'heightfield' | 'columns' | 'mesh' | 'mesh 20°';
type Shape = 'box' | 'L, density 500' | 'L, density 1';
async function make(device: GPUDevice, floor: Floor, dt: number, iterations: number, release: boolean) {
  const world = await World.create({ device, maxBodies: 16, sleep: false, dt, iterations, gravity: [0, -G, 0], ...(release ? { releaseSlidingAnchors: true } : {}), ...(floor === 'columns' ? { solidHeightfields: 'columns' as const } : {}) });
  const th = floor === 'mesh 20°' ? (20 * Math.PI) / 180 : 0;
  const q: Quat = [0, 0, Math.sin(th / 2), Math.cos(th / 2)];
  const dir = [Math.cos(th), Math.sin(th), 0], normal = [-Math.sin(th), Math.cos(th), 0];
  if (floor === 'heightfield' || floor === 'columns') world.addHeightfield({ heights: new Float32Array(129 * 129), rows: 129, columns: 129, size: [64, 64], friction: 0.5 });
  else world.addStaticMesh(gridMesh(32, 0.5), { friction: 0.5, rotation: q });
  // 5 m from the centre (down the slope), just above the floor, off the triangle edges in z
  const at = (h: number) => [0, 1, 2].map((i) => -5 * dir[i] + h * normal[i] + (i === 2 ? 0.13 : 0)) as [number, number, number];
  return { world, q, dir, normal, at };
}
function place(world: World, shape: Shape, q: Quat, at: (h: number) => [number, number, number]): Body {
  if (shape === 'box') return world.addBox({ size: [0.3, 0.3, 0.3], position: at(0.151), rotation: q, friction: 0.5 })!;
  return world.addCompound({ parts: [...KINDS.lBlock], position: at(0.101), rotation: q, density: shape === 'L, density 500' ? 500 : 1, friction: 0.6 })!;
}

const ofPair = (cs: GpuContact[], i: number) => cs.filter((c) => c.a === i || c.b === i);
const floorAnchor = (c: GpuContact, i: number) => (c.a === i ? c.rB : c.rA);
const same = (u: number[], v: number[]) => u[0] === v[0] && u[1] === v[1] && u[2] === v[2];

/** Rested 60 steps, pushed 2 m/s with history kept: the stop, the move along and across from it over 300 steps, the stale anchors at the stop, and (with `trace`) each step's key classes. */
async function push(device: GPUDevice, floor: Floor, shape: Shape, dt: number, iterations: number, release: boolean, trace = false) {
  const { world, q, dir, normal, at } = await make(device, floor, dt, iterations, release);
  try {
    const body = place(world, shape, q, at);
    for (let k = 0; k < 60; k++) world.step();
    await world.read();
    const i = raw(body).index;
    const before = ofPair(await world.solver.readContactList(), i);
    const rest = before.map((c) => floorAnchor(c, i));
    pushKeep(world, body, dir.map((x) => 2 * x));
    let stop = 0, from: number[] = [], stale = 0, contacts = 0, along = 0, across = 0;
    let prev = before;
    const classes: string[] = [];
    for (let k = 1; k <= 500; k++) {
      world.step();
      await world.read();
      if (!stop && dot(body.velocity, dir) <= 0) {
        stop = k;
        from = [...body.position];
        const cs = ofPair(await world.solver.readContactList(), i);
        contacts = cs.length;
        stale = cs.filter((c) => c.stick && rest.some((r) => same(r, floorAnchor(c, i)))).length;
      } else if (stop) {
        const d = [0, 1, 2].map((j) => body.position[j] - from[j]);
        along = Math.max(along, Math.abs(dot(d, dir)));
        across = Math.max(across, Math.abs(dot(d, normal)));
      }
      if (trace && k <= (stop ? stop + 20 : 200)) {
        const cs = ofPair(await world.solver.readContactList(), i);
        classes.push(`${k}:${cs.map((c) => (prev.some((p) => p.feature === c.feature) ? 'k' : prev.some((p) => same(floorAnchor(p, i), floorAnchor(c, i))) ? 'c' : 'f')).join('')}`);
        prev = cs;
      }
      if (stop && k >= stop + 300) break;
      if (!stop && k >= 200) break;
    }
    return { stop, along, across, stale, contacts, classes };
  } finally {
    world.destroy();
  }
}

gpuTest('releaseSlidingAnchors, geometry path: no pull-back after a stop on heightfields and meshes, never more than the default (bound 1)', async (device) => {
  const lines: string[] = [];
  const misses: string[] = [];
  for (const floor of ['heightfield', 'columns', 'mesh'] as Floor[]) for (const shape of ['box', 'L, density 500', 'L, density 1'] as Shape[]) for (const [dt, it] of [[1 / 30, 10], [1 / 30, 40], [1 / 60, 10], [1 / 60, 40]]) {
    const cell = `${floor}, ${shape}, dt 1/${Math.round(1 / dt)}, ${it} it`;
    const off = await push(device, floor, shape, dt, it, false), on = await push(device, floor, shape, dt, it, true);
    const stale = off.stale > 0;
    lines.push(`${cell}: default stop ${off.stop}, ${mm(off.along)} mm along (${mm(off.across)} across), stale anchors at its stop ${off.stale} of ${off.contacts}; option stop ${on.stop}, ${mm(on.along)} mm along (${mm(on.across)} across)`);
    if (!off.stop || !on.stop) { misses.push(`${cell}: no stop`); continue; }
    if (!(on.along <= off.along + 1e-4)) misses.push(`${cell}: (a) ${on.along} m against the default's ${off.along}`);
    if (stale && !(on.along < 1e-3)) misses.push(`${cell}: (b) ${on.along} m with stale anchors in the default`);
  }
  console.log(lines.join('\n'));
  assert.deepEqual(misses, []);
});
const mm = (x: number) => f(x * 1000, 2);

gpuTest('releaseSlidingAnchors, geometry path: a box pushed up a 20° mesh stops and stays (bound 2)', async (device) => {
  const lines: string[] = [];
  for (const it of [10, 40]) {
    const off = await push(device, 'mesh 20°', 'box', 1 / 60, it, false), on = await push(device, 'mesh 20°', 'box', 1 / 60, it, true);
    lines.push(`${it} it: option stop ${on.stop}, ${mm(on.along)} mm along the slope after it; default stop ${off.stop}, ${mm(off.along)} mm (stale anchors at its stop ${off.stale} of ${off.contacts})`);
    assert.ok(on.stop > 0, `${it} it: stopped`);
    assert.ok(on.along <= 0.01, `${it} it: ${on.along} m after the stop`);
  }
  console.log(`mesh 20°: ${lines.join('; ')}`);
});

// ---- Bound 3: the compounds page's pour of 2,000 ----------------------------------------------------------------------

/** World y of the ground under (x, z), or null off the grid (tests-gpu/compounds-page.gpu.test.ts). */
function groundY(hf: Heightfield, x: number, z: number): number | null {
  const u = (x - hf.xs[0]) / hf.cell[0], v = (z - hf.zs[0]) / hf.cell[1];
  if (!(u >= 0 && v >= 0 && u <= hf.columns - 1 && v <= hf.rows - 1)) return null;
  const j = Math.min(Math.floor(u), hf.columns - 2), i = Math.min(Math.floor(v), hf.rows - 2);
  const t = 2 * (i * (hf.columns - 1) + j) + (u - j >= v - i ? 0 : 1);
  const [a, b, c] = heightfieldCorners(hf, t).map(([r, s]) => [hf.xs[s], hf.local[r * hf.columns + s], hf.zs[r]]);
  const e1 = [b[0] - a[0], b[1] - a[1], b[2] - a[2]], e2 = [c[0] - a[0], c[1] - a[1], c[2] - a[2]];
  const n = [e1[1] * e2[2] - e1[2] * e2[1], e1[2] * e2[0] - e1[0] * e2[2], e1[0] * e2[1] - e1[1] * e2[0]];
  return a[1] - (n[0] * (x - a[0]) + n[2] * (z - a[2])) / n[1] + hf.center[1];
}
/** The lowest points of a compound's parts: box corners, sphere and capsule-end bottoms (the page test's). */
function partPoints(body: Body): number[][] {
  const out: number[][] = [];
  for (const c of body.compound!.shape.children) {
    const [x, y, z] = c.size;
    if (c.shape === 'box') {
      for (let k = 0; k < 8; k++) out.push([...transform(vec3(), body.position, body.rotation, transform(vec3(), c.position, c.rotation, [(k & 1 ? 0.5 : -0.5) * x, (k & 2 ? 0.5 : -0.5) * y, (k & 4 ? 0.5 : -0.5) * z]))]);
      continue;
    }
    const r = x / 2;
    const h = Math.max(y / 2 - r, 0);
    for (const s of [-1, 1]) {
      const p = transform(vec3(), body.position, body.rotation, transform(vec3(), c.position, c.rotation, [0, s * h, 0]));
      out.push([p[0], p[1] - r, p[2]]);
    }
  }
  return out;
}
/** The page test's run: 2,000 for 600 steps, lost checked every 60 (a wait for the GPU every 10). */
async function pour(device: GPUDevice, release: boolean) {
  const count = COUNTS.start;
  const world = await World.create({ device, ...worldOptions(pileLayout(count)), ...(release ? { releaseSlidingAnchors: true } : {}) });
  try {
    const scene = buildCompounds(world, count, groundHeights());
    scene.fill();
    const hf = scene.terrain.heightfield!.heightfield;
    const lost = new Set<number>();
    let deepest = 0;
    const check = () => {
      deepest = 0;
      for (const b of scene.pile) {
        for (const p of partPoints(b)) {
          const g = p.every(Number.isFinite) ? groundY(hf, p[0], p[2]) : null;
          if (g === null || p[1] < g - 0.2) { lost.add(b.index); break; }
          deepest = Math.max(deepest, g - p[1]);
        }
      }
    };
    for (let step = 1; step <= 600; step++) {
      world.step();
      if (step % 10 === 0) await device.queue.onSubmittedWorkDone();
      if (step % 60 === 0) { await world.read(); check(); }
    }
    await world.read();
    check();
    assert.equal(world.error, null);
    let moving = 0;
    for (const b of scene.pile) if (Math.hypot(...b.velocity) > 0.5) moving++;
    const { heldSteps, overflowSteps } = await world.readContactStorage();
    return { lost: lost.size, deepest, moving, heldSteps, overflowSteps };
  } finally {
    world.destroy();
  }
}

gpuTest('releaseSlidingAnchors, geometry path: the compounds page pour of 2,000 loses none and settles no worse (bound 3)', async (device) => {
  const off = await pour(device, false), on = await pour(device, true);
  const line = (s: typeof off) => `lost ${s.lost}, deepest part point ${mm(s.deepest)} mm in the ground, ${s.moving} moving faster than 0.5 m/s at the end, overflowing steps ${s.overflowSteps} (held ${s.heldSteps})`;
  console.log(`pour of ${COUNTS.start}: option ${line(on)}; default ${line(off)}`);
  assert.equal(on.lost, 0, 'none lost');
  assert.ok(on.deepest <= Math.max(1.1 * off.deepest, off.deepest + 1e-3), `deepest ${on.deepest} against ${off.deepest}`);
  assert.ok(on.moving <= 1.1 * off.moving + 2, `moving ${on.moving} against ${off.moving}`);
  assert.ok(on.heldSteps !== null && on.heldSteps === on.overflowSteps, 'every overflowing step held');
});

// ---- Bound 6: still scenes -------------------------------------------------------------------------------------------

/** Poses and contact keys every 10th step. */
async function still(device: GPUDevice, scene: 'box on 20° mesh' | 'stack of 10 on the heightfield', release: boolean) {
  const steps = scene === 'box on 20° mesh' ? 360 : 600;
  const { world, q, at } = await make(device, scene === 'box on 20° mesh' ? 'mesh 20°' : 'heightfield', 1 / 60, 10, release);
  try {
    const bodies = scene === 'box on 20° mesh' ? [place(world, 'box', q, at)] : Array.from({ length: 10 }, (_, k) => world.addBox({ size: [1, 1, 1], position: [0, 0.5 + k, 0], friction: 0.5 })!);
    const ps: number[][] = [], keys: Map<string, boolean>[] = [];
    for (let k = 1; k <= steps; k++) {
      world.step();
      if (k % 10 === 0) {
        await world.read();
        for (const b of bodies) ps.push([...b.position]);
        keys.push(new Map((await world.solver.readContactList()).map((c) => [`${c.a}-${c.b}:${c.feature.toString(16)}`, c.stick])));
      }
    }
    return { ps, keys };
  } finally {
    world.destroy();
  }
}

gpuTest('releaseSlidingAnchors, geometry path: resting contacts are untouched: poses within 0.1 mm, stick bits equal on matching contacts (bound 6)', async (device) => {
  const lines: string[] = [];
  const misses: string[] = [];
  for (const scene of ['box on 20° mesh', 'stack of 10 on the heightfield'] as const) {
    const on = await still(device, scene, true), off = await still(device, scene, false);
    let d = 0;
    on.ps.forEach((p, i) => { d = Math.max(d, Math.hypot(p[0] - off.ps[i][0], p[1] - off.ps[i][1], p[2] - off.ps[i][2])); });
    let matched = 0, differ = 0, other = 0;
    const log: string[] = [];
    on.keys.forEach((m, r) => {
      const o = off.keys[r];
      for (const [key, stick] of m) {
        if (!o.has(key)) { other++; log.push(`step ${(r + 1) * 10} ${key} (option only)`); continue; }
        matched++;
        if (o.get(key) !== stick) differ++;
      }
      for (const key of o.keys()) if (!m.has(key)) { other++; log.push(`step ${(r + 1) * 10} ${key} (default only)`); }
    });
    lines.push(`${scene}: largest pose difference ${f(d * 1000, 4)} mm, stick bits ${differ ? `DIFFER on ${differ}` : 'equal'} of ${matched} matched contact-reads, ${other} contact-reads under another key${log.length ? `\n    ${log.slice(0, 20).join('\n    ')}` : ''}`);
    if (!(d <= 1e-4)) misses.push(`${scene}: ${d} m`);
    if (differ) misses.push(`${scene}: stick bits differ on ${differ}`);
  }
  console.log(lines.join('\n'));
  assert.deepEqual(misses, []);
});

// ---- Item 9: compound-on-mesh keys -----------------------------------------------------------------------------------

gpuTest('releaseSlidingAnchors, geometry path: the L on a mesh, its contacts per step (item 9, logged)', async (device) => {
  for (const release of [false, true]) {
    const r = await push(device, 'mesh', 'L, density 1', 1 / 30, 10, release, true);
    const all = r.classes.join('').replace(/\d+:/g, '');
    const n = (ch: string) => all.split(ch).length - 1;
    console.log(`L, density 1, on the mesh, dt 1/30, 10 it, ${release ? 'option' : 'default'} (stop ${r.stop}; k same key, c new key with its anchor carried, f fresh): k ${n('k')}, c ${n('c')}, f ${n('f')}\n  ${r.classes.join(' ')}`);
  }
});
