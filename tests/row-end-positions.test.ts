// Row ends read in place (STE-3288, 2026-12-10), host side on a fake device (no GPU): a distance
// row's default rest length and an attachment's default local point read each particle end where
// the World knows it (as added, read back, or frozen) without copying the whole set per end, which
// made adding rows cost rows × particles (a 50k-particle chain took seconds).
//   - bit-identical: the same rows built through the old path (a whole-set particleState copy per
//     end) and the new one hold the same rest lengths, ends and locals to the bit, before and after
//     a readback, with particle, body and point ends, targets and skins;
//   - the guard: adding rows and attachments makes no whole-set copy (an operation count, not a
//     wall-clock bound).

import assert from 'node:assert/strict';
import { test } from 'node:test';
import { B_POS, BODY_FLOATS } from '../src/avbd3d/gpu/layout.ts';
import { World } from '../src/lib/world.ts';
import { fakeDevice } from './helpers/fake-device.ts';

type Any = any; // eslint-disable-line @typescript-eslint/no-explicit-any

const N = 257;
const bits = (a: ArrayLike<number>): number[] => Array.from(new Uint32Array(Float32Array.from(a).buffer));
const f64 = (v: number): string => Buffer.from(new Float64Array([v]).buffer).toString('hex');

/** Awkward f32 positions, so a rest length rounds differently if any value or operation changes. */
function positions(n: number, phase: number): Float32Array {
  const out = new Float32Array(3 * n);
  for (let i = 0; i < n; i++) out.set([Math.sin(i * 0.37 + phase) * 0.731 + i * 0.0123, Math.cos(i * 0.113 + phase) * 1.7, ((i * 7) % 11) * 0.0031 - phase], 3 * i);
  return out;
}

/** A World with a box, two targets and one set; `old` reads row ends the way they were read before (a whole-set copy per end). */
async function scene(old: boolean) {
  const world = await World.create({ device: fakeDevice(), maxBodies: 4, maxParticles: 2 * N, maxTargets: 2 });
  if (old) (world as Any).particlePosition = (set: Any, i: number) => {
    const p = world.particleState(set, 'positions');
    return [p[3 * i], p[3 * i + 1], p[3 * i + 2]];
  };
  const body = world.addBox({ size: [0.2, 0.2, 0.2], position: [0.3, 1.1, -0.2], rotation: [0.1, 0.2, 0.3, Math.sqrt(1 - 0.14)], density: 100 })!;
  const t0 = world.addTarget({ position: [0.1, 0.9, 0.05], rotation: [0, Math.sin(0.4), 0, Math.cos(0.4)] })!;
  const t1 = world.addTarget({ position: [-0.4, 1.3, 0.2], rotation: [Math.sin(0.3), 0, 0, Math.cos(0.3)] })!;
  const set = world.addParticles({ positions: positions(N, 0), mass: 0.01, radius: 0.004 })!;
  return { world, body, t0, t1, set };
}

/** The same rows on either World: every endPosition path (set pairs, mixed ends, target, body and skin attachments). */
function build({ world, body, t0, t1, set }: Awaited<ReturnType<typeof scene>>) {
  const pairs: number[] = [];
  for (let i = 0; i + 1 < N; i++) pairs.push(i, i + 1);
  for (let i = 0; i + 7 < N; i += 3) pairs.push(i + 7, i);
  const chain = world.addDistanceConstraints(set, pairs, { stiffness: 1e4 });
  const mixed = world.addDistanceConstraints([
    [{ set, index: 3 }, { point: [0.25, 1.5, -0.125] }],
    [{ body, anchor: [0.1, 0, -0.05] }, { set, index: N - 1 }],
    [{ set, index: 100 }, { set, index: 7 }],
  ], { stiffness: 'hard' });
  const evens = Array.from({ length: Math.ceil(N / 2) }, (_, k) => 2 * k);
  const odds = Array.from({ length: Math.floor(N / 2) }, (_, k) => 2 * k + 1);
  const onTarget = world.attach(set, evens, t0, { stiffness: 1e3 });
  const onBody = world.attach(set, odds.slice(0, 40), body, { stiffness: 1e3 });
  const onSkin = world.attach(set, odds.slice(40), { targets: [t0, t1], weights: [0.3, 0.7] }, { stiffness: 1e3 });
  return { chain, mixed, onTarget, onBody, onSkin };
}

function assertSame(a: ReturnType<typeof build>, b: ReturnType<typeof build>, when: string): void {
  for (const k of ['chain', 'mixed'] as const) {
    assert.deepEqual(bits(a[k].rest), bits(b[k].rest), `${when}: ${k} rest lengths, bit for bit`);
    assert.deepEqual(JSON.stringify(a[k].ends.map((e: Any) => e.map((x: Any) => x.index ?? x.point ?? x.anchor))), JSON.stringify(b[k].ends.map((e: Any) => e.map((x: Any) => x.index ?? x.point ?? x.anchor))), `${when}: ${k} row order`);
  }
  for (const k of ['onTarget', 'onBody'] as const) {
    assert.deepEqual(a[k].indices, b[k].indices, `${when}: ${k} order`);
    assert.deepEqual(a[k].locals.flat().map(f64), b[k].locals.flat().map(f64), `${when}: ${k} locals, bit for bit`);
  }
  const influences = (x: ReturnType<typeof build>) => x.onSkin.skin!.influences.flat().flatMap((f: Any) => [f.target, f.weight, ...f.local]).map(f64);
  assert.deepEqual(influences(a), influences(b), `${when}: skin influences, bit for bit`);
  assert.deepEqual(a.onSkin.locals.flat().map(f64), b.onSkin.locals.flat().map(f64), `${when}: skin locals, bit for bit`);
}

/** Stand in for a readback: the World's snapshot holds other positions for the set, read after its last write. */
function readBack(world: World, set: Any): void {
  const w = world as Any;
  w.particleSnapshot ??= new Float32Array(w.maxParticles * BODY_FLOATS);
  const moved = positions(set.count, 0.5);
  for (let k = 0; k < set.count; k++) w.particleSnapshot.set(moved.subarray(3 * k, 3 * k + 3), (set.offset + k) * BODY_FLOATS + B_POS);
  w.particleReadAt = set.written + 1;
}

test('row ends: rest lengths, row order and attachment locals match the whole-set copy path to the bit, as added and after a readback', async () => {
  for (const after of [false, true]) {
    const [oldScene, newScene] = [await scene(true), await scene(false)];
    if (after) for (const s of [oldScene, newScene]) readBack(s.world, s.set);
    const when = after ? 'after a readback' : 'as added';
    // The readback is what the World reads, so the rows differ from those as added
    if (after) assert.notDeepEqual(Array.from(newScene.set.positions), Array.from(positions(N, 0)));
    assertSame(build(oldScene), build(newScene), when);
  }
});

test('row ends: each particle read in place is particleState\'s value, as added, read back and frozen', async () => {
  const { world, set } = await scene(false);
  const w = world as Any;
  const check = (what: string) => {
    const p = world.particleState(set, 'positions');
    for (let i = 0; i < N; i++) assert.deepEqual(w.particlePosition(set, i).map(f64), [p[3 * i], p[3 * i + 1], p[3 * i + 2]].map(f64), `${what}: particle ${i}`);
  };
  check('as added');
  readBack(world, set);
  check('read back');
  const before = Array.from(set.positions);
  set.remove();
  assert.ok(set.frozen);
  check('frozen');
  assert.deepEqual(Array.from(set.positions), before);
});

test('row ends: adding rows and attachments copies no particle set (operation count)', async () => {
  for (const after of [false, true]) {
    const s = await scene(false);
    if (after) readBack(s.world, s.set);
    let copies = 0;
    const own = s.world.particleState.bind(s.world);
    (s.world as Any).particleState = (...args: Parameters<World['particleState']>) => (copies++, own(...args));
    const built = build(s);
    assert.ok(built.chain.rest.length > N && built.onTarget.indices.length > 100);
    assert.equal(copies, 0, `${after ? 'after a readback' : 'as added'}: whole-set copies while adding ${built.chain.rest.length + 3} rows and ${N} attached particles`);
  }
});
