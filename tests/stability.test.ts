import assert from 'node:assert/strict';
import { test } from 'node:test';
import { contactQuality } from '../src/comparison/contact-quality.ts';
import { quality, STATE_SIZE } from '../src/comparison/quality.ts';
import { makeScene, sceneHash, type Scene } from '../src/comparison/scenes.ts';
import { ROWS } from '../tools/qualification-core.ts';
import {
  ANGLE, APEX, ARM, ARM_X, judge, LIMITS, loadScene, LoadTrace, loadWindow, matchedDepth,
  PERIOD, PIVOT, RATIOS, RATES, RateTrace, SECONDS, spreads, WallTrace, type Pose,
} from '../tools/stability-core.ts';
import { acceptable, Audit, checkReplay, RATE_STORAGE, validateState, WALL_STORAGE, WORLD } from '../tools/stability-run.ts';
import { parseArgs } from '../tools/stability.ts';

function snapshot(scene: Scene) {
  return new Float64Array(scene.bodies.flatMap(b => [...b.position, ...b.rotation, ...b.velocity, ...b.angularVelocity]));
}

test('G7 retains S1 inputs and changes both mass and moments on only the loaded end', () => {
  for (const key of ['Q1', 'Q2'] as const) {
    assert.equal(sceneHash(loadScene(key === 'Q1' ? 'rest-grid-100' : 'sphere-pile-hcp-100', 1)), ROWS[key].hash);
  }
  for (const name of ['chain-heavy', 'stack-heavy'] as const) {
    const base = makeScene(name);
    assert.equal(sceneHash(loadScene(name, 1000)), sceneHash(base));
    for (const ratio of RATIOS) {
      const scene = loadScene(name, ratio);
      assert.deepEqual(scene.bodies.slice(0, -1), base.bodies.slice(0, -1));
      assert.deepEqual(scene.joints, base.joints);
      const load = scene.bodies.at(-1)!, usual = scene.bodies.at(-2)!;
      assert.ok(Math.abs(load.mass / usual.mass - ratio) < 1e-10);
      load.inertia.forEach((v, i) => assert.ok(Math.abs(v / usual.inertia[i] - ratio) < 1e-10));
    }
  }
});

test('G7 names the worst relative pair even when an unrelated pair is deeper in metres', () => {
  const scene = makeScene('sphere-pile-hcp-100');
  const [ground, sphere] = scene.bodies;
  const at = (x: number) => ({ ...sphere, position: [x, 0, 1] });
  // Overlap 15 mm between two 1 m spheres. A 0.5 m wall and another sphere overlap only
  // 10 mm, but the fraction is 2%. They win C3 even though the spheres win in metres.
  const wall = { ...ground, size: [0.5, 2, 2], position: [4.74, 0, 1] };
  scene.bodies = [ground, at(0), at(0.985), at(4), wall];
  const s = snapshot(scene);
  const contacts = contactQuality(scene, s)!;
  assert.deepEqual(contacts.worstPair, [1, 2]);
  assert.deepEqual(contacts.worstRelativePair, [3, 4]);
  const samples = Array.from({ length: 60 }, (_, i) => ({ step: i + 1, contacts, quality: quality(scene, s) }));
  const result = loadWindow(scene, samples, 0.01);
  assert.deepEqual(result.failed, ['pairFraction']);
  assert.equal(result.witness?.step, 1);
  assert.deepEqual(result.witness?.pair, [3, 4]);
  assert.equal(result.witness?.scale, 0.5);
  s[4 * STATE_SIZE] = 4.749;
  assert.deepEqual(contactQuality(scene, s)?.worstRelativePair, [1, 2]);
  const matched = matchedDepth(scene, s, result.witness!);
  assert.ok(Math.abs(matched.depthB - 0.001) < 1e-12);
  assert.ok(Math.abs(matched.reduction - 0.009) < 1e-12);
  assert.throws(() => loadWindow(scene, samples.slice(0, 59), 0.01), /Incomplete/);
  assert.equal(loadWindow(scene, samples.map(r => ({ ...r, contacts: null })), 0.01).verdict, 'unknown');
  assert.ok(!acceptable({ verdict: 'pass', first120: result }));
  assert.ok(!acceptable({ verdict: 'pass', first120: { verdict: 'unknown' } }));
  assert.ok(acceptable({ verdict: 'pass', first120: { verdict: 'pass' } }));
});

test('G7 distinguishes a temporary slip from late speed and excludes ignored chain neighbours', () => {
  const stack = loadScene('stack-heavy', 10);
  const s = snapshot(stack);
  const trace = new LoadTrace();
  s[STATE_SIZE] += 0.06;
  s[10 * STATE_SIZE + 2] -= 0.16;
  trace.add(stack, s);
  trace.add(stack, snapshot(stack));
  assert.deepEqual(judge({ sideways: trace.sideways, top: trace.top }).failed, ['sideways', 'top']);
  const chain = loadScene('chain-heavy', 1);
  const c = snapshot(chain);
  c[2 * STATE_SIZE + 2] += 0.04;
  c[3 * STATE_SIZE + 7] = 0.051;
  const moving = { step: 1, quality: quality(chain, c), contacts: contactQuality(chain, c) };
  assert.ok(moving.contacts!.maxRelativeDepth > LIMITS.pairFraction);
  const quiet = Array.from({ length: 60 }, (_, i) => ({ ...moving, step: i + 2, quality: quality(chain, snapshot(chain)) }));
  assert.equal(loadWindow(chain, [moving, ...quiet], 0.01).verdict, 'pass');
  assert.deepEqual(loadWindow(chain, [...quiet, moving], 0.01).failed, ['finalSpeed']);
});

const pose = (x: number, vx: number): Pose => ({ position: [x, 0, 0], velocity: [vx, 0, 0], rotation: [0, 0, 0, 1] });
test('G7 measures actual support, crossings, premature stops and outward speed', () => {
  const wall = new WallTrace();
  wall.add(pose(0.05, 0), 'sphere', 100);
  assert.equal(wall.summary().verdict, 'pass');
  wall.add(pose(0.05, 0.5), 'sphere', 100);
  assert.deepEqual(wall.summary().failed, ['outward']);
  const short = new WallTrace();
  short.add(pose(0.055, 0), 'box', 100);
  short.add(pose(0.05, 0), 'box', 100);
  assert.deepEqual(short.summary().failed, ['shortfall']);
  const tipped = new WallTrace();
  tipped.add({ ...pose(0.05, 0), rotation: [0, 0, Math.SQRT1_2, Math.SQRT1_2] }, 'capsule', 50);
  assert.ok(Math.abs(tipped.summary().metrics.depth - 0.11) < 1e-10);
  const gone = new WallTrace();
  gone.add(pose(-1, -200), 'box', 200);
  assert.equal(gone.summary().verdict, 'fail');
  assert.ok(!acceptable(gone.summary()));
  assert.ok(acceptable({ ...gone.summary(), controlCrossed: true }));
  assert.ok(!acceptable({ verdict: 'pass', controlCrossed: false }));
});

function syntheticRate(hz: number, frozen = false) {
  const trace = new RateTrace();
  for (let i = 1; i <= SECONDS * hz; i++) {
    const t = i / hz;
    const x = ARM_X * (frozen ? 1 : Math.cos(2 * Math.PI * t / PERIOD));
    const q = (Math.asin(x / ARM) - ANGLE) / 2;
    const bob = { ...pose(x, 0), position: [x, PIVOT[1] - Math.sqrt(ARM ** 2 - x ** 2), 0], rotation: [0, 0, Math.sin(q), Math.cos(q)] };
    const ball = { ...pose(3, 0), position: [3, 0.5 + (t > 1.5 ? 2 : APEX - (t - 1) ** 2), 0],
      velocity: [0, frozen || t < 0.25 ? -1 : t === 0.25 && hz === 120 ? 0 : 1 - t, 0] };
    trace.add(hz, { ...pose(-3, 0), position: [-3, 0.49, 0] }, ball, bob);
  }
  return trace.summary(hz);
}

test('G7 uses physical seconds, ignores a later higher apex and checks all three rates', () => {
  const rows = RATES.map(h => syntheticRate(h));
  for (const row of rows) {
    assert.equal(row.verdict, 'pass');
    // Centre at 1.48 m on the exact t = 1 s sample, minus the 0.5 m radius.
    assert.equal(row.apex, 0.98);
    assert.ok(Math.abs(row.period! - PERIOD) < 1e-5);
    assert.ok(Math.abs(row.crossings[0] - PERIOD / 4) < 1e-5);
    assert.ok(row.metrics.anchorError < 1e-12);
  }
  assert.equal(spreads(rows).verdict, 'pass');
  assert.equal(spreads([rows[0], rows[1], rows[0]]).verdict, 'unknown');
  rows[1].meanHeight += 0.002;
  rows[1].apex! *= 1.03;
  rows[1].period! *= 1.006;
  assert.deepEqual(spreads(rows).failed, ['restSpread', 'apexSpread', 'periodSpread']);
  const stuck = syntheticRate(60, true);
  assert.equal(stuck.verdict, 'fail');
  assert.deepEqual(stuck.unknown, ['apexError', 'periodError']);
  assert.equal(spreads([stuck, ...rows.slice(1)]).metrics.periodSpread, null);
});

test('G7 uses supported bounce storage with the same initial contact budgets and checks both allocations', () => {
  assert.equal(RATE_STORAGE.growth, 'adaptive');
  for (const key of ['pairs', 'contacts', 'manifolds'] as const) {
    assert.equal(RATE_STORAGE.perBody[key] * WORLD.maxBodies, WALL_STORAGE[key]);
  }
  const audit = new Audit();
  audit.recordCapacity(WALL_STORAGE);
  audit.recordCapacity({ ...WALL_STORAGE });
  assert.throws(() => audit.recordCapacity({ ...WALL_STORAGE, pairs: 5000 }), /capacity/);
  assert.throws(() => new Audit().recordCapacity({ ...WALL_STORAGE, contacts: 0 }), /capacity/);
});

test('G7 refuses missing, held or invalid steps, a changed endpoint, and runtime retuning', () => {
  const s = snapshot(makeScene('rest-stack'));
  const n = s.length / STATE_SIZE;
  validateState(s, n);
  assert.throws(() => validateState(s, n + 1), /Missing/);
  const copy = s.slice();
  copy[2] += 0.000001;
  assert.throws(() => checkReplay(s, copy), /differ/);
  copy[6] = 0;
  assert.throws(() => validateState(copy, n), /quaternion/);
  copy[8] = NaN;
  assert.throws(() => validateState(copy, n), /non-finite/);
  assert.throws(() => new Audit().inspect({}), /overflow/);
  for (const key of ['overflow', 'clashes', 'stepHeld', 'overflowSteps', 'heldSteps']) {
    assert.throws(() => new Audit().inspect({ overflow: 0, clashes: 0, [key]: 1 }), new RegExp(key));
  }
  assert.equal(judge({ pairFraction: 0.01 }).verdict, 'pass');
  assert.equal(judge({ pairFraction: 0.010001 }).verdict, 'fail');
  assert.equal(judge({ pairFraction: NaN }).verdict, 'fail');
  assert.throws(() => judge({}), /at least/);
  assert.throws(() => parseArgs(['--margin', '0.0001']), /stability.ts/);
  assert.throws(() => parseArgs(['--json', 'package.json']), /exists/);
});
