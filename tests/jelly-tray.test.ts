import assert from 'node:assert/strict';
import { test } from 'node:test';
import { Particle } from '../src/avbd3d/ref/body.ts';
import { Solver } from '../src/avbd3d/ref/solver.ts';
import { ParticlePlane, snhParameters, TetElement } from '../src/avbd3d/ref/tet.ts';
import { advanceTray, JELLY, LATTICE, POUR, RADIUS, TRAY, TRAY_PULSE, readWave, worldOptions } from '../examples/jelly-pour-scene.ts';
import { batchDefaults, parseParams, sceneOptions, writeParams } from '../examples/jelly-pour-params.ts';

test('tray and original pour retain their own defaults, including an explicit override equal to the other default', () => {
  for (const count of [TRAY, 64, 128, 256, 512]) {
    const url = new URLSearchParams();
    const tray = count === TRAY;
    const defaults = batchDefaults(count);
    assert.equal(defaults.poisson, tray ? .46 : .3);
    assert.deepEqual(parseParams(url, count), defaults);
    assert.equal(worldOptions(count).dt, tray ? 1/240 : 1/120);
    assert.equal(worldOptions(count).particleMarginFraction, tray ? .02 : undefined);
    const custom = { ...defaults, poisson: tray ? .3 : .46 };
    writeParams(url, custom, count);
    assert.deepEqual(parseParams(url, count), custom);
    assert.equal(sceneOptions(custom, count).jelly.poisson, custom.poisson);
    writeParams(url, defaults, count);
    assert.equal(url.has('poisson'), false);
  }
});

test('tray pulse retains its duration when four fixed steps straddle the gravity change', () => {
  const { dt } = worldOptions(TRAY);
  assert.equal(TRAY_PULSE*dt, 1/15);
  const samples: number[] = [];
  const world = {
    dt, stepCount: 0, gravity: [0, 10, 0] as [number,number,number],
    update(seconds: number) {
      const n = Math.round(seconds / dt);
      for (let i = 0; i < n; i++) samples.push(this.gravity[1]);
      this.stepCount += n;
      return n;
    },
  };
  for (const n of [2,4,4,4,4]) advanceTray(world, dt*n, TRAY_PULSE, [0,-9.81,0]);
  assert.deepEqual(samples.slice(0, TRAY_PULSE), Array(TRAY_PULSE).fill(10));
  assert.deepEqual(samples.slice(TRAY_PULSE), [-9.81,-9.81]);
});

// Reference analogue only. The plane omits GPU friction/finite-box contact
// and its signed offset represents the specified resting overlap.
test('tray drop preserves volume while still squashing, spreading and recovering on a frictionless plane', () => {
  const options = worldOptions(TRAY);
  const solver = new Solver();
  solver.dt = options.dt;
  solver.iterations = options.iterations;
  solver.gravity = -9.81;
  const { positions, tets } = LATTICE;
  const masses = new Float64Array(positions.length / 3);
  const point = (i: number) => positions.subarray(i*3, i*3+3);
  for (let i = 0; i < tets.length; i += 4) {
    const [a,b,c,d] = tets.subarray(i,i+4);
    const mass = TetElement.rest(point(a),point(b),point(c),point(d)).volume * JELLY.density;
    for (const j of [a,b,c,d]) masses[j] += mass/4;
  }
  const particles = Array.from(masses, (mass,i) => new Particle(solver,mass,RADIUS,point(i)));
  const elements: TetElement[] = [];
  const parameters = snhParameters(JELLY.youngs, batchDefaults(TRAY).poisson);
  for (let i = 0; i < tets.length; i += 4) {
    const [a,b,c,d] = tets.subarray(i,i+4);
    elements.push(new TetElement(solver,particles[a],particles[b],particles[c],particles[d],parameters));
  }
  for (const particle of particles) {
    particle.positionLin[2] += POUR.gap + 2*RADIUS;
    new ParticlePlane(solver,particle,[0,0,1], -options.particleMarginFraction! * RADIUS);
  }
  const face = (axis: number, side: number) => particles.filter((_,i) => Math.abs(point(i)[axis]-side) < 1e-9);
  const mean = (p: Particle[], axis: number) => p.reduce((sum,v) => sum+v.positionLin[axis], 0)/p.length;
  const base = face(2,0), top = face(2,JELLY.side);
  const left = face(0,0), right = face(0,JELLY.side);
  let minHeight = Infinity, maxWidth = 0;
  for (let i = 0; i < .5/solver.dt; i++) {
    solver.step();
    const volume = elements.reduce((sum,t) => sum+t.restVolume*t.volumeRatio(),0);
    assert.ok(Math.abs(volume/JELLY.side**3-1) < .02);
    minHeight = Math.min(minHeight, mean(top,2)-mean(base,2));
    maxWidth = Math.max(maxWidth, mean(right,0)-mean(left,0));
  }
  assert.ok(minHeight < .97*JELLY.side && minHeight > .85*JELLY.side);
  assert.ok(maxWidth > 1.02*JELLY.side);
  assert.ok(Math.abs(mean(base,2)-RADIUS) < .001);
  assert.ok(Math.abs(mean(top,2)-mean(base,2)-JELLY.side) < .001);
});

test('switching batches during readback discards only the old wave and its errors', async () => {
  for (const replaced of [false, true]) for (const fails of [false, true]) {
    let current = true, waves = 0;
    const failure = new Error('read failed');
    const run = { reading: false, world: { async read() {
      if (fails) throw failure;
      return { step: 4 };
    } } };
    const pending = readWave(run, () => current, () => { waves++; });
    assert.equal(run.reading, true);
    if (replaced) current = false;
    if (fails && !replaced) await assert.rejects(pending, error => error === failure);
    else await pending;
    assert.equal(run.reading, false);
    assert.equal(waves, replaced || fails ? 0 : 1);
  }
});
