import assert from 'node:assert/strict';
import { World, type Body } from '../src/lib/index.ts';
import { buildPickPlace, pickPlaceOptions, pickPlaceSteps } from '../examples/pick-place-scene.ts';
import { gpuTest } from './device.ts';

for (const mode of ['grip','open','frictionless'] as const) {
  gpuTest(`five motor hinges carry and release an unconstrained box: ${mode}`, async device => {
    const world = await World.create({ device, ...pickPlaceOptions });
    try {
      const { advance, beam, fingers, payload, rail } = buildPickPlace(world, mode);
      const contacts = new Set<Body>();
      const touched = new Set<Body>();
      let leftRail = 0, released = 0, landed = 0;
      world.onContact(({ a,b,type,step }) => {
        const other = a === payload ? b : a;
        if (type === 'begin') {
          contacts.add(other);
          touched.add(other);
          if (other === rail && leftRail) landed = step;
        } else {
          contacts.delete(other);
          if (other === rail) leftRail = step;
          else if (leftRail && contacts.size === 0) released = step;
        }
      });
      let peakY = -Infinity, peakDrift = 0, peakSpeed = 0;
      for (let i = 1; i <= pickPlaceSteps; i++) {
        advance();
        if (i % 6) continue;
        await world.read();
        const [x,y,z] = payload.position;
        peakY = Math.max(peakY, y);
        peakDrift = Math.max(peakDrift, Math.hypot(x-.64,z));
        peakSpeed = Math.max(peakSpeed, Math.hypot(...payload.velocity));
        assert.ok([peakY, peakDrift, peakSpeed, ...payload.rotation, ...payload.angularVelocity].every(Number.isFinite));
        if (i === 144) assert.ok(beam.position[1] > .52, 'same arm motion with and without grip');
        if (mode === 'grip' && i >= 90 && i <= 198) {
          assert.ok(!contacts.has(rail) && fingers.every(({ jaw }) => contacts.has(jaw)));
          assert.ok(Math.hypot(x-beam.position[0], y-beam.position[1]+.15, z) < .01, 'payload follows the jaws');
        }
      }
      const [x,y,z] = payload.position;
      console.log({ mode, peakY, peakSpeed, peakDrift, leftRail, released, landed, x,y,z });
      assert.ok(beam.position[1] > .50 && contacts.size === 1 && contacts.has(rail), 'wrist withdrawn, box on rail');
      assert.ok(Math.abs(y-.23) < .012 && Math.hypot(...payload.velocity) < .03);
      assert.ok(fingers.every(({ jaw }) => touched.has(jaw) === (mode !== 'open')), 'both jaws touch unless held open');
      assert.equal(touched.size, mode === 'open' ? 1 : 3, 'no payload contacts outside the jaws and rail');
      if (mode === 'grip') {
        assert.ok(peakY > .37 && Math.hypot(x-.5,z) < .01);
        assert.ok(leftRail > 0 && released >= 195 && landed > released);
      } else {
        assert.equal(leftRail, 0);
        assert.ok(peakY < .235 && peakDrift < .005);
      }
      const stats = await world.readContactStorage();
      assert.equal(stats.overflowSteps, 0);
      assert.equal(stats.heldSteps, 0);
      assert.equal(world.droppedContactEvents, 0);
    } finally { world.destroy(); }
  });
}
