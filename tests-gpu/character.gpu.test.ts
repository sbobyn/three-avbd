import assert from 'node:assert/strict';
import { World } from 'three-avbd';
import { cookCharacter, addCharacterPhysics } from 'three-avbd/cook';
import { character } from '../tests/character-fixture.ts';
import { gpuTest } from './device.ts';

gpuTest('one animated rig drives a proxy, rigid accessory, cloth and tet pins, then releases and respawns', async device => {
  const { root, bone, recipe } = character();
  const asset = JSON.parse(JSON.stringify(cookCharacter(root, recipe)));
  root.position.x = 2;
  const world = await World.create({ device, maxBodies: 2, maxTargets: 1, maxParticles: 25, particlePairMarginFraction: .1 });
  try {
    const broken = structuredClone(asset);
    broken.regions[2].pins[0].vertices = [999];
    assert.throws(() => addCharacterPhysics(world, root, broken), /particle|index/i);
    assert.equal(world.bodies.length, 0);
    for (let i = 0; i < 2; i++) {
      bone.position.x = 0;
      const actor = addCharacterPhysics(world, root, asset);
      world.step();
      await world.read();
      const cape = actor.cloth.get('Cape')!.set, pad = actor.soft.get('Pad')!.set;
      const x = cape.positions[0], y = pad.positions[0];
      bone.position.x = .03;
      root.updateMatrixWorld(true);
      actor.update();
      world.step();
      await world.read();
      const near = (actual: number, expected: number) => assert.ok(Math.abs(actual - expected) < 1e-5, actual + ' vs ' + expected);
      near(actor.binding.proxies[0].position[0], 2.03);
      near(actor.rigid.get('Badge')!.body.position[0], 2.03);
      near(cape.positions[0], x + .03);
      near(pad.positions[0], y + .03);
      assert.ok(cape.positions.every(Number.isFinite) && pad.positions.every(Number.isFinite));
      actor.remove();
      actor.remove();
      assert.equal(world.bodies.length, 0);
      assert.equal(cape.alive || pad.alive || actor.binding.alive, false);
    }
  } finally { world.destroy(); }
});

gpuTest('editor sample runs with a painted spring and hard shoulder pins at the preview budget', async device => {
  const { sampleRig } = await import('../examples/character-sample.ts');
  const { root, recipe } = sampleRig();
  const cape = recipe.regions[0];
  assert.ok(cape.kind === 'cloth');
  cape.pins[1].weight = .4;
  const asset = JSON.parse(JSON.stringify(cookCharacter(root, recipe)));
  const world = await World.create({ device, dt: 1 / 120, maxBodies: 14, maxTargets: 10, maxParticles: 610, particlePairMarginFraction: .1 });
  try {
    const actor = addCharacterPhysics(world, root, asset);
    assert.deepEqual(actor.binding.attachments.map(a => a.stiffness), ['pin', 8000, 'pin', 'pin']);
    for (let i = 0; i < 120; i++) world.step();
    await world.read();
    const cloth = actor.cloth.get('Cape')!.set, soft = actor.soft.get('Shoulder pad')!.set;
    assert.ok(cloth.positions.every(x => Number.isFinite(x) && Math.abs(x) < 3));
    assert.ok(soft.positions.every(x => Number.isFinite(x) && Math.abs(x) < 3));
    const counts = await world.readContactStorage();
    assert.equal(counts.overflowSteps, 0);
    assert.equal(counts.heldSteps, 0);
    actor.remove();
  } finally { world.destroy(); }
});
