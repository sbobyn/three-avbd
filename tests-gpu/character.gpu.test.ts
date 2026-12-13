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
