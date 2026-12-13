import assert from 'node:assert/strict';
import { Vector3 } from 'three';
import { World } from 'three-avbd';
import { readUrdfTree } from '../examples/urdf-chain.ts';
import { buildUrdfWorld, collisionProxies } from '../examples/urdf-world.ts';
import { gpuTest } from './device.ts';

function el(tagName: string, attrs: Record<string,string>, ...children: Element[]): Element {
  return { tagName, children, getAttributeNames: () => Object.keys(attrs), getAttribute: (k: string) => attrs[k] ?? null } as unknown as Element;
}

// Two sibling arms sharing a fixed hub. The tips swing independently under gravity.
gpuTest('URDF tree tracks independent sibling commands, then releases all links', async device => {
  const link = (name: string, xyz: string, shape: Element) => el('link',{name},
    el('collision',{},el('origin',{xyz}),el('geometry',{},shape)));
  const hinge = (name: string) => el('joint',{name,type:'revolute'},
    el('parent',{link:'hub'}), el('child',{link:name}), el('axis',{xyz:'0 0 1'}),
    el('limit',{lower:'-1',upper:'1',velocity:'2',effort:'8'}));
  const tree = readUrdfTree({documentElement:el('robot',{name:'pair'},
    link('hub','0 0 0',el('sphere',{radius:'.05'})),
    link('left','-.15 0 0',el('box',{size:'.3 .04 .045'})),
    link('right','.15 0 0',el('box',{size:'.3 .04 .045'})),hinge('left'),hinge('right'))} as Document);
  const world = await World.create({device,dt:1/120,iterations:25,maxBodies:3});
  try {
    const robot = buildUrdfWorld(world,tree,collisionProxies(tree,500));
    for (const [a,b] of [[-.6,.25],[.3,-.55]]) {
      const targets = new Map([['left',a],['right',b]]);
      const expected = tree.forward(targets);
      let worst = 0;
      for (let i = 1; i <= 240; i++) {
        robot.advance(targets);
        if (i < 180 || i % 12) continue;
        await world.read();
        for (const side of targets.keys()) {
          const tip = new Vector3(side === 'left' ? -.3 : .3, 0, 0);
          const error = tip.clone().applyMatrix4(robot.linkFrame(side)).distanceTo(tip.applyMatrix4(expected.get(side)!));
          worst = Math.max(worst,error);
          assert.ok(Math.abs(robot.joints.get(side)!.motorTorque) <= 8.001);
        }
      }
      console.log({a,b,worst});
      assert.ok(worst < .01, 'each branch holds its target within 1 cm');
    }
    robot.remove();
    assert.equal(world.bodyStats.live,0);
  } finally { world.destroy(); }
});
