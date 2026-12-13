import assert from 'node:assert/strict';
import { Vector3 } from 'three';
import { World } from 'three-avbd';
import { pivotY, reachOptions, solveReach } from '../examples/reach-scene.ts';
import { readUrdfChain } from '../examples/urdf-chain.ts';
import { buildUrdfWorld, type LinkBox } from '../examples/urdf-world.ts';
import { gpuTest } from './device.ts';

// The same geometry and reach targets as reach.gpu.test.ts, through the parsed
// URDF DOM adapter. Node does not provide the browser XML parser.
function el(tagName: string, attrs: Record<string,string>, ...children: Element[]): Element {
  return { tagName, children, getAttributeNames: () => Object.keys(attrs), getAttribute: (k: string) => attrs[k] ?? null } as unknown as Element;
}
function arm() {
  const hinge = (name: string, parent: string, child: string, xyz: string, effort: string) =>
    el('joint',{name,type:'revolute'},el('parent',{link:parent}),el('child',{link:child}),
      el('origin',{xyz}),el('axis',{xyz:'0 0 1'}),el('limit',{lower:'-2.9',upper:'2.9',effort,velocity:'3'}));
  return readUrdfChain({ documentElement: el('robot',{name:'arm'},
    el('link',{name:'base'}),el('link',{name:'upper'}),el('link',{name:'fore'}),
    hinge('shoulder','base','upper','0 '+pivotY+' 0','20'), hinge('elbow','upper','fore','.32 0 0','10')) } as Document);
}

gpuTest('URDF dynamic arm follows three reach targets under gravity with torque caps', async device => {
  const world = await World.create({device,...reachOptions});
  try {
    const link: LinkBox = {size:[.32,.045,.06],center:[.16,0,0],density:600};
    const robot = buildUrdfWorld(world,arm(),new Map<string,LinkBox>([
      ['base',{size:[.09,.09,.12],center:[0,pivotY,0]}],['upper',link],['fore',link],
    ]));
    for (const [x,y] of [[.45,.5],[.25,.28],[.5,.22]]) {
      const targets = new Map(Object.entries(solveReach(x,y)));
      let worst = 0;
      for (let i = 1; i <= 240; i++) {
        robot.advance(targets);
        if (i % 12) continue;
        await world.read();
        const tip = new Vector3(.32,0,0).applyMatrix4(robot.linkFrame('fore'));
        const error = tip.distanceTo(new Vector3(x,y,0));
        assert.ok(Number.isFinite(error));
        assert.ok(Math.abs(robot.joints.get('shoulder')!.motorTorque) <= 20.001);
        assert.ok(Math.abs(robot.joints.get('elbow')!.motorTorque) <= 10.001);
        if (i >= 180) worst = Math.max(worst,error);
      }
      console.log({x,y,worst});
      assert.ok(worst < .01, 'measured tip within 1 cm during sampled hold');
    }
    robot.remove();
    assert.equal(world.bodyStats.live,0);
  } finally { world.destroy(); }
});
