import { test } from 'node:test';
import assert from 'node:assert/strict';
import { Vector3 } from 'three';
import { World } from 'three-avbd';
import { readUrdfChain } from '../examples/urdf-chain.ts';
import { buildUrdfWorld, type LinkBox } from '../examples/urdf-world.ts';
import { fakeDevice } from './helpers/fake-device.ts';

function el(tagName: string, attrs: Record<string,string>, ...children: Element[]): Element {
  return { tagName, children, getAttributeNames: () => Object.keys(attrs), getAttribute: (k: string) => attrs[k] ?? null } as unknown as Element;
}

function chain() {
  const hinge = (name: string, parent: string, child: string, yaw: number) =>
    el('joint', { name, type: 'revolute' }, el('parent',{link:parent}), el('child',{link:child}),
      el('origin',{ xyz: '.4 0 0', rpy: '0 0 '+yaw }), el('axis',{xyz:'1 0 0'}),
      el('limit',{lower:'-.5',upper:'1',effort:'3',velocity:'2'}));
  return readUrdfChain({ documentElement: el('robot',{name:'stub'},
    el('link',{name:'base'}), el('link',{name:'arm'},el('inertial',{},el('mass',{value:'2'}),
      el('origin',{xyz:'.2 0 0'}),el('inertia',{ixx:'.01',iyy:'.03',izz:'.03',ixy:'0',ixz:'0',iyz:'0'}))),
    el('link',{name:'tool'}),el('link',{name:'end'}),
    hinge('a','base','arm', Math.PI/2), hinge('b','arm','tool',0),
    el('joint',{name:'fixed',type:'fixed'},el('parent',{link:'tool'}),el('child',{link:'end'}),
      el('origin',{xyz:'.3 0 0', rpy: '1 0 0'}))) } as Document);
}
function boxes() {
  return new Map<string,LinkBox>([
    ['base',{size:[.1,.1,.1],center:[.1,0,0]}], ['arm',{size:[.4,.04,.04]}],
    ['tool',{size:[.2,.04,.04],center:[.1,0,0],density:500}],
    ['end',{size:[.02,.02,.02],center:[0,0,0],density:500}],
  ]);
}
function close(v: number[], expected: number[]) {
  assert.equal(v.length, expected.length);
  v.forEach((x,i) => assert.ok(Math.abs(x-expected[i]) < 1e-12, v.join(' ')));
}

test('rotated joint origin, COMs and fixed orientation reproduce URDF rest frames', async () => {
  const world = await World.create({device:fakeDevice(),maxBodies:4});
  try {
    const spec = chain(), robot = buildUrdfWorld(world, spec, boxes());
    assert.equal(robot.bodies.get('base')!.fixed, true);
    const arm = robot.bodies.get('arm')!;
    close(arm.position, [.4,.2,0]);
    assert.deepEqual(arm.massProperties,{mass:2,moments:[.01,.03,.03]});
    const a = robot.joints.get('a')!;
    close(a.anchorA,[.3,0,0]);
    close(a.anchorB,[-.2,0,0]);
    close(a.axisA!,[0,1,0]);
    close(a.axisB!,[1,0,0]);
    assert.deepEqual(a.limits,[-.5,1]);
    close(robot.joints.get('fixed')!.restRotation!, [Math.sin(.5),0,0,Math.cos(.5)]);
    for (const [key, expected] of spec.forward(new Map([['a',0],['b',0]]))) {
      close(robot.linkFrame(key).elements, expected.elements);
    }
    // Measured transforms must follow the actual body after a pose edit.
    arm.set({position:[.5,.2,0]});
    close(new Vector3().setFromMatrixPosition(robot.linkFrame('arm')).toArray(),[.5,0,0]);
    robot.remove();
    robot.remove();
    assert.equal(a.holding,false);
    assert.equal(world.bodyStats.live,0);
    assert.throws(() => robot.linkFrame('arm'),/missing link/);
  } finally { world.destroy(); }
});

test('limits and speed are applied before stepping, invalid multi-joint commands change no motor', async () => {
  const world = await World.create({device:fakeDevice(),maxBodies:4,dt:1/100});
  try {
    const robot = buildUrdfWorld(world,chain(),boxes());
    const a = robot.joints.get('a')!, b = robot.joints.get('b')!;
    const move = (x: number,y: number) => robot.advance(new Map([['a',x],['b',y]]));
    move(.8,-.01);
    assert.deepEqual(a.motor,{type:'position',targetAngle:.02,maxTorque:3});
    assert.deepEqual(b.motor,{type:'position',targetAngle:-.01,maxTorque:3});
    const old = [a.motor,b.motor];
    for (const q of [1.01, -.51, Infinity, NaN]) assert.throws(() => move(-.25,q), /target for b/);
    assert.throws(() => robot.advance(new Map()), /one target/);
    assert.deepEqual([a.motor,b.motor],old);
    assert.equal(world.stepCount,1);
    move(.8,.1);
    assert.deepEqual(a.motor,{type:'position',targetAngle:.04,maxTorque:3});
    b.remove();
    assert.throws(() => move(0,0), /inactive chain/);
    assert.equal(world.stepCount,2);
  } finally { world.destroy(); }
});

test('invalid imports fail before mutation and late joint failure releases owned links only', async () => {
  const world = await World.create({device:fakeDevice(),maxBodies:5});
  try {
    const other = world.addBox({fixed:true,size:[1,1,1]})!;
    for (const patch of [{lower:-4},{lower:.1},{mimic:{joint:'a',offset:0,multiplier:1}}]) {
      const spec = chain();
      Object.assign(spec.joints[1],patch);
      assert.throws(() => buildUrdfWorld(world,spec,boxes()), /limits|mimic/);
    }
    const bad = boxes();
    bad.get('arm')!.center = [0,0,0];
    assert.throws(() => buildUrdfWorld(world,chain(),bad), /COM/);
    assert.equal(world.bodyStats.allocatedSlots,1);
    const add = world.addJoint.bind(world);
    let n = 0;
    world.addJoint = (...args) => {
      if (++n === 2) throw new Error('joint refused');
      return add(...args);
    };
    assert.throws(() => buildUrdfWorld(world,chain(),boxes()), /joint refused/);
    assert.deepEqual(world.bodies,[other]);
    assert.equal(world.bodyStats.available,4);
  } finally { world.destroy(); }
});
