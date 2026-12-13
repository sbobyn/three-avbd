import assert from 'node:assert/strict';
import { test } from 'node:test';
import { Quaternion, Vector3 } from 'three';
import { World } from 'three-avbd';
import { readUrdfChain, readUrdfTree, parseUrdfTree } from '../examples/urdf-chain.ts';
import { buildUrdfWorld, collisionProxies } from '../examples/urdf-world.ts';
import { fakeDevice } from './helpers/fake-device.ts';

function el(tagName: string, attrs: Record<string,string>, ...children: Element[]): Element {
  return { tagName, children, getAttributeNames: () => Object.keys(attrs), getAttribute: (k: string) => attrs[k] ?? null } as unknown as Element;
}
const doc = (...nodes: Element[]) => ({ documentElement: el('robot',{name:'tree'},...nodes) }) as Document;
const link = (name: string, ...children: Element[]) => el('link',{name},...children);
const shape = (primitive: Element, xyz = '0 0 0', rpy = '0 0 0') =>
  el('collision',{},el('origin',{xyz,rpy}),el('geometry',{},primitive));
function hinge(parent: string, child: string, ...extra: Element[]) {
  return el('joint',{type:'revolute',name:parent+child},el('parent',{link:parent}),el('child',{link:child}),
    el('origin',{xyz:'0 0 .2'}),el('axis',{xyz:'0 0 1'}),el('limit',{lower:'-2',upper:'2',effort:'3',velocity:'2'}),...extra);
}
const sphere = () => shape(el('sphere',{radius:'.03'}));
const box = () => shape(el('box',{size:'.04 .05 .06'}));
function makeTree(center = '0 0 .1') {
  return doc(link('tip',sphere()),link('hub',box()),link('arm',shape(el('cylinder',{radius:'.02',length:'.2'}),center),
    el('inertial',{},el('mass',{value:'2'}),el('origin',{xyz:'0 0 .1'}),
      el('inertia',{ixx:'.02',iyy:'.03',izz:'.015',ixy:'0',ixz:'0',iyz:'0'}))),
    link('other',box()),hinge('arm','tip'),hinge('hub','arm'),hinge('hub','other'));
}

test('parent-first walk retains separate tips and independent frame transforms', () => {
  const tree = readUrdfTree(makeTree());
  assert.deepEqual(tree.tips,['tip','other']);
  assert.deepEqual(tree.inputs,['hubarm','armtip','hubother']);
  const frames = tree.forward(new Map([['hubarm',.3],['armtip',.7],['hubother',-.2]]));
  for (const [name,angle,height] of [['tip',1,.4],['other',-.2,.2]] as const) {
    const p = new Vector3(1,0,0).applyMatrix4(frames.get(name)!);
    assert.ok(p.distanceTo(new Vector3(Math.cos(angle),Math.sin(angle),height)) < 1e-12);
  }
  assert.throws(() => readUrdfChain(makeTree()), /collision/);
  assert.throws(() => parseUrdfTree('<!ENTITY a>'), /DTD/);
});

test('branches cannot cross-reference mimic siblings, create cycles or share children', () => {
  const links = [link('a'),link('b'),link('c'),link('d')];
  for (const edges of [
    [hinge('a','b'),hinge('a','c',el('mimic',{joint:'ab'})),hinge('a','d')],
    [hinge('a','b'),hinge('c','d'),hinge('d','c')],
    [hinge('a','c'),hinge('a','b'),hinge('b','c')],
    [hinge('a','b'),hinge('b','d'),hinge('unknown','c')],
  ]) assert.throws(() => readUrdfTree(doc(...links,...edges)), /URDF/);
});

test('collision parser rejects unsupported and ambiguous geometry, COM mismatch and missing density', () => {
  for (const geometry of [shape(el('mesh',{filename:'do-not-load'})),shape(el('box',{size:'1 2 0'})),
    shape(el('sphere',{radius:'-1'})), shape(el('cylinder',{radius:'1'})),
    shape(el('sphere',{radius:'1'}),'0 0 0','1 0 0'),el('collision',{},el('geometry',{},box(),sphere()))])
    assert.throws(() => readUrdfTree(doc(link('a',geometry),link('b'),hinge('a','b'))), /URDF/);
  assert.throws(() => readUrdfTree(doc(link('a',sphere(),sphere()),link('b'),hinge('a','b'))), /duplicate/);
  assert.throws(() => collisionProxies(readUrdfTree(makeTree('.1 0 0')), 500), /COM/);
  assert.throws(() => collisionProxies(readUrdfTree(makeTree())), /density/);
});

test('Z cylinder maps COM, inertia and adjacent hinge axes into World Y and recovers link frames', async () => {
  const tree = readUrdfTree(makeTree()), proxies = collisionProxies(tree,500);
  const world = await World.create({device:fakeDevice(9),maxBodies:4});
  try {
    const robot = buildUrdfWorld(world,tree,proxies);
    const arm = robot.bodies.get('arm')!;
    assert.equal(arm.shape,'hull');
    assert.equal(robot.bodies.get('tip')!.shape,'sphere');
    assert.deepEqual(arm.massProperties, {mass:2,moments:[.02,.015,.03]});
    const axis = new Vector3(0,1,0).applyQuaternion(new Quaternion(...arm.rotation));
    assert.ok(axis.distanceTo(new Vector3(0,0,1)) < 1e-10);
    const a = robot.joints.get('armtip')!, b = robot.joints.get('hubarm')!;
    for (const v of [a.axisA!,b.axisB!]) assert.ok(new Vector3(...v).distanceTo(new Vector3(0,1,0)) < 1e-10);
    assert.ok(new Vector3(...a.anchorA).distanceTo(new Vector3(0,.1,0)) < 1e-10);
    assert.ok(new Vector3(...b.anchorB).distanceTo(new Vector3(0,-.1,0)) < 1e-10);
    for (const [name,frame] of tree.forward(new Map(tree.inputs.map(k => [k,0])))) {
      const actual = robot.linkFrame(name);
      assert.ok(frame.elements.every((x,i) => Math.abs(x-actual.elements[i]) < 1e-9));
    }
    robot.remove();
    assert.equal(world.bodyStats.live,0);
  } finally { world.destroy(); }
});

test('native cylinder collision refusal happens before any links are allocated', async () => {
  const tree = readUrdfTree(makeTree());
  const world = await World.create({device:fakeDevice(8),maxBodies:4});
  try {
    assert.throws(() => buildUrdfWorld(world,tree,collisionProxies(tree,500)), /native hulls/);
    assert.equal(world.bodyStats.allocatedSlots,0);
  } finally { world.destroy(); }
});
