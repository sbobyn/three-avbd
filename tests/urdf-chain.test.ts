import { strict as assert } from 'node:assert';
import { test } from 'node:test';
import { Vector3 } from 'three';
import { pivotY, solveReach } from '../examples/reach-scene.ts';
import { parseUrdfChain, readUrdfChain } from '../examples/urdf-chain.ts';

// Node has no DOMParser. Model only the read-only XML DOM operations the example uses.
function element(tagName: string, attributes: Record<string,string> = {}, ...children: Element[]): Element {
  return { tagName, namespaceURI: null, textContent: '', children,
    getAttributeNames: () => Object.keys(attributes),
    getAttribute: (key: string) => attributes[key] ?? null,
  } as unknown as Element;
}
function robot(...children: Element[]) {
  return { documentElement: element('robot', { name: 'arm' }, ...children), doctype: null } as unknown as Document;
}
const link = (name: string, ...children: Element[]) => element('link', { name }, ...children);
const origin = (xyz: string, rpy = '0 0 0') => element('origin', { xyz, rpy });
function joint(name: string, parent: string, child: string, type: string, ...children: Element[]) {
  return element('joint', { name, type }, element('parent', { link: parent }), element('child', { link: child }), ...children);
}
const axis = (xyz: string) => element('axis', { xyz });
const limit = (lower = '-3.15', upper = '3.15') => element('limit', { lower, upper, effort: '20', velocity: '3' });
const mimic = (name: string) => element('mimic', { joint: name, multiplier: '-1', offset: '.25' });
const fixed = (parent: string, child: string) => joint(parent + child, parent, child, 'fixed');
const half = Math.PI / 2;
function close(actual: Vector3, x: number, y: number, z: number) {
  assert.ok(actual.distanceTo(new Vector3(x,y,z)) < 1e-12, actual.toArray().join(' '));
}

test('unsorted two-link chain round trips reach demo IK in the original root frame', () => {
  const chain = readUrdfChain(robot(link('upper'), link('base'), link('tool'), link('fore'),
    joint('tip','fore','tool','fixed', origin('.32 0 0')),
    joint('elbow','upper','fore','revolute', origin('3.2e-1 0 0'), axis('0 0 1'), limit('0')),
    joint('shoulder','base','upper','revolute', origin('0 .38 0'), axis('0 0 1'), limit())));
  assert.equal(chain.root, 'base');
  assert.equal(chain.tip, 'tool');
  assert.deepEqual(chain.inputs, ['shoulder','elbow']);
  assert.deepEqual(chain.links.map(l => l.name), ['base','upper','fore','tool']);
  assert.equal(chain.links[1].inertia, null);
  for (const [x,y] of [[.64,pivotY],[.32,.7],[.42,.17],[.13,.38]]) {
    const target = solveReach(x,y);
    const frames = chain.forward(new Map(Object.entries(target)));
    close(new Vector3().setFromMatrixPosition(frames.get(chain.tip)!), x,y,0);
    close(new Vector3().setFromMatrixPosition(frames.get('upper')!), 0,pivotY,0);
  }
});

test('fixed-axis roll then pitch then yaw precede local default +X joint motion', () => {
  const chain = readUrdfChain(robot(link('a'),link('b'),link('c'),
    joint('q','a','b','revolute',origin('1 2 3',[half,half,half].join(' ')),limit()),
    joint('offset','b','c','fixed',origin('0 1 0'))));
  const tip = (q: number) => new Vector3().setFromMatrixPosition(chain.forward(new Map([['q', q]])).get('c')!);
  close(tip(0), 1,3,3);
  close(tip(half), 2,2,3);
});

test('mimic angles are derived and range-checked. Caller cannot bypass limits or override a follower', () => {
  const chain = readUrdfChain(robot(link('a'),link('b'),link('c'),
    joint('q','a','b','revolute',limit('0','1')),
    joint('f','b','c','revolute',limit('-.5','.25'),mimic('q'))));
  assert.deepEqual(chain.inputs, ['q']);
  const tip = (q: number) => chain.forward(new Map([['q',q]])).get('c')!;
  for (const q of [0,.5,.75]) close(new Vector3(0,1,0).applyMatrix4(tip(q)), 0, Math.cos(.25),Math.sin(.25));
  assert.throws(() => chain.forward(new Map()), /independent/);
  assert.throws(() => chain.forward(new Map([['q',0],['f',0]])), /independent/);
  assert.throws(() => chain.forward(new Map([['other',0]])), /independent/);
  assert.throws(() => tip(1), /limits for f/);
  for (const q of [-.1,1.001,NaN,Infinity]) assert.throws(() => tip(q), /limits for q/);
});

test('optional inertial data retains COM and diagonal. Unsupported tensors and frames fail explicitly', () => {
  const load = (rpy = '0 0 0', ixy = '0', izz = '.03', mass = '.6') => readUrdfChain(robot(link('a'),
    link('b',element('inertial', {}, origin('.16 0 0',rpy), element('mass',{value: mass}),
      element('inertia',{ixx:'.01',iyy:'.02',izz,ixy,ixz:'0',iyz:'0'}))), fixed('a','b')));
  assert.deepEqual(load().links[1].inertia, {center:[.16,0,0], mass:.6, diagonal:[.01,.02,.03]});
  assert.throws(() => load('0 .1 0'), /rotated/);
  assert.throws(() => load(undefined,'.01'), /non-diagonal/);
  assert.throws(() => load(undefined,undefined,'.04'), /invalid mass or inertia/);
  assert.throws(() => load(undefined,undefined,undefined,'0'), /invalid mass or inertia/);
});

test('refuse ambiguous graph topology and missing endpoints', () => {
  const abc = [link('a'),link('b'),link('c')];
  for (const nodes of [
    [...abc, fixed('a','b'), fixed('a','c')],
    [...abc, fixed('a','b'), fixed('c','b')],
    [...abc, fixed('a','b'), fixed('b','a')],
    [...abc, fixed('a','b'), fixed('b','z')],
    [...abc, fixed('a','b')],
    [link('a'), link('a'), fixed('a','b')],
    [...abc, joint('q','a','b','fixed'),joint('q','b','c','fixed')],
  ]) assert.throws(() => readUrdfChain(robot(...nodes)), /URDF/);
});

test('reject unsupported semantics, malformed origins, duplicate fields and non-unit axes', () => {
  const load = (j: Element) => readUrdfChain(robot(link('a'),link('b'),j));
  for (const e of [axis('0 0 0'),axis('1 1 0'),origin('0 1'),origin('NaN 1 2'),origin('0x1 0 0'),
    origin('0 0 1e999'),origin('0 0 1e-999'),origin('0 0 0','1 0'),limit(),mimic('q'),element('dynamics')]) {
    assert.throws(() => load(joint('q','a','b','revolute',e,limit())), /URDF/);
  }
  assert.throws(() => load(joint('q','a','b','prismatic')), /unsupported/);
  assert.throws(() => load(joint('q','a','b','revolute')), /missing limit/);
  assert.throws(() => load(joint('q','a','b','revolute',limit('1','0'))), /invalid joint limit/);
  assert.throws(() => readUrdfChain(robot(link('a',element('collision')),link('b'),fixed('a','b'))), /collision/);
});

test('reject DTDs and excessive input before browser XML parsing', () => {
  assert.throws(() => parseUrdfChain('<!DOCTYPE robot><robot/>'), /DTD/);
  assert.throws(() => parseUrdfChain(' '.repeat(262145)), /oversize/);
  assert.throws(() => readUrdfChain(robot(...Array.from({length:130},(_,i) => link('x'+i)))), /64 joints/);
});
