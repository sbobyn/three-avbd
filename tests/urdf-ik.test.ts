import { strict as assert } from 'node:assert';
import { test } from 'node:test';
import { Vector3 } from 'three';
import { readUrdfChain, readUrdfTree } from '../examples/urdf-chain.ts';
import { solveUrdfIk } from '../examples/urdf-ik.ts';

function element(tagName: string, attributes: Record<string, string> = {}, ...children: Element[]): Element {
  return { tagName, namespaceURI: null, textContent: '', children,
    getAttributeNames: () => Object.keys(attributes),
    getAttribute: (key: string) => attributes[key] ?? null,
  } as unknown as Element;
}

function robot(links: string[], ...joints: Element[]) {
  const documentElement = element('robot', { name: 'arm' }, ...links.map(name => element('link', { name })), ...joints);
  return { documentElement, doctype: null } as unknown as Document;
}

function chain(links: string[], ...joints: Element[]) {
  return readUrdfChain(robot(links, ...joints));
}

function joint(name: string, parent: string, child: string, xyz: string, rpy: string, ...motion: Element[]) {
  return element('joint', { name, type: motion.length ? 'revolute' : 'fixed' },
    element('parent', { link: parent }), element('child', { link: child }), element('origin', { xyz, rpy }), ...motion);
}

function revolute(axis: string, lower = '-2', upper = '2') {
  return [element('axis', { xyz: axis }), element('limit', { lower, upper, effort: '20', velocity: '3' })];
}

const armLinks = ['base', 'shoulder', 'upper', 'fore', 'tool'];
const armJoints = [
  joint('yaw', 'base', 'shoulder', '.1 .2 -.3', '.3 -.2 .4', ...revolute('0 0 1')),
  joint('shoulder', 'shoulder', 'upper', '.1 0 .2', '.2 .1 -.1', ...revolute('0 1 0')),
  joint('elbow', 'upper', 'fore', '.6 .1 0', '-.1 .3 .2', ...revolute('0 1 0', '0', '2')),
  joint('mount', 'fore', 'tool', '.5 0 .1', '.4 -.2 .1')];

function point(model: Pick<ReturnType<typeof readUrdfChain>, 'forward'>, tip: string, offset: Vector3, angles: Record<string, number>) {
  return offset.clone().applyMatrix4(model.forward(new Map(Object.entries(angles))).get(tip)!);
}

test('spatial IK reaches tip-local points through rotated and fixed joint frames', () => {
  const model = chain(armLinks, ...armJoints);
  const offset = new Vector3(.12, -.07, .09);
  const initial = new Map([['yaw', -.2], ['shoulder', .1], ['elbow', .3]]);
  for (const angles of [{ yaw: .6, shoulder: -.45, elbow: 1.2 }, { yaw: -.9, shoulder: .55, elbow: .4 }]) {
    const target = point(model, 'tool', offset, angles);
    const result = solveUrdfIk(model, 'tool', offset, target, { initial, tolerance: 1e-7 });
    assert.equal(result.status, 'reached');
    const actual = offset.clone().applyMatrix4(model.forward(result.positions).get('tool')!);
    assert.ok(actual.distanceTo(target) <= 1e-7);
    assert.deepEqual(result.position.toArray(), actual.toArray());
  }
  assert.deepEqual([...initial], [['yaw', -.2], ['shoulder', .1], ['elbow', .3]]);
});

test('only inputs that influence the tip move, including at an interior tip', () => {
  const model = readUrdfTree(robot([...armLinks, 'side'], ...armJoints,
    joint('side', 'shoulder', 'side', '0 0 0', '0 0 0', ...revolute('1 0 0'))));
  const offset = new Vector3(.3, .13, -.22);
  const target = point(model, 'upper', offset, { yaw: -.6, shoulder: .7, elbow: .2, side: .4 });
  const initial = new Map([['yaw', .1], ['shoulder', .2], ['elbow', 1.3], ['side', -.8]]);
  const result = solveUrdfIk(model, 'upper', offset, target, { initial });
  assert.equal(result.status, 'reached');
  assert.equal(result.positions.get('elbow'), 1.3);
  assert.equal(result.positions.get('side'), -.8);
  assert.ok(result.position.distanceTo(target) <= 1e-5);
});

test('joint limits constrain unattainable targets and return a valid best candidate', () => {
  const model = chain(['base', 'tip'],
    joint('q', 'base', 'tip', '0 0 0', '0 0 0', ...revolute('0 0 1', '0', '.25')));
  const offset = new Vector3(1, 0, 0);
  const target = new Vector3(0, 1, 0);
  const result = solveUrdfIk(model, 'tip', offset, target);
  assert.equal(result.status, 'unreachable');
  assert.equal(result.positions.get('q'), .25);
  assert.equal(result.distance, Math.hypot(Math.cos(.25), 1 - Math.sin(.25)));
  assert.equal(solveUrdfIk(model, 'base', offset, offset).status, 'reached');
  assert.throws(() => solveUrdfIk(model, 'absent', offset, target), /unknown tip/);
  assert.throws(() => solveUrdfIk(model, 'tip', offset, target, { initial: new Map([['q', 1]]) }), /limits/);
});

test('restarts escape a straight-arm seed whose Jacobian cannot shorten the reach', () => {
  const model = chain(['base', 'upper', 'tip'],
    joint('shoulder', 'base', 'upper', '0 0 0', '0 0 0', ...revolute('0 0 1')),
    joint('elbow', 'upper', 'tip', '1 0 0', '0 0 0', ...revolute('0 0 1', '0', '3')));
  const result = solveUrdfIk(model, 'tip', new Vector3(1, 0, 0), new Vector3(1.2, 0, 0));
  assert.equal(result.status, 'reached');
  assert.ok(result.distance <= 1e-5);
});

test('mimic derivatives combine and follower limits restrict the independent input', () => {
  const model = chain(['base', 'upper', 'tip'],
    joint('q', 'base', 'upper', '0 0 0', '0 0 0', ...revolute('0 0 1', '0', '1')),
    joint('f', 'upper', 'tip', '0 0 0', '0 0 0', ...revolute('0 0 1', '0', '.2'),
      element('mimic', { joint: 'q', multiplier: '-.5', offset: '.35' })));
  const offset = new Vector3(1, 0, 0);
  const target = point(model, 'tip', offset, { q: .55 });
  const reached = solveUrdfIk(model, 'tip', offset, target);
  assert.equal(reached.status, 'reached');
  assert.ok(Math.abs(reached.positions.get('q')! - .55) < 1e-5);
  const limited = solveUrdfIk(model, 'tip', offset, offset);
  assert.equal(limited.status, 'unreachable');
  assert.ok(Math.abs(limited.positions.get('q')! - .3) < 1e-12);
  assert.deepEqual(limited.position.toArray(), point(model, 'tip', offset, Object.fromEntries(limited.positions)).toArray());
});
