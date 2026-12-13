// Example-only kinematic URDF 1.0 subset, no asset loading or World mutation.
// Metres, kilograms, seconds and radians in the original right-handed root frame.
// For the joint and mimic conventions see ros/urdfdom, urdf_parser/src/joint.cpp.
import { Euler, Matrix4, Vector3 } from 'three';

function check(ok: unknown, message: string): asserts ok {
  if (!ok) throw new Error('URDF: ' + message);
}

function inspect(el: Element, attributes: string[], children: string[] = []) {
  check(!el.namespaceURI && !el.textContent?.trim(), 'unexpected namespace or text in ' + el.tagName);
  for (const key of el.getAttributeNames()) check(attributes.includes(key), 'unsupported attribute ' + key);
  for (const child of el.children) check(children.includes(child.tagName), 'unsupported element ' + child.tagName);
}

function one(el: Element, tag: string) {
  const matches = Array.from(el.children).filter(c => c.tagName === tag);
  check(matches.length <= 1, 'duplicate ' + tag);
  return matches.at(0);
}

function required(el: Element, tag: string, attributes: string[]) {
  const child = one(el, tag);
  check(child, 'missing ' + tag);
  inspect(child, attributes);
  return child;
}

function name(el: Element, key = 'name') {
  const value = el.getAttribute(key);
  check(value && /^[a-zA-Z0-9_.-]{1,128}$/.test(value), 'invalid ' + key);
  return value;
}

function scalar(value: string | null) {
  check(value && /^[+-]?(?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?$/.test(value), 'expected decimal number');
  const n = Number(value);
  check(Number.isFinite(n) && (n !== 0 || !/[1-9]/.test(value.split(/[eE]/)[0])), 'numeric range');
  return n;
}

function vector(s: string) {
  const words = s.trim().split(/\s+/);
  check(words.length === 3, 'expected three coordinates');
  return new Vector3().fromArray(words.map(scalar));
}

function origin(el: Element) {
  const node = one(el, 'origin');
  if (node) inspect(node, ['xyz', 'rpy']);
  const xyz = vector(node?.getAttribute('xyz') ?? '0 0 0');
  const rpy = vector(node?.getAttribute('rpy') ?? '0 0 0');
  return { xyz, rpy };
}

function readCollision(el: Element) {
  const node = one(el, 'collision');
  if (!node) return null;
  inspect(node, ['name'], ['geometry', 'origin']);
  const { xyz, rpy } = origin(node);
  check(rpy.toArray().every(v => v === 0), 'rotated collision frame');
  const geometry = one(node, 'geometry');
  check(geometry && geometry.children.length === 1, 'expected one collision shape');
  inspect(geometry, [], ['box', 'sphere', 'cylinder']);
  const primitive = geometry.children[0];
  const center = xyz.toArray();
  if (primitive.tagName === 'box') {
    inspect(primitive, ['size']);
    const size = vector(primitive.getAttribute('size') ?? '').toArray();
    check(size.every(x => x > 0), 'box dimensions');
    return { shape: 'box' as const, center, size };
  }
  const sphere = primitive.tagName === 'sphere';
  inspect(primitive, sphere ? ['radius'] : ['radius', 'length']);
  const radius = scalar(primitive.getAttribute('radius'));
  check(radius > 0, 'radius');
  if (sphere) return { shape: 'sphere' as const, center, radius };
  const length = scalar(primitive.getAttribute('length'));
  check(length > 0, 'cylinder length');
  return { shape: 'cylinder' as const, center, radius, length };
}

function readLink(el: Element, tree: boolean) {
  inspect(el, ['name'], tree ? ['inertial','collision'] : ['inertial']);
  const link = name(el);
  const inertial = one(el, 'inertial');
  if (!inertial) return { name: link, inertia: null };
  inspect(inertial, [], ['mass', 'origin', 'inertia']);
  const { xyz, rpy } = origin(inertial);
  check(rpy.toArray().every(v => v === 0), 'rotated inertia frame');
  const mass = scalar(required(inertial, 'mass', ['value']).getAttribute('value'));
  const tensor = required(inertial, 'inertia', ['ixx','ixy','ixz','iyy','iyz','izz']);
  const entry = (key: string) => scalar(tensor.getAttribute(key));
  check(['ixy','ixz','iyz'].every(k => entry(k) === 0), 'non-diagonal inertia');
  const diagonal = ['ixx','iyy','izz'].map(entry);
  const [a,b,c] = diagonal.slice().sort((x,y) => x-y);
  check(mass > 0 && a > 0 && c <= a+b, 'invalid mass or inertia');
  return { name: link, inertia: { mass, center: xyz.toArray(), diagonal } };
}

function readJoint(el: Element) {
  const type = el.getAttribute('type');
  check(type === 'fixed' || type === 'revolute', 'unsupported joint type ' + type);
  const allowed = ['parent','child','origin'];
  if (type === 'revolute') allowed.push('limit','axis','mimic');
  inspect(el, ['name','type'], allowed);
  const link = (tag: string) => name(required(el, tag, ['link']), 'link');
  const { xyz, rpy } = origin(el);
  const frame = { name: name(el), parent: link('parent'), child: link('child'), xyz: xyz.toArray(), rpy: rpy.toArray() };
  if (type === 'fixed') return { ...frame, type } as const;
  const axisNode = one(el, 'axis');
  if (axisNode) inspect(axisNode, ['xyz']);
  const axis = vector(axisNode ? axisNode.getAttribute('xyz') ?? '' : '1 0 0');
  check(Math.abs(axis.length() - 1) < 1e-6, 'expected unit axis');
  const limit = required(el, 'limit', ['lower','upper','effort','velocity']);
  const number = (key: string) => scalar(limit.getAttribute(key));
  const lower = number('lower'), upper = number('upper'), effort = number('effort'), velocity = number('velocity');
  check(lower <= upper && effort > 0 && velocity > 0, 'invalid joint limit');
  const m = one(el, 'mimic');
  if (m) inspect(m, ['joint','multiplier','offset']);
  const mimic = m ? { joint: name(m, 'joint'), multiplier: scalar(m.getAttribute('multiplier') ?? '1'),
    offset: scalar(m.getAttribute('offset') ?? '0') } : null;
  return { ...frame, type, axis: axis.normalize().toArray(), lower, upper, effort, velocity, mimic } as const;
}

type Joint = ReturnType<typeof readJoint>;

function readGraph(doc: Document, tree: boolean) {
  const robot = doc.documentElement;
  check(!doc.doctype && robot?.tagName === 'robot', 'expected robot document without doctype');
  check(robot.children.length <= 129, 'at most 64 joints');
  inspect(robot, ['name','version'], ['link','joint']);
  check((robot.getAttribute('version') ?? '1.0') === '1.0', 'unsupported version');
  const links = new Map<string, ReturnType<typeof readLink>>();
  const collisions = new Map<string, NonNullable<ReturnType<typeof readCollision>>>();
  const edges = new Map<string, Joint[]>();
  const children = new Set<string>(), names = new Set<string>();
  for (const el of robot.children) {
    if (el.tagName === 'link') {
      const link = readLink(el, tree);
      const shape = tree && readCollision(el);
      if (shape) collisions.set(link.name, shape);
      check(!links.has(link.name), 'duplicate link');
      links.set(link.name, link);
    } else {
      const joint = readJoint(el);
      check(!names.has(joint.name), 'duplicate joint');
      check((tree || !edges.has(joint.parent)) && !children.has(joint.child), 'branch or multiple parents');
      names.add(joint.name);
      const siblings = edges.get(joint.parent) ?? [];
      siblings.push(joint);
      edges.set(joint.parent, siblings);
      children.add(joint.child);
    }
  }
  const roots = [...links.keys()].filter(k => !children.has(k));
  check(roots.length === 1 && links.size === names.size + 1 && names.size > 0, 'expected one rooted robot');
  const root = roots[0];
  const joints: Joint[] = [];
  const inputs = new Set<string>(), tips: string[] = [];
  const ancestors = new Set<string>();
  function visit(link: string) {
    const outgoing = edges.get(link);
    if (!outgoing) tips.push(link);
    for (const joint of outgoing ?? []) {
      check(links.has(joint.child), 'missing child link');
      if (joint.type === 'revolute') {
        if (joint.mimic) check(ancestors.has(joint.mimic.joint), 'expected upstream revolute mimic source');
        else inputs.add(joint.name);
        ancestors.add(joint.name);
      }
      joints.push(joint);
      visit(joint.child);
      ancestors.delete(joint.name);
    }
  }
  // A unique root and single-parent children rule out any reachable cycle.
  visit(root);
  check(joints.length === names.size, 'disconnected or cyclic graph');

  // Every independent position is explicit. Effort/velocity are metadata only.
  function forward(positions: ReadonlyMap<string, number>) {
    check(positions.size === inputs.size && [...inputs].every(k => positions.has(k)), 'expected exactly the independent joints');
    const angles = new Map<string, number>();
    const frames = new Map([[root, new Matrix4()]]);
    for (const joint of joints) {
      const [r,p,y] = joint.rpy;
      const local = new Matrix4().makeRotationFromEuler(new Euler(r,p,y,'ZYX')).setPosition(...joint.xyz);
      if (joint.type === 'revolute') {
        const m = joint.mimic;
        const q = m ? angles.get(m.joint)! * m.multiplier + m.offset : positions.get(joint.name)!;
        check(Number.isFinite(q) && q >= joint.lower && q <= joint.upper, 'angle outside limits for ' + joint.name);
        angles.set(joint.name, q);
        local.multiply(new Matrix4().makeRotationAxis(new Vector3(...joint.axis), q));
      }
      const frame = frames.get(joint.parent)!.clone().multiply(local);
      check(frame.elements.every(Number.isFinite), 'frame overflow');
      frames.set(joint.child, frame);
    }
    return frames;
  }

  return { name: name(robot), root, tips, collisions, links: [links.get(root)!, ...joints.map(j => links.get(j.child)!)],
    joints: structuredClone(joints), inputs: [...inputs], forward };
}

/** For pre-parsed XML use a trusted parser with external entities disabled. */
export function readUrdfChain(doc: Document) {
  const { name, root, tips, links, joints, inputs, forward } = readGraph(doc, false);
  return { name, root, tip: tips[0], links, joints, inputs, forward };
}

/** Parent-first traversal, one optional link-aligned collision primitive per link. */
export function readUrdfTree(doc: Document) {
  return readGraph(doc, true);
}

function parse(xml: string) {
  check(xml.length <= 256 * 1024 && !/<!DOCTYPE|<!ENTITY/i.test(xml), 'oversize document or DTD');
  return new DOMParser().parseFromString(xml, 'application/xml');
}

/** Browser convenience entries. No referenced assets are fetched by this importer. */
export function parseUrdfChain(xml: string) { return readUrdfChain(parse(xml)); }
export function parseUrdfTree(xml: string) { return readUrdfTree(parse(xml)); }
