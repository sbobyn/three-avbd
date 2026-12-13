// Dynamic subset of urdf-chain.ts. Root frame = World frame, same axes and metres.
// Fixed base, zero initial joint angles. No XML mesh loading or inferred collisions.
import { Euler, Matrix4, Quaternion, Vector3 } from 'three';
import type { Body, Joint, Vec3, World } from 'three-avbd';
import type { readUrdfChain, readUrdfTree } from './urdf-chain.ts';

type Tree = ReturnType<typeof readUrdfTree>;
type Chain = ReturnType<typeof readUrdfChain> | Tree;
export interface LinkBox {
  shape?: 'box';
  /** Link-aligned box centred on the COM. Sizes in metres. */
  size: Vec3;
  /** Required without URDF inertia. The fixed base also defaults to the link origin. */
  center?: Vec3;
  /** kg/m³, required only for moving links without URDF inertia. */
  density?: number;
}

export type LinkProxy = LinkBox | (Pick<LinkBox, 'center' | 'density'> &
  ({ shape: 'sphere'; radius: number } | { shape: 'cylinder'; radius: number; length: number }));

/** Use the collision tags as supplied. Moving links without inertia need a density.
 * World stores one body per link, so collision and inertial centres must agree. */
export function collisionProxies(tree: Tree, density?: number) {
  const proxies = new Map<string, LinkProxy>();
  for (const { name, inertia } of tree.links) {
    const shape = tree.collisions.get(name);
    check(shape, 'missing collision for ' + name);
    if (inertia) check(inertia.center.every((x,i) => x === shape.center[i]), 'collision off COM for ' + name);
    const moving = name !== tree.root && !inertia;
    if (moving) check(density !== undefined && positive(density), 'expected density for ' + name);
    proxies.set(name, { ...structuredClone(shape), center: inertia ? undefined : [...shape.center],
      density: moving ? density : undefined });
  }
  return proxies;
}

function check(ok: unknown, why: string): asserts ok {
  if (!ok) throw new Error('URDF World: ' + why);
}
const finite = (n: number) => Number.isFinite(n) && Number.isFinite(Math.fround(n));
const positive = (n: number) => finite(n) && Math.fround(n) > 0;

/** One COM-centred primitive per link. Cylinders use URDF local Z. Use the chain as parsed, before editing any of its metadata. */
export function buildUrdfWorld(world: World, chain: Chain, proxies: ReadonlyMap<string, LinkProxy>) {
  check(world.capabilities.hinges && world.capabilities.bodyActivation, 'requires the standard backend');
  check(proxies.size === chain.links.length, 'expected one proxy per link');
  check(world.bodyStats.available >= proxies.size, 'not enough body slots');
  const joints = structuredClone(chain.joints);
  const drives = joints.filter(j => j.type === 'revolute');
  for (const j of drives) {
    check(!j.mimic, 'mimic coupling is unsupported');
    check(j.lower > -Math.PI && j.upper < Math.PI && j.lower <= 0 && j.upper >= 0,
      'limits must include zero and lie inside (-π, π) for ' + j.name);
    check(positive(j.effort) && positive(j.velocity), 'invalid motor limits for ' + j.name);
  }
  const frames = chain.forward(new Map(drives.map(j => [j.name, 0])));
  const centers = new Map<string, Vector3>();
  // World cylinders are along local Y. This rotation maps body vectors into URDF link coordinates.
  const cylinderFrame = new Quaternion().setFromAxisAngle(new Vector3(1,0,0), Math.PI/2);
  const toBody = new Map<string, Quaternion>();
  const plans = chain.links.map(({ name, inertia }) => {
    const fixed = name === chain.root, box = proxies.get(name);
    check(box, 'missing proxy for ' + name);
    const cylinder = box.shape === 'cylinder';
    if (cylinder || box.shape === 'sphere') {
      check(positive(box.radius) && finite(2*box.radius), 'invalid radius for ' + name);
      if (cylinder) {
        check(positive(box.length/2) && finite(box.length), 'invalid cylinder length for ' + name);
        check(world.capabilities.hullCollisions === 'native', 'cylinders require native hulls');
      }
    } else {
      check((box.shape === undefined || box.shape === 'box') && box.size?.length === 3 && box.size.every(positive),
        'invalid box for ' + name);
    }
    check(!inertia || box.center === undefined, 'inertial origin already defines the COM for ' + name);
    if (fixed || inertia) check(box.density === undefined, 'redundant density for ' + name);
    else check(box.density !== undefined && positive(box.density), 'missing or invalid density for ' + name);
    const xyz = inertia?.center ?? box.center ?? (fixed ? [0,0,0] : undefined);
    check(xyz && xyz.length === 3 && xyz.every(finite), 'missing or invalid center for ' + name);
    if (inertia) check(positive(inertia.mass) && inertia.diagonal.every(positive), 'invalid inertia for ' + name);
    const center = new Vector3(...xyz);
    centers.set(name, center);
    const frame = frames.get(name)!;
    const position = center.clone().applyMatrix4(frame).toArray();
    check(position.every(finite), 'position overflow for ' + name);
    const bodyFrame = cylinder ? cylinderFrame : new Quaternion();
    toBody.set(name, bodyFrame.clone().invert());
    const rotation = new Quaternion().setFromRotationMatrix(frame).multiply(bodyFrame).normalize().toArray();
    const massProperties = !fixed && inertia ? { mass: inertia.mass, moments: [...inertia.diagonal] as Vec3 } : undefined;
    if (massProperties && cylinder) {
      const [x,y,z] = massProperties.moments;
      massProperties.moments = [x,z,y];
    }
    const options = { fixed, position, rotation, density: box.density, massProperties };
    return { name, box, options };
  });

  const bodies = new Map<string, Body>(), constraints = new Map<string, Joint>();
  function remove() {
    if (!world.isDestroyed) for (const body of bodies.values()) body.remove();
  }
  try {
    for (const { name, box, options } of plans) {
      const body = box.shape === 'cylinder' ? world.addCylinder({ ...options, radius: box.radius, halfHeight: box.length/2 })
        : box.shape === 'sphere' ? world.addSphere({ ...options, radius: box.radius })
        : world.addBox({ ...options, size: box.size });
      check(body, 'could not create ' + name);
      bodies.set(name, body);
    }
    for (const j of joints) {
      // The child origin is the pivot. Body-local anchors are measured from each COM.
      const anchorA = new Vector3(...j.xyz).sub(centers.get(j.parent)!).applyQuaternion(toBody.get(j.parent)!).toArray();
      const anchorB = centers.get(j.child)!.clone().negate().applyQuaternion(toBody.get(j.child)!).toArray();
      check(anchorA.every(finite), 'anchor overflow for ' + j.name);
      const a = bodies.get(j.parent)!, b = bodies.get(j.child)!;
      if (j.type === 'fixed') {
        constraints.set(j.name, world.addJoint(a,b,{ type: 'fixed', rest: 'current', anchorA, anchorB }));
      } else {
        const axisA = new Vector3(...j.axis).applyEuler(new Euler(...j.rpy, 'ZYX')).applyQuaternion(toBody.get(j.parent)!).toArray();
        constraints.set(j.name, world.addJoint(a,b,{ type: 'hinge', anchorA, anchorB, axisA, rest: 'current',
          limits: [j.lower,j.upper], motor: { type: 'position', targetAngle: 0, maxTorque: j.effort } }));
      }
    }
  } catch (error) { remove(); throw error; }

  const commands = new Map(drives.map(j => [j.name, 0]));
  return {
    bodies: bodies as ReadonlyMap<string, Body>,
    joints: constraints as ReadonlyMap<string, Joint>,
    remove,
    /** Rate-limit the requested angles, cap motor torque and step this World once.
     * The URDF velocity caps target slew, not physical speed after an impact. */
    advance(targets: ReadonlyMap<string, number>) {
      check(!world.isDestroyed && !world.error && [...constraints.values()].every(j => j.holding && !j.suspended),
        'inactive chain');
      check(targets.size === drives.length, 'expected one target per hinge');
      const next = drives.map(j => {
        const target = targets.get(j.name);
        check(target !== undefined && Number.isFinite(target) && target >= j.lower && target <= j.upper,
          'missing or out-of-range target for ' + j.name);
        const angle = commands.get(j.name)!, step = world.dt * j.velocity;
        return Math.max(angle-step, Math.min(angle+step, target));
      });
      drives.forEach((j,i) => {
        constraints.get(j.name)!.setMotor({ type: 'position', targetAngle: next[i], maxTorque: j.effort });
        commands.set(j.name, next[i]);
      });
      world.step();
    },
    /** Measured link transform after world.read(), independent of motor commands. */
    linkFrame(name: string) {
      const body = bodies.get(name);
      check(body?.alive && !world.isDestroyed, 'missing link ' + name);
      return new Matrix4().makeRotationFromQuaternion(new Quaternion(...body.rotation).multiply(toBody.get(name)!))
        .setPosition(...body.position).multiply(new Matrix4().makeTranslation(...centers.get(name)!.clone().negate().toArray()));
    },
  };
}
