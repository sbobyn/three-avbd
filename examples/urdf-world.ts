// Dynamic subset of urdf-chain.ts. Root frame = World frame, same axes and metres.
// Fixed base, zero initial joint angles. No XML mesh loading or inferred collisions.
import { Euler, Matrix4, Quaternion, Vector3 } from 'three';
import type { Body, Joint, Vec3, World } from 'three-avbd';
import type { readUrdfChain } from './urdf-chain.ts';

type Chain = ReturnType<typeof readUrdfChain>;
export interface LinkBox {
  /** Link-aligned box centred on the COM. Sizes in metres. */
  size: Vec3;
  /** Required without URDF inertia. The fixed base also defaults to the link origin. */
  center?: Vec3;
  /** kg/m³, required only for moving links without URDF inertia. */
  density?: number;
}

function check(ok: unknown, why: string): asserts ok {
  if (!ok) throw new Error('URDF World: ' + why);
}
const finite = (n: number) => Number.isFinite(n) && Number.isFinite(Math.fround(n));
const positive = (n: number) => finite(n) && Math.fround(n) > 0;

/** One box per link. Use the chain as parsed, before editing any of its metadata. */
export function buildUrdfWorld(world: World, chain: Chain, boxes: ReadonlyMap<string, LinkBox>) {
  check(world.capabilities.hinges && world.capabilities.bodyActivation, 'requires the standard backend');
  check(boxes.size === chain.links.length, 'expected one box per link');
  check(world.bodyStats.available >= boxes.size, 'not enough body slots');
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
  const plans = chain.links.map(({ name, inertia }) => {
    const fixed = name === chain.root, box = boxes.get(name);
    check(box && box.size.length === 3 && box.size.every(positive), 'missing or invalid box for ' + name);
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
    const rotation = new Quaternion().setFromRotationMatrix(frame).normalize().toArray();
    const massProperties = !fixed && inertia ? { mass: inertia.mass, moments: [...inertia.diagonal] as Vec3 } : undefined;
    return { name, options: { fixed, size: box.size, position, rotation, density: box.density, massProperties } };
  });

  const bodies = new Map<string, Body>(), constraints = new Map<string, Joint>();
  function remove() {
    if (!world.isDestroyed) for (const body of bodies.values()) body.remove();
  }
  try {
    for (const { name, options } of plans) {
      const body = world.addBox(options);
      check(body, 'could not create ' + name);
      bodies.set(name, body);
    }
    for (const j of joints) {
      // The child origin is the pivot. Body-local anchors are measured from each COM.
      const anchorA = new Vector3(...j.xyz).sub(centers.get(j.parent)!).toArray();
      const anchorB = centers.get(j.child)!.clone().negate().toArray();
      check(anchorA.every(finite), 'anchor overflow for ' + j.name);
      const a = bodies.get(j.parent)!, b = bodies.get(j.child)!;
      if (j.type === 'fixed') {
        constraints.set(j.name, world.addJoint(a,b,{ type: 'fixed', rest: 'current', anchorA, anchorB }));
      } else {
        const axisA = new Vector3(...j.axis).applyEuler(new Euler(...j.rpy, 'ZYX')).toArray();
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
      return new Matrix4().makeRotationFromQuaternion(new Quaternion(...body.rotation))
        .setPosition(...body.position).multiply(new Matrix4().makeTranslation(...centers.get(name)!.clone().negate().toArray()));
    },
  };
}
