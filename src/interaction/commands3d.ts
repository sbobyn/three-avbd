// The interaction commands (./interaction3d.ts Commands3D) on each AVBD 3D solver, written once
// for the harness's backends and the playground's sims. Bodies are added as a scene spec
// describes them (../scene/reference3d.ts addBodyInto3D), so a hull's `hull` indexes `spec`'s hulls.

import type { GpuSolver3D } from '../avbd3d/gpu/solver.ts';
import { Joint } from '../avbd3d/ref/forces.ts';
import { Solver } from '../avbd3d/ref/solver.ts';
import { addBodyInto3D } from '../scene/reference3d.ts';
import type { SceneSpec3D } from '../scene/spec.ts';
import type { Commands3D } from './interaction3d.ts';

/** Commands on a CPU reference solver built from `spec`; bodies by their index in the solver. */
export function referenceCommands3D(spec: SceneSpec3D, solver: Solver): Commands3D {
  const pulls = new Map<number, Joint>();
  let nextPull = 0;
  return {
    addBody(body) {
      addBodyInto3D(spec, body, solver);
      return solver.bodies.length - 1;
    },
    pull(body, local, target, stiffness) {
      const b = solver.bodies[body];
      if (!b) throw new Error(`commands: no body ${body}`);
      pulls.set(nextPull, new Joint(solver, null, b, target, local, stiffness, 0));
      return nextPull++;
    },
    movePull: (handle, target) => pulls.get(handle)?.rA.set(target),
    release(handle) {
      pulls.get(handle)?.destroy();
      pulls.delete(handle);
    },
  };
}

/**
 * Commands on a GPU solver built from `spec`. `slotOf` maps a body index to its body-buffer slot
 * (by default the index is the slot); a body added takes the next slot, null when the solver is full.
 */
export function gpuCommands3D(spec: SceneSpec3D, solver: GpuSolver3D, slotOf: (body: number) => number = (i) => i): Commands3D {
  // Built here first, so an added body has the reference's mass properties
  const scratch = new Solver();
  return {
    addBody(body) {
      addBodyInto3D(spec, body, scratch);
      const at = solver.addBodies(scratch.bodies);
      scratch.clear();
      return at < 0 ? null : at;
    },
    pull(body, local, target, stiffness) {
      if (!(body >= 0 && body < solver.bodyCount)) throw new Error(`commands: no body ${body}`);
      return solver.appendJoint(-1, slotOf(body), target, local, stiffness, 0);
    },
    movePull: (handle, target) => solver.setWorldAnchor(handle, target),
    release: (handle) => solver.disableConstraint(handle),
  };
}
