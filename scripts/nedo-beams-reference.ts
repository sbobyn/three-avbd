// One NeDO beam (examples/nedo-beams-scene.ts) in the CPU reference solver (src/avbd3d/ref, f64), for the converged
// answer the page's World is compared with: the same mesh, masses, band materials, pins, step and damping, at any
// iteration count. A static shape does not depend on the step or the iterations once the beam is at rest, so the
// reference runs with many more iterations than the page, and with every velocity damped (NeDO's `damping_rate`, done
// here on the reference's particles after each step: the library has no such damping for particles) so that it comes
// to rest. tests-gpu/nedo-beams.gpu.test.ts holds the values this printed.
//
// As a script it prints the tip over time:
//   node --experimental-transform-types --no-warnings scripts/nedo-beams-reference.ts mass|stiffness [ratio] [iterations] [seconds] [damping] [hz] [velocityDamping]
import { Particle } from '../src/avbd3d/ref/body.ts';
import { Solver } from '../src/avbd3d/ref/solver.ts';
import { snhParameters, TetElement } from '../src/avbd3d/ref/tet.ts';
import { bandMaterials, BEAM, type BeamKind, beamMasses, DAMPING, GRAVITY, LENGTH, MESH, PARTICLES_PER_BEAM, place, RADIUS, TETS_PER_BEAM, WORLD } from '../examples/nedo-beams-scene.ts';

export interface ReferenceOptions {
  ratio: number; iterations?: number; dt?: number; damping?: number;
  /** A rate (1/s) every velocity decays by after each step, as NeDO's `damping_rate` (8): it brings the beam to rest and does not change where it rests. Default 0. */
  velocityDamping?: number;
}
export interface ReferenceBeam {
  solver: Solver;
  particles: Particle[];
  /** The hanging beam's stretch, or the cantilever's tip deflection (m), as the scene's stretchOf and deflectionOf. */
  tip(): number;
  /** The fastest particle (m/s). */
  speed(): number;
  /** One step, then the velocity damping if any. */
  step(): void;
}

export function referenceBeam(kind: BeamKind, options: ReferenceOptions): ReferenceBeam {
  const solver = new Solver();
  solver.dt = options.dt ?? WORLD.dt;
  solver.iterations = options.iterations ?? WORLD.iterations;
  solver.gravity = -GRAVITY;
  const masses = beamMasses(kind, options.ratio);
  const pinned = new Set(MESH.pinned);
  // The reference's gravity is along its z: the scene's (x, y, z) is the reference's (x, −z, y), a quarter turn about x
  const particles = Array.from({ length: PARTICLES_PER_BEAM }, (_, i) => {
    const [x, y, z] = place(kind, [0, 0, 0], MESH.positions[3 * i], MESH.positions[3 * i + 1], MESH.positions[3 * i + 2]);
    return new Particle(solver, pinned.has(i) ? 0 : masses[i], RADIUS, [x, -z, y]);
  });
  const materials = bandMaterials(kind, options.ratio).map((m) => snhParameters(m.youngs, BEAM.poisson));
  for (let t = 0; t < TETS_PER_BEAM; t++) {
    const q = [...MESH.tets.subarray(4 * t, 4 * t + 4)];
    // Placing the hanging beam mirrors the mesh: keep each tet positively oriented
    try {
      TetElement.rest(particles[q[0]].positionLin, particles[q[1]].positionLin, particles[q[2]].positionLin, particles[q[3]].positionLin);
    } catch {
      [q[1], q[2]] = [q[2], q[1]];
    }
    const element = new TetElement(solver, particles[q[0]], particles[q[1]], particles[q[2]], particles[q[3]], materials[MESH.band[t] % 2]);
    element.damping = options.damping ?? DAMPING;
  }
  const tipY = () => MESH.tip.reduce((sum, i) => sum + particles[i].positionLin[2], 0) / MESH.tip.length;
  return {
    solver, particles,
    tip: () => (kind === 'mass' ? -LENGTH - tipY() : -tipY()),
    speed: () => particles.reduce((max, p) => Math.max(max, Math.hypot(p.velocityLin[0], p.velocityLin[1], p.velocityLin[2])), 0),
    step: () => {
      solver.step();
      const keep = Math.exp(-(options.velocityDamping ?? 0) * solver.dt);
      if (keep < 1) for (const p of particles) for (let c = 0; c < 3; c++) p.velocityLin[c] *= keep;
    },
  };
}

/** Step the reference until its fastest particle is under `slow` m/s (checked from 1 s on) or `seconds` pass. */
export function referenceStatic(kind: BeamKind, options: ReferenceOptions & { seconds?: number; slow?: number }): { tip: number; seconds: number; speed: number } {
  const beam = referenceBeam(kind, options);
  const dt = beam.solver.dt;
  const steps = Math.round((options.seconds ?? 20) / dt);
  let n = 0;
  for (; n < steps; n++) {
    beam.step();
    if ((n + 1) * dt >= 1 && beam.speed() < (options.slow ?? 1e-6)) { n++; break; }
  }
  return { tip: beam.tip(), seconds: n * dt, speed: beam.speed() };
}

if (process.argv[1]?.endsWith('nedo-beams-reference.ts')) {
  const [kind = 'mass', ratio = '100', iterations = '15', seconds = '2', damping = String(DAMPING), hz = '120', velocityDamping = '0'] = process.argv.slice(2);
  const beam = referenceBeam(kind as BeamKind, { ratio: Number(ratio), iterations: Number(iterations), damping: Number(damping), dt: 1 / Number(hz), velocityDamping: Number(velocityDamping) });
  const t0 = performance.now();
  const steps = Math.round(Number(seconds) * Number(hz));
  for (let n = 1; n <= steps; n++) {
    beam.step();
    if (n % Math.round(Number(hz) / 4) === 0) console.log(`${kind} ${ratio}:1, ${iterations} it, β ${damping}, velocity damping ${velocityDamping}/s: t ${(n / Number(hz)).toFixed(2)} s, tip ${(1e3 * beam.tip()).toFixed(4)} mm, fastest ${beam.speed().toExponential(2)} m/s`);
  }
  console.log(`${((performance.now() - t0) / steps).toFixed(2)} ms a step`);
}
