// A plastic fixed joint with a large torque arm gains energy (STE-3753; docs/FINDINGS.md 2026-12-04 "A plastic joint
// gains energy when its torque arm is large"). Our own version of the scene three-destruction reported (their
// standalone repro, STE-3664, is not copied here): a static cube wall of side w whose +x face is at x = 0, a beam
// 1 m × t × t of 0.2 t along +x from that face, one fixed joint at the face's centre (rA (w/2, 0, 0) on the wall,
// rB (−0.5, 0, 0) on the beam, rest the identity) with a yield torque and no break threshold. Only the wall's size
// changes between runs, and with it the joint's torque arm |size_a + size_b|²: 1.93 m² (w 0.1) or 10.62 m² (w 1.2,
// t 0.5). Units are tonnes, metres and seconds (kN, kN·m, kJ), as theirs: the solver sees only numbers, but its
// penalty floor and ramps are absolute, so a scene and the same scene in kilograms are not the same run.
//
//   node --experimental-transform-types --no-warnings scripts/plastic-yield-energy.ts [ref|gpu|both] [load|hit|all]
//
// load: gravity −9.81, 6 substeps of a 1/60 s frame, yield 0.8 × the beam's weight torque about the joint. A rigid
//   beam on a perfectly plastic hinge falls until gravity's work equals the plastic work, M g D sin θ = Y θ: 1.131 rad,
//   and stops there (gravity's torque is then under the yield). E = kinetic + potential + Y × bend, the energy plus the
//   work the yield has taken, should only fall.
// hit: no gravity, yield 0.5 kN·m, the beam starts turning about the joint with ½ I ω² = Y × 0.3 rad, so it should
//   bend 0.3 rad and stop. Beams 0.06 and 0.5 m thick on both walls, 3 and 6 substeps.
// ARM=<m²> (reference only) overrides the torque arm, to show that it, not the wall's size or the anchor, decides.
// BOUNDED=1 runs with the opt-in bounded yield (2026-12-04, STE-3753: the reference's Solver.boundedYield, the GPU's
// joints.boundedYield). UNITS=kg runs the same scene in kilograms (a 200 kg beam: N, N·m and J where the default
// prints kN, kN·m and kJ), which the solver's absolute penalty floor and ramps make a different run.
//
// The GPU solver is made from the reference's bodies and given the joint with appendJoints({ yieldTorque }), as
// three-destruction does; it is read back every frame. M4 Max only; Dawn.

import { B_ANGVEL, B_POS, B_ROT, B_VEL, BODY_FLOATS, J_REST, J_REST_START, JOINT_FLOATS } from '../src/avbd3d/gpu/layout.ts';
import { GpuSolver3D } from '../src/avbd3d/gpu/solver.ts';
import { Rigid } from '../src/avbd3d/ref/body.ts';
import { Joint } from '../src/avbd3d/ref/forces.ts';
import { Solver } from '../src/avbd3d/ref/solver.ts';

const which = process.argv[2] ?? 'both';
const what = process.argv[3] ?? 'all';
const ARM = process.env.ARM ? Number(process.env.ARM) : undefined;
const BOUNDED = process.env.BOUNDED === '1';
const KG = process.env.UNITS === 'kg';
const M = KG ? 200 : 0.2; // t (kg with UNITS=kg)
const J = KG ? 'J' : 'kJ';
const UNIT_SCALE = KG ? 1000 : 1; // forces, torques and energies in N, N·m and J with UNITS=kg
const D = 0.5; // m, the joint to the beam's centre
const Z = 4; // m, the height of the joint (nothing else is in the scene)

interface Case { wall: number; t: number; substeps: number; g: number; yieldTorque: number; omega: number; frames: number }
interface Row { bend: number; e: number }

const momentAboutJoint = (t: number) => (M * (4 * D * D + t * t)) / 12 + M * D * D;

/** The scene in the reference: the wall (static), the beam level along x, its end on the wall's face. */
function build(c: Case, withJoint: boolean): { ref: Solver; beam: Rigid; joint?: Joint } {
  const ref = new Solver();
  ref.dt = 1 / (60 * c.substeps);
  ref.gravity = -c.g;
  ref.boundedYield = BOUNDED;
  new Rigid(ref, [c.wall, c.wall, c.wall], 0, 0.5, [-c.wall / 2, 0, Z]);
  const beam = new Rigid(ref, [2 * D, c.t, c.t], 1, 0.5, [D, 0, Z]);
  beam.mass = M;
  beam.moment.set([(M * 2 * c.t * c.t) / 12, (M * (4 * D * D + c.t * c.t)) / 12, (M * (4 * D * D + c.t * c.t)) / 12]);
  // Nose down about y, the centre moving with it (the joint stays put)
  beam.velocityAng.set([0, c.omega, 0]);
  beam.velocityLin.set([0, 0, -c.omega * D]);
  if (!withJoint) return { ref, beam };
  const joint = new Joint(ref, ref.bodies[0], beam, [c.wall / 2, 0, 0], [-D, 0, 0], Infinity, Infinity, Infinity);
  if (ARM !== undefined) (joint as unknown as { torqueArm: number }).torqueArm = ARM;
  joint.yield = c.yieldTorque / joint.torqueArm;
  return { ref, beam, joint };
}

/** Kinetic + potential (kJ): the spin's energy from the body-frame angular velocity and the beam's principal moments. */
function energy(c: Case, beam: Rigid, z: number, v: ArrayLike<number>, w: ArrayLike<number>, q: ArrayLike<number>): number {
  // ω in the body frame: q⁻¹ ω q
  const [x, y, zq, s] = [-q[0], -q[1], -q[2], q[3]];
  const tx = 2 * (y * w[2] - zq * w[1]), ty = 2 * (zq * w[0] - x * w[2]), tz = 2 * (x * w[1] - y * w[0]);
  const wb = [w[0] + s * tx + (y * tz - zq * ty), w[1] + s * ty + (zq * tx - x * tz), w[2] + s * tz + (x * ty - y * tx)];
  const m = beam.moment;
  return 0.5 * M * (v[0] ** 2 + v[1] ** 2 + v[2] ** 2) + 0.5 * (m[0] * wb[0] ** 2 + m[1] * wb[1] ** 2 + m[2] * wb[2] ** 2) + M * c.g * z;
}

/** How far a rest has turned from where it started (rad): 2 atan2(|vec|, |w|) of start⁻¹·rest. */
function bendOf(a: ArrayLike<number>, b: ArrayLike<number>): number {
  const [ax, ay, az, aw] = [-a[0], -a[1], -a[2], a[3]];
  const x = aw * b[0] + ax * b[3] + ay * b[2] - az * b[1], y = aw * b[1] - ax * b[2] + ay * b[3] + az * b[0];
  const z = aw * b[2] + ax * b[1] - ay * b[0] + az * b[3], w = aw * b[3] - ax * b[0] - ay * b[1] - az * b[2];
  return 2 * Math.atan2(Math.hypot(x, y, z), Math.abs(w));
}

function runRef(c: Case): Row[] {
  const { ref, beam, joint } = build(c, true);
  const row = (): Row => ({
    bend: joint!.bend,
    e: energy(c, beam, beam.positionLin[2], beam.velocityLin, beam.velocityAng, beam.positionAng) + c.yieldTorque * joint!.bend,
  });
  const rows = [row()];
  for (let f = 0; f < c.frames; f++) {
    for (let s = 0; s < c.substeps; s++) ref.step();
    rows.push(row());
  }
  return rows;
}

async function runGpu(c: Case, device: GPUDevice): Promise<Row[]> {
  const { ref, beam } = build(c, false);
  const gpu = new GpuSolver3D(device, ref, { spatialSort: false, ...(BOUNDED ? { joints: { boundedYield: true } } : {}) });
  const [wall, b] = [gpu.gpuIndex(0), gpu.gpuIndex(1)];
  const [slot] = gpu.appendJoints([{ a: wall, b, rA: [c.wall / 2, 0, 0], rB: [-D, 0, 0], yieldTorque: c.yieldTorque }]);
  const read = async (): Promise<Row> => {
    const bodies = await gpu.readBodies();
    const j = (await gpu.readJoints()).subarray(slot * JOINT_FLOATS);
    const o = b * BODY_FLOATS;
    const bend = bendOf(j.subarray(J_REST_START, J_REST_START + 4), j.subarray(J_REST, J_REST + 4));
    const e = energy(c, beam, bodies[o + B_POS + 2], bodies.subarray(o + B_VEL, o + B_VEL + 3), bodies.subarray(o + B_ANGVEL, o + B_ANGVEL + 3), bodies.subarray(o + B_ROT, o + B_ROT + 4));
    return { bend, e: e + c.yieldTorque * bend };
  };
  const rows = [await read()];
  for (let f = 0; f < c.frames; f++) {
    for (let s = 0; s < c.substeps; s++) gpu.step();
    rows.push(await read());
  }
  gpu.destroy();
  return rows;
}

function report(label: string, c: Case, predicted: number, rows: Row[], every: number): void {
  const e0 = rows[0].e;
  // The rise up to the peak bend: past a half turn the bend (0 to π) no longer counts the work the yield took
  let peak = 0, at = 0, rise = 0;
  rows.forEach((r, f) => { if (r.bend > peak) { peak = r.bend; at = f; } });
  for (const r of rows.slice(0, at + 1)) rise = Math.max(rise, r.e - e0);
  const shown = rows.map((r, f) => (f % every === 0 ? `${f}:${r.bend.toFixed(2)}` : '')).filter(Boolean).join(' ');
  console.log(`${label} wall ${c.wall} t ${c.t} ${c.substeps} substeps: peak bend ${peak.toFixed(3)} rad (predicted ${predicted.toFixed(3)}, ${((peak / predicted - 1) * 100).toFixed(0)}%), ` +
    `E − E0 at most ${rise.toFixed(4)} ${J} up to the peak (frame ${at}), at the end ${(rows.at(-1)!.e - e0).toFixed(4)} ${J} (plastic work predicted ${(c.yieldTorque * predicted).toFixed(3)} ${J})`);
  console.log(`  frame:bend ${shown}`);
}

const device = which === 'ref' ? undefined : await (async () => {
  const { device, skip } = await import('../tests-gpu/device.ts');
  if (skip || !device) console.log(`GPU skipped: ${skip}`);
  return device ?? undefined;
})();

async function run(c: Case, predicted: number, every: number): Promise<void> {
  if (which !== 'gpu') report('reference', c, predicted, runRef(c), every);
  if (which !== 'ref' && device) report('GPU      ', c, predicted, await runGpu(c, device), every);
}

if (what !== 'hit') {
  const g = 9.81, yieldTorque = 0.8 * M * g * D;
  let lo = 0.5, hi = Math.PI / 2 + 1; // the largest root of sin θ = 0.8 θ
  for (let k = 0; k < 60; k++) { const m = (lo + hi) / 2; if (Math.sin(m) > 0.8 * m) lo = m; else hi = m; }
  console.log(`load: yield ${yieldTorque.toFixed(4)} ${KG ? 'N·m' : 'kN·m'} (0.8 M g D), gravity −${g}, 120 frames${ARM !== undefined ? `, torque arm ${ARM} m² (ARM)` : ''}${BOUNDED ? ', boundedYield' : ''}`);
  for (const wall of [1.2, 0.1]) await run({ wall, t: 0.5, substeps: 6, g, yieldTorque, omega: 0, frames: 120 }, lo, 6);
}
if (what !== 'load') {
  const yieldTorque = 0.5 * UNIT_SCALE, theta = 0.3;
  console.log(`hit: yield ${yieldTorque} ${KG ? 'N·m' : 'kN·m'}, no gravity, ½ I ω² = Y × ${theta} rad, 90 frames${ARM !== undefined ? `, torque arm ${ARM} m² (ARM)` : ''}${BOUNDED ? ', boundedYield' : ''}`);
  for (const substeps of [3, 6]) {
    for (const [t, wall] of [[0.06, 0.1], [0.06, 1.2], [0.5, 0.1], [0.5, 1.2]]) {
      await run({ wall, t, substeps, g: 0, yieldTorque, omega: Math.sqrt((2 * yieldTorque * theta) / momentAboutJoint(t)), frames: 90 }, theta, 10);
    }
  }
}
process.exit(0);
