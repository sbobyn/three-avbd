// STE-3767, the throws of stickByForce: is the compounds page as shipped throwing bodies, why the option throws, and
// what follows. Headless Dawn and the CPU reference on the M4 Max only: nothing here says anything about an M1 or a
// GTX 1080. Follows docs/FINDINGS.md 2026-12-06 "`stickByForce` as a default" (#386), which found the option alone
// throwing bodies as they land and measured an opt-in `stickSlipLimit`.
//
//   node --experimental-transform-types --no-warnings scripts/stick-throws.ts [compounds] [bridge] [bridge2]
//
// Parts, criteria and predictions, each written before its run (the commit that adds it precedes the run).
//
//   compounds  the public compounds page since #379 runs PAGE_OPTIONS (examples/compounds-scene.ts): stepStartArms and
//              stickByForce, both on. #386's 976 J sample against 76 J was stickByForce ALONE (its builder used
//              worldOptions and no stepStartArms; a fact of that script, not a measurement here). Here: the page's
//              World (worldOptions, the pour filled before the first step, as the page does) under four settings:
//              both off; stickByForce alone (#386's); the page (both on); the page with stickSlipLimit 0.003. Five
//              pours each: the page seeds its pour by its count, so the counts 1,990, 1,995, 2,000 (the page's
//              start), 2,005 and 2,010 are five different pours of about the same size. 2,400 steps (40 s, as
//              tests-gpu/compounds-page-options.gpu.test.ts), body records read every 5 steps.
//              Criteria, fixed here. Settled is from step 600 (that test's). THROWN: a compound whose linear speed
//              is over 3 m/s at any sample from step 600 (a 0.46 m free fall; #386 read the default's fastest body
//              over 300-900 at 1.44 m/s and the option's at 5.08). LOST: not finite, over 1 km from the origin, or
//              under y −50. Per run also: the largest kinetic-energy sample and the fastest body from step 600, the
//              largest angular speed from step 600 (the page test's bound is 15 rad/s), compounds over 1.5 m/s from
//              600, and compounds moving over 1 mm over the last 600 steps.
//              Predicted: both off: no compound thrown in any pour, largest sample under 200 J. stickByForce alone:
//              a compound thrown in at least 2 of 5 pours and a largest sample over 300 J in at least 2. The page
//              (both on): none thrown in at least 4 of 5 pours and the largest sample within 3× of both off's in at
//              least 4 (the 976 J event is one of #360's spin-ups, which stepStartArms removes; about 65%). The
//              page with the 3 mm limit: none thrown in any pour; moving count within 30% of the page's in at least
//              4 of 5. Nothing lost under any setting.
//
// Added 2026-12-06 while `compounds` ran, before `bridge` ran:
//   bridge     why the option throws, in the CPU reference: the Bridge (src/avbd3d/ref/scenes.ts; #386: 3 boxes off
//              the deck in 14 of 20 runs with the option, none by default, none at 50 iterations), run 0 (as built),
//              default and option, 1,200 steps.
//              The measure: friction's work. For every contact, every step, the tangential rows' work on the pair,
//              W = −(λ_1 ΔC_1 + λ_2 ΔC_2), where λ is the step's final force and ΔC the anchors' relative move
//              along the tangents over the step (world anchors at the step's end minus at its start, the poses
//              saved by this script). Coulomb friction only takes energy from relative sliding: W ≤ 0. W > 0 is a
//              contact pushing its bodies along the way they slide: a spring paying back, which friction cannot do.
//              Per contact-step also: whether its anchors were kept (the bit set at the step's start), the kept
//              offset |C0_t|, the tangential penalty, λ_n, |λ_t| / (μ|λ_n|) (1 is the cone clamp), and its age (steps
//              since its feature key appeared in its manifold).
//              Readouts per rule: the sum of positive W and of negative W over 0-300, 300-600, 600-1,200; the
//              positive W split by kept / fresh and by age under 30 / from 30; the ten contact-steps with the
//              largest W, in full. Each box's mechanical energy (kinetic + m g z) per step: the ten largest
//              one-step gains. For each box that ends under z 3 with the option: the last step it has a loaded
//              contact, the positive W it took part in over the 120 steps before, and its largest such contact-step.
//              The hypothesis to test: a contact that stuck by force during a landing keeps anchors from a moment
//              when the bodies were still moving; the offset is paid back as a spring push when the normal force
//              rises (the cone, μ|λ_n|, is what bounds it).
//              Predicted (about 55% that the hypothesis is the cause): the option's positive W over 0-1,200 is at
//              least 5× the default's; at least 80% of the option's positive W is on kept anchors with an offset
//              over 1 mm; at least 7 of its ten largest are on contacts under 30 steps old, and in at least 7 the
//              force is inside the cone (ratio under 0.99: the clamp is not what applies); each fallen box takes
//              part in a contact-step of at least 0.5 J of positive W in the 120 steps before it leaves (0.5 J is a
//              1 kg box at 1 m/s). If instead the positive W is small beside the boxes' energy gains (under a tenth
//              of the ten largest gains), the cause is elsewhere (the normal rows, or the planks' joints) and this
//              part says so.
//
// `bridge` outcome (2026-12-06): the hypothesis does not hold on the Bridge. Positive W over 0-1,200: the default
// 10.728 J, the option 9.817 J ("at least 5×": MISSED; it is less). 42% of the option's is on kept anchors with an
// offset over 1 mm (4.146 J; "at least 80%": MISSED). Its ten largest: 8 under 30 steps old and 9 inside the cone
// (both held), the largest 0.088 J. The fallen boxes (43, 44, 45: the top three of the five-high column at the boxes'
// −x end) take part in 0.001 J of positive W in the 120 steps before they leave at step 352 ("at least 0.5 J":
// MISSED), and their largest one-step energy gain there is 0.1-0.5 J. The boxes' largest gains (15 J, steps 71-74)
// are the landing's bounce under both rules. So the "instead" clause applies: friction's payback is under a tenth of
// those gains, nothing kicks the three boxes, and they leave 280 steps after the landing. It is not a throw.
//
// Added 2026-12-06 after `bridge` ran, before `bridge2` ran:
//   bridge2    what the column does. A block h tall on a base w on a slope θ with friction μ topples before it slides
//              when w / h < μ and tan θ > w / h. Here μ 0.5 (slides past 26.57°); the top three boxes as one block
//              have w / h = 1/3 (topple past 18.43°), the top four 1/4 (14.04°), all five 1/5 (11.31°). A contact
//              that creeps (the default's: fresh anchors every step) lets a tall column shear slowly instead.
//              Both rules, run 0, every 10 steps over 100-400, for the column (boxes 41-45, bottom to top) and the
//              plank carrying box 41 (its largest |λ_n| contact): the plank's slope along x; each box's tilt from
//              vertical; each box's x relative to the box below (and box 41's relative to the plank, along the
//              plank). And the plank's slope at steps 200, 300 and 350 at 50 iterations (`bridgeyard`'s refinement),
//              both rules.
//              Predicted (about 50%): with the option at 10 iterations the plank under the column slopes over 14°
//              somewhere in 200-350 and the upper boxes tilt as a block (a tilt over 10° before step 352, with under
//              10 mm of sliding between them before the tilt passes 5°): it topples, as a stuck column on that
//              slope should. By default the same plank slopes within 2° of the option's at step 200, and the column
//              shears instead: over 20 mm of sliding between some pair by step 350 with every tilt under 5°. At 50
//              iterations the plank slopes under 11.31° at all three steps under both rules (the deck sags less), so
//              no column should topple there. If so, the Bridge at 10 iterations is not the option throwing: it is
//              the option holding a column that the 10-iteration deck tips, where the default's creep lets it shear.

import { buildCompounds, PAGE_OPTIONS, pileLayout, worldOptions } from '../examples/compounds-scene.ts';
import { B_ANGVEL, B_MOMENT, B_ROT, B_SIZE, B_VEL, BODY_FLOATS } from '../src/avbd3d/gpu/layout.ts';
import { Manifold } from '../src/avbd3d/ref/manifold.ts';
import { rotate, transform, vec3 } from '../src/avbd3d/ref/math.ts';
import { sceneByName } from '../src/avbd3d/ref/scenes.ts';
import { Solver } from '../src/avbd3d/ref/solver.ts';
import { World } from '../src/lib/index.ts';
import { device, skip } from '../tests-gpu/device.ts';
import { execSync } from 'node:child_process';

const parts = process.argv.slice(2);
const want = (p: string) => parts.length === 0 || parts.includes(p);
const load = () => { try { return execSync('uptime').toString().trim().replace(/.*load averages?:?\s*/, 'load '); } catch { return 'load unavailable'; } };
const f = (x: number, d = 3) => (Number.isFinite(x) ? x.toFixed(d) : String(x));
const e = (x: number) => x.toExponential(2);

const gpuParts = ['compounds'];
if ((parts.length === 0 || parts.some((p) => gpuParts.includes(p))) && (skip || !device)) { console.log(`skipped: ${skip}`); process.exit(0); }
const gpu = device!;

/** A body record's kinetic energy (½ m v² + ½ ω·Iω in the principal frame), linear speed and angular speed. */
function record(b: Float32Array, i: number) {
  const o = i * BODY_FLOATS, m = b[o + B_SIZE + 3];
  const v = Math.hypot(b[o + B_VEL], b[o + B_VEL + 1], b[o + B_VEL + 2]);
  const q = b.subarray(o + B_ROT, o + B_ROT + 4), w = b.subarray(o + B_ANGVEL, o + B_ANGVEL + 3);
  // ω in the body frame: rotate by the conjugate
  const x = -q[0], y = -q[1], z = -q[2], s = q[3];
  const tx = 2 * (y * w[2] - z * w[1]), ty = 2 * (z * w[0] - x * w[2]), tz = 2 * (x * w[1] - y * w[0]);
  const l = [w[0] + s * tx + (y * tz - z * ty), w[1] + s * ty + (z * tx - x * tz), w[2] + s * tz + (x * ty - y * tx)];
  const ke = 0.5 * m * v * v + 0.5 * (b[o + B_MOMENT] * l[0] * l[0] + b[o + B_MOMENT + 1] * l[1] * l[1] + b[o + B_MOMENT + 2] * l[2] * l[2]);
  const finite = [b[o], b[o + 1], b[o + 2]].every(Number.isFinite);
  const gone = !finite || Math.hypot(b[o], b[o + 1], b[o + 2]) > 1000 || b[o + 1] < -50;
  return { m, v, spin: Math.hypot(w[0], w[1], w[2]), ke, gone };
}

// ---- compounds (stated in the header before its run) ---------------------------------------------------------------------

if (want('compounds')) {
  const STEPS = 2400, SETTLED = 600, EVERY = 5;
  type Setting = { name: string; opts: Record<string, unknown> };
  const settings: Setting[] = [
    { name: 'both off', opts: {} },
    { name: 'stickByForce alone', opts: { stickByForce: true } },
    { name: 'the page (stepStartArms, stickByForce)', opts: { ...PAGE_OPTIONS } },
    { name: 'the page with stickSlipLimit 3 mm', opts: { ...PAGE_OPTIONS, stickSlipLimit: 0.003 } },
  ];
  console.log(`compounds, M4 Max, headless Dawn; ${STEPS} steps, records every ${EVERY}; thrown: over 3 m/s at a sample from step ${SETTLED}`);
  for (const setting of settings) {
    const rows: string[] = [];
    const sum = { thrown: [] as number[], most: [] as number[], fastest: [] as number[], moving: [] as number[], lost: [] as number[], spin: [] as number[] };
    for (const count of [1990, 1995, 2000, 2005, 2010]) {
      const world = await World.create({ device: gpu, ...worldOptions(pileLayout(count)), ...setting.opts });
      const scene = buildCompounds(world, count);
      while (scene.remaining > 0) scene.fill(1000);
      let n = world.bodies.length;
      const thrown = new Set<number>(), quick = new Set<number>(), lost = new Set<number>();
      let most = 0, mostStep = 0, fastest = 0, fastStep = 0, fastBody = -1, spin = 0, from: Float32Array | null = null, end: Float32Array | null = null;
      for (let step = 1; step <= STEPS; step++) {
        world.step();
        if (step % EVERY !== 0) continue;
        const b = await world.solver.readBodies();
        n = Math.floor(b.length / BODY_FLOATS);
        let ke = 0;
        for (let i = 0; i < n; i++) {
          const r = record(b, i);
          if (!(r.m > 0)) continue;
          if (r.gone) { lost.add(i); continue; }
          if (Number.isFinite(r.ke)) ke += r.ke;
          if (step < SETTLED) continue;
          if (r.v > 3) thrown.add(i);
          if (r.v > 1.5) quick.add(i);
          if (r.v > fastest) { fastest = r.v; fastStep = step; fastBody = i; }
          spin = Math.max(spin, r.spin);
        }
        if (step >= SETTLED && ke > most) { most = ke; mostStep = step; }
        if (step === STEPS - 600) from = b.slice();
        if (step === STEPS) end = b;
      }
      let moving = 0;
      for (let i = 0; i < n; i++) {
        const o = i * BODY_FLOATS;
        if (!(end![o + B_SIZE + 3] > 0)) continue;
        if (!(Math.hypot(end![o] - from![o], end![o + 1] - from![o + 1], end![o + 2] - from![o + 2]) <= 1e-3)) moving++;
      }
      const err = world.error;
      world.destroy();
      rows.push(`  pour ${count}: thrown ${thrown.size}${thrown.size ? ` (${[...thrown].slice(0, 6).join(', ')})` : ''}; over 1.5 m/s ${quick.size}; fastest ${f(fastest)} m/s (step ${fastStep}, body ${fastBody}); largest KE sample ${e(most)} J (step ${mostStep}); largest spin ${f(spin, 2)} rad/s; lost ${lost.size}; moving over 1 mm over ${STEPS - 600}-${STEPS}: ${moving}${err ? `; ERROR ${err}` : ''}`);
      sum.thrown.push(thrown.size); sum.most.push(most); sum.fastest.push(fastest); sum.moving.push(moving); sum.lost.push(lost.size); sum.spin.push(spin);
    }
    console.log(`\n### compounds, ${setting.name} (${load()})`);
    console.log(rows.join('\n'));
    console.log(`  summary: pours with a thrown compound ${sum.thrown.filter((x) => x > 0).length} of 5 (${sum.thrown.join(', ')}); largest KE sample ${sum.most.map(e).join(', ')} J; fastest ${sum.fastest.map((x) => f(x, 2)).join(', ')} m/s; largest spin ${sum.spin.map((x) => f(x, 1)).join(', ')} rad/s; lost ${sum.lost.join(', ')}; moving ${sum.moving.join(', ')}`);
  }
}

// ---- friction's work in the reference (stated in the header before its run) ----------------------------------------------

type Row = { step: number; a: number; b: number; feature: number; kept: boolean; offset: number; pen: number; ln: number; ratio: number; age: number; w: number };

/** One reference run with every contact-step's tangential work on its pair, and every body's mechanical energy a step. */
function workRun(build: (s: Solver) => void, set: (s: Solver) => void, steps: number, g: number) {
  const s = new Solver();
  build(s);
  set(s);
  const index = new Map(s.bodies.map((b, i) => [b, i] as const));
  const rows: Row[] = [];
  const stuck = new Map<string, boolean>(), born = new Map<string, number>();
  const energy: number[][] = [], loaded: number[] = s.bodies.map(() => 0);
  const xA = vec3(), xB = vec3();
  const mech = () => s.bodies.map((b) => {
    if (!(b.mass > 0)) return 0;
    const q = b.positionAng, w = rotate(vec3(), [-q[0], -q[1], -q[2], q[3]], b.velocityAng);
    return 0.5 * b.mass * (b.velocityLin[0] ** 2 + b.velocityLin[1] ** 2 + b.velocityLin[2] ** 2) + 0.5 * (b.moment[0] * w[0] * w[0] + b.moment[1] * w[1] * w[1] + b.moment[2] * w[2] * w[2]) + b.mass * g * b.positionLin[2];
  });
  energy.push(mech());
  for (let step = 1; step <= steps; step++) {
    const start = s.bodies.map((b) => ({ p: [...b.positionLin], q: [...b.positionAng] }));
    s.step();
    const seen = new Set<string>();
    for (const m of s.forces) {
      if (!(m instanceof Manifold)) continue;
      const a = index.get(m.bodyA!)!, b = index.get(m.bodyB)!, n = m.basis;
      for (const c of m.contacts) {
        const key = `${a}:${b}:${c.feature}`;
        seen.add(key);
        if (!born.has(key)) born.set(key, step);
        const kept = stuck.get(key) === true;
        // The anchors' relative move over the step along the tangents
        const d = [0, 0, 0];
        for (const [sign, pose] of [[1, null], [-1, start]] as const) {
          transform(xA, pose ? pose[a].p : m.bodyA!.positionLin, pose ? pose[a].q : m.bodyA!.positionAng, c.rA);
          transform(xB, pose ? pose[b].p : m.bodyB.positionLin, pose ? pose[b].q : m.bodyB.positionAng, c.rB);
          for (let k = 0; k < 3; k++) d[k] += sign * (xA[k] - xB[k]);
        }
        const d1 = n[3] * d[0] + n[4] * d[1] + n[5] * d[2], d2 = n[6] * d[0] + n[7] * d[1] + n[8] * d[2];
        const lt = Math.hypot(c.lambda[1], c.lambda[2]), bound = m.friction * Math.abs(c.lambda[0]);
        if (c.lambda[0] < 0) { loaded[a] = step; loaded[b] = step; }
        rows.push({ step, a, b, feature: c.feature, kept, offset: Math.hypot(c.C0[1], c.C0[2]), pen: Math.max(c.penalty[1], c.penalty[2]), ln: c.lambda[0], ratio: bound > 0 ? lt / bound : NaN, age: step - born.get(key)!, w: -(c.lambda[1] * d1 + c.lambda[2] * d2) });
        stuck.set(key, c.stick);
      }
    }
    for (const key of [...stuck.keys()]) if (!seen.has(key)) { stuck.delete(key); born.delete(key); }
    energy.push(mech());
  }
  return { s, rows, energy, loaded };
}

if (want('bridge')) {
  const STEPS = 1200, G = 10;
  const scene = sceneByName('Bridge');
  const probe = new Solver();
  scene.build(probe);
  const name = (i: number) => (probe.bodies[i].mass > 0 ? (probe.bodies[i].size[1] > 2 ? `plank ${i}` : `box ${i}`) : (probe.bodies[i].size[1] > 2 && probe.bodies[i].size[0] < 2 ? `end plank ${i}` : `ground ${i}`));
  const show = (r: Row) => `step ${r.step}, ${name(r.a)} on ${name(r.b)}: W ${f(r.w, 4)} J; anchors ${r.kept ? 'kept' : 'fresh'}, offset ${f(r.offset * 1000, 2)} mm, age ${r.age}, λ_n ${f(r.ln, 2)}, |λ_t| / cone ${f(r.ratio, 3)}, tangential penalty ${e(r.pen)}`;
  console.log(`bridge, CPU reference, run 0, ${STEPS} steps, gravity ${-probe.gravity} (mechanical energy uses g ${G})`);
  const fallen: number[] = [];
  for (const on of [false, true]) {
    const { s, rows, energy, loaded } = workRun((x) => scene.build(x), (x) => { x.stickByForce = on; }, STEPS, G);
    const label = on ? 'stickByForce' : 'default';
    const sum = (rs: Row[]) => rs.reduce((t, r) => t + r.w, 0);
    const pos = rows.filter((r) => r.w > 0), neg = rows.filter((r) => r.w < 0);
    const win = (rs: Row[], lo: number, hi: number) => sum(rs.filter((r) => r.step > lo && r.step <= hi));
    console.log(`\n### bridge, ${label}: contact-steps ${rows.length}, kept ${rows.filter((r) => r.kept).length}`);
    console.log(`  positive W: ${f(sum(pos), 3)} J (0-300 ${f(win(pos, 0, 300), 3)}, 300-600 ${f(win(pos, 300, 600), 3)}, 600-1,200 ${f(win(pos, 600, 1200), 3)}); negative W: ${f(sum(neg), 3)} J (${f(win(neg, 0, 300), 3)}, ${f(win(neg, 300, 600), 3)}, ${f(win(neg, 600, 1200), 3)})`);
    console.log(`  positive W on kept anchors ${f(sum(pos.filter((r) => r.kept)), 3)} J (with an offset over 1 mm ${f(sum(pos.filter((r) => r.kept && r.offset > 1e-3)), 3)}), on fresh ${f(sum(pos.filter((r) => !r.kept)), 3)}; on contacts under 30 steps old ${f(sum(pos.filter((r) => r.age < 30)), 3)}, from 30 ${f(sum(pos.filter((r) => r.age >= 30)), 3)}; inside the cone (ratio under 0.99) ${f(sum(pos.filter((r) => r.ratio < 0.99)), 3)}`);
    const top = [...pos].sort((x, y) => y.w - x.w).slice(0, 10);
    console.log(`  the ten largest W:\n${top.map((r) => `    ${show(r)}`).join('\n')}`);
    const gains: { step: number; body: number; gain: number }[] = [];
    for (let k = 1; k < energy.length; k++) energy[k].forEach((x, i) => { if (s.bodies[i].mass > 0 && s.bodies[i].size[1] <= 2) gains.push({ step: k, body: i, gain: x - energy[k - 1][i] }); });
    gains.sort((x, y) => y.gain - x.gain);
    console.log(`  boxes' ten largest one-step gains of mechanical energy: ${gains.slice(0, 10).map((x) => `${name(x.body)} step ${x.step} ${f(x.gain, 3)} J`).join('; ')}`);
    const down = s.bodies.map((b, i) => (b.mass > 0 && b.positionLin[2] < 3 ? i : -1)).filter((i) => i >= 0);
    console.log(`  bodies under z 3 at ${STEPS}: ${down.length ? down.map(name).join(', ') : 'none'}`);
    if (on) fallen.push(...down);
    for (const i of on ? down : fallen) {
      // The last step it rests on the deck's bodies: a loaded contact with a plank or a box, not the ground
      let last = 0;
      for (const r of rows) if ((r.a === i || r.b === i) && r.ln < 0 && probe.bodies[r.a].mass > 0 && probe.bodies[r.b].mass > 0 && r.step > last) last = r.step;
      const mine = pos.filter((r) => (r.a === i || r.b === i) && r.step > last - 120 && r.step <= last);
      const most = [...mine].sort((x, y) => y.w - x.w)[0];
      const gain = gains.filter((x) => x.body === i && x.step > last - 120 && x.step <= last)[0];
      console.log(`  ${name(i)}${on ? '' : ' (fallen with the option)'}: last loaded contact with a plank or box at step ${last} (any body: ${loaded[i]}); positive W it took part in over the 120 steps before: ${f(sum(mine), 3)} J; its largest: ${most ? show(most) : 'none'}; its largest one-step energy gain there: ${gain ? `step ${gain.step} ${f(gain.gain, 3)} J` : 'none'}`);
    }
  }
}

// ---- the Bridge's column (stated in the header before its run) -----------------------------------------------------------

if (want('bridge2')) {
  const scene = sceneByName('Bridge');
  const COLUMN = [41, 42, 43, 44, 45];
  const deg = (x: number) => (x * 180) / Math.PI;
  const axis = (q: ArrayLike<number>, v: number[]) => rotate(vec3(), q, v);
  const under = (s: Solver, box: number) => {
    let best = -1, most = 0;
    for (const m of s.forces) {
      if (!(m instanceof Manifold)) continue;
      const a = s.bodies.indexOf(m.bodyA!), b = s.bodies.indexOf(m.bodyB);
      if (a !== box && b !== box) continue;
      const other = a === box ? b : a;
      if (!(s.bodies[other].size[1] > 2)) continue;
      const load = m.contacts.reduce((t, c) => t + Math.abs(Math.min(c.lambda[0], 0)), 0);
      if (load > most) { most = load; best = other; }
    }
    return best;
  };
  const slope = (s: Solver, plank: number) => { const x = axis(s.bodies[plank].positionAng, [1, 0, 0]); return deg(Math.atan2(x[2], Math.abs(x[0]))); };
  for (const iterations of [10, 50]) for (const on of [false, true]) {
    const s = new Solver();
    scene.build(s);
    s.stickByForce = on;
    s.iterations = iterations;
    console.log(`\n### bridge2, ${on ? 'stickByForce' : 'default'}, ${iterations} iterations`);
    const rel0: number[] = [];
    for (let step = 1; step <= 400; step++) {
      s.step();
      const at = iterations === 10 ? step >= 100 && step % 10 === 0 : step === 200 || step === 300 || step === 350;
      if (!at) continue;
      const plank = under(s, COLUMN[0]);
      const tilts = COLUMN.map((i) => deg(Math.acos(Math.min(1, Math.abs(axis(s.bodies[i].positionAng, [0, 0, 1])[2])))));
      // Each box's centre relative to the one below, along x; box 41's relative to its plank along the plank
      const rel = COLUMN.map((i, k) => {
        if (k > 0) return s.bodies[i].positionLin[0] - s.bodies[COLUMN[k - 1]].positionLin[0];
        if (plank < 0) return NaN;
        const x = axis(s.bodies[plank].positionAng, [1, 0, 0]), d = [0, 1, 2].map((j) => s.bodies[i].positionLin[j] - s.bodies[plank].positionLin[j]);
        return d[0] * x[0] + d[1] * x[1] + d[2] * x[2];
      });
      if (!rel0.length) rel0.push(...rel);
      console.log(`  step ${step}: ${plank < 0 ? 'box 41 on no plank' : `box 41 on plank ${plank}, slope ${f(slope(s, plank), 2)}°`}; tilts 41-45 ${tilts.map((t) => f(t, 2)).join(', ')}°; x from the body below, change since the first row, mm: ${rel.map((r, k) => f((r - rel0[k]) * 1000, 1)).join(', ')}; heights ${COLUMN.map((i) => f(s.bodies[i].positionLin[2], 2)).join(', ')}`);
    }
  }
}

process.exit(0);
