// The hair gallery page's simulation (examples/hair.html; STE-3657), headless, as the page builds and steps it
// (examples/hair-arms.ts, examples/hair-scene.ts), through 10 s of the scripted motion: the bust dragged left and right,
// let go, shaken and nodded, then still (hair-scene.ts SCRIPT).
// - Strand kernel, every style at the page's default 2,000 guides: every vertex finite, the roots back where the head
//   carries them, and the tips' return to their rest at 2 s. Bound for short and shoulder: RMS under 25 mm (measured
//   9.5 and 9.9 mm on 2026-12-11 before the bound was written, M4 Max; friction on the head and shoulders keeps some hair
//   where the shake left it). The long style's return is printed only: a few strands that hang exactly over the
//   shoulders' ridge are still creeping a few mm/s at 20 s, which bounds nothing about the shake.
// - Strand kernel with full wind: finite, and the tips carried downwind.
// - Library rods (arm A) at 500 guides: finite and no World error through the same motion (return printed only: at one
//   1/120 s step of 10 iterations the rods hold their shape and do not return, docs/RODS_DESIGN.md §8.12).

import assert from 'node:assert/strict';
import { buildHairRun, type HairRun } from '../examples/hair-arms.ts';
import { BustMotion, gravityWith, groom, REST_POSE, SCRIPT, scriptedPose, type Style, STYLES, tipDrift, windAt } from '../examples/hair-scene.ts';
import { gpuTest } from './device.ts';
import { pivotAt, PIVOT } from '../examples/hair-scene.ts';
import { rotate } from '../examples/hair-eval-scene.ts';

/** Run the scripted motion (wind strength `wind`); the positions at the rest mark and at the end. */
async function script(run: HairRun, wind = 0): Promise<{ rest: Float32Array; end: Float32Array }> {
  const motion = new BustMotion();
  let rest: Float32Array | null = null;
  for (let n = 1; n <= SCRIPT.steps; n++) {
    run.step(scriptedPose(motion, n), gravityWith(windAt(n / 120, wind)));
    if (n % 120 === 0) await run.queue.onSubmittedWorkDone();
    if (n === SCRIPT.rest) rest = (await run.read()).x.slice();
  }
  const end = (await run.read()).x.slice();
  assert.equal(run.error, null);
  return { rest: rest!, end };
}
const allFinite = (x: Float32Array) => x.every(Number.isFinite);
/** Largest distance of any root from its groomed place (the bust is back at rest at the end). */
function rootError(run: HairRun, x: Float32Array): number {
  const groomed = groom(run.style, run.guides).positions;
  let worst = 0;
  for (let c = 0; c < run.guides; c++) { const o = 3 * c * run.verts; worst = Math.max(worst, Math.hypot(x[o] - groomed[o], x[o + 1] - groomed[o + 1], x[o + 2] - groomed[o + 2])); }
  return worst;
}

gpuTest('hair page: the strand kernel runs 10 s of drag, shake and nod finite and the hair returns, every style', async (device) => {
  for (const style of ['short', 'swept', 'shoulder', 'long'] as Style[]) {
    const run = await buildHairRun(device, { method: 'S', style, guides: 2000 });
    try {
      const { rest, end } = await script(run);
      assert.ok(allFinite(end), `${style}: finite`);
      const roots = rootError(run, end);
      assert.ok(roots < 1e-4, `${style}: roots ${roots} m from the scalp`);
      const d = tipDrift(rest, end, STYLES[style].verts);
      console.log(`hair page S ${style}: tips' return at 10 s against 2 s: RMS ${(d.rms * 1000).toFixed(1)} mm, largest ${(d.max * 1000).toFixed(1)} mm`);
      if (style === 'swept') assert.ok(d.max < .05, 'swept locks return within 5 cm');
      if (style !== 'long') assert.ok(d.rms < 0.025, `${style}: RMS ${d.rms} m`);
    } finally {
      run.destroy();
    }
  }
});

gpuTest('hair page: full wind keeps the strand kernel finite and carries the tips downwind', async (device) => {
  const run = await buildHairRun(device, { method: 'S', style: 'long', guides: 1000 });
  try {
    for (let n = 1; n <= 240; n++) run.step(REST_POSE, gravityWith([0, 0, 0]));
    const still = (await run.read()).x.slice();
    const { end } = await script(run, 1);
    assert.ok(allFinite(end));
    // The wind blows towards +x (WIND.direction): the tips' mean x moves that way
    let shift = 0;
    const v = run.verts;
    for (let c = 0; c < run.guides; c++) { const o = 3 * (c * v + v - 1); shift += end[o] - still[o]; }
    shift /= run.guides;
    console.log(`hair page S long, full wind: tips' mean x moved ${(shift * 1000).toFixed(1)} mm downwind`);
    assert.ok(shift > 0.01, `downwind ${shift} m`);
  } finally {
    run.destroy();
  }
});

gpuTest('hair page: the library rods (arm A) run the same 10 s finite', async (device) => {
  for (const style of ['shoulder', 'swept'] as const) {
    const run = await buildHairRun(device, { method: 'A', style, guides: 500 });
    try {
      const { rest, end } = await script(run);
      assert.ok(allFinite(end));
      const d = tipDrift(rest, end, run.verts);
      console.log(`hair page A ${style} (500 guides): tips' return at 10 s against 2 s: RMS ${(d.rms * 1000).toFixed(1)} mm, largest ${(d.max * 1000).toFixed(1)} mm`);
    } finally {
      run.destroy();
    }
  }
});

gpuTest('hair page: both tied cuts stay pinned during a turn and the free tips respond', async device => {
  for (const method of ['S','A'] as const) for (const style of ['ponytail','low'] as const) {
    const run = await buildHairRun(device,{method,style,guides:500});
    try {
      const motion = new BustMotion();
      motion.play('shake');
      let pose = REST_POSE;
      for (let n=0;n<54;n++) {
        pose=motion.advance(1/120);
        run.step(pose,gravityWith([3,0,0]));
      }
      const {x} = await run.read();
      assert.ok(allFinite(x));
      const pivot = pivotAt(pose);
      let max = 0, swing = 0;
      for (let c=0;c<run.guides;c++) {
        const i=3*c*run.verts;
        const delta=rotate(pose.rotation,[run.rest[i],run.rest[i+1]-PIVOT[1],run.rest[i+2]]);
        max=Math.max(max, Math.hypot(...delta.map((d,k)=>x[i+k]-pivot[k]-d)));
        const tip=i+3*(run.verts-1);
        swing+=Math.abs(x[tip]-run.rest[tip]);
      }
      console.log(method,style,'root error (m)',max,'mean tip travel x (m)',swing/run.guides);
      assert.ok(max<1e-4);
      assert.ok(swing/run.guides>.001);
      assert.equal(run.error,null);
    } finally { run.destroy(); }
  }
});
