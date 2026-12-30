// The paper-cases page's numbers (examples/paper-cases-scene.ts, D1-8 of
// docs/DEFORMABLES_DESIGN.md): each case run through the page's own case module for 20 s with
// `vbd` off and on, and the readings the page shows checked against the analytic values or the
// 100-iteration reference, with the tolerances of tests/avbd3d-particles.test.ts (the same scenes,
// built there independently). Measured values are in the comments.

import assert from 'node:assert/strict';
import { test } from 'node:test';
import { caseSettings, compareCase, CASES, type CaseId, type CaseRun, SETTLE } from '../examples/paper-cases-scene.ts';

function settled(id: CaseId, vbd: boolean): CaseRun {
  const run = CASES.find((c) => c.id === id)!.build(vbd);
  for (let k = 0; k < SETTLE; k++) run.step();
  assert.equal(run.steps, SETTLE);
  for (const r of run.readings()) assert.ok(Number.isFinite(r.value), `${id}: ${r.label} is finite`);
  return run;
}

test('paper cases: the page lists the three cases at the paper iteration counts', () => {
  assert.deepEqual(CASES.map((c) => [c.id, c.iterations]), [['fig2', 5], ['fig4', 5], ['chain', 10]]);
  for (const c of CASES) for (const vbd of [false, true]) {
    const run = c.build(vbd);
    assert.equal(run.solver.vbd, vbd);
    assert.equal(run.solver.iterations, c.iterations);
    // The Fig. 4 reference is always AVBD at 100 iterations, whatever the switch
    if (run.reference) assert.ok(!run.reference.vbd && run.reference.iterations === 100);
  }
});

test('paper cases, Fig. 2: the page shows AVBD at equilibrium and VBD sagging', () => {
  // Measured: AVBD soft 0.20006, stiff 4.69e-4; VBD soft 5.735 (tests/avbd3d-particles.test.ts)
  const [soft, stiff] = settled('fig2', false).readings();
  const [vbdSoft] = settled('fig2', true).readings();
  assert.equal(soft.against, 0.2);
  assert.equal(stiff.against, 1e-5);
  assert.ok(soft.error! < 0.002, `AVBD soft extension ${soft.value}, analytic 0.2`);
  assert.ok(stiff.error! < 1e-3, `AVBD stiff extension ${stiff.value}, analytic 1e-5`);
  assert.ok(vbdSoft.error! > 2, `VBD soft extension ${vbdSoft.value}`);
  assert.ok(vbdSoft.error! > 1000 * soft.error!, 'VBD error is far larger than AVBD error');
});

test('paper cases, Fig. 4: the page shows AVBD close to the 100-iteration reference and VBD not', () => {
  // Measured: AVBD 5 iterations 2.06e-2, VBD 0.732, of a 1.52 m sag (tests/avbd3d-particles.test.ts)
  const [avbd, sag] = settled('fig4', false).readings();
  const [vbd] = settled('fig4', true).readings();
  assert.ok(avbd.value < 0.04, `AVBD largest height error ${avbd.value}`);
  assert.ok(vbd.value > 0.4, `VBD largest height error ${vbd.value}`);
  assert.ok(Math.abs(sag.value - 1.52) < 0.01, `the reference chain sags ${sag.value} m`);
});

test('paper cases, hanging particle chain: AVBD and VBD both settle at the analytic extensions', () => {
  // Measured (means over the last second): largest relative error AVBD 6.5e-6, VBD 8.0e-8. With
  // these parameters (finite elements only, a stiffness ratio of 10) plain VBD reaches the same
  // equilibrium, and the page says so
  for (const vbd of [false, true]) {
    const run = settled('chain', vbd);
    const readings = run.readings();
    assert.equal(readings.length, 6);
    readings.forEach((r, i) => assert.equal(r.against, (10 * (6 - i)) / (i % 2 ? 1e4 : 1e3)));
    assert.ok(run.headline() < 1e-4, `${vbd ? 'VBD' : 'AVBD'} largest relative error ${run.headline()}`);
  }
});

test('paper cases: before a second has passed the readings average what there is, and links follow the elements', () => {
  const run = CASES[0].build(false);
  // At the start: unstretched, so both extensions 0
  assert.deepEqual(run.readings().map((r) => r.value), [0, 0]);
  run.step();
  const links = run.links();
  assert.deepEqual(links.map((l) => l.stiff), [false, true]);
  // The soft link runs from the fixed block's bottom face down to the middle block's top face
  assert.deepEqual(links[0].a, [0, 0, 9.5]);
  assert.ok(links[0].b[2] < 9.5);
});

test('paired export freezes both CPU readings at the same endpoint and preserves error units', () => {
  for (const info of CASES) {
    const pair = compareCase(info.id);
    assert.throws(() => pair.report(), /incomplete/);
    for (let i = 0; i <= SETTLE; i++) pair.advance();
    const r = JSON.parse(JSON.stringify(pair.report()));
    assert.equal(r.errorUnit, info.id === 'chain' ? 'relative' : 'm');
    assert.equal(r.steps, 1200);
    assert.equal(r.history.length, 201);
    assert.deepEqual(r.history.at(-1), { step: 1200, avbd: r.avbd.maxError, vbd: r.vbd.maxError });
    assert.equal(r.iterations, info.iterations);
    assert.equal(r.meanWindowSteps, 60);
    assert.deepEqual(r.avbd.readings, settled(info.id, false).readings());
    assert.deepEqual(r.vbd.readings, settled(info.id, true).readings());
  }
});

test('shared experiment parameters apply to both solvers and leave the reference fixed', () => {
  const { info, mode, iterations } = caseSettings('?case=fig4&iterations=10&mode=both');
  assert.equal(mode, 'both');
  assert.equal(info.id, 'fig4');
  const pair = compareCase(info.id, iterations);
  for (const run of [pair.avbd, pair.vbd]) {
    assert.equal(run.solver.iterations, 10);
    assert.equal(run.reference!.iterations, 100);
  }
  for (let n = 1; n <= 12; ++n) {
    pair.advance();
    assert.equal(pair.avbd.steps, n);
    assert.equal(pair.vbd.steps, n);
    if (n % 6 === 0) assert.deepEqual(pair.history.at(-1), { step: n, avbd: pair.avbd.headline(), vbd: pair.vbd.headline() });
  }
  assert.deepEqual(pair.history.map(h => h.step), [0, 6, 12]);
  assert.deepEqual(caseSettings('?case=chain&iterations=0&mode=no'), { info: CASES[2], mode: 'avbd', iterations: 10 });
  assert.equal(caseSettings('?case=bad').info, CASES[0]);
  assert.throws(() => compareCase('chain', 1e6), RangeError);
});
