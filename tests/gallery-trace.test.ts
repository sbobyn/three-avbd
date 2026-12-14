import assert from 'node:assert/strict';
import { test } from 'node:test';
import { CASES, SETTLE } from '../examples/paper-cases-scene.ts';
import { dropMm } from '../src/gallery/trace.ts';

test('recorded gallery trace matches both Figure 2 runs at each scrub position', () => {
  const figure = CASES.find(c => c.id === 'fig2')!;
  for (const method of ['avbd', 'vbd'] as const) {
    const simulation = figure.build(method === 'vbd');
    const middle = simulation.solver.bodies[1];
    const start = middle.positionLin[2];
    assert.equal(simulation.solver.dt, 1 / 60);
    assert.equal(simulation.solver.iterations, 5);
    const recorded = [0];
    for (let step = 1; step <= SETTLE; step++) {
      simulation.step();
      if (step % 10 === 0) recorded.push(Math.round(1000 * (start - middle.positionLin[2])));
    }
    assert.deepEqual(dropMm[method], recorded);
  }
});
