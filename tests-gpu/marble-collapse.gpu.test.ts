// The marble collapse page's scene (examples/marble-collapse-scene.ts) through the public World API, headless on Dawn
// (STE-3785): the block cut into 1,000 Voronoi hulls (1,040 at its grid), loose, glued and as bricks, a ball thrown at
// it as the page's button throws one. This runs the page's World setup (worldOptions, buildMarble, fire)
// and nothing it draws beyond pieceFaces' arrays. M4 Max only.
//
// Bounds, stated and committed 2026-12-11 before this test first ran (from scripts/marble-collapse-page.ts runs of the
// same scene: loose at rest moved at most 0.18 m with one piece past 0.5 m, glued 0.013 m). A missed bound is recorded
// here with its date, never moved. 2026-12-31: bricks reached 0.338 m/s at the default 10 mm margin.
// The scene now requests 1 mm for all three modes. Same time step, iterations and bounds here (STE-4405).
//   1. At rest (2 s, no ball), loose: no piece faster than 0.1 m/s at the end, at most 1% moved more than 0.5 m.
//      Glued: none moved more than 0.05 m. Bricks: no piece faster than 0.1 m/s.
//   2. After one ball (3 s more): in every mode no piece is lost (non-finite, or its centre under the floor's top);
//      loose and bricks have at least 10% of the pieces moved more than 0.25 m; glued has at least one joint broken.
//   3. pieceFaces draws the block's own faces at its surface area (within 1%: cells simplified to 32 corners are a
//      little smaller) and the cut faces inside it, for hulls and bricks alike.
// Recorded, not bounded: the counts, steps held while storage grew.

import assert from 'node:assert/strict';
import { BLOCK, buildMarble, cutBlock, MODES, pieceFaces, worldOptions } from '../examples/marble-collapse-scene.ts';
import { World } from '../src/lib/index.ts';
import { gpuTest } from './device.ts';

const COUNT = 1000;
const surface = 2 * (BLOCK[0] * BLOCK[1] + BLOCK[1] * BLOCK[2] + BLOCK[0] * BLOCK[2]);

gpuTest('marble collapse page: 1,000 pieces stand at rest in each break-up and fall to a ball', async (device) => {
  const cut = cutBlock(COUNT);
  for (const mode of MODES) {
    const world = await World.create({ device, ...worldOptions(COUNT) });
    try {
      const scene = buildMarble(world, mode, COUNT, cut);
      const faces = pieceFaces(scene.pieces);
      console.log(`marble page, ${mode}: ${scene.pieces.length} pieces, ${scene.joints.length} joints, ${faces.cut.length / 3} triangles, block faces ${faces.area.outer.toFixed(3)} m² of ${surface}, cut faces ${faces.area.cut.toFixed(2)} m²`);
      assert.ok(Math.abs(faces.area.outer - surface) < 0.01 * surface, `3: ${mode}: block faces ${faces.area.outer} m²`);
      assert.ok(faces.area.cut > surface, `3: ${mode}: cut faces ${faces.area.cut} m²`);
      const start = scene.pieces.map(b => b.position);
      const moved = () => scene.pieces.map((b, i) => Math.hypot(...b.position.map((p, a) => p - start[i][a])));
      for (let s = 1; s <= 120; s++) {
        world.step();
        if (s % 10 === 0) await device.queue.onSubmittedWorkDone();
      }
      await world.read();
      const rest = moved();
      const fastest = Math.max(...scene.pieces.map(b => Math.hypot(...b.velocity)));
      const far = rest.filter(d => d > 0.5).length;
      console.log(`marble page, ${mode} at rest 2 s: farthest ${Math.max(...rest).toFixed(3)} m, ${far} past 0.5 m, fastest ${fastest.toFixed(3)} m/s`);
      if (mode === 'loose') {
        assert.ok(fastest < 0.1, `1: loose: fastest ${fastest} m/s`);
        assert.ok(far <= 0.01 * scene.pieces.length, `1: loose: ${far} moved past 0.5 m`);
      } else if (mode === 'glued') assert.ok(Math.max(...rest) < 0.05, `1: glued: moved ${Math.max(...rest)} m`);
      else assert.ok(fastest < 0.1, `1: bricks: fastest ${fastest} m/s`);

      const to: [number, number, number] = [0, BLOCK[1] / 3, BLOCK[2] / 2];
      scene.fire([0, to[1] + 1, to[2] + 10], to);
      for (let s = 1; s <= 180; s++) {
        world.step();
        if (s % 10 === 0) await device.queue.onSubmittedWorkDone();
      }
      await world.read();
      if (world.error) throw world.error;
      const lost = scene.pieces.filter(b => !b.position.every(Number.isFinite) || !b.rotation.every(Number.isFinite) || b.position[1] < 0).length;
      const after = moved().filter(d => d > 0.25).length;
      const broken = scene.joints.filter(j => j.broken).length;
      const held = (await world.readContactStorage()).heldSteps;
      console.log(`marble page, ${mode} 3 s after a ball: ${after} moved past 0.25 m, ${lost} lost, ${broken} joints broken, steps held ${held}`);
      assert.equal(lost, 0, `2: ${mode}: ${lost} lost`);
      if (mode === 'glued') assert.ok(broken > 0, '2: glued: no joint broke');
      else assert.ok(after >= 0.1 * scene.pieces.length, `2: ${mode}: ${after} moved`);
    } finally {
      world.destroy();
    }
  }
});
