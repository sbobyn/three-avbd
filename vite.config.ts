import { readFileSync } from 'node:fs';
import { fileURLToPath } from 'node:url';
import { defineConfig } from 'vite';
import { gitProvenance } from './scripts/git-provenance.ts';
import { sourceEntries } from './scripts/source-entries.ts';

export default defineConfig({
  define: {
    // Source archives have no Git metadata: the report records unknown provenance instead of failing
    __COMPARISON_BUILD__: JSON.stringify(gitProvenance(fileURLToPath(new URL('.', import.meta.url)))),
  },
  resolve: {
    // The library examples import the package by name, as an installed project does; here that is src/lib
    alias: [...sourceEntries()].map(([specifier, path]) => ({ find: new RegExp(`^${specifier}$`), replacement: path })),
  },
  plugins: [
    {
      // The bundles drop licence comments; ship the licence and notices alongside them instead
      name: 'licences',
      generateBundle() {
        for (const fileName of ['LICENSE', 'THIRD_PARTY_NOTICES.md']) this.emitFile({ type: 'asset', fileName, source: readFileSync(fileName, 'utf8') });
      },
    },
  ],
  build: {
    target: 'es2022',
    outDir: 'dist',
    rollupOptions: {
      input: {
        main: 'index.html',
        sdf: 'sdf.html',
        sdfGears: 'sdf-gears.html',
        sdfReleased: 'sdf-released.html',
        demo2d: '2d.html',
        bench: 'bench.html',
        bench3d: 'bench3d.html',
        comparison: 'compare.html',
        comparisonFrame: 'compare-frame.html',
        comparisonSide: 'compare-side.html',
        results: 'results.html',
        examples: 'examples/index.html',
        exampleRapierDemos: 'examples/rapier-demos.html',
        exampleCar: 'examples/car.html',
        exampleAnySize: 'examples/any-size.html',
        exampleForcePlate: 'examples/force-plate.html',
        exampleConvexCcd: 'examples/convex-ccd.html',
        exampleRotationalCcd: 'examples/rotational-ccd.html',
        exampleSweets: 'examples/sweets.html',
        exampleBasic: 'examples/basic.html',
        interlockingRapier: 'examples/interlocking-rapier.html',
        interlockingAvbd: 'examples/interlocking-avbd.html',
        exampleBodyLifecycle: 'examples/body-lifecycle.html',
        exampleBodyPool: 'examples/body-pool.html',
        examplePosePlayback: 'examples/pose-playback.html',
        exampleSceneFile: 'examples/scene-file.html',
        exampleSdfGear: 'examples/sdf-gear.html',
        exampleSdfHollow: 'examples/sdf-hollow.html',
        exampleSdfFromMesh: 'examples/sdf-from-mesh.html',
        exampleParticleSheet: 'examples/particle-sheet.html',
        exampleFlagPole: 'examples/flag-pole.html',
        examplePaperCases: 'examples/paper-cases.html',
        exampleShowcaseScale: 'examples/showcase-scale.html',
        exampleShowcaseMassRatio: 'examples/showcase-mass-ratio.html',
        exampleCapeCrowd: 'examples/cape-crowd.html',
        exampleRagdollPile: 'examples/ragdoll-pile.html',
        exampleTerrain: 'examples/terrain.html',
        exampleCompounds: 'examples/compounds.html',
        exampleKinematicMeshes: 'examples/kinematic-meshes.html',
        exampleCookedProps: 'examples/cooked-props.html',
        characterEditor: 'examples/character-editor.html',
        examplePhysicsLab: 'examples/physics-lab.html',
        exampleFlagField: 'examples/flag-field.html',
        exampleRopeField: 'examples/rope-field.html',
        exampleRope: 'examples/rope.html',
        exampleTablecloth: 'examples/tablecloth.html',
        exampleClothPile: 'examples/cloth-pile.html',
        exampleRagdollCloth: 'examples/ragdoll-cloth.html',
        exampleGarmentCrowd: 'examples/garment-crowd.html',
        exampleJellyPour: 'examples/jelly-pour.html',
        exampleNedoSheets: 'examples/nedo-sheets.html',
        exampleNedoBeams: 'examples/nedo-beams.html',
        exampleNedoSquishy: 'examples/nedo-squishy.html',
        exampleNedoTwist: 'examples/nedo-twist.html',
        exampleNedoWebSim: 'examples/nedo-web-sim.html',
        exampleSelfContact: 'examples/self-contact.html',
        exampleMarbleCollapse: 'examples/marble-collapse.html',
        exampleFashionRunway: 'examples/fashion-runway.html',
        exampleHair: 'examples/hair.html',
      },
    },
  },
});
