# three-avbd

Interactive physics for Three.js. Break a wall, hang a load from a rope or find out how much a spring stretches when the solver has only five iterations.

[**Play the demos**](https://three-avbd.vercel.app/examples/) · [Bring a GLB](https://three-avbd.vercel.app/examples/physics-lab.html?mode=mesh) · [Compare AVBD and VBD](https://three-avbd.vercel.app/examples/paper-cases.html?mode=both)

[![Marble fractured into pieces after impact. Open Marble collapse.](https://raw.githubusercontent.com/sbobyn/three-avbd/main/public/captures/marble-collapse.webp)](https://three-avbd.vercel.app/examples/marble-collapse.html)

**0.5.0-rc.1 is available from source.** The registry releases don't include these workflows. Most demos need hardware WebGPU. The gallery itself needs no GPU, and the spring comparison runs its physics on the CPU.

## Play, then change one thing

| Open | Try | Code |
|---|---|---|
| [Marble collapse](https://three-avbd.vercel.app/examples/marble-collapse.html) | Hit the block. Reset, switch to glued pieces and aim at the same spot. | [Breakable joints](https://github.com/sbobyn/three-avbd/blob/main/examples/marble-collapse-scene.ts) |
| [Rope and crate](https://three-avbd.vercel.app/examples/rope.html) | Flick the crate over the bar. Switch to Pulley and pull the red end. | [Rope constraints](https://github.com/sbobyn/three-avbd/blob/main/examples/rope-scene.ts) |
| [Hair in motion](https://three-avbd.vercel.app/examples/hair.html) | Choose a cut and comb the strands. | [Groom workflow](https://github.com/sbobyn/three-avbd/blob/main/docs/HAIR_AUTHORING.md) |
| [Robot pickup](https://three-avbd.vercel.app/examples/physics-lab.html?mode=arm-cloth) | Compare gripping a prepared edge with closing the jaws without friction. | [How the grip works](https://github.com/sbobyn/three-avbd/blob/main/docs/ROBOTICS.md) |

### Run locally

Use Node 22.18+ and pnpm 10.18.0. Development checks use Node 25.2.1 and Three 0.187.0.

```sh
git clone https://github.com/sbobyn/three-avbd.git
cd three-avbd
pnpm install --frozen-lockfile
pnpm dev
```

Open [the local gallery](http://127.0.0.1:5317/examples/). No account or API key is required. Use Ctrl-C to stop the server.

**Try one prompt** in a coding assistant with this checkout open. The existing demo supplies the geometry, physics and controls.

> In examples/marble-collapse.ts, add a double-shot button. Reuse the existing throw action twice, 300 ms apart. Cancel the second shot on reset. Keep the solver unchanged.

Check the result in [your local demo](http://127.0.0.1:5317/examples/marble-collapse.html). One click should launch two balls. Reset between shots and make sure no second ball appears. This is a suggested edit. Time and token use depend on the assistant.

## Build a game scene

**No model handy?** [Play the recorded cargo impact](https://three-avbd.vercel.app/examples/?path=build), then [open the same sample in the lab](https://three-avbd.vercel.app/examples/physics-lab.html?mode=mesh&sample=cargo). Drop the ball down the ramp. Change the crate density from 1 to 4 and repeat. Use the grid to compare travel, outline the collision shapes and save the settings for another run.

[Try your mesh](https://three-avbd.vercel.app/examples/physics-lab.html?mode=mesh) with an uncompressed GLB up to 16 MiB. Choose a box for a crate, static geometry for the floor, or cloth for a sheet. The lab scales the assembly to a 1.5 m diagonal and treats parts independently. It skips skins, animation and textures. Use the [character editor](https://three-avbd.vercel.app/examples/character-editor.html) for weighted attachments.

For an existing game, [build and install the candidate locally](https://github.com/sbobyn/three-avbd/blob/main/docs/SETUP.md#fresh-threejs-consumer). Start with the [complete World example](https://github.com/sbobyn/three-avbd/blob/main/examples/basic.ts). With a World and a Three.js mesh already placed in the scene, use metres and attach a collider once.

```ts
import { addPhysicsMesh } from 'three-avbd/cook'

const prop = addPhysicsMesh(world, crate, {
  level: 'box', density: 650, friction: 0.45, damping: { angular: 0.2 },
})
if (!prop) throw new Error('World is full')
```

After stepping, use `await world.read()` then `prop.sync()` to update the original mesh. For many bodies, use [GPU-backed drawing](https://github.com/sbobyn/three-avbd/blob/main/examples/basic.ts) to avoid a CPU round trip. [Cook repeated props offline](https://github.com/sbobyn/three-avbd/blob/main/docs/USER_GUIDE.md#physics-for-a-loaded-mesh) and reuse the sidecar. Call `world.destroy()` when leaving the scene.

**Tune by replaying one action.** In Rope and crate, keep 120 segments and change only the crate-to-rope mass ratio from 10 to 100 to 1,000. Watch the stretch. Keep the mass fixed and compare 60 against 240 segments. Check step cost and `world.droppedTime` in your own loop before increasing the simulation budget. [Timing, units and settings](https://github.com/sbobyn/three-avbd/blob/main/docs/USER_GUIDE.md#physics-concepts-and-configuration)

## Reproduce an experiment

[Browse the 47 research references by demo](https://github.com/sbobyn/three-avbd/blob/main/docs/RESEARCH_DEMOS.md) · [Open the research gallery](https://three-avbd.vercel.app/examples/?path=study)

[Augmented Vertex Block Descent](https://graphics.cs.utah.edu/research/projects/avbd/) is the rigid-body solver. The independent strand kernel uses [Stable Cosserat Rods](https://graphics.cs.utah.edu/research/projects/stable-cosserat-rods/).

In [Paper cases](https://three-avbd.vercel.app/examples/paper-cases.html?mode=both), pause and step both simulations together. Change the iteration count and share the URL to repeat the setup. Choose **Run both to 20 s** for a fresh accelerated run, then **Export JSON** for the readings and error history. Both CPU solvers run 1,200 steps at 60 Hz and report means over the final second. The GPU World has no plain VBD switch.

| Case | Iterations | AVBD error | VBD error |
|---|---:|---:|---:|
| Fig. 2, spring extension vs equilibrium | 5 | 0.459 mm | 5,535 mm |
| Fig. 4, block heights vs 100-iteration AVBD | 5 | 20.6 mm | 732 mm |
| Hanging particle chain vs equilibrium | 10 | 6.45 × 10⁻⁶ relative | 7.97 × 10⁻⁸ relative |

These are maxima across the averaged readings in the [local reference cases](https://github.com/sbobyn/three-avbd/blob/main/examples/paper-cases-scene.ts), measured December 14, 2026. Fig. 4 uses a higher-iteration AVBD run as its reference. These values describe accuracy, not speed.

- [Large AVBD scenes](https://three-avbd.vercel.app/examples/?group=large) · [Paper timings and measured runs](https://three-avbd.vercel.app/results.html) · [Benchmark your GPU](https://three-avbd.vercel.app/bench3d.html). The Fig. 14 stand-in uses jointed plates for the net.
- [SDF studies](https://three-avbd.vercel.app/sdf-released.html) · [Reproduction limits](https://github.com/sbobyn/three-avbd/blob/main/docs/SDF_REPRODUCTION_STATUS.md). The experimental contacts do not establish numerical reproduction of the paper.
- [NeDO-inspired sheets](https://three-avbd.vercel.app/examples/nedo-sheets.html), [beams](https://three-avbd.vercel.app/examples/nedo-beams.html), [ball](https://three-avbd.vercel.app/examples/nedo-squishy.html) and [twist](https://three-avbd.vercel.app/examples/nedo-twist.html) use our solver. Inspect [cloth self-contact](https://three-avbd.vercel.app/examples/self-contact.html) for remaining crossings.
- [Rapier's own demos in both engines](https://three-avbd.vercel.app/examples/rapier-demos.html) · [Rapier side by side](https://three-avbd.vercel.app/compare-side.html) · [Timing and quality criteria](https://github.com/sbobyn/three-avbd/blob/main/docs/COMPARISON.md). Compare identical inputs and inspect contact error before drawing conclusions about throughput.
- [Rigid and collision references](https://github.com/sbobyn/three-avbd/blob/main/docs/RESEARCH_RIGID.md) · [Deformable and rendering references](https://github.com/sbobyn/three-avbd/blob/main/docs/RESEARCH_DEFORMABLES.md) · [Implementation map](https://github.com/sbobyn/three-avbd/blob/main/docs/API.md) · [Candidate limits](https://github.com/sbobyn/three-avbd/blob/main/docs/RELEASE_0.5.0.md).


## Development checks

Run from the repository root after installing the development dependencies.

| Command | Scope |
| --- | --- |
| `pnpm test:fast` | CPU smoke tests for the solver reference, World lifecycle, geometry, queries, asset cooking and example integration |
| `pnpm test` | Full CPU regression suite |
| `pnpm check` | Required for delivery. Typecheck, CPU and GPU tests, site and package builds |

The fast suite uses the same sources and tests as the full suite. Run focused
tests for the feature you change. For release verification, check for skipped
GPU tests and record the hardware, source revision and archive hash.

## Feedback and license

Record the exact candidate, device/browser, example/settings, expected and actual behavior.
[Report a bug or friction](https://github.com/sbobyn/three-avbd/issues).

MIT ([LICENSE](LICENSE)). AVBD by Chris Giles, Elie Diaz and Cem Yuksel; reference ports derive
from the authors' MIT demos. See [third-party notices](THIRD_PARTY_NOTICES.md).
