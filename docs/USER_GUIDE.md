# Library and demo guide

[Start with the README](../README.md) for setup. This guide describes the local [0.5.0-rc.1](RELEASE_0.5.0.md)
candidate source; 0.3.0 on npm lacks the new APIs. Historical measurements below retain
their original scope and are not release or cross-device acceptance.

## Hair for a character

[Author guides, generate cards or rig a mesh](HAIR_AUTHORING.md) with the experimental
cook entry and World.addStrands. The guide format is independent of Blender.

## What's new in 0.4

Partial body writes that keep the GPU state you didn't set, GPU kinematic targets, lifetime body
IDs and step-stamped reads, body activation and reset, fixed storage with `three-avbd/pool`,
CPU static queries (`three-avbd/queries`), capability and hull preflight, an opt-in contact
margin, and the experimental `three-avbd/sdf` entry point. `body.set` and `world.read()` changed
behaviour: read [the 0.4.0 release notes and migration](RELEASE_0.4.md) before upgrading
from 0.3.

## three-avbd or Rapier?

**[three-avbd vs Rapier](COMPARISON.md)**: features side by side, the measurements so far,
the cons and how to shrink each one today. In short, why three-avbd (M4 Max, sources in that page;
the Rapier timings are the 2026-11-01 baseline, measured before 0.4.0-rc.1):

- **Scale.** A 110,000-brick ring steps in 9.3 ms headless (10.4 ms in Chrome), 4 iterations. On a 9,132-body ring,
 Rapier 0.21 took 67 ms a step and three-avbd 2.1 ms (serialized, 4 iterations each; neither met
 the shared quality target).
- **No copy to draw.** `BodyMesh` renders straight from the solver's GPU buffer.
- **Structures that break and bend.** Breakable and plastic joints run on the GPU; Rapier has
 neither built in.
- **Churn without allocation.** Fixed-storage body pools acquire, release and step with no new GPU
 buffers or pipelines.

Where Rapier is better: small scenes (at 1,000 resting boxes it was slightly faster per step and rested tighter),
more joint types (rope, generic) and shapes (cylinder, cone, rounded), character and
vehicle controllers, synchronous queries, cross-machine determinism, mature sleeping and CCD (three-avbd
has both since 0.4.0-rc.1, opt-in and checked on an M4 Max only: `sleep`, `ccd`), and it runs without WebGPU.

## Experimental SDF collisions (new in 0.4)

The experimental `three-avbd/sdf` entry point is new in 0.4.0; 0.3.0 does not contain it.
Its API may change. It provides mesh-to-voxel baking,
analytic/voxel sampling, mass properties and curvature seeds, plus a cancellable
worker helper. [CPU baking/API usage](SDF_BAKING.md) feeds the experimental
[`World.enableSdfCollisions()` API](SDF_WORLD.md): automatic GPU candidate
spatial filtering, runtime body/field refresh, automatic capacity growth,
independent normals and warm starts.
Pair-level contact events and bounded SDF surface raycasts are supported.

Run `pnpm dev` and open `/sdf.html` for the interactive SDF playground: rings,
twisted solids and a mesh-baked gear pile. Start with **Play**, grab a body with
left-drag, right-drag to orbit, or drop another shape. It starts paused with 12
bodies and caps spawning at 36. Rendering follows the browser's animation frames;
physics retains its fixed timestep and bounded catch-up. Hidden tabs pause, and
paused views stop rendering once camera motion settles. Contact points/normals are
an optional throttled readback; body drawing reads the GPU buffer directly.
Mass/inertia use box proxies, so this is a collision playground, not a paper benchmark.

Open `/sdf-gears.html` for a contact-driven gear train. One motorized input drives
20/12/28-tooth gears through baked SDF collisions; follower rotations are not scripted.
Drag the gold gear or handwheel, reverse the motor, and toggle the contact-load overlay.
Disabling tooth collisions resets the train with stationary followers as a negative control.
The gears use polygon-integrated mass/inertia and two ball joints per follower axle.
See [gear-demo validation and limitations](SDF_GEARS.md).

Open `/sdf-released.html` for eleven scenes using the released resolution-100 fields,
original geometry, poses, mass and full inertia: box/gear stacks, plain and distorted
planks, chairs, cows on spikes, bunnies, a spiky wheel and analytic primitives.
Default **smooth playback** runs without per-substep reference readbacks. Expand
**Reference comparison** to reset into the bounded six-second diagnostic mode with
CPU-reference metrics; that mode is for numerical inspection, not FPS measurement.

The playground and reference-scene pages offer **Measure 4s**: one second of warmup, four seconds of visible browser
frame intervals, then automatic pause. The report separates frame cadence from simulation
speed and records final GPU drain time; **Save JSON** exports the raw intervals and context.
The historical SDF package checkpoint is in [SDF_RELEASE_0.4.md](SDF_RELEASE_0.4.md).
Current local desktop results, verification and release boundaries are in
[SDF demo release notes](SDF_DEMO_RELEASE.md). These are short observations on one device,
not a promise of 60 FPS across browsers or a reproduction of paper GPU performance.
See [API & limitations](SDF_WORLD.md) and
[released-scene comparisons](SDF_RELEASED_COMPARISON.md).
See [paper reproduction status](SDF_REPRODUCTION_STATUS.md) and
[research reconciliation](SDF_RECONCILIATION.md) for historical evidence and acceptance limits.

`three-avbd/queries` provides CPU-only static triangle BVHs, nearest rays, bounded sphere
and capsule overlaps and translational sweeps, with no GPU or Three runtime import. See
[static queries](QUERIES.md) and the [Node projectile example](../examples/static-projectile.ts).
These queries are independent of solver collisions and GPU bodies.

## Use it in your project

For a complete standalone consumer, follow [the setup guide](SETUP.md#fresh-threejs-consumer).

The shorter API sketch below assumes you have already created `scene` and `camera`
as in a normal Three.js application. For a runnable starting point, use the complete example above.

```ts
import * as THREE from 'three/webgpu';
import { World, BodyMesh } from 'three-avbd';

const renderer = new THREE.WebGPURenderer();
const world = await World.create({ renderer, maxBodies: 50_000 }); // y-up, gravity -9.81

world.addBox({ size: [40, 1, 40], position: [0, -0.5, 0], fixed: true });
const crate = world.addBox({ size: [1, 1, 1], position: [0, 5, 0] })!;
const ball = world.addSphere({ radius: 0.5, position: [0, 7, 0], density: 3 })!;
world.addJoint(crate, ball, { anchorA: [0, 0.5, 0], anchorB: [0, -0.5, 0], breakForce: 200 });

// Every box, drawn straight from the solver's GPU buffer (a mesh per material or shape)
scene.add(new BodyMesh(world, { bodies: 'box', material: new THREE.MeshStandardNodeMaterial() }));
scene.add(new BodyMesh(world, { bodies: 'sphere' }));

let previous = performance.now(); // THREE.Clock is deprecated: use the loop's timestamp (ms)
renderer.setAnimationLoop((now) => {
 world.update(Math.min((now - previous) / 1000, 0.1)); // fixed steps; the gap is capped at 0.1 s
 previous = now;
 renderer.render(scene, camera);
});

// Poses come back from the GPU on request (an async copy): after this, crate.position is current
await world.read();
```

- **Bodies**: `addBox`, `addSphere`, `addHull({ points })`, and the faceted hulls `addCylinder` and `addCone`
 (convex hulls; pass the renderer
 `requiredLimits: await recommendedLimits()` so they collide as hulls;
 use `World.create({ ..., requireHulls: true })` to reject unsupported devices and
 `world.capabilities` to inspect the installed collision backend), with position, rotation,
 velocity, density, friction, `fixed`;
 `body.applyImpulse(J, point)`, `applyForce(F, point)` (every step until `clearForces()`; calls add up, and the world-space `point` stays put while the body moves),
 `applyTorque`, collision groups (`group`, `collidesWith`), `body.moveTo(position, rotation)` (a
 fixed body as a moving platform or door, carrying what it touches), `body.set({ position, velocity, ... })`,
 `body.setFixed()`, `body.remove()` (its slot is
 reused). Adds, changes and removals go to the GPU together at the next step.
- **Joints**: `addJoint(a, b, { anchorA, anchorB, type: 'fixed' | 'ball', breakForce, breakOnPull, rest, yieldForce, breakBend })`,
 `addSpring(a, b, { stiffness, rest })`, `joint.remove()`, and `world.onBreak(joint => ...)` at
 each readback. A fixed joint can hold two bodies turned apart (`rest`: a rotation, or
 `'current'`, which takes the rotations as last read, so read first or add the joint before the
 bodies move), bend for good under load (`yieldForce`: a plastic hinge, on the GPU with no
 readback) and break once it has bent too far (`breakBend`, in radians: a `breakForce` above the
 yield only catches a sudden jump, and with `breakOnPull` it is in newtons);
 `world.readJoints()` then `joint.force` and `joint.bend` say what it carries and how far it has
 given.
- **Drawing**: `BodyMesh` takes any node material, geometry (scaled to each body's size) and
 a set of bodies (a shape, a list or a test), with `setColor(body, color)` per body.
- **Raycasts**: `await world.raycast(origin, direction)` gives the first body hit, the point and
 the normal; `world.raycasts([...])` casts many rays in one GPU pass.
- **Contact events**: `reportContacts: true` on a body and `world.onContact(e => ...)` for
 begin and end, with where, the normal and how hard (for sounds, damage, triggers).
- **Sustained load** is independent of begin and end. Set `plate.contactForceThreshold = 10`
 and use `world.onContactForce(e => ...)` for each solved rigid pair carrying at least 10 N
 per step. Either body can request a lower threshold. Samples share the bounded contact queue
 and arrive on readback. Try the [force plate](../examples/force-plate.html) or see the
 [event lifecycle](API.md#contact-forces-and-event-lifecycle).
- **Reading back**: `await world.read()` (or `world.readbackEvery = n`) for positions,
 rotations and velocities, and to learn which joints broke. `world.read(bodies)` and
 `world.track(bodies)` read only the bodies you need (160 bytes each, not the whole world).
- **Headless**: `World.create({ device })` runs without a renderer (Node with Dawn, workers).
- **Advanced**: `three-avbd/advanced` exposes the solver underneath (`world.solver`) and the
 layout of its body, joint and contact buffers and counters, for your own compute passes and
 readbacks. `appendJoints` takes each joint's own break threshold, rest rotation, yield and bend
 limit. (0.3 grew the joint record to 40 floats: stride by `JOINT_FLOATS`.)
- **New in 0.4.0-rc.1** (details in the [CHANGELOG](../CHANGELOG.md)): `addCapsule`, `addCompound({ parts })`,
 `addStaticMesh(geometry)` and `addHeightfield(...)`; hinge joints with limits and motors, swing-twist
 limits and `addWorldJoint`; sensors (`sensor: true`); particles, cloth and soft bodies (`addParticles`,
 `addCloth`, `addTets`); opt-in island sleeping (`sleep`) and continuous collision (`ccd`);
 `world.save()` / `restore()` snapshots; and scene files (`World.load(spec)`, `world.describe()`).

The design and what's planned: [docs/API.md](API.md). Runnable examples are indexed at
`/examples/index.html` (`pnpm dev`, then
`/examples/`): [basic](../examples/basic.ts), [body lifecycle](../examples/body-lifecycle.ts),
[body pool](../examples/body-pool.ts), and experimental SDF examples
([gears](../examples/sdf-gear.ts), [balls in a torus](../examples/sdf-hollow.ts),
[mesh baked in a worker](../examples/sdf-from-mesh.ts)).

## Per-body gravity scale

Candidate source supports `gravityScale` on box, sphere and hull options. In your small
consumer, replace the existing ball creation line to try a floatier mechanic. Try each
setter separately while the simulation is running; running all calls before the first step
would leave only the final value:

```ts
const ball = world.addSphere({ radius: 0.5, position: [0, 7, 0], gravityScale: 0.35 })!;
// Step/update the same World as before; rendering and fixed timing are unchanged.
ball.setGravityScale(0);  // from the next step: existing velocity continues, with no gravity
ball.setGravityScale(-1); // reversed gravity; other forces and wind are not scaled
console.log(ball.gravityScale, world.capabilities.gravityScale);
```

Default1 is ordinary gravity. Values must be finite as f32 and within[-1000,1000] as f32;
the effective gravity product must also be finite. Invalid changes throw before changing
configuration, including a `world.gravity` change that would overflow a live body's or pool
template's scale. These are numeric input bounds, not a guarantee of stable extreme scenes.
Tiny values can flush to zero on a device. Fixed/kinematic bodies store the configuration but
do not fall. Reset/disable keep it; pool reacquisition restores the template, not the previous
lease. Read the capability again after switching advanced backends; custom solve shaders are
unsupported for per-body scaling. Standard and experimental SDF paths have bounded M4 Max
checks; no M1/GTX1080 or performance claim follows.

This is current source, not registry0.3.0. Rebuild/repack deliberately using the setup recipe
before trying it in your own consumer. Bouncing is opt-in: set [`restitution`](API.md#rigid-contact-restitution-opt-in--2026-12-29-ste-3329) on both bodies. Sleeping (`sleep`) and continuous
collision (`ccd`) are separate opt-in World options. [API and data flow](API.md#per-body-gravity-scale).

## Per-body velocity damping

In the existing small crate-and-ball consumer, replace the ball's creation line:

```ts
const ball = world.addSphere({
  radius: 0.5, position: [0, 7, 0], velocity: [2, 0, 0],
  angularVelocity: [0, 0.5, 0], damping: { linear: 1, angular: 0.2 },
})!;
// Later, while running: turn decay off, or set another complete pair.
ball.setDamping({ linear: 0, angular: 0 });
console.log(ball.damping, world.capabilities.damping);
```

Try the creation setting first, then call the setter separately while it is running.
Rates are in 1/s: rate 1 leaves about 37% of an incoming free velocity after one second.
The predictor applies `exp(-rate * dt)` each step; ongoing gravity/contacts still affect motion.
This is useful for an art-directed drifting or spinning prop, not air/fluid simulation.
The default is 0 for each rate; fixed/kinematic motion is never damped. To isolate decay,
use a free body with `gravityScale: 0` and no contacts, then restore gravity for the mechanic.

Creation may omit a component (0), but `setDamping` requires both. Nonnegative finite-f32
rates are capped at 1000; their product with `world.dt` must stay finite. Invalid pairs,
misspelled keys and an overflowing future `dt` throw before mutation. The getter is frozen
and owns its data. Reset/disable keep the pair, pools restore their template for every lease,
and dispose/recreate remains the normal way to start a new World. Standard and experimental
SDF integrators have focused M4 Max checks; custom solve shaders do not support damping.
See [API/units/limits](API.md#per-body-velocity-damping). Rebuild/repack current source using
[setup](SETUP.md#fresh-threejs-consumer); registry0.3.0 does not contain this API.

## Physics for a loaded mesh

In current source, place a rigid Three.js Mesh in its parent first. Use metres.
For a one-off prop, supply its physical properties when adding it.

```ts
import { addPhysicsMesh } from 'three-avbd/cook'

const prop = addPhysicsMesh(world, crate, {
  level: 'box', density: 650, friction: 0.45, damping: { angular: 0.2 },
})
if (!prop) throw new Error('World is full')
```

For repeated props, fit a collider once in your asset build. With a package built
from this source installed locally, run the included command from a package script.

```sh
three-avbd-cook props.glb --mesh Crate --level box --density 650 --friction 0.45 --out crate.collider.json
```

Omit `--mesh` for a single mesh. The command prints the fit report and refuses
to overwrite files. Save the JSON alongside the art. The original mesh supplies
the appearance. Choose box, sphere, capsule or hull for collision. A closed
mesh supplies volume and inertia by default, an open one uses the fitted shape.
Density is kg/m³ and defaults to 1. Friction defaults to 0.5. Check the fit
and resulting mass, especially for hollow objects. Use `fixed: true` for scenery.

```ts
import { readPhysicsMesh } from 'three-avbd/cook'
import type { PhysicsMesh } from 'three-avbd/cook'

// crate is the Mesh from GLTFLoader. Load and validate once.
const response = await fetch('/crate.collider.json')
if (!response.ok) throw new Error('Missing crate collider')
const asset = readPhysicsMesh(crate, await response.json())
const active = new Set<PhysicsMesh>()

function spawn(x: number) {
  const mesh = crate.clone()
  mesh.position.x = x
  crate.parent!.add(mesh)
  const binding = asset.add(world, mesh, { velocity: [0, 0, 1] })
  if (!binding) { mesh.removeFromParent(); return null }
  active.add(binding)
  return { body: binding.body, despawn() {
    binding.remove()
    active.delete(binding)
    mesh.removeFromParent()
  } }
}

// Await each tick before the next. One read for the whole scene.
async function tick(seconds: number) {
  world.update(seconds)
  await world.read()
  for (const binding of active) binding.sync()
  renderer.render(scene, camera)
}
```

For procedural assets, replace the fetch and read with
`preparePhysicsMesh(crate, { level: 'box', density: 650, friction: 0.45 })`.
Clones share immutable geometry and must keep the same effective scale.
Keep parents uniformly scaled. Changing the art or scale requires recooking.
Do not dispose shared geometry or materials on despawn. For large crowds use
`asset.collider` with `poolTemplate` and GPU-driven BodyMesh to avoid a blocking
read each frame. Apply the baked scale to a geometry copy before converting
with `bodyMeshGeometry`. Pools exclude capsules.

This adapter moves one rigid object. For character parts use `fitBoneProxies`
or `cookRagdoll`, for a garment use `world.addCloth` and `bindSurface`, and for
a convex soft cage use `cookConvexVolume`. Those require their own constraints,
bindings and collision decisions. See the [API](API.md) for limits.

## See every collider (debug render)

`DebugColliders` draws every body's collider as lines, as Rapier's debug render does: boxes, spheres, capsules,
hulls, compound parts, and the triangle edges of static meshes and heightfields. It places them from each body's
last read pose and never reads from the GPU itself, so keep poses fresh with `world.read()` or `readbackEvery`:

```ts
import { DebugColliders } from 'three-avbd';

const debug = new DebugColliders(world, { color: 0xff00ff }); // include: ['hull', 'compound'] to show only some
scene.add(debug);
renderer.setAnimationLoop(() => {
  world.update(1 / 60);
  debug.update(); // bodies added or removed since are picked up here
  renderer.render(scene, camera);
});
// debug.dispose() when you are done
```

It is for debugging: it rewrites every line each update on the CPU, and a large heightfield is a lot of lines.
Details: [API](API.md#debug-render--2026-12-10-ste-3288). Not yet checked in a browser.

## Capture poses and play them back

A small, end-to-end use of the public API: step a `World` headless, record every body's pose, and
play the result back with plain Three.js and no physics. It is an example-local workflow
(STE-3003, partial), separate from the realtime demo and not a release or format claim.

Prerequisites: a source checkout with its dependencies already installed (Node with
`--experimental-transform-types`, the `webgpu` Dawn binding from `devDependencies`) and a **hardware**
WebGPU adapter. Fallback, software and unidentified adapters are refused, with no override, and
nothing is written when they are. Run from the repository root:

```bash
node --experimental-transform-types --no-warnings examples/pose-capture.ts --out ~/pose-track.json --bodies 12 --steps 120
pnpm dev    # then open http://127.0.0.1:5317/examples/pose-playback.html and choose the file
```

- `--out` is required, must end in `.json`, and must be a **new** file in an existing directory
  (never overwritten; write it outside the repository). Bad arguments, an existing file or a missing
  directory are refused before any GPU is requested. `--bodies` is 1 to 63 dynamic bodies (a fixed
  floor is added; default 12), `--steps` 1 to 300 (default 120). Time step 1/60 s and 10 iterations
  are fixed and written into the file.
- The scene is a fixed floor and a staggered grid of dropped boxes and spheres. It is authored in
  [pose-capture.ts](../examples/pose-capture.ts), not a scene editor.
- The track records, per step actually read (`world.read().step`), each body's id, shape, size,
  position and unit quaternion (y-up, metres, seconds), plus the capture record: package version,
  Git head and change counts (no paths), adapter identity, requested limits (no optional features),
  configuration, and **one run's** wall-clock capture and readback times and the file's byte size.
  Those times are not GPU time, a performance comparison or a first-load measurement.
- The playback page checks the 8 MiB byte limit before reading the file. After parsing JSON it
  validates counts, poses and a frame span of at most 300 steps (64 bodies, 301 frames) before
  allocating pose arrays or meshes. An invalid file keeps the previous track loaded. Play,
  pause, scrub and orbit; it loops.
  The file stays in the browser. No sample track ships with the site.
- **Transforms only.** No velocities, joints, contacts or events are recorded, so the file cannot
  restore a World, resume a simulation or support a claim of repeatable replay. The schema
  (`three-avbd.example.pose-track/v0-provisional`) is private to these examples, not a package
  export or interchange format (no USD/Alembic/glTF).

Status (2026-11-09, source base `fc12420` plus the pose-example patch): focused CPU checks
cover validation, sampling and CLI refusals. A Node 25.2.1/Dawn 0.6.1 run on Apple M4 Max,
Metal 3 (not a fallback adapter), captured six dynamic bodies plus the floor for 30 steps:
31 frames, 13,574 bytes. Capture wall time was 91.6 ms, including 65.5 ms awaiting reads;
these are one run's observations, not a performance qualification. In the Three 0.187.0
hardware WebGPU player, selecting that file, pause, scrubbing to the end/back to zero,
reloading and rejecting a bad file while keeping the previous track all worked. No sample
file is shipped. Large scenes, pixel quality, touch, memory stress, other devices and
deterministic re-simulation remain unqualified.

## Make your own scene file

A scene file is a scene spec as JSON: every body, joint and particle of a scene as plain data, which
`World.load` builds into a World and `world.describe()` writes back out (STE-3346; the format and every
field are in [SCENE_SPEC.md](SCENE_SPEC.md)). Run `pnpm dev` and open `/examples/scene-file.html`
([source](../examples/scene-file.ts)): pick a sample, edit its JSON in the box and load it again, open
your own file, or **Save** the running World as a new file. The page has not been checked in a browser
yet; its two samples load and step on headless Dawn (`tests-gpu/scene-file-samples.gpu.test.ts`, M4 Max).

Three ways to make one:

1. **Edit a sample.** [`pyramid.scene.json`](../examples/scenes/pyramid.scene.json) (version 1: a ground,
   55 boxes and a ball rolled at them) and [`joints.scene.json`](../examples/scenes/joints.scene.json)
   (version 3: a chain on ball joints that break past 2,000 N, and a door on a hinge with limits and a
   velocity motor) hold one body or constraint a line. A body states its `shape`, `size` (full widths; a
   sphere's diameter three times), `position`, `rotation` (x, y, z, w), velocities, `mass` (0: fixed) and
   principal `inertia`, `friction` and bounding `radius`. A number `gravity` is along z, so z is up.
2. **Build it in code and describe it.** Make the World as usual, then
   `sceneSpecToJSON(world.describe())` after a `world.read()` (poses are the last read). `describe` throws
   `World.DescribeError` listing anything a spec cannot hold. Solver settings (`dt`, `iterations`, `ccd`,
   `sleep`, contact reporting) are not written: pass them to `World.load`.
3. **Write it by hand** from [SCENE_SPEC.md](SCENE_SPEC.md). `sceneSpecFromJSON(text)` checks the version,
   that every number is finite and that every index is in range; it does not check a mass or a shape name.
   `World.load` then refuses, naming it, the first entry a World cannot hold.

In your project:

```ts
import { BodyMesh, World } from 'three-avbd';
const { world, bodies, joints } = await World.load(json, { renderer }); // bodies[i] is spec.bodies[i]
scene.add(new BodyMesh(world, { bodies: 'box' }), new BodyMesh(world, { bodies: 'sphere' }));
```

Meshes and heightfields are named by asset id and need World.load's `assets` option, which the page
does not take. A spec is authored content, not a checkpoint: it starts afresh (no warm start or
contacts); to continue a run, load the same spec and `world.restore(snapshot)`.

**Copying an example.** Since 2026-12-08 (STE-3288) the gallery's "Build with the library" examples
import only `three-avbd`, its subpaths (`three-avbd/cook`, `/pool`, `/queries`, `/advanced`), Three.js and
the files beside them in `examples/` (a test, `tests/library-examples.test.ts`, holds them to it). Copy
the page's `.html`, `.ts`, its `-scene.ts`, `startup.ts` and `interlocking-rapier-lifecycle.ts`, and the
`.css` it links; in the CSS, copy `src/ui/tokens.css` beside it and point its `@import` there, or delete
that line (styling only). In this repository the package name resolves to `src/lib`: a Vite alias, the
`paths` in `tsconfig.json`, and for Node `--import ./scripts/use-source.ts` (the `test` scripts load it).

## What's in the demo

- **The paper's scenes.** Brick Ring (110,000 bricks, Fig. 1), Brick Walls (Fig. 3), Wall
 Smash, Breakable Wall, Chain Mail, Ragdolls on Cloth (Fig. 14), Heavy Pendulum (a 50,000:1
 mass ratio), a Flag in the Wind (pressure drag and skin friction on bodies marked as sails),
 and scale tests: Jointed Drop, box piles and Box Columns (100,000 boxes).
- **Plastic Beam**: a cantilever welded to a wall with a weight on its end. The welds are
 plastic: they hold up to a moment, bend past it and keep the bend (take the weight off and the
 beam stays bent), and the wall's weld tears under a heavy enough weight.
- **Starry Night** pours 20,000 spheres into a glass-fronted box and they come to rest as the
 painting. **Mona Lisa Tower** drops 50,000 bricks that stack into the Mona Lisa. Both lean
 on the solver being deterministic: the scene runs once off screen to find where each body
 lands, colours it from the painting there, and then runs again for real.
- **The 2D demo**: the 19 scenes of the authors' 2D demo (stacks, ropes, springs, soft
 bodies, a motor, fracture), on the CPU reference or the GPU, plus scalable box rain.
- **Custom** builds any showcase scene at a size you pick.

Controls, 3D: left-drag a body to grab it (it glows under the pointer), left-drag elsewhere to
orbit, right-drag to pan, wheel to zoom. Space, B or middle-click fires a cannonball (its
radius, mass and speed are in the scene panel, and under Settings → Advanced). P pauses, `.`
steps, R resets. 2D: left-drag grabs, right-click spawns a box, wheel zooms, shift-drag or
middle-drag pans, WASD/QE move the camera.

On a device's first visit the demo times a few solver steps off screen and remembers what
the GPU can run: a weaker GPU lands on a smaller scene, scenes that would run under 60 fps are
marked "slow here" and those under 30 fps ask before loading. Settings → Advanced measures
again.

## Physics concepts and configuration

The public `World` uses metres, kilograms and seconds, **y-up**, quaternion `[x,y,z,w]` rotations,
and default gravity `[0,-9.81,0]`. Some research/showcase scenes use z-up internally; don't copy
those coordinates blindly into a library scene. Bodies are rigid: deformation comes from collections
of bodies joined by constraints, not deformable meshes. Density sets mass from geometry; `fixed`
makes a body immovable. Contacts resist overlap; friction resists sliding. Joint anchors are local
to their bodies. Springs, plastic yielding and breaking have distinct parameters and units.

`World.create({renderer, maxBodies, dt: 1/60, iterations: 10, gravity: [0,-9.81,0]})`
sets the basic budget. More iterations generally improve constraint convergence at extra GPU cost;
they do not guarantee stable large piles. `world.update(seconds)` manages fixed steps; `world.step()`
is for explicit stepping. Keep the timestep fixed when comparing quality. Body creation can fail at
capacity, so check its result. Use fixed storage and `BodyPool` only after sizing capacities;
see [pooling](API.md) and [release/migration contracts](RELEASE_0.4.md).

Rendering reads GPU storage directly; CPU body poses are stale until `await world.read()`.
Readback is asynchronous and adds cost. In 0.4, `body.set` changes only supplied fields; it does
not implicitly reset the rest of the motion. Use the lifecycle example for intentional resets.
CPU static queries are a separate service, not live solver-body collision queries.
Destroy a world when your app retires it (`world.destroy()`); dispose your renderer/materials
according to Three.js ownership. GPU device loss requires recreating app-owned GPU resources.

Continuous collision (`ccd: true`) and island sleeping (`sleep: true`) are opt-in, off by default and
newer than a mature CPU engine's (measured on an M4 Max only); without `ccd`, small fast bodies can tunnel.
For a tall pour onto a fixed floor, start with `World.create({ device, ccd: true })`.
In the [2,000-box experiment](FINDINGS.md), even a metre-thick floor lost a box at 30 Hz
with CCD off. With CCD on, the worst corner penetration was 11.8 cm. Smaller steps
alone did not consistently reduce peak depth. See [Dense pours](#dense-pours) below.
Restitution works between rigid bodies with the built-in collisions, not against particles or SDF shapes. Cross-device bitwise determinism is not promised. The SDF interface is
experimental, fixed storage pools use standard collisions, and a dynamic convex hull is not an arbitrary
concave mesh (concave static geometry: `addStaticMesh`, `addHeightfield`; a dynamic concave body:
`addCompound` or SDF).
See [API and architecture](API.md), [queries](QUERIES.md),
[SDF contracts](SDF_WORLD.md) and [migration](RELEASE_0.4.md).

### Dense pours

For many fast boxes pressing into a fixed floor, try this starting point at 60 Hz.
Keep your own device and size the capacity for your scene.

```ts
const world = await World.create({
  device, maxBodies: 2100, dt: 1 / 60, sleep: true,
  ccd: true, ccdDynamic: true,
  deepContacts: { alpha: 0.9, depth: 0.01, speed: 1 },
  storage: { growth: 'adaptive', perBody: { pairs: 8, manifolds: 4, contacts: 8, staged: 1 } },
})
```

This reserves more memory up front. Inspect `await world.readContactStorage()` for
held or overflow steps before judging motion. Across [six 2,000-box pours](FINDINGS.md),
the two extra options reduced samples deeper than 5 cm by 82% versus fixed-floor CCD
with the same storage. Corners still reached 9.43 cm into the floor and peak upward
speed increased in two pours. Check both depth and motion in your own scene.

### Timing diagnostics

`world.update(seconds)` retains its existing fixed-step and `maxSubsteps` policy. Read
`world.droppedTime` for the cumulative seconds discarded by its catch-up clamp, starting at 0
per World. Simulated time and the at-most-one-dt carried remainder are excluded. If your app
caps a frame delta before passing it to `update`, that earlier loss is invisible to the World;
keep host-clock accounting separately if needed. The value is not GPU time or a speed score.
It has no reset setter; creating a new World starts a new total, and body reset does not.

## Troubleshooting and updates

- **Blank canvas / WebGPU error:** inspect DevTools console, confirm localhost/HTTPS and a
 hardware WebGPU device. A renderer's WebGL fallback cannot execute this solver. Don't disable
 browser security or force software rendering to claim support.
- **Port in use:** choose another port; don't kill an existing project's server.
- **Cannot resolve package export:** run `pnpm build:lib` before packing and reinstall the new
 tarball in the consumer. Registry 0.3.0 lacks candidate 0.4 subpaths such as SDF.
- **Hull fallback / device limit failure:** use `recommendedLimits()` when creating the renderer;
 inspect capabilities or require hull support explicitly. Lower body/storage budgets on small devices.
- **Slow / unstable scene:** start small, keep the tab visible, separate frame cadence from solver
 time, and record iterations, timestep and device. Avoid extreme mass ratios and oversized time steps.
- **Node on Windows runs out of memory or takes minutes to start:** Dawn (the `webgpu` package, 0.6.1) uses Direct3D 12
 there with Microsoft's older shader compiler, which cannot build the convex hull shaders. Ask for Vulkan:
 `create(['backend=vulkan'])`. If it then finds no adapter, copy `C:\Windows\System32\vulkan-1.dll` into
 `node_modules/webgpu/dist/win32-x64/`. On a laptop with two GPUs also pass `{ powerPreference: 'high-performance' }` to
 `requestAdapter`, or Vulkan takes the slower one. Steps take about
 50 ms there until a readback lands, so `await world.read()` within the first ten. Browsers need neither the option nor the file. [Measurements](FINDINGS.md).
- **Install fails:** check Node/pnpm versions and network access. Don't silently regenerate the lockfile.
- **Updates:** retain this snapshot and its manifest. Obtain an explicitly chosen newer version,
 read migration notes, test it in a separate copy, then update your consumer's pinned dependency
 and lockfile. Updates are chosen explicitly by the user; no automatic installation is performed.

## How it works

The whole step runs on the GPU, following the paper's Algorithm 1: a hashed-grid broadphase,
an OBB SAT narrowphase with up to eight contacts per pair, contact persistence through a hash
table (warm-started penalties and multipliers), a CSR adjacency, Jones-Plassmann graph
colouring, and then per-colour primal solves (a 6×6 LDLᵀ per body, cone friction) with a
dual update per iteration, all dispatched indirectly so the CPU never reads a count back.
Rendering is zero-copy: Three.js draws the instances from the solver's body buffer.

The GPU solvers are validated against faithful TypeScript ports of the authors' C++ demos,
which are themselves checked bit for bit against the upstream code. A seeded single step on
the GPU matches the 3D reference to 3e-6; behaviour suites cover stacking, friction, joints,
fracture and scale. Deterministic replay observations are scoped to the measured device, build and setup;
this is not a cross-device or arbitrary-scene replay guarantee.

Measured on an M4 Max in Chrome, against the paper's numbers on an RTX 4090:

| scene | ours | paper |
|---|---|---|
| Brick ring, 110k bricks, 4 iterations | 10.4 ms | 9.8 ms |
| Jointed drop, 34k bodies + 71k joints, 10 iterations | 6.4 ms | 16 ms (incl. cloth) |
| Brick gables, 506k bricks, 3 iterations | 25.5 ms | 17.6 ms |

Every measured decision, with how it was measured, is in [docs/FINDINGS.md](FINDINGS.md);
the stages the project went through are in [docs/PLAN.md](PLAN.md). The
[results page](https://three-avbd.vercel.app/results.html) compares machines; add yours from
[bench3d.html](https://three-avbd.vercel.app/bench3d.html) with "Download results".

## Running it locally

```bash
pnpm install
pnpm dev    # http://127.0.0.1:5317 (3D), /2d.html, /bench.html, /bench3d.html, /results.html
pnpm check   # typecheck + CPU tests + GPU tests (headless Dawn) + production build
```

URL parameters: `?scene=Pyramid`, `&backend=gpu` or `cpu`, `&paused`.

Benchmarks and studies, headless through Dawn (the `webgpu` package):

```bash
pnpm compare:rapier # experimental Rapier/AVBD batched-throughput comparison (Node + Dawn)
pnpm bench3d:gpu # 3D suite: the paper's large scenes and small ones (args: tiers or case names)
pnpm bench2d:gpu # 2D GPU benchmark with per-phase timing
pnpm bench2d   # 2D CPU scaling baseline
pnpm sweep2d   # iteration count: cost vs quality on the GPU
pnpm scaling2d  # box rain 10k-250k, writes docs/data/scaling2d-<adapter>.json
```

`pnpm bench3d:gpu <tiers> --json <file> --machine <name>` writes a report for the results
page (they live in `docs/data/bench3d/`). Keep a browser benchmark's tab visible while it runs.

The experimental [Rapier comparison](RAPIER_COMPARISON.md) also runs at `/compare.html`
(`/compare-frame.html` for a rendered workflow, `/compare-side.html` for a live side-by-side view). Its completed-batch timing is not a rendered FPS
comparison, and the numbers in that document are historical (see its header).



## Sensors and trigger zones

Current-source 0.4 candidate API; use the local package recipe. A sensor detects
overlaps without applying collision force or stiffness to either body. It still
responds to gravity, damping, applied forces/impulses and joints. `reportContacts`
independently requests existing asynchronous begin/end events: a sensor alone does
not allocate a contact watcher or schedule readback.

In the [fresh Three.js consumer](SETUP.md#fresh-threejs-consumer), add this after
creating `world`. Keep the consumer's existing render loop, clock and disposal.
The fixed zone encloses the falling crate's path. Add it before the starter's
`BodyMesh` declarations; change that existing box mesh's `bodies: 'box'` to
`bodies: body => body.shape === 'box' && body !== zone` so it does not draw the
zone as an opaque solid. The physics zone itself does not own a Three.js mesh.

```js
const zone = world.addBox({
  size: [4, 1, 4], position: [0, 1.5, 0],
  fixed: true, sensor: true, reportContacts: true,
});
if (!zone) throw new Error('No body slot for the trigger');
const unsubscribe = world.onContact(event => {
  if (event.a === zone || event.b === zone) {
    console.log(event.type, event.step, event.a.id, event.b.id);
  }
});
world.readbackEvery = 4; // gameplay/event observations; no extra physics stepping
// Or call await world.read() explicitly at a suitable cadence.
// Contact callbacks arrive on reads; reporting does not step the World.
```

For a 20-minute Gamerthesia goal-zone study, start with a nonsolid zone, let the
crate pass through, and read begin/end events. Toggle `zone.setSensor(false)` to
make the same shape solid; toggle back and reset the crate using its existing
`body.reset` recipe. `zone.sensor` reports authored configuration immediately;
the next submitted detecting step applies it. `sensor` is a strict boolean, not
a material or visual flag. `setSensor(true)` does not imply reporting.

`body.reset` and disable/re-enable retain sensor intent. A pool lease starts with
its copied template's value; lease edits do not change the template, release clears
the parked slot, and a later lease gets a new lifetime ID. Removal/reuse cannot
retarget an unread event. Changing sensor mode while touching does not synthesize
a new begin/end; membership changes only with detection. Sensor collision impulses
are zero; event point/normal are geometric witnesses, not a volume centroid.

Support and limits:

- `world.capabilities.sensors` is true for the built-in standard backend. Boxes and
  spheres work on the default eight-storage-buffer device; hull sensors require
  negotiated native hulls (nine), checked with `hullCollisions === 'native'`. A World
  using sensors refuses fallback-hull mixing, in either admission order. Removed
  unsupported uploaded geometry may need an explicit `flushCommands()` before
  first activation; rejection does not silently flush your pending state.
- Moving fixed, dynamic and sensor-sensor contacts use existing standard geometry.
  Fixed-fixed pairs and collision exclusions from connected joints/groups remain
  excluded. Sensors are discrete: detection precedes integration, so a fast body
  or teleport can cross a zone without an event. No sensor-crossing guarantee is
  documented for the opt-in `ccd`.
- First use lazily creates owned native pipelines. That World keeps fresh detection
  and refuses all non-null collision backends for its lifetime, even after every
  sensor is off/removed. Use a separate/recreated World for SDF. SDF/custom/preparing
  Worlds refuse true sensor intent before mutation. Performance and startup cost
  are unqualified; no shader-cache or large-scene speed claim is implied.
- Pair/contact/manifold, watch-set and event capacities remain bounded. Inspect
  overflow/dropped-event counters; membership under overflow is unreliable. Native
  M4 Max fixtures are evidence, not other-device or broad physical qualification.

On teardown, call `unsubscribe()` and destroy your owned World; continue disposing
your own renderer/meshes as in the consumer. Nothing is saved unless you call
`world.save()`, which snapshots a World with sensors as well (SDF collisions are refused). [API and source-qualified evidence](API.md#public-native-sensors).

## World-point pendulum study — about 20 minutes

Use the [fresh Three.js consumer](SETUP.md#fresh-threejs-consumer) with a **current source-built
local package**, not registry 0.3.0. Reuse its renderer, scene, camera and fixed-step loop.
In `main.js`, replace only the `crate = world.addBox(...)` line with:

```js
world.dt = 1 / 120;
world.iterations = 20;
const initialRotation = new THREE.Quaternion().setFromAxisAngle(new THREE.Vector3(0, 0, 1), Math.PI / 9);
const localPivot = new THREE.Vector3(0, 0.5, 0);
const centre = localPivot.clone().applyQuaternion(initialRotation).negate().add(new THREE.Vector3(0, 3, 0));
const crate = world.addBox({ size: [0.1, 1, 0.1], density: 100,
  position: centre.toArray(), rotation: initialRotation.toArray() });
if (!crate) throw new Error('Body capacity exhausted');
const anchor = world.addWorldJoint(crate, { anchorWorld: [0, 3, 0], anchorBody: [0, 0.5, 0],
  policy: 'inertial-hard' });
```

The existing box `BodyMesh` draws it straight from GPU storage. No per-frame pose read is needed.
The existing Kick button applies an impulse; it is not a torque motor. Keep the other sphere clear
of the pendulum for an isolated study. Expected: gravity swings the bar about its top point; rotation
is free. No hinge-axis restriction is provided. Try `crate.setDamping({linear: 0, angular: 1})`, then
`{linear: 0, angular: 0}`; compare swing persistence. Try a horizontal centre impulse
`crate.applyImpulse([0.2, 0, 0])`. These are behavior observations, not an energy benchmark.

Reset safely with `crate.reset({position: centre.toArray(), rotation: initialRotation.toArray(),
velocity: [0,0,0], angularVelocity: [0,0,0]})`; target and damping are retained. Restore zero damping
explicitly if desired. `anchor.setWorldAnchor([0.25,3,0])` teleports the target and can inject energy.
`await world.read([crate])` gives a stamped pose for occasional inspection, not a synchronous GPU query.
Remove with `anchor.remove()` to release the constraint slot; a subsequent `addWorldJoint` creates a
new handle. `world.destroy()` removes remaining constraints; dispose your owned `BodyMesh`, material,
renderer and loop as in the integration/lifecycle guide. Never destroy another owner's device.

The policy is explicit: omitted/`'legacy'` retains the old solver's startup compliance and retarget
error decay. Only the explicit opt-in was qualified against the dated one-body 1 mm fixture;
changing loads, timestep, iterations, collisions or adding constraints is a new experiment.
The app loop's capped delta/catch-up can drop time (`world.droppedTime`); use direct `step()` for a
fixed count offline. This study does not use `world.save()`; no resumable or reproducible bake is implied here.
See [API limits and metadata migration](API.md#world-point-ball-joints-current-source-2026-11-11-utc).

### Mesh physics lab

With the dev server running, open [Mesh physics lab](http://localhost:5317/examples/physics-lab.html?mode=mesh).
Start with the sample block and sheet. Change the block from **box** to **soft** and
press **Drop parts**. Use **Reset** to rebuild the starting arrangement. Drag to orbit.

For a local model, use a trusted uncompressed GLB 2.0 with one embedded buffer,
positive transforms and triangle geometry. The example strips textures, materials,
cameras and animation. It refuses skins, morph targets and external geometry. It
scales the whole arrangement to a 1.5 m diagonal and preserves relative transforms.
Each primitive becomes a separate part, including material splits. Merge material
groups in the source if the object should move as one body. Separate overlapping
parts before export. The lab never uploads the file.

- Choose **box**, **sphere**, **capsule** or **hull** for a dynamic rigid part.
  **static** keeps a fixed triangle mesh.
- **cloth** makes a free sheet. **soft** needs a closed convex cage of at most
  512 triangles. **skip** leaves a part out. The budget is 16 MiB, 32 parts,
  100,000 vertices and triangles, and 8,192 combined particle slots before welding.
- To carry assignments from Blender, add a string custom property named `avbdMode`
  to each mesh object, using one lowercase choice above. Include custom properties
  when exporting GLB. The lab reads the corresponding glTF node extras. Missing
  values default to box. This interchange has been checked with synthetic GLBs.
  A Blender round trip is still pending. The properties are example-local.

In [Friction grip](http://localhost:5317/examples/physics-lab.html?mode=grip),
press **Run trial**. Two pads squeeze a pre-positioned swatch and lift it
18 cm without pins. Compare **Open pads** and **No friction**. Selecting a
trial resets the simulation. The first two readings show how far the mean
vertex height moved from the start. The last shows how far it fell after
release. There is no floor. This experiment uses 120 Hz and 2 mm of squeeze
per side. It failed to hold at 60 Hz on the test device. See the
[measurements](FINDINGS.md#2026-12-13--lifting-cloth-with-friction-ste-3790).

In [Table pickup](http://localhost:5317/examples/physics-lab.html?mode=pickup),
the cloth starts with one edge upright. Run all three pad settings and compare
the mean lift and release readings. The two pads follow prescribed paths.
In [Servo arm](http://localhost:5317/examples/physics-lab.html?mode=reach),
choose a target and press **Start**. Change the target while running.
The teal ring marks the goal. The end of the orange link follows under motor
torque. This arm has no gripper yet.

In [Towel fold](http://localhost:5317/examples/physics-lab.html), press **Fold towel**.
The arms follow a prescribed path with two-link inverse kinematics. Four particles
follow the grippers and two are clamped at the far edge. All release after three
seconds. The final measurement compares 25 paired edge points after one more second
and counts edge-through-triangle crossings. It cannot detect every intervening
crossing. The hands have no physical gripping force. The detailed surface switches
to coarse geometry past 6 m and returns inside 5 m. Only drawing changes.
**Show simulation triangles** shows the 625-particle simulation mesh at any distance.

See [mesh physics authoring](API.md#mesh-physics-authoring-ste-3790-2026-12-12)
for the separate character, volume and cloth APIs.

## Character physics from a recipe

Use a rig with a named skinned body and separate plain simulation meshes.
For example, put a badge, a cape and a convex shoulder pad alongside the
body. Apply scale in your authoring tool, use metres and give every bone a
unique name. Export an uncompressed GLB. Keep a copy of your recipe in source
control. Use the names Three.js sees and pick attachment vertices on the
exported geometry. These sample numbers assume four vertices on the cape's
top edge and one on the pad near the shoulder.

```json
{
  "skin": "Body",
  "inset": 0.85,
  "regions": [
    { "mesh": "Badge", "kind": "rigid", "bone": "Chest", "preset": "metal" },
    { "mesh": "Cape", "kind": "cloth", "preset": "silk",
      "pins": [{ "bone": "Chest", "vertices": [0, 1, 2, 3] }] },
    { "mesh": "Pad", "kind": "soft", "preset": "foam",
      "pins": [{ "bone": "Chest", "vertices": [0] }] }
  ]
}
```

Choose leather or metal for rigid accessories, silk or canvas for cloth, foam
or rubber for soft cages. These are starting values. Inspect proxy fit and
the skipped bone list. Reduce inset to shrink fitted radii. Split pins into
multiple groups for a cape spanning the left and right shoulders.

```sh
three-avbd-cook rig.glb --character recipe.json --out rig.physics.json
```

For an in-memory build, use `cookCharacter(root, recipe)` from `three-avbd/cook`.
At runtime load the GLB as usual. Reserve `maxTargets` for all skeleton bones,
`maxBodies` for collision proxies and rigid pieces, and `maxParticles` for
cloth and cage particles. Use adaptive storage and set
`particlePairMarginFraction` for tet contact, for example 0.1.

```ts
import { ClothMesh, TetMesh } from 'three-avbd'
import { addCharacterPhysics } from 'three-avbd/cook'

const response = await fetch('/rig.physics.json')
if (!response.ok) throw new Error('Missing character physics')
const actor = addCharacterPhysics(world, root, await response.json())
const cape = new ClothMesh(world, actor.cloth.get('Cape')!)
const pad = new TetMesh(world, actor.soft.get('Pad')!)
scene.add(cape, pad) // identity transforms, outside the animated hierarchy
root.getObjectByName('Cape')!.visible = false
root.getObjectByName('Pad')!.visible = false

function animate(seconds: number) {
  mixer.update(seconds)
  root.updateMatrixWorld(true)
  actor.update()
  world.update(seconds) // once after all actors have updated
  renderer.render(scene, camera)
}
```

The two draws above use GPU positions. Parent the visible badge to its bone in
the art file so it follows animation without readback. Otherwise call its
`actor.rigid.get('Badge')!.sync()` after a shared `await world.read()`.
Start in the authored pose so pins capture the intended offsets. Animation
drives the collision bodies. Test with your own motions and inspect the
contacts around joints. The adapter never changes source visibility or owns
your renderer. On despawn remove the two draws, dispose their owned geometry
and materials, and call `actor.remove()` before destroying the World. Restore
the original meshes' visibility if you reuse the model.

### Edit a character in the browser

Open the [character physics editor](https://three-avbd.vercel.app/examples/character-editor.html)
from Cape crowd in the gallery on a hardware WebGPU browser. The sample suit
starts with a cloth cape, a driven badge and a soft shoulder pad. For your own
model, choose **Open GLB**. The file stays local. Use an uncompressed rig up to
16 MiB with a named skin and separate, uniquely named simulation meshes.

1. Select the skin and adjust **Proxy fit**. Inspect the turquoise wireframes
   from several angles. Skipped bones have no fitted shape.
2. Select a region, its physics type and a material. Numeric edits override
   preset values. Switching presets resets the numeric edits.
3. For a rigid piece, select its bone. For cloth or a soft cage, pick a bone,
   select **Paint** and drag over the selected mesh. Gold marks the current
   bone, blue the others. A full weight pins exactly. Lower weights follow
   with a spring. **Erase** frees vertices. Use a small radius near thin layers.
   When a brush covers no vertex, it picks the closest one and its duplicates.
   Undo retains up to 20 strokes for the current selection.
4. Choose **Simulate** to check gravity on the stationary skeleton, then
   **Stop & reset** to edit again. The preview accepts up to 8,192 simulation
   vertices. It does not play animations or reproduce the original materials.
5. Use **Save JSON** for an editable recipe and **Export physics** for the
   runtime asset. Both validate the recipe. Reopen the same model before
   loading a saved recipe. Keep the exact vertex order when updating art.
   The editor does not autosave.

The editor only assigns existing mesh regions. Prepare separate garment and
convex cage geometry in your modelling tool. Always test the cooked asset
with your real animation and inspect its contact and attachment behavior.
