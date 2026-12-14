# three-avbd

![three-avbd — GPU rigid-body physics for Three.js](https://raw.githubusercontent.com/sbobyn/three-avbd/main/public/brand-banner.svg)

GPU physics for Three.js, from rigid bodies to cloth, soft bodies and hair. The core solver is implemented in TypeScript and WebGPU using
[Augmented Vertex Block Descent](https://graphics.cs.utah.edu/research/projects/avbd/).
For developers building scenes with boxes, spheres, capsules, convex hulls, compounds, static
triangle meshes and heightfields, friction, joints and breakable structures, plus particles, cloth
and soft bodies; experimental non-convex SDF collisions are also available.

![Basic example: box pyramid, falling spheres, convex rocks and a suspended chain, captured locally November 7](https://raw.githubusercontent.com/sbobyn/three-avbd/main/docs/media/basic-20261107.png)

[Repository](https://github.com/sbobyn/three-avbd) ·
[Hosted showcase](https://three-avbd.vercel.app) ·
[Media provenance](https://github.com/sbobyn/three-avbd/blob/main/docs/MEDIA.md)

## Status and requirements

Current source is **0.5.0-rc.1**, available as a [local build](https://github.com/sbobyn/three-avbd/blob/main/docs/SETUP.md#fresh-threejs-consumer).
It has not been published. On December 14, 2026, npm `next` was **0.4.0-rc.1** and
`latest` was **0.3.0**. See [CHANGELOG.md](https://github.com/sbobyn/three-avbd/blob/main/CHANGELOG.md) for changed
defaults, migration and known issues. The hosted demo and your checkout may differ.

Use Node **22.18+**, pnpm **10.18.0**, and a browser with a **hardware WebGPU adapter**.
The tested environment is Node 25.2.1, Three 0.187.0, Chromium/Metal on Apple M4 Max.
Minimum Node and other platforms are not separately qualified. WebGL fallback cannot run the
compute solver. Hull collisions need additional device limits; optional subgroups/timestamps
have fallbacks. [Device limits and configuration](https://github.com/sbobyn/three-avbd/blob/main/docs/USER_GUIDE.md#physics-concepts-and-configuration).

The library is available for bounded developer review. Large-scene quality/performance,
M1/GTX 1080 targets and release qualification remain open. Continuous collision (`ccd`) and
island sleeping (`sleep`) are opt-in and measured on an M4 Max only; restitution is not supported,
and cross-device bitwise determinism is not promised. SDF APIs are experimental.

## Get and run the demos

Choose your own parent folder. For the ordinary committed development source:

```sh
git clone https://github.com/sbobyn/three-avbd.git
cd three-avbd
pnpm install --frozen-lockfile
pnpm dev
```

For the already supplied frozen review snapshot, extract it into your chosen folder, open
a terminal there and run the same install/start commands. Its exact changes differ from main;
see [candidate identity](https://github.com/sbobyn/three-avbd/blob/main/docs/REVIEW_20261106.md).

Open **http://127.0.0.1:5317/examples/** for the demo gallery. Highlights opens twelve scenes. All demos includes grouped scenes,
Rapier comparisons, source links and runtime requirements. Open **/sdf.html** for the paused
SDF playground. The root opens the gallery. Use `/index.html` for the 3D playground. If 5317 is occupied, use a free port
with `pnpm dev --port 5318` and follow Vite's printed URL. Ctrl-C stops your own server.
Serve through localhost/HTTPS, not `file://`.

No account, API key, environment file or paid service is needed. Installing dependencies
uses the registry; the demos fetch their assets. Some demo preferences/reports use browser
storage. Physics state is transient, except that the scene file page (`/examples/scene-file.html`)
loads and saves scene files ([make your own](https://github.com/sbobyn/three-avbd/blob/main/docs/USER_GUIDE.md#make-your-own-scene-file)).

## First useful session — about 20 minutes

For a small reusable mechanic, extend the existing consumer with the
[world-point pendulum study](https://github.com/sbobyn/three-avbd/blob/main/docs/USER_GUIDE.md#world-point-pendulum-study--about-20-minutes):
explicit opt-in anchoring, impulses, damping, reset and disposal. See its standard-backend
and bounded-qualification limits; the 0.5 candidate is for local evaluation.

1. Open `/examples/`: try basic bodies/materials/joints, then lifecycle and body pool examples.
   Expect a box pyramid, falling spheres, convex rocks and a breakable hanging chain in basic.
2. Open `/sdf.html`, press **Play**, drag a body, drop a shape, then **Pause**. Its 12-body start
   and 36-body cap are a collision playground, not a large-scene benchmark or exact mesh inertia.
3. Follow the [fresh Three.js consumer recipe](https://github.com/sbobyn/three-avbd/blob/main/docs/SETUP.md#fresh-threejs-consumer). It installs
   a locally built package in a new project and supplies a complete scene. The crate and sphere
   should fall onto the ground; **Kick the crate** applies an upward impulse. Change size,
   density/friction and material color separately: visual roughness does not alter physics friction.

For a small mechanic or simulation-art variation, try the documented [per-body gravity scale
and velocity damping](https://github.com/sbobyn/three-avbd/blob/main/docs/USER_GUIDE.md#per-body-gravity-scale) in that same consumer. Add a
[nonblocking trigger zone](https://github.com/sbobyn/three-avbd/blob/main/docs/USER_GUIDE.md#sensors-and-trigger-zones) with `sensor: true` and
independent `reportContacts: true`; this works on the standard backend, not SDF. These
are current-source APIs; follow the local package recipe rather than registry 0.3.0.

Your durable result is the consumer's source and pinned dependency files. Reopening reconstructs
the scene; it does not restore its last simulation frame. [Save/reopen and recovery](https://github.com/sbobyn/three-avbd/blob/main/docs/SETUP.md#keep-and-reopen-your-first-result).

For the **Rapier-first interlocking study**, open `/examples/interlocking-rapier.html`.
Then try `/examples/interlocking-avbd.html`: the same rings, peg, mass, push and rendering,
using analytic SDF contacts. Follow the [20-minute task and comparison limits](https://github.com/sbobyn/three-avbd/blob/main/docs/PAIRED_STUDIES.md).
These are developer studies; no performance winner or new release qualification is established.
For future demo choices, see the [source-linked engine and research shortlist](https://github.com/sbobyn/three-avbd/blob/main/docs/DEMO_REFERENCES.md).
Those studies are proposals; the gallery lists implemented demos only.

## Learn and integrate

- [Rigid bodies and collision research](https://github.com/sbobyn/three-avbd/blob/main/docs/RESEARCH_RIGID.md) and [deformables, strands and rendering research](https://github.com/sbobyn/three-avbd/blob/main/docs/RESEARCH_DEFORMABLES.md).

- [Sensors and trigger zones](https://github.com/sbobyn/three-avbd/blob/main/docs/USER_GUIDE.md#sensors-and-trigger-zones): nonblocking box/sphere/native-hull overlaps, async enter/exit, reset and pool behavior, and backend/device limits.
- [Per-body gravity scale](https://github.com/sbobyn/three-avbd/blob/main/docs/USER_GUIDE.md#per-body-gravity-scale): current candidate option and setter for floatier/reversed-gravity mechanics; ordinary stepping/rendering stays the same.
- [Make your own scene file](https://github.com/sbobyn/three-avbd/blob/main/docs/USER_GUIDE.md#make-your-own-scene-file): load, edit and save a scene as JSON (`World.load`, `world.describe()`), and copy a library example into your project.
- [Core concepts, APIs, demos and configuration](https://github.com/sbobyn/three-avbd/blob/main/docs/USER_GUIDE.md): units, fixed stepping,
 bodies, materials, forces, joints, async readback, expected behavior and limitations.
- [Fresh project, packaging, persistence and deliberate updates](https://github.com/sbobyn/three-avbd/blob/main/docs/SETUP.md).
 Use a local built tarball for candidate 0.5: a bare Git dependency does not build its exports,
 and registry 0.3.0 lacks the new subpaths.
- [API and editable architecture/map](https://github.com/sbobyn/three-avbd/blob/main/docs/API.md), [static queries](https://github.com/sbobyn/three-avbd/blob/main/docs/QUERIES.md),
 [experimental SDF API](https://github.com/sbobyn/three-avbd/blob/main/docs/SDF_WORLD.md), [SDF baking](https://github.com/sbobyn/three-avbd/blob/main/docs/SDF_BAKING.md).
- [0.5 candidate and known limits](https://github.com/sbobyn/three-avbd/blob/main/docs/RELEASE_0.5.0.md), [loaded mesh workflow](https://github.com/sbobyn/three-avbd/blob/main/docs/USER_GUIDE.md#physics-for-a-loaded-mesh)
 and [character recipes](https://github.com/sbobyn/three-avbd/blob/main/docs/USER_GUIDE.md#character-physics-from-a-recipe).
- [0.4 release/migration notes](https://github.com/sbobyn/three-avbd/blob/main/docs/RELEASE_0.4.md), [measured findings](https://github.com/sbobyn/three-avbd/blob/main/docs/FINDINGS.md),
 [plan/status](https://github.com/sbobyn/three-avbd/blob/main/docs/PLAN.md), [Rapier comparison](https://github.com/sbobyn/three-avbd/blob/main/docs/COMPARISON.md),
 [feature coverage against Rapier](https://github.com/sbobyn/three-avbd/blob/main/docs/COVERAGE.md).
- [Setup troubleshooting](https://github.com/sbobyn/three-avbd/blob/main/docs/USER_GUIDE.md#troubleshooting-and-updates) and [architecture inventory](https://github.com/sbobyn/three-avbd/blob/main/docs/ARCHITECTURE_INVENTORY.md).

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
