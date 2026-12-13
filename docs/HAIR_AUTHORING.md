# From a groom to moving hair in Three.js

Experimental source workflow, 2026-12-13. Start with a small set of root-first curves.
Simulate the guides once and let them drive the denser visible hair. The character,
material, renderer and clock stay in your application.

## Try a generated hair shell

Open [the hair viewer](../examples/hair.html?groom=men-medium-straight).
Men and Women each offer short, medium and long cuts in straight and curly
textures. **Match haircut** switches to the male portrait for Men and the
female portrait otherwise. The Model menu overrides that choice for any cut.
Use Left, Right and Crown to check the hairline, or start Turntable for
a continuous orbit. Choose the closest silhouette before importing.
Showcase returns to the original styles.

1. Start with a hair-only mesh or make a single reference sheet with matching
   front, left and rear views of a hollow wig. Use a consistent scale, a clear
   hairline and an unobstructed nape. Keep the face, shoulders and stand out.
2. For the Comfy Cloud trial, each view was 724 px square. Crop the 2172 × 724
   sheet at x = 0, 724 and 1448. Connect the three crops to the corresponding
   Tripo P1 multiview inputs and save an uncompressed GLB with a target of
   5,000 triangles. Cloud generation is a separate paid operation. The viewer
   never sends files to that service.
3. Under **Rig a local GLB**, select the local static Y-up GLB (16 MiB maximum).
   Use **Rotate 90°** if the nape estimate points the wrong way. The face
   should point along +Z. Inspect the hairline, ears and silhouette from both
   sides, then try Shake and Nod. **Remove mesh** restores the procedural look.

The importer retains triangle topology and uses the viewer colour. Textures,
skin weights and animation are outside this workflow. Fitting scales each axis
independently and rejects degenerate shells, excessive interior geometry and
vertices more than 55 mm from the nearest guide. Try a better matched preset
or clean up the shell in a modelling tool if fitting fails.

The lining follows the head. Over 24 mm the outer layers gain up to 65% guide
motion. The final vertex projection uses a spherical head proxy with 1 mm of
clearance. This does not test triangle interiors, garment contact or self
intersection. The rig exists in memory and rebinds on a cut change. A shared
URL records the preset only. For precise strand flow or a reusable cooked
asset, author the curves below.

## Make the guides

Author a centreline down each lock. Put roots on the scalp, split the part into
left and right groups and add shorter guides along the hairline. Follow the volume
of a curl with several points. Two points describe a straight segment. The first
point is fixed to the head, so include the full lock between scalp and tip.

In Blender, select one Hair Curves object or legacy POLY curve object in Object Mode
and save. The [exporter](../tools/export_hair_guides.py) reads original control
points in object space. Bake scale and any necessary modifiers first. Match the
object's local axes and pivot to the head at rest. It converts Blender XYZ to
(X, Z, −Y) in metres. For a unitless scene pass a scale such as
`--metres-per-unit 0.01` after the JSON filename for centimetres.

```sh
blender --background groom.blend --python-exit-code 1 --python tools/export_hair_guides.py -- guides.json
three-avbd-cook guides.json --hair 16 --out groom.hair.json
```

The CLI expects a new output path and at most 16 MiB of input. The input is an
array of flat XYZ arrays. Any DCC tool can produce it. To skip Blender and the
CLI entirely, cook a pair of locks in TypeScript.

```ts
import { cookHairGuides } from 'three-avbd/cook';

const asset = cookHairGuides([
  [-.02,.10,0, -.08,.06,0, -.10,-.03,.02, -.09,-.13,.03],
  [ .02,.10,0,  .08,.06,0,  .10,-.03,.02,  .09,-.13,.03],
], { verts: 16 });
```

Each curve gets 2–64 equally spaced samples along its arc. More samples preserve
tight curls at greater cost. Check the cooked shape before rigging. The cooker
rejects collapsed segments and limits input and output to 1,048,576 points each.
Defaults represent a bundle with 0.00005 kg/m linear density, 38 N stretch/shear
and 3.5e−8 N m² bend/twist. Override these per set with `linearDensity`,
`stretchShear` and `bendTwist`. Guide density and material stiffness are independent.
The JSON stores head-local rest positions and material values. Each character gets
its own simulation buffers.

## Animate a character

Use the asset above or the parsed JSON from the CLI. Supply the head's world
position in metres and quaternion in XYZW order. Use a rigid transform with no
scale. Here the scene is at identity and the app provides a double-sided material.

```ts
import { Mesh } from 'three';
import { hairStrands, createHairCards, deformHairMesh } from 'three-avbd/cook';

const rest = hairStrands(asset, headPose);
const strands = world.addStrands({ ...rest, contactRadius: .001,
  colliders: [{ a: [0,0,0], radius: .085, attached: true }] });
const initial = await strands.read();
const guides = { ...rest, orientations: initial.orientations };
const { geometry, binding } = createHairCards(guides, .012);
const hair = new Mesh(geometry, material);
scene.add(hair);

// Inside an existing fixed-step loop, once per tick
strands.moveTo(nextHeadPose);
world.step();

// Once per displayed sample, with at most one read outstanding
const sample = await strands.read();
const attr = geometry.getAttribute('position');
deformHairMesh(binding, sample, attr.array as Float32Array);
attr.needsUpdate = true;
geometry.computeVertexNormals();
geometry.computeBoundingSphere();

// On teardown, after the last read
scene.remove(hair);
geometry.dispose();
strands.remove();
```

For a simulated head pass `parent: headBody` to addStrands with a matching rest
pose and omit moveTo. Adjust the example sphere to match the scalp. Add neck and
shoulder capsules where needed. Obstacles attached to the head use local points.
Roots alone do not prevent clipping. Dispose owned resources on errors as well
as normal teardown. See the [moving-root test](../tests-gpu/hair-cook.gpu.test.ts).

## Rig a finished mesh

Replace the card creation line with a clone of the hair geometry transformed to
world rest space. Bake any skin pose first. Use a regular Mesh with identity
transform for the output to avoid applying the skeleton twice.

```ts
import { bindHairMesh } from 'three-avbd/cook';

source.updateWorldMatrix(true, false);
const geometry = source.geometry.clone().applyMatrix4(source.matrixWorld);
const binding = bindHairMesh(guides, geometry.attributes.position.array, .025);
```

Use a packed, noninterleaved Float32 position buffer. A vertex farther than
25 mm from any segment fails this example. Use `binding.worstDistance` to inspect
the fit. If neighbouring locks overlap, pass a fourth argument containing a
zero-based guide index for each vertex. Give both sides of a card the same guide.
Rebind after reordering guides or changing topology. Binding preserves offsets,
UVs and indices. Supplying initial orientations captures twist. Without them the
offset follows the shortest rotation between tangents.

Generated cards are tapered UV ribbons for blocking out a style. Finish with an
artist's strand texture and cutout material or authored mesh. The CPU path reads
back the guide state and updates vertices. For dense crowds, measure that cost
before scaling up. The solver also exposes a borrowed GPU position buffer for
custom rendering. For GPU-resident deformation see below. Automatic strand extraction
from an arbitrary solid hairstyle remains future work.

## Dense hair with GPU deformation

Source addition, December 13. The [Blender sidebar](BLENDER_GROOM.md) validates
guide lengths and units. Export in group order, keeping the two sides of a part
separate. For example, with four guides use `[[0,1],[2,3]]` to avoid generating
ribbons between guides 1 and 2. Each group has at least two indices.

The following replaces the CPU rendering loop above. Use a WebGPU renderer
shared with the World. Take one initial read for twist before the first step.
The CPU does no per-frame vertex deformation or readback.

```ts
import { createHairMesh } from 'three-avbd';
import { createHairFollowers } from 'three-avbd/cook';

const followers = createHairFollowers(guides, [[0,1]], {
  followersPerPair: 10, width: .0015, seed: 27,
  densityVariation: .25, clumping: .6, taper: .95, taperVariation: .1,
});
const view = createHairMesh(renderer, strands, followers.geometry, followers);
scene.add(view.mesh);

// After animating the head and stepping the world, once per displayed frame
view.update();
renderer.render(scene, camera);

// On teardown
scene.remove(view.mesh);
view.dispose();
followers.geometry.dispose();
strands.remove();
```

For a finished mesh, pass its world-space geometry and a single HairBinding
instead of the follower geometry and pair. A fifth argument may supply a
MeshStandardNodeMaterial. The bridge clones it, sets flat shading for moving
triangles and replaces its position node. Use a double-sided material for cards.
Keep the returned mesh at identity. Its CPU geometry remains in the rest pose,
so ordinary Three raycasts do not track deformed hair. Dispose the view before
disposing the renderer. Geometry and the original material remain yours.

Each extra follower adds vertices without adding simulation guides. Start with
a few ribbons per gap. Increase density where the scalp shows through. Strong
clumping pulls tips toward the nearer guide. Do not interpolate across a part or
between disconnected lengths. The followers have no independent collisions.
Rendering quality and real-time budgets require checking on the target device.

For custom renderers, `createHairDeformer(strands, rig)` exposes `output`, a borrowed
GPU buffer of world-space float32 XYZW vertices with W = 1. Call update before
first use and after stepping. It submits one compute pass. The GPU uses 48 bytes
per vertex per influence plus 16 bytes per output vertex, excluding geometry and
guide buffers. Removing strands also disposes attached deformers. Rebuild bindings
when the guide order, topology or rest pose changes.

## Layered hairstyles

Choose a cut and try Shake, Nod and Ambient wind. Use Crop or Waves for brush tools.

| Cut | Guide construction |
| --- | --- |
| [Quiff](../examples/hair.html?groom=quiff) | Swept crest with a narrow side part |
| [Coils](../examples/hair.html?groom=coils) | Helices expand away from the scalp with varying phase and radius |
| [Mohawk](../examples/hair.html?groom=mohawk) | A central ridge tapers into close sides |
| [Pixie](../examples/hair.html?groom=pixie) | Short layers sweep across the crown and taper around the ears |
| [Double buns](../examples/hair.html?groom=buns) | Two banks of guides wind around raised centres. Rest curvature holds the shape without simulated elastics |

[Authored sections](../examples/hair-quiff.ts) keep the two sides of the part
in separate groups, so ribbons never interpolate across it. The 864 guides
use 17 samples each. For a Blender groom, preserve section membership and
order neighbouring roots within each section before generating followers.
The [viewer adapter](../examples/hair-quiff-run.ts) drives 3,317 ribbons and
20,000 fine fibres from the same guides. Only guides simulate contacts.
Followers can intersect the scalp or one another. The example uses generated
curves and does not require Blender.
