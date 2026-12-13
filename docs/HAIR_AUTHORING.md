# From a groom to moving hair in Three.js

Experimental source workflow, 2026-12-13. Start with a small set of root-first curves.
Simulate the guides once and let them drive the denser visible hair. The character,
material, renderer and clock stay in your application.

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
custom rendering. GPU-resident card deformation and automatic strand extraction
from an arbitrary solid hairstyle remain future work.
