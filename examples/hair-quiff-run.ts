import { buildHairMesh } from '../src/lib/hair-mesh.ts';
import { createShellFit } from './hair-shell.ts';
import { fitHairShape, type HairShape } from './hair-glb.ts';
import type { LayeredCut } from './hair-layered.ts';
import * as T from 'three/webgpu';
import { storage, uniform, uint } from 'three/tsl';
import { World } from 'three-avbd';
import { createHairFollowers } from 'three-avbd/cook';
import { releaseStorageAttribute } from '../src/lib/storage.ts';
import { DAMPING, DT, HEAD, headCentreAt, pivotAt, REST_POSE, strandColliders } from './hair-scene.ts';
import { guideCount, layeredGroom, guideVerts } from './hair-quiff.ts';
import type { HairRun } from './hair-arms.ts';
import { HAIR_COLOURS } from './hair-look-shading.ts';

export interface LayeredRun extends HairRun {
  layer: T.Mesh;
  detail: string;
  colour(name: string): void;
  update(): void;
}

export async function buildLayeredRun(renderer: T.WebGPURenderer, cut: LayeredCut, shape?: HairShape, turn = 0): Promise<LayeredRun> {
  const { rest, groups, pairs } = layeredGroom(cut);
  const count = guideCount*guideVerts;
  const backend = renderer.backend as unknown as {
    createStorageAttribute(a: T.BufferAttribute): void;
    get(a: T.BufferAttribute): { buffer?: GPUBuffer };
  };
  const attr = new T.StorageInstancedBufferAttribute(new Float32Array(count*4),4);
  const world = await World.create({ renderer, maxBodies: 1, dt: DT });
  let view: ReturnType<typeof buildHairMesh> | undefined, geometry: T.BufferGeometry | undefined;
  let shell: ReturnType<typeof createShellFit> | undefined;
  let dead = false;
  function destroy() {
    if (dead) return;
    dead = true;
    shell?.dispose();
    view?.dispose();
    geometry?.dispose();
    world.destroy();
    releaseStorageAttribute(renderer,attr);
  }
  try {
    backend.createStorageAttribute(attr);
    const positionBuffer = backend.get(attr).buffer;
    if (!positionBuffer) throw new Error('Missing guide storage');
    const set = world.addStrands({ ...rest, positionBuffer, damping: DAMPING, contactRadius: .003,
      friction: .06, colliders: strandColliders(REST_POSE) });
    const guides = { ...rest, orientations: (await set.read()).orientations };
    let binding, detail;
    if (shape) {
      const fit = fitHairShape(shape,guides,turn);
      geometry = fit.geometry;
      binding = fit.binding;
      detail = `${shape.xyz.length/3} imported vertices · max offset ${(binding.worstDistance*1000).toFixed(1)} mm`;
    } else {
      const rig = createHairFollowers(guides, groups,
        { followersPerPair: 4, width: .0018, seed: 21, clumping: .68, densityVariation: .25 });
      geometry = rig.geometry;
      // Darker at the root with subtle, coherent variation across each lock.
      const colors = new Float32Array(rig.blend.length*3);
      const uv = geometry.attributes.uv;
      for (let i = 0; i < uv.count; i++) {
        const value = (.52 + .48*(1-uv.getY(i))) * (.9+.1*Math.sin(Math.floor(i/(2*guideVerts))*17));
        colors.fill(value,i*3,i*3+3);
      }
      geometry.setAttribute('color',new T.BufferAttribute(colors,3));
      binding = rig;
      detail = `${uv.count/(guideVerts*2)} ribbons`;
    }
    const base = new T.MeshStandardNodeMaterial({ vertexColors: !shape, side: T.DoubleSide, roughness: .77 });
    try { view = buildHairMesh(renderer,set,geometry,binding,base); } finally { base.dispose(); }
    if (shape) {
      shell = createShellFit(world.device,view.output,geometry.attributes.position.array);
      shell.update(HEAD,REST_POSE.rotation);
    }
    const layer = view.mesh;
    const points = storage(attr,'vec4',count).toReadOnly();
    const centre = uniform(new T.Vector3(...HEAD)), rotation = uniform(new T.Vector4(0,0,0,1));
    return {
      method: 'S', style: 'swept', guides: guideCount, verts: guideVerts, rest: rest.positions,
      input: { authoredSweep: true, curves: guideCount, verts: guideVerts, pairs, rest: rest.positions,
        point: index => points.element(uint(index)).xyz, headPos: () => centre, headRot: () => rotation },
      layer, detail,
      update() {
        view!.update();
        shell?.update(centre.value.toArray(),rotation.value.toArray());
      },
      colour(name) { layer.material.color.setRGB(...HAIR_COLOURS[name].fibre).multiplyScalar(.36); },
      get error() { return world.error; },
      timestamped: false, queue: world.device.queue, encodeMs: 0, timeSteps() {},
      step(pose, gravity) {
        world.gravity = gravity;
        set.moveTo({ position: pivotAt(pose), rotation: pose.rotation });
        set.setColliders(strandColliders(pose));
        world.step();
        centre.value.fromArray(headCentreAt(pose));
        rotation.value.fromArray(pose.rotation);
      },
      async read() {
        const sample = await set.read();
        const unpack = (a: Float32Array) => a.filter((_,i) => i%4 !== 3);
        return { x: unpack(sample.positions), v: unpack(sample.velocities) };
      },
      destroy,
    };
  } catch (e) { destroy(); throw e; }
}
