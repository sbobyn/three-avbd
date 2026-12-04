/** CPU-only queries against copied static triangle meshes. */
export { StaticQueryScene, boxMesh } from '../queries/scene.ts';
export type { Vec3, QueryStats, MeshInput, CookedMeshInput, MeshHandle, QueryOptions, RayOptions, OverlapOptions, RayHit, OverlapHit, Capsule, CapsuleSweep, CapsuleSweepOptions, CapsuleSweepResult, SphereSweep, SweepHit, SweepResult } from '../queries/scene.ts';
/** Cook a triangle mesh once (weld, clean, flag active edges, build a BVH) and give it to `StaticQueryScene.addCookedMesh`. */
export { cookTriangleMesh } from '../queries/mesh-cook.ts';
export type { CookedMesh, CookInput, CookOptions, CookReport } from '../queries/mesh-cook.ts';
