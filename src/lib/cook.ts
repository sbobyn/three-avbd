// three-avbd/cook (docs/MESH_INGEST_DESIGN.md, STE-3770): from a render mesh to a collider the World already
// collides, cheapest first: a fitted box, the smallest sphere, a fitted capsule or a convex hull, each with the
// mesh's own mass properties and a report of what it lost. Plain CPU code with no dependency beyond three.js (the
// preview and mesh adapters); nothing here touches a GPU, so it runs the same in Node, a page or a worker.

export { cookCollider, colliderBody, addCollider, poolTemplate, bodyPose, bodySize, colliderMass, COOK_LEVELS } from '../cook/collider.ts';
export type { CookLevel, CookFit, CookOptions, ResolvedCookOptions, CookedCollider, ColliderReport, ColliderBody, ColliderBodyOptions, ColliderWorld, UnitMass } from '../cook/collider.ts';
export { meshMassProperties } from '../cook/mesh.ts';
export type { CookSource, MeshArrays, GeometryLike, MeshMassReport, MeshTopology, SolidMass } from '../cook/mesh.ts';
export type { ColliderShape, Frame, SurfaceReport } from '../cook/report.ts';
export { colliderGeometry, colliderPreview, bodyMeshGeometry } from '../cook/preview.ts';
export type { ColliderPreviewOptions } from '../cook/preview.ts';
export { colliderSidecar, sidecarToJSON, readColliderSidecar, sidecarName, ColliderSidecarError, SIDECAR_FORMAT, SIDECAR_VERSION, COOKER_VERSION } from '../cook/sidecar.ts';
export type { ColliderSidecar, SidecarCollider } from '../cook/sidecar.ts';
export { bindSurface } from '../cook/surface-binding.ts';
export { cookRagdoll, fitBoneProxies } from '../cook/bone-proxies.ts';
export { cookConvexVolume } from '../cook/soft-volume.ts';
export { addPhysicsMesh, preparePhysicsMesh, readPhysicsMesh } from '../cook/physics-mesh.ts';
export type { PhysicsMesh, PhysicsMeshRecipe, PhysicsMeshOptions, PreparedPhysicsMesh } from '../cook/physics-mesh.ts';
export { cookPhysicsGLB } from '../cook/glb.ts';
export { characterMaterial, cookCharacter, cookCharacterGLB, addCharacterPhysics } from '../cook/character.ts';
export type { CharacterAsset, CharacterRecipe, CharacterRegion, CharacterPhysics } from '../cook/character.ts';
export { cookHairGuides, hairStrands } from '../cook/hair.ts';
export type { HairAsset, HairOptions } from '../cook/hair.ts';
export { bindHairMesh, deformHairMesh } from '../cook/hair-binding.ts';
export type { HairBinding } from '../cook/hair-binding.ts';
export { createHairCards } from '../cook/hair-cards.ts';
export { createHairFollowers } from '../cook/hair-followers.ts';
export type { HairFollowerOptions } from '../cook/hair-followers.ts';
