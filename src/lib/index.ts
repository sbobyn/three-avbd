// three-avbd: GPU rigid-body physics for Three.js (WebGPU), on Augmented Vertex Block Descent
// (Giles, Diaz and Yuksel, SIGGRAPH 2025). See docs/API.md.

export type { StrandOptions, StrandSet, StrandPose, StrandObstacle, StrandRead, StrandSelfContactOptions, StrandContactCounters } from './strands.ts';
export { World, Body, Joint, WorldJoint, recommendedLimits } from './world.ts';
export type { ReadResult, ContactStorageStats, StepOptions, WorldOptions, SdfBodyBinding, BodyState, BodyOptions, BoxOptions, SphereOptions, CapsuleOptions, CylinderOptions, ConeOptions, HullOptions, CompoundOptions, RayHit, RaycastOptions, JointOptions, HingeMotor, HingeVelocityMotor, HingePositionMotor, SliderMotor, SliderVelocityMotor, SliderPositionMotor, SwingTwistLimits, SwingTwistInfo, WorldJointOptions, SpringOptions, ContactEvent, ContactForceEvent, SleepStats, Vec3, Quat } from './world.ts';
export type { DeepContacts } from '../avbd3d/gpu/wgsl-deep-contacts.ts';
export type { SleepParams } from '../avbd3d/ref/sleep.ts';
export type { RestitutionCombine } from '../avbd3d/ref/restitution.ts';
export type { FrictionCombine } from '../avbd3d/ref/friction-combine.ts';
export type { WorldSnapshot, WorldSnapshotHeader } from './snapshot.ts';
// Scene specs (STE-3346): World.load's input and its handles; the format is docs/SCENE_SPEC.md
export { validateSceneSpec, sceneSpecToJSON, sceneSpecFromJSON, sceneHash, sceneSpecVersion, SCENE_SPEC_VERSION, SCENE_SPEC_VERSION_DEFORMABLES, SCENE_SPEC_VERSION_SKELETON, SCENE_SPEC_VERSION_WORLD } from '../scene/spec.ts';
export type { SceneSpec, SceneSpec3D, SceneSpec2D, BodySpec3D, BodySpec2D, HullSpec, SdfSpec, FieldSpec, JointSpec3D, SpringSpec3D, HingeSpec3D, SwingTwistSpec, MeshSpec, HeightfieldSpec, CompoundSpec, CompoundPartSpec, IgnoreCollisionSpec, ConstraintSpec3D, ConstraintSpec2D, RowSpec2D, Rows, ParticleSpec, BlockRef, ElementSpec, TwoEndedElementSpec, DistanceElementSpec, AttachmentElementSpec, BendingElementSpec, AeroElementSpec, WindSpec, SkinSpec, MaterialSpec, TrackSpec, TargetSpec, TargetGroupSpec, ParticleSetSpec, DriveSpec, SpawnSpec, Quat4 } from '../scene/spec.ts';
export type { SceneWorld, SceneLoadOptions, SceneWorldOptions, SceneAssets, SceneAssetProblem } from '../scene/world3d.ts';
// Scene assets (STE-3733): what a spec's meshes and heightfields name by id and hash
export { SceneAssetError } from '../scene/world3d.ts';
export { sceneAssetHash } from '../scene/asset-hash.ts';
export type { SceneAsset, MeshAsset, HeightfieldAsset } from '../scene/asset-hash.ts';
export type { DescribeOptions, DescribeGap } from './describe.ts';
export type { CompoundPart, BoxPart, SpherePart, CapsulePart, HullPart } from './compound.ts';
export type { StaticMeshGeometry, StaticMeshArrays, StaticMeshBufferGeometry, StaticMeshOptions, StaticMeshInfo } from './static-mesh.ts';
export type { HeightfieldOptions, HeightfieldInfo } from './heightfield.ts';
export type { CookReport } from '../queries/mesh-cook.ts';
export { BodyMesh, ParticleMesh, ClothMesh, TetMesh, TET_ATTRIBUTES, hullGeometry } from './mesh.ts';
// Collider outlines from the last read (STE-3288, 2026-12-10): a debug render, as Rapier's
export { DebugColliders } from './debug-colliders.ts';
export type { DebugCollidersOptions, ColliderShape } from './debug-colliders.ts';
export { Cloth } from './cloth.ts';
export { ParticleSet, DistanceConstraints, Attachment, Target, TargetGroup } from './particles.ts';
export type { RodElements, RodOptions, TetElements, TetOptions, AeroElements, AeroOptions, BendingElements, ParticleOptions, DistanceEnd, DistanceOptions, BendingOptions, AttachOptions, TargetPose, Skin, AttachmentSkin, AttachmentInfluence } from './particles.ts';
export { SkeletonBinding } from './skeleton-binding.ts';
export type { SkeletonBindingOptions, SkeletonSkin, SkeletonAttachOptions, ProxySpec, CapsuleProxy, SphereProxy, BoxProxy, BoneRef } from './skeleton-binding.ts';
export type { Ray } from '../avbd3d/gpu/raycast.ts';
// A walking character over query snapshots (STE-3787)
export { CharacterController } from './character.ts';
export type { CharacterOptions, CharacterInput, CharacterGround } from './character.ts';
export { QuerySnapshot, QuerySnapshotStaleError, QuerySnapshotDisposedError } from './query-snapshot.ts';
export type { QuerySnapshotOptions, QueryShape, QuerySphere, QueryBox, QueryCapsule, SweepShape, QueryPose, QueryFilter, ListQueryOptions, ClosestPointOptions, SnapshotBodyRef, SnapshotRayHit, SnapshotOverlapHit, SnapshotSweepHit, SnapshotClosestHit, SnapshotContact, SnapshotList } from './query-snapshot.ts';
export { coneHull, convexHull, cylinderHull, type HullShape } from '../avbd3d/shapes.ts';
export { latticeTets, snhParameters } from '../avbd3d/ref/tet.ts';
export type { BodyMeshOptions, ParticleMeshOptions, ClothMeshOptions, TetMeshOptions } from './mesh.ts';
export type { ClothOptions, ClothPaintOptions, ClothPaint, ClothSkin, ClothMatrix, ClothConstraints, ClothBending } from './cloth.ts';
export type { TetherRest } from './cloth-tethers.ts';
export type { ClothTopology } from './cloth-topology.ts';

export type { SdfBroadphaseOptions } from '../avbd3d/gpu/sdf-broadphase.ts';

export type { BodyDamping, DampingOptions } from './world-validation.ts';

export { deviceCapabilities } from './capabilities.ts';
export type { DeviceCapabilities, WorldCapabilities } from './capabilities.ts';

export { BodyLifecycleError, BodyDisabledError, UnsupportedLifecycleError } from './lifecycle.ts';

export { StorageCapacityError, StorageLimitError, STORAGE_FLOORS } from '../avbd3d/gpu/storage-budget.ts';
export type { WorldStorageOptions, AdaptiveStoragePerBody, FixedStoragePlan, StorageResource } from '../avbd3d/gpu/storage-budget.ts';
export { createHairDeformer } from './hair-deformation.ts';
export type { HairRig } from './hair-deformation.ts';
export { createHairMesh } from './hair-mesh.ts';
