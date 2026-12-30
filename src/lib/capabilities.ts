/** Capabilities of a supplied device, using negotiated device limits, never adapter limits. */
export interface DeviceCapabilities {
  readonly maxStorageBuffersPerShaderStage: number;
  readonly standardHullCollisions: boolean;
}

/** CPU-only preflight; does not request a device or allocate GPU resources. */
export function deviceCapabilities(device: { readonly limits: Pick<GPUSupportedLimits, 'maxStorageBuffersPerShaderStage'> }): Readonly<DeviceCapabilities> {
  const maxStorageBuffersPerShaderStage = device.limits.maxStorageBuffersPerShaderStage;
  return Object.freeze({ maxStorageBuffersPerShaderStage, standardHullCollisions: maxStorageBuffersPerShaderStage >= 9 });
}

/** Immutable observation of the currently installed collision backend. Re-read after switching. */
export interface WorldCapabilities extends DeviceCapabilities {
  readonly bodyActivation: boolean;
  readonly bodyReset: boolean;
  /** BodyPool (three-avbd/pool): a fixed-storage World on built-in standard collisions. */
  readonly bodyPooling: boolean;
  /** Island sleeping (WorldOptions.sleep): made with it, on the standard backend with the built-in shaders and adaptive storage. */
  readonly nativeSleeping: boolean;
  readonly lifecycleAbi: 1;
  readonly backend: 'standard' | 'sdf' | 'custom';
  /** Standard hull SAT only; SDF hull bodies require explicit fields. */
  readonly hullCollisions: 'native' | 'box-fallback' | 'explicit-sdf-field' | 'unknown';
  readonly boxes: boolean;
  readonly spheres: boolean;
  readonly sdfFields: boolean;
  /**
   * Capsules (World.addCapsule): fixed, kinematic and dynamic, collided against boxes, spheres,
   * particles and capsules, and hit by raycasts. The standard backend with built-in shaders only; SDF
   * collisions refuse them.
   */
  readonly capsules: boolean;
  /**
   * Capsule-hull pairs are never collided: a World refuses capsules while native hulls are live or
   * reserved, and native hulls while capsules are live (where hulls fall back to boxes, they collide
   * with capsules as boxes).
   */
  readonly capsuleHullCollisions: false;
  /**
   * Compound bodies (World.addCompound, STE-3343 WC-10): box, sphere, capsule and hull parts (hull parts as hulls on
   * every device, never meeting capsules), collided against floors, boxes, spheres, capsules, particles, other
   * compounds, static meshes and heightfields and hit by raycasts. The standard backend with built-in shaders on
   * adaptive storage; native hulls are refused alongside them until a later WC-10 slice, and sensors as for meshes.
   */
  readonly compounds: boolean;
  /**
   * Static triangle meshes (World.addStaticMesh, STE-3343 WC-4): fixed, collided against spheres, particles,
   * capsules (WC-5), boxes and hulls (WC-6) and hit by raycasts. The standard backend with
   * built-in shaders on adaptive storage; SDF collisions, a collision backend, custom shaders, fixed
   * storage and sensors refuse them.
   */
  readonly staticMeshes: boolean;
  /**
   * Heightfields (World.addHeightfield, STE-3343 WC-8): fixed, collided against spheres, capsules, boxes, hulls
   * and particles, hit by raycasts and answered by query snapshots. Where
   * `staticMeshes` is: they share the geometry path and its refusals.
   */
  readonly heightfields: boolean;
  readonly sensors: boolean;
  /** Body gravityScale on built-in solve shaders, independent of the collision backend. */
  readonly gravityScale: boolean;
  /** Body damping on built-in solve shaders, independent of the collision backend (as gravityScale). */
  readonly damping: boolean;
  /**
   * Particles, distance constraints and attachments (World.addParticles): a World made with
   * maxParticles, on adaptive storage, built-in shaders and the standard backend (particles
   * collide through the built-in narrowphase only; fixed storage, custom shaders and SDF refuse them).
   */
  readonly particles: boolean;
  /** Kinematic targets (World.addTarget): a World made with maxTargets, on adaptive storage and built-in shaders, outside SDF. */
  readonly targets: boolean;
  /** Hinge joints with limits and velocity motors (addJoint type 'hinge'): built-in shaders and the standard backend; SDF refuses them. */
  readonly hinges: boolean;
  /** Slider joints with limits and motors (addJoint type 'slider', STE-3339): as `hinges`. */
  readonly sliders: boolean;
  /** Ball joints with swing-twist limits (addJoint type 'ball', `swingTwist`, STE-3697): as `hinges`. */
  readonly swingTwist: boolean;
}

/** @internal Pure backend decision, also used for CPU limit-boundary tests. */
export function worldCapabilities(device: DeviceCapabilities, backend: WorldCapabilities['backend'], hulls: boolean, customShaders = false, fixedStorage = false, bodyAux = !customShaders, nativeSensors = !customShaders, particles = false, targets = false, sleeping = false): Readonly<WorldCapabilities> {
  return Object.freeze({ ...device, backend,
    bodyActivation: backend === 'standard' && !customShaders, bodyReset: backend === 'standard' && !customShaders,
    bodyPooling: fixedStorage && backend === 'standard' && !customShaders, nativeSleeping: sleeping && backend === 'standard' && !customShaders && !fixedStorage, lifecycleAbi: 1,
    hullCollisions: backend === 'sdf' ? 'explicit-sdf-field' : backend === 'custom' ? 'unknown' : hulls ? 'native' : 'box-fallback',
    boxes: backend !== 'custom', spheres: backend !== 'custom', sdfFields: backend === 'sdf',
    capsules: backend === 'standard' && !customShaders, capsuleHullCollisions: false,
    compounds: backend === 'standard' && !customShaders && !fixedStorage,
    staticMeshes: backend === 'standard' && !customShaders && !fixedStorage,
    heightfields: backend === 'standard' && !customShaders && !fixedStorage, sensors: backend === 'standard' && !customShaders && nativeSensors,
    gravityScale: !customShaders && bodyAux,
    damping: !customShaders && bodyAux,
    particles: particles && backend === 'standard' && !customShaders && !fixedStorage,
    targets: targets && backend === 'standard' && !customShaders && !fixedStorage,
    hinges: backend === 'standard' && !customShaders,
    sliders: backend === 'standard' && !customShaders,
    swingTwist: backend === 'standard' && !customShaders,
  });
}

/** @internal Run before renderer attributes or solver buffers are allocated. */
export function checkRequiredHulls(device: DeviceCapabilities, requireHulls = false): void {
  if (requireHulls && !device.standardHullCollisions) {
    throw new Error('World.create: requireHulls needs maxStorageBuffersPerShaderStage >= 9 on the supplied GPUDevice; request that limit when creating the renderer/device');
  }
}
