// What the library on `main` supports, for the home page (index.html). Plain data, no imports.
// One line per feature: when something lands on main, add or move its line. Keep every claim
// to what `main` has (docs/API.md, src/lib/capabilities.ts, the gallery's `experimental` flags);
// no performance numbers here (tests/site.test.ts checks this file's shape).

export type FeatureStatus = 'available' | 'experimental' | 'unsupported';

export interface Feature {
  status: FeatureStatus;
  /** A few words naming the feature. */
  title: string;
  /** One sentence: what it does, or what is missing. */
  detail: string;
  /** A reference on GitHub, if one explains it. */
  doc?: string;
}

export const FEATURE_GROUPS: { status: FeatureStatus; title: string; blurb: string }[] = [
  { status: 'available', title: 'Available now', blurb: 'In the source on main (0.4.0, not yet on npm).' },
  { status: 'experimental', title: 'Experimental', blurb: 'On main and usable; the API and behaviour may change.' },
  { status: 'unsupported', title: 'Not supported', blurb: 'Missing today. Some are on the project page as in development or upcoming.' },
];

const DOCS = 'https://github.com/sbobyn/three-avbd/blob/main/docs/';

export const FEATURES: Feature[] = [
  { status: 'available', title: 'Boxes, spheres and convex hulls', detail: 'Hulls collide as hulls on devices that allow nine storage buffers per shader stage, otherwise as their bounding box.', doc: `${DOCS}API.md#bodies` },
  { status: 'available', title: 'Friction, density and collision groups', detail: 'Per-body friction and density, and 32 collision groups set as bitmasks.', doc: `${DOCS}API.md#bodies` },
  { status: 'available', title: 'Fixed, ball and spring joints', detail: 'Joints can break at a force, or yield and stay bent (plastic joints); world-point ball joints are opt-in.', doc: `${DOCS}API.md#joints` },
  { status: 'available', title: 'Forces, impulses and kinematic bodies', detail: 'Push bodies with impulses, forces and torques; move fixed bodies with moveTo and they carry what they touch.', doc: `${DOCS}API.md#bodies` },
  { status: 'available', title: 'Raycasts and contact events', detail: 'GPU raycasts against boxes, spheres and hulls, and begin and end contact events, both returned asynchronously.', doc: `${DOCS}API.md#queries-02` },
  { status: 'available', title: 'Sensors and trigger zones', detail: 'Box, sphere and hull sensors that report overlaps without pushing back, on the standard collision backend.', doc: `${DOCS}USER_GUIDE.md#sensors-and-trigger-zones` },
  { status: 'available', title: 'Gravity scale and damping per body', detail: 'Each body can scale gravity and damp its linear and angular velocity.', doc: `${DOCS}USER_GUIDE.md#per-body-gravity-scale` },
  { status: 'available', title: 'Body lifecycle and pools', detail: 'Enable, disable, reset and remove bodies with slot reuse; fixed-storage worlds recycle bodies through three-avbd/pool.', doc: `${DOCS}BODY_LIFECYCLE.md` },
  { status: 'available', title: 'Static triangle-mesh queries', detail: 'Rays, sphere and capsule overlaps and sweeps against static meshes on the CPU, with no GPU (three-avbd/queries).', doc: `${DOCS}QUERIES.md` },
  { status: 'available', title: 'Drawing from the GPU buffer', detail: 'BodyMesh draws bodies with Three.js straight from the solver’s buffer, with no copy back to the CPU.', doc: `${DOCS}API.md#drawing-bodymesh` },
  { status: 'available', title: 'Headless and advanced use', detail: 'Run a World in Node through Dawn, or write your own compute passes over the solver’s buffers (three-avbd/advanced).', doc: `${DOCS}API.md#package` },
  { status: 'experimental', title: 'Nonconvex SDF collisions', detail: 'Signed-distance-field shapes such as rings, gears and hollow bodies, from analytic fields or baked meshes (three-avbd/sdf).', doc: `${DOCS}SDF_WORLD.md` },
  { status: 'experimental', title: 'Particles and distance constraints', detail: 'Particle sets joined by soft or hard distance constraints; particles collide with rigid bodies, not with each other.', doc: `${DOCS}API.md#particles-distance-constraints-and-targets-d1-7-2026-12-03-ste-3654` },
  { status: 'experimental', title: 'Kinematic targets', detail: 'Targets you move each frame carry attached particles and drive fixed bodies along their path.', doc: `${DOCS}API.md#particles-distance-constraints-and-targets-d1-7-2026-12-03-ste-3654` },
  { status: 'experimental', title: 'Target groups and pins', detail: 'Pose a group of targets with one call per frame, from poses or world matrices, and pin particles to a target.', doc: `${DOCS}API.md#target-groups-d2-1-2026-12-03-ste-3655` },
  { status: 'experimental', title: 'Deepest box contact witness', detail: 'An opt-in solver parameter that keeps the deepest new box-face contact from being replaced by an older friction anchor.', doc: `${DOCS}BOX_DEPTH_WITNESS_2026-11-03.md` },
  { status: 'unsupported', title: 'No CPU or WebGL fallback', detail: 'The library needs a WebGPU device; without one it does not run.' },
  { status: 'unsupported', title: 'No sleeping yet', detail: 'Resting bodies are solved every step.' },
  { status: 'unsupported', title: 'No hinge joints, limits or motors yet', detail: 'Joints are fixed, ball or spring; none limits or drives an angle.' },
  { status: 'unsupported', title: 'No capsule or triangle-mesh colliders yet', detail: 'Moving bodies are boxes, spheres, hulls or experimental SDF shapes; capsules exist only in the CPU static queries.' },
  { status: 'unsupported', title: 'No continuous collision detection', detail: 'A fast body can pass through a thin wall in one step; a smaller time step is the remedy.' },
  { status: 'unsupported', title: 'No compound bodies or restitution', detail: 'A body has one shape, and there is no bounciness setting.' },
  { status: 'unsupported', title: 'No world save and load', detail: 'Physics state lives on the GPU for the session; nothing saves a World to restore it later.' },
  { status: 'unsupported', title: 'No cross-device determinism', detail: 'Results can differ between GPUs, browsers and drivers.' },
];
