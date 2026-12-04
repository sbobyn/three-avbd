// The project page (project.html): what changed recently, what is in development and what comes
// next. Plain data, no imports. Edit here; the page renders it and shows `lastUpdated`.
//
// UPDATE_LOG: from `git log origin/main` (merged pull requests), newest first, plain and factual.
// IN_DEVELOPMENT and UPCOMING: technical, architecture and optimisation work only. By the owner's
// rule, future big features, demos and new simulation types are left out; tests/site.test.ts
// checks both lists against a denylist so this cannot slip back in.

export const lastUpdated = '2026-12-03';

export interface LogEntry {
  /** ISO date the pull requests merged (YYYY-MM-DD). */
  date: string;
  title: string;
  detail: string;
  /** Pull request numbers on GitHub; empty for commits merged without one. */
  prs: number[];
}

export interface RoadmapItem {
  title: string;
  detail: string;
}

export const UPDATE_LOG: LogEntry[] = [
  {
    date: '2026-12-03', title: 'Target groups and pins',
    detail: 'World.addTargets makes a group of targets posed with one call per frame, from 7-number poses or world matrices. World.attach can pin particles to a target and attach a list of particles at once. Experimental.',
    prs: [141, 142],
  },
  {
    date: '2026-12-03', title: 'Particles, distance constraints and kinematic targets',
    detail: 'The 3D solver gained a particle region, distance constraints and kinematic targets, and the World API exposes them: addParticles, addDistanceConstraints, attach and addTarget. Particles collide with rigid bodies. Experimental.',
    prs: [128, 130, 131, 134, 135, 136, 138],
  },
  {
    date: '2026-12-03', title: 'Flag and paper-cases demos',
    detail: 'A particle flag attached to a sprung pole of rigid segments, and a page with the paper’s spring-ratio cases and a switch between AVBD and plain VBD. The 3D GPU benchmark gained particle cases.',
    prs: [137, 139],
  },
  {
    date: '2026-12-03', title: 'Solver split into stages',
    detail: 'The 3D GPU solver sizes its buffers from one descriptor table and is split into storage, topology, solve and collision stages; solver.buffers() hands out the live buffers with a generation number. The 2D GPU solver uses the same structure.',
    prs: [118, 120, 123, 124, 126, 127, 129, 132, 133],
  },
  {
    date: '2026-12-03', title: 'Deepest box witness option',
    detail: 'An opt-in solver parameter that keeps the deepest new box-face contact from being replaced by an older friction anchor. Off by default.',
    prs: [70],
  },
  {
    date: '2026-12-03', title: 'Skeleton coupling design',
    detail: 'A design proposal for bone-driven targets, capsule proxies and particle-to-bone attachments.',
    prs: [140],
  },
  {
    date: '2026-12-02', title: 'Scene specs, backend contract and trial harness',
    detail: 'Every 3D and 2D scene is described by a scene spec; AVBD and Rapier run through one backend contract; comparison trials are written to disk and run from Node. The 3D playground loads its scenes from specs.',
    prs: [104, 105, 106, 107, 108, 109, 110, 112, 113, 114, 115, 116, 121],
  },
  {
    date: '2026-11-10', title: 'Sensors, gravity scale, damping and world-point joints',
    detail: 'Bodies can be sensors that report overlaps without pushing back, scale their gravity and damp their velocity; ball joints can hold a body to a fixed point in the world (opt-in).',
    prs: [89, 93, 96, 97, 98, 99],
  },
  {
    date: '2026-11-10', title: 'Diagnostics',
    detail: 'World.droppedTime reports update time the step limit discarded; startup phases are measured; a repeatability probe compares runs of the public World.',
    prs: [83, 88, 91, 92],
  },
  {
    date: '2026-11-09', title: 'Demo gallery and pose playback',
    detail: 'One searchable page lists every demo, scene, comparison and benchmark. A new example plays back a pose track captured in Node. World checks its inputs before changing anything.',
    prs: [79, 80, 81, 82],
  },
  {
    date: '2026-11-08', title: 'Rapier and AVBD interlocking study',
    detail: 'The same interlocking sculpture built in Rapier and in three-avbd, with pose-quality observations.',
    prs: [74, 75],
  },
  {
    date: '2026-11-02', title: 'Body lifecycle, body pools and Rapier comparison',
    detail: 'Bodies can be enabled, disabled and reset; fixed-storage worlds and three-avbd/pool recycle bodies. A side-by-side Rapier comparison page and small SDF examples were added.',
    prs: [59, 61, 62, 65],
  },
];

export const IN_DEVELOPMENT: RoadmapItem[] = [
  { title: 'Skeleton coupling', detail: 'Bone-driven kinematic targets, pins and a capsule shape, so an animated skeleton can push and hold simulated bodies and particles. Target groups and pins are on main; the capsule shape is next.' },
  { title: '3D hinge joints', detail: 'A joint that turns about one axis, with angle limits and motors.' },
  { title: 'Query snapshot', detail: 'An explicit, step-stamped copy of body poses that answers rays, overlaps and sweeps synchronously.' },
  { title: 'Sleeping and fewer dispatches', detail: 'A design for letting resting bodies sleep and for reducing the compute dispatches each step makes.' },
];

export const UPCOMING: RoadmapItem[] = [
  { title: 'Fewer compute dispatches per step', detail: 'Merge and skip passes so each step costs the GPU less fixed overhead.' },
  { title: 'Sleeping', detail: 'Skip bodies that have come to rest until something touches them.' },
  { title: 'Measurements on older hardware', detail: 'Measure on an Apple M1 and an NVIDIA GTX 1080, the performance targets; there are no measurements on either yet.' },
  { title: 'Static triangle-mesh colliders', detail: 'Let moving bodies collide with fixed triangle meshes, such as level geometry.' },
  { title: 'Continuous collision detection', detail: 'Stop fast bodies passing through thin walls between steps.' },
  { title: 'World save and load', detail: 'Save a World’s state and restore it later.' },
  { title: 'Debug kit and UI kit interfaces', detail: 'Interfaces for drawing debug views (contacts, joints) and for building control panels over a World.' },
  { title: 'Versioning policy and the next npm release', detail: 'A stable versioning policy, then publish the current source to npm (the registry has 0.3.0).' },
];
