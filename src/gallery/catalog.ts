// The examples gallery (examples/index.html): every page, scene collection and command, as plain
// data. Deliberately imports nothing: the gallery must load without the solver, Three.js, Rapier
// or a GPU device. tests/gallery.test.ts checks this list against the real scene registries
// (src/avbd2d/sim.ts, src/avbd3d/sim.ts via src/ui/scene-menu.ts, src/comparison/scenes.ts,
// src/sdf-released/scenes.ts) and the Vite page inputs, so a new scene without an entry fails.
//
// Links are relative to /examples/index.html. Only query parameters the pages actually read are
// used: `?scene=` on the 3D (/) and 2D (/2d.html) viewers and on compare-side.html. Pages without
// a deep link (sdf.html, sdf-released.html, compare.html) list their contents with a `pick` hint.

export type GroupId = 'fabric' | 'soft' | 'contacts' | 'joints' | 'large' | 'sdf' | 'rapier' | 'library' | 'research';
/** How you use it: an interactive scene, a page that prints a result, a measuring tool, a terminal command, or a written guide. */
export type Kind = 'playable' | 'headless' | 'diagnostic' | 'benchmark' | 'command' | 'guide';
export type Engine = 'avbd' | 'rapier';
/** What it needs: WebGPU; WebGPU for the large scenes but CPU for the small ones; Node (no GPU); Node with headless Dawn; nothing (a static page). */
export type Requirement = 'webgpu' | 'webgpu-or-cpu' | 'node' | 'node-gpu' | 'none';

export interface Group { id: GroupId; title: string; blurb: string }

/** A named scene or preset inside an entry: a direct link when the page reads one, else where to pick it. */
export interface Item {
  label: string;
  href?: string;
  /** Searchable names the item also covers, e.g. the body-count variants of one comparison family. */
  covers?: string[];
  /** A very large scene: the link opens it paused and the chip is marked (see HEAVY_NOTE). */
  heavy?: boolean;
}

/** Shown with any entry that has heavy items. Paused does not bound the cost: the scene is still built in full. */
export const HEAVY_NOTE = 'Fast impacts open paused for single stepping. Marked heavy: opens paused, but the whole scene is still built. Memory and time on your device are not qualified.';

export interface Link { label: string; href: string; note?: string }

export interface Entry {
  id: string;
  title: string;
  /** One concrete sentence: what to try and what it shows. */
  description: string;
  /** Copyable public-entry example, independent of its display topic. */
  libraryExample?: boolean;
  group: GroupId;
  kind: Kind;
  engines: Engine[];
  requires: Requirement;
  /** Under active development; behaviour and API may change. */
  experimental?: boolean;
  /** Built and reachable by its URL, but not shown in the gallery (its headline behaviour falls short). */
  unlisted?: boolean;
  /** 2D or 3D, where it matters. */
  dimension?: '2D' | '3D';
  /** Primary action. Absent for commands, which show `command` instead. */
  href?: string;
  command?: string;
  /** Repository source path (shown as a "source" link). */
  source?: string;
  /** Original source illustration retained for design history. Cards use captures or text. */
  thumb: string;
  thumbKind: 'capture' | 'resource';
  thumbAlt: string;
  items?: Item[];
  /** Hint shown above `items` when they cannot be linked directly. */
  pick?: string;
  links?: Link[];
  /** Honest limits worth reading before drawing conclusions. */
  limits?: string;
  /** Paired study: the same physical intent built in each engine. */
  pair?: { rapier: string; avbd: string };
}

export const GROUPS: Group[] = [
  { id: 'contacts', title: 'Contacts and stacks', blurb: 'Balance stacks, slide objects down slopes and test fitted colliders.' },
  { id: 'joints', title: 'Joints, springs and breaking', blurb: 'Ropes, bridges, springs and joints that snap or bend and stay bent.' },
  { id: 'fabric', title: 'Cloth and hair', blurb: 'Bend, stretch and layer fabric, or move a head of hair in the wind.' },
  { id: 'soft', title: 'Soft bodies', blurb: 'Explore deformation, elasticity and recovery in tetrahedral meshes.' },
  { id: 'large', title: 'Large GPU scenes', blurb: "The paper's big scenes, scale tests and scenes you size yourself. Most need WebGPU." },
  { id: 'sdf', title: 'Nonconvex SDF collisions', blurb: 'Rings, gears and hollow shapes that keep their holes. Experimental.' },
  { id: 'rapier', title: 'Rapier comparisons', blurb: 'The same intent in Rapier and three-avbd. Check quality first; timings come second.' },
  { id: 'library', title: 'Build with the library', blurb: 'Start a project, manage bodies and save or replay a scene.' },
  { id: 'research', title: 'Results and benchmarks', blurb: "Timing tools and recorded results against the paper's figures." },
];

export const KIND_LABELS: Record<Kind, string> = {
  playable: 'Playable', headless: 'Headless', diagnostic: 'Diagnostic', benchmark: 'Benchmark', command: 'Command', guide: 'Guide',
};
export const ENGINE_LABELS: Record<Engine, string> = { avbd: 'three-avbd', rapier: 'Rapier' };
export const REQUIREMENT_LABELS: Record<Requirement, string> = {
  webgpu: 'WebGPU', 'webgpu-or-cpu': 'Small scenes: CPU physics available', node: 'Node, no GPU', 'node-gpu': 'Node + headless WebGPU', none: 'No GPU needed',
};

const scene3D = (name: string): Item => ({ label: name, href: `../index.html?scene=${encodeURIComponent(name)}` });
const scene2D = (name: string): Item => ({ label: name, href: `../2d.html?scene=${encodeURIComponent(name)}` });
/** A comparison case: the searchable case ID selects exactly the linked input. */
const side = (label: string, scene: string): Item => {
  const heavy = isHeavyCase(scene);
  // At 240 m/s the grazing sphere crosses the box in a single frame. Let visitors step through.
  const inspect = scene.startsWith('impact-') && scene !== 'impact-train';
  return { label, href: `../compare-side.html?scene=${scene}${heavy || inspect ? '&paused=1' : ''}`, covers: [scene], ...(heavy ? { heavy } : {}) };
};
/** Comparison cases of 9k bodies and up (rest-grid-10k, pile-10k, ring-9k, ring-110k...), named by their `Nk` count. */
export function isHeavyCase(id: string): boolean {
  const thousands = /-(\d+)k(?:-|$)/.exec(id);
  return thousands !== null && Number(thousands[1]) >= 9;
}
const GITHUB = 'https://github.com/sbobyn/three-avbd/blob/main/';
const TWO_D_LIMITS = "The 2D solver is a TypeScript port of the authors' 2D demo for study, with a GPU backend. It is not part of the published three-avbd package, which is 3D.";
export const sourceUrl = (path: string) => GITHUB + path;

export const ENTRIES: Entry[] = [
  // Start here (see FEATURED) is drawn from these entries; every entry belongs to one group.
  {
    id: 'playground-3d', title: '3D physics playground', group: 'contacts', kind: 'playable', engines: ['avbd'], requires: 'webgpu-or-cpu', dimension: '3D',
    description: 'Drag blocks, press Space to fire a cannonball and switch scenes from the menu. A one-time GPU speed check picks the opening scene: a 28,000-brick ring, a 2,000-body wall or a Pyramid.',
    href: '../index.html', source: 'src/app3d/main.ts', thumb: 'playground-3d.svg', thumbKind: 'capture',
    thumbAlt: 'Coloured blocks stacked in a pyramid with a cannonball flying towards it',
  },
  {
    id: 'contacts-3d', title: 'Stacks and friction in 3D', group: 'contacts', kind: 'playable', engines: ['avbd'], requires: 'webgpu-or-cpu', dimension: '3D',
    description: 'Put a heavy block on a light one in Stack Ratio, or watch boxes hold and slide on Static and Dynamic Friction slopes.',
    href: '../index.html?scene=Pyramid', source: 'src/avbd3d/ref/scenes.ts', thumb: 'contacts-3d.svg', thumbKind: 'capture',
    thumbAlt: 'A tall stack with a large block resting on a small one, beside boxes on a slope',
    items: ['Pyramid', 'Stack', 'Stack Ratio', 'Dynamic Friction', 'Static Friction'].map(scene3D),
  },
  {
    id: 'contacts-2d', title: 'Stacks and friction in 2D', group: 'contacts', kind: 'playable', engines: ['avbd'], requires: 'webgpu-or-cpu', dimension: '2D',
    description: "The authors' 2D demo ported to TypeScript: build a house of cards, then switch the backend between CPU and GPU to compare.",
    href: '../2d.html?scene=Cards', source: 'src/avbd2d/ref/scenes.ts', thumb: 'contacts-2d.svg', thumbKind: 'capture',
    thumbAlt: 'A flat 2D pyramid of boxes next to a leaning house of cards',
    items: ['Pyramid', 'Cards', 'Stack', 'Stack Ratio', 'Dynamic Friction', 'Static Friction'].map(scene2D),
    limits: TWO_D_LIMITS,
  },
  {
    id: 'joints-3d', title: 'Ropes, bridges and breakable joints', group: 'joints', kind: 'playable', engines: ['avbd'], requires: 'webgpu-or-cpu', dimension: '3D',
    description: 'Hang a heavy block on a rope, load a bridge, snap a Breakable chain or bend the Plastic Beam until it stays bent.',
    href: '../index.html?scene=Bridge', source: 'src/avbd3d/ref/scenes.ts', thumb: 'joints-3d.svg', thumbKind: 'capture',
    thumbAlt: 'A plank bridge sagging between two posts, with a broken chain hanging beside it',
    items: ['Rope', 'Heavy Rope', 'Bridge', 'Breakable', 'Plastic Beam', 'Spring', 'Spring Ratio', 'Soft Body'].map(scene3D),
    limits: 'Soft Body is a grid of rigid boxes held by soft joints, not a continuum or finite-element soft body. The scene names follow the AVBD demos.',
  },
  {
    id: 'joints-2d', title: 'Ropes, nets and motors in 2D', group: 'joints', kind: 'playable', engines: ['avbd'], requires: 'webgpu-or-cpu', dimension: '2D',
    description: 'Shake a Net, drive the Motor, or break a jointed block apart in Fracture. Drag any body to pull it.',
    href: '../2d.html?scene=Rope', source: 'src/avbd2d/ref/scenes.ts', thumb: 'joints-2d.svg', thumbKind: 'capture',
    thumbAlt: 'A 2D net of jointed nodes sagging under a weight, next to a spinning motor',
    items: ['Rope', 'Heavy Rope', 'Hanging Rope', 'Rod', 'Spring', 'Spring Ratio', 'Soft Body', 'Joint Grid', 'Net', 'Motor', 'Fracture'].map(scene2D),
    limits: `Soft Body is a grid of rigid boxes held by soft joints, not a continuum soft body. ${TWO_D_LIMITS}`,
  },
  {
    id: 'paper-3d', title: "The paper's large scenes", group: 'large', kind: 'playable', engines: ['avbd'], requires: 'webgpu', dimension: '3D',
    description: 'Topple a 28,000-brick ring, smash a wall with the cannonball, or drop ragdolls on a sheet of linked plates. Scenes after the AVBD paper figures, on your GPU.',
    href: '../index.html?scene=Brick%20Ring%20(28k)', source: 'src/avbd3d/bench-scenes.ts', thumb: 'paper-3d.svg', thumbKind: 'capture',
    thumbAlt: 'A circular ring of bricks, partly toppled, seen from above at an angle',
    items: ['Brick Ring (28k)', 'Brick Ring (110k)', 'Brick Walls (27k)', 'Wall Smash (2k)', 'Breakable Wall (600)', 'Chain Mail (1.6k)', 'Ragdolls on Cloth (24k)', 'Flag in the Wind (1.5k)', 'Heavy Pendulum'].map(scene3D),
    limits: 'Scene layouts follow the paper; its reported timings are not a claim about your device. See Results vs the paper. The "cloth" in Ragdolls on Cloth and Flag in the Wind is a grid of thin rigid plates on ball joints, not a cloth simulation.',
  },
  {
    id: 'hair', title: 'Hair', group: 'fabric', kind: 'playable', engines: ['avbd'], requires: 'webgpu', experimental: true, dimension: '3D',
    description: 'Grab a lock, brush the hair or blow it sideways. Compare two solvers with the same head shake.',
    links: [{ label: 'Swept back', href: './hair.html?style=swept' },
      { label: 'Coils', href: './hair.html?groom=coils' },
      { label: 'Double buns', href: './hair.html?groom=buns' },
      { label: 'Mohawk', href: './hair.html?groom=mohawk' },
      { label: 'Pixie', href: './hair.html?groom=pixie' }],
    href: './hair.html', source: 'examples/hair.ts', thumb: 'hair.svg', thumbKind: 'capture',
    thumbAlt: 'A side part and shoulder-length waves on a moving mannequin',
    limits: 'The demo runs the experimental World.addStrands kernel directly. Unlike AVBD rods, strands do not push the head back. Layered cuts use fixed guides without brushes or mutual collision. Only guides collide with the head and bust, and drawn hairs are pushed out of them when drawn. The procedural bust uses capsule colliders.',
  },
  {
    id: 'paintings-3d', title: 'Paintings made of blocks', group: 'large', kind: 'playable', engines: ['avbd'], requires: 'webgpu', dimension: '3D',
    description: 'Knock down Starry Night built from 20,000 coloured blocks, or the 50,000-block Mona Lisa Tower.',
    href: '../index.html?scene=Starry%20Night%20(20k)', source: 'src/avbd3d/painting.ts', thumb: 'paintings-3d.svg', thumbKind: 'capture',
    thumbAlt: 'A wall of small coloured tiles forming swirling sky, with a tall tiled tower beside it',
    items: ['Starry Night (20k)', 'Mona Lisa Tower (50k)'].map(scene3D),
  },
  {
    id: 'scale-3d', title: 'Scale tests in 3D', group: 'large', kind: 'playable', engines: ['avbd'], requires: 'webgpu', dimension: '3D',
    description: 'Push the body count: pile 32,000 boxes or stand 100,000 in columns, and read the step time in the timing panel.',
    href: '../index.html?scene=Box%20Pile%20(4k)', source: 'src/avbd3d/bench-scenes.ts', thumb: 'scale-3d.svg', thumbKind: 'capture',
    thumbAlt: 'A dense heap of many small boxes beside tall thin columns',
    items: ['Jointed Drop (34k)', 'Box Pile (4k)', 'Box Pile (32k)', 'Box Columns (100k)'].map(scene3D),
  },
  {
    id: 'scale-2d', title: 'Scale tests in 2D', group: 'large', kind: 'playable', engines: ['avbd'], requires: 'webgpu-or-cpu', dimension: '2D',
    description: 'Rain thousands of boxes or swing a wrecking ball into a 40,000-box wall. The smaller sizes run on the CPU; the largest need the GPU backend.',
    href: '../2d.html?scene=Pyramid%2050%20(1.3k)', source: 'src/avbd2d/bench-scenes.ts', thumb: 'scale-2d.svg', thumbKind: 'capture',
    thumbAlt: 'A wrecking ball on a chain swinging into a wide wall of small boxes',
    items: [
      'Pyramid 50 (1.3k)', 'Pyramid 100 (5k)', 'Box Rain 40x25 (1k)', 'Box Rain 100x50 (5k)', 'Joint Lattice 64x64 (4k)', 'Wrecking Ball 100x40 (4k)',
      'Pyramid 200 (20k)', 'Wrecking Ball 400x100 (40k)', 'Box Rain 900x100 (90k)', 'Joint Lattice 320x320 (100k)', 'Joint Lattice 512x512 (262k)',
    ].map(scene2D),
    limits: TWO_D_LIMITS,
  },
  {
    id: 'custom', title: 'Build your own scene', group: 'large', kind: 'playable', engines: ['avbd'], requires: 'webgpu-or-cpu',
    description: 'Pick a scene type and body count from the Custom panel and find where your device stops keeping up.',
    href: '../index.html?scene=Custom', source: 'src/avbd3d/custom.ts', thumb: 'custom.svg', thumbKind: 'capture',
    thumbAlt: 'A slider controlling how many blocks fill a scene',
    items: [{ label: '3D Custom (WebGPU)', href: '../index.html?scene=Custom' }, { label: '2D Custom', href: '../2d.html?scene=Custom' }],
    limits: `The 2D Custom scene runs on the 2D solver. ${TWO_D_LIMITS}`,
  },
  {
    id: 'sdf-playground', title: 'SDF playground', group: 'sdf', kind: 'playable', engines: ['avbd'], requires: 'webgpu', experimental: true, dimension: '3D',
    description: 'Drop rings, twisted solids and baked gears into a pile and grab them. Rings hook through each other because their holes stay open.',
    href: '../sdf.html', source: 'src/sdf-showcase/main.ts', thumb: 'sdf-playground.svg', thumbKind: 'capture',
    thumbAlt: 'Two tori linked through each other above a twisted block and a gear',
    pick: 'Choose with the Scene menu on the page:',
    items: [{ label: '01 · Rings' }, { label: '02 · Twisted solids' }, { label: '03 · Baked gears' }],
  },
  {
    id: 'sdf-gear-train', title: 'Gear train', group: 'sdf', kind: 'playable', engines: ['avbd'], requires: 'webgpu', experimental: true, dimension: '3D',
    description: 'Turn one wheel and watch tooth contacts alone drive the rest of the train; no joints couple the gears.',
    href: '../sdf-gears.html', source: 'src/sdf-gears/main.ts', thumb: 'sdf-gear-train.svg', thumbKind: 'capture',
    thumbAlt: 'Three meshing gears of different sizes with arrows showing opposite rotation',
  },
  {
    id: 'sdf-released', title: 'SDF collision studies', group: 'sdf', kind: 'playable', engines: ['avbd'], requires: 'webgpu', experimental: true, dimension: '3D',
    description: "Eleven scenes after the SDF collision paper's released demo: chairs, bunnies, spiky wheels. Compare mesh-quality and released contact settings.",
    href: '../sdf-released.html', source: 'src/sdf-released/scenes.ts', thumb: 'sdf-released.svg', thumbKind: 'capture',
    thumbAlt: 'A wheel with spikes resting on a pile of small chair shapes',
    pick: 'Choose with the Scene menu on the page:',
    items: ['Box Stack', 'Gear Stack', 'Falling Boxes', 'Falling Boxes: Bend', 'Falling Boxes: Twist', 'Falling Boxes: Displace', 'Pile of Chairs', 'Spiky Wheel', 'Cows on Spikes', 'Bunny Pile', 'Primitives'].map(label => ({ label })),
    limits: 'Reproductions, not paper parity: the original uses a CPU optimizer and a different solver. See docs/SDF_RELEASED_COMPARISON.md.',
  },
  {
    id: 'sdf-gear', title: 'Two meshing gears', group: 'sdf', kind: 'playable', engines: ['avbd'], requires: 'webgpu', experimental: true, dimension: '3D',
    description: 'The smallest SDF example: bake a gear mesh, drive one gear kinematically and let its teeth push the other.',
    href: './sdf-gear.html', source: 'examples/sdf-gear.ts', thumb: 'sdf-gear.svg', thumbKind: 'capture',
    thumbAlt: 'Two gears with clearly drawn teeth meshing at one point',
  },
  {
    id: 'sdf-hollow', title: 'Balls in a torus', group: 'sdf', kind: 'playable', engines: ['avbd'], requires: 'webgpu', experimental: true, dimension: '3D',
    description: 'Drop balls into an analytic torus field: they rest inside the tube and fall through the hole, which a convex hull would fill.',
    href: './sdf-hollow.html', source: 'examples/sdf-hollow.ts', thumb: 'sdf-hollow.svg', thumbKind: 'capture',
    thumbAlt: 'A cut-away torus with balls lying inside its tube and one dropping through the centre hole',
  },
  {
    id: 'sdf-from-mesh', title: 'SDF from a mesh', group: 'sdf', kind: 'playable', engines: ['avbd'], requires: 'webgpu', experimental: true, dimension: '3D',
    description: 'Bake a field from a triangle mesh in a worker, read its mass properties and principal frame, and see where the API stops.',
    href: './sdf-from-mesh.html', source: 'examples/sdf-from-mesh.ts', thumb: 'sdf-from-mesh.svg', thumbKind: 'capture',
    thumbAlt: 'A triangle mesh outline over a grid of distance samples with principal axes drawn through it',
  },
  {
    id: 'interlocking-pair', title: 'Interlocking sculpture: Rapier and AVBD', group: 'rapier', kind: 'playable', engines: ['rapier', 'avbd'], requires: 'webgpu', experimental: true, dimension: '3D',
    description: 'Two linked rings hang on a peg with contact only, no joints. Push the lower ring in Rapier first, then do the same in the AVBD counterpart.',
    href: './interlocking-rapier.html', source: 'docs/PAIRED_STUDIES.md', thumb: 'interlocking-pair.svg', thumbKind: 'capture',
    thumbAlt: 'Two linked rings hanging from a peg, drawn twice side by side',
    pair: { rapier: './interlocking-rapier.html', avbd: './interlocking-avbd.html' },
    links: [{ label: 'Bounded trial CLI', href: sourceUrl('scripts/interlocking-trial.ts') }],
    limits: 'Same rings, peg, mass, push and camera, but different geometry: Rapier uses 16–64 convex pieces per ring, AVBD exact analytic torus fields. AVBD reads poses back asynchronously, has no native sleeping or CCD, does not model restitution, and its default SDF regularization can add drag. Observations, not a winner or a benchmark.',
  },
  {
    id: 'side-by-side', title: 'Rapier and AVBD side by side', group: 'rapier', kind: 'diagnostic', engines: ['rapier', 'avbd'], requires: 'webgpu', dimension: '3D',
    description: 'Run one scene in both engines at once with linked cameras; each scene says whether it is valid for a resting comparison.',
    href: '../compare-side.html', source: 'src/comparison/side.ts', thumb: 'side-by-side.svg', thumbKind: 'capture',
    thumbAlt: 'A split view with the same pile of boxes on the left and right',
    items: [
      side('Impact train', 'impact-train'), side('Free fall', 'free-fall'), side('Slide', 'slide'), side('Spin', 'spin'),
      side('Resting grid · 100', 'rest-grid-100'), side('Resting grid · 1k', 'rest-grid-1k'), side('Resting grid · 10k', 'rest-grid-10k'),
      side('Stack of 50', 'stack-50'), side('Heavy stack', 'stack-heavy'), side('Chain of 20', 'chain-20'), side('Heavy chain', 'chain-heavy'),
      side('Sphere pile', 'sphere-pile-100'), side('Sphere pile, packed', 'sphere-pile-hcp-100'),
      side('Grazing impact', 'impact-graze'), side('Rotating impact', 'impact-rotate'),
      side('Impact · mass ratio 1', 'impact-1'), side('Impact · mass ratio 100', 'impact-100'), side('Impact · mass ratio 1000', 'impact-1000'),
      side('Box drop', 'drop-box'), side('Resting stack', 'rest-stack'),
      side('Box pile · 100', 'pile-100'), side('Box pile · 1k', 'pile-1k'), side('Box pile · 10k', 'pile-10k'),
      side('Settled box pile · 1k', 'pile-1k-settled'), side('Settled box pile · 10k', 'pile-10k-settled'),
      side('Brick ring · 9k', 'ring-9k'), side('Brick ring · 110k', 'ring-110k'),
    ],
    links: [{ label: 'Rendered workflow benchmark', href: '../compare-frame.html', note: 'diagnostic: same renderer for both engines, alternating repeats' }],
    limits: 'Equal iteration counts are not equal work or accuracy. Rapier sleeping is a setting here; AVBD has none.',
  },
  {
    id: 'quality-runner', title: 'Physics quality comparison', group: 'rapier', kind: 'diagnostic', engines: ['rapier', 'avbd'], requires: 'webgpu',
    description: 'Measure one case in both engines without drawing: floor and contact penetration checks, an exact replay and batched timing, with a raw JSON report.',
    href: '../compare.html', source: 'src/comparison/run.ts', thumb: 'quality-runner.svg', thumbKind: 'resource',
    thumbAlt: 'Two overlaid error curves on a chart with a pass threshold line',
    pick: 'Choose any of the side-by-side cases from the Scene menu on the page.',
    limits: 'Preliminary, physics only. Passing the penetration targets does not establish overall accuracy; compare timings only where both engines meet them. See docs/COMPARISON.md.',
  },
  {
    id: 'compare-cli', title: 'Comparison from the terminal', group: 'rapier', kind: 'command', engines: ['rapier', 'avbd'], requires: 'node-gpu',
    description: 'Run the same comparison cases headless in Node with Dawn and print or save the report.',
    command: 'pnpm compare:rapier', source: 'scripts/compare-rapier.ts', thumb: 'command.svg', thumbKind: 'resource',
    thumbAlt: 'A terminal window printing a small table',
  },
  {
    id: 'basic-world', libraryExample: true, title: 'Basic world', group: 'library', kind: 'playable', engines: ['avbd'], requires: 'webgpu', dimension: '3D',
    description: 'A box pyramid, raining spheres, convex-hull rocks and a breakable joint chain in one short file: the place to start your own scene.',
    href: './basic.html', source: 'examples/basic.ts', thumb: 'basic-world.svg', thumbKind: 'capture',
    thumbAlt: 'A small box pyramid with spheres falling and rocks on the ground',
  },
  {
    id: 'particle-sheet', libraryExample: true, title: 'Particle sheet', group: 'fabric', kind: 'playable', engines: ['avbd'], requires: 'webgpu', dimension: '3D',
    description: 'Particles on distance constraints: a sheet pinned at one corner and held at another to a circling kinematic target, draped over rigid shapes.',
    href: './particle-sheet.html', source: 'examples/particle-sheet.ts', thumb: 'particle-sheet.svg', thumbKind: 'capture',
    thumbAlt: 'A grid of particles draped over a sphere, one corner on a circling marker',
  },
  {
    id: 'flag-pole', libraryExample: true, title: 'Flag on a jointed pole', group: 'fabric', kind: 'playable', engines: ['avbd'], requires: 'webgpu', dimension: '3D',
    description: 'Hit the flag or sway its base to see the cloth and the jointed pole pull on each other.',
    href: './flag-pole.html', source: 'examples/flag-pole.ts', thumb: 'flag-pole.svg', thumbKind: 'capture',
    thumbAlt: 'A cloth flag hanging from a segmented pole, a ball flying towards it',
    limits: 'No wind, so the flag hangs. Particles touch rigid bodies at their centres only, never each other; no cloth surface is drawn.',
  },
  {
    id: 'showcase-scale', libraryExample: true, title: 'How many bodies?', group: 'large', kind: 'playable', engines: ['avbd'], requires: 'webgpu', dimension: '3D',
    description: 'Fill an arena with 1,000 to 500,000 bodies, launch a ball and track frame time and simulation steps.',
    href: './showcase-scale.html', source: 'examples/showcase-scale.ts', thumb: 'showcase-scale.svg', thumbKind: 'capture',
    thumbAlt: 'A walled arena heaped with thousands of small boxes and spheres, a heavy ball arriving, and a slider above',
    limits: 'Starts at 20,000. The largest counts need a large GPU buffer limit and are slow on older GPUs. The public API has no GPU step timer, so the page shows frame time, steps per second and simulation speed.',
  },
  {
    id: 'showcase-mass-ratio', libraryExample: true, title: 'Heavy on light', group: 'contacts', kind: 'playable', engines: ['avbd'], requires: 'webgpu', dimension: '3D',
    description: 'Load 64 towers with heavy slabs, change the mass ratio and pull out the supports.',
    href: './showcase-mass-ratio.html', source: 'examples/showcase-mass-ratio.ts', thumb: 'showcase-mass-ratio.svg', thumbKind: 'capture',
    thumbAlt: 'Three towers of small light blocks, each carrying a large dark slab; the right one has lost its lower supports and the slab is coming down',
    limits: 'The ratio is the slab to ONE light block; each slab rests on sixteen piers, so each pier carries a sixteenth of it. A single column of blocks does not hold as much.',
  },
  {
    id: 'fashion-runway', libraryExample: true, title: 'Fashion runway', group: 'fabric', kind: 'playable', engines: ['avbd'], requires: 'webgpu', dimension: '3D',
    description: 'Try a draped silk dress or linen trousers with a camp collar shirt. Change the fabric, wind and pace, then pause to inspect the fit.',
    href: './fashion-runway.html', source: 'examples/fashion-runway.ts', thumb: 'fashion-runway.svg', thumbKind: 'capture',
    thumbAlt: 'A soft grey mannequin in a flowing garnet silk dress against a pleated backdrop.',
    limits: 'One garment at a time. Fitted capsules approximate the skin. Sleeves are separate panels and cloth can clip at bends. Fabric presets and soft attachments are hand-tuned.',
  },
  {
    id: 'cape-crowd', libraryExample: true, title: 'Cape crowd', group: 'fabric', kind: 'playable', engines: ['avbd'], requires: 'webgpu', dimension: '3D',
    description: 'Follow a marching crowd as capes swing behind each figure. Scale from one walker to 4,096.',
    links: [{ label: 'Character physics editor', href: './character-editor.html' }],
    href: './cape-crowd.html', source: 'examples/cape-crowd.ts', thumb: 'cape-crowd.svg', thumbKind: 'capture',
    thumbAlt: 'Three capsule figures walking in a row, each with a cape trailing from its shoulders, a crate and a ball ahead of them',
    limits: 'Starts at 16 figures. Toggle between fitted mannequins and collision proxies. Particles touch shapes at their centres only, never each other; fast limbs can push cape particles into a proxy.',
  },
  {
    id: 'garment-crowd', libraryExample: true, title: 'Garment crowd', group: 'fabric', kind: 'playable', engines: ['avbd'], requires: 'webgpu', dimension: '3D',
    description: 'Compare capes and skirts pinned to animated skeletons across a crowd of 16 to 640 figures.',
    href: './garment-crowd.html', source: 'examples/garment-crowd.ts', thumb: 'garment-crowd.svg', thumbKind: 'capture',
    thumbAlt: 'Three capsule figures walking in a row, two with capes trailing from their shoulders and one in a flared skirt, a crate and a ball ahead of them',
    limits: 'Starts at 16 figures. Toggle between fitted mannequins and collision proxies. Particles touch shapes at their centres only, never each other; running, legs and hands can push garment particles into a proxy.',
  },
  {
    id: 'ragdoll-pile', libraryExample: true, title: 'Ragdoll pile', group: 'joints', kind: 'playable', engines: ['avbd'], requires: 'webgpu', dimension: '3D',
    description: 'Drop jointed ragdolls down a staircase and watch the revolving arm sweep them into blocks.',
    href: './ragdoll-pile.html', source: 'examples/ragdoll-pile.ts', thumb: 'ragdoll-pile.svg', thumbKind: 'capture',
    thumbAlt: 'Capsule ragdolls tumbling down a staircase onto a floor, an orange arm sweeping through those at the bottom',
    limits: 'Starts at 200 ragdolls. Hinges go up to about 20° past their limits on hard landings, and about 1 % of the bodies keep jittering instead of coming to rest.',
  },
  {
    id: 'terrain', libraryExample: true, title: 'Terrain', group: 'contacts', kind: 'playable', engines: ['avbd'], requires: 'webgpu', dimension: '3D',
    description: 'Spheres and capsules poured over a 513 × 513 heightfield of rolling hills made in code; 500 to 64,000 bodies roll into the valleys in one World.',
    href: './terrain.html', source: 'examples/terrain.ts', thumb: 'terrain.svg', thumbKind: 'capture',
    thumbAlt: 'Layers of rolling green hills, coloured spheres and capsules resting on their slopes',
    limits: 'Starts at 4,000 bodies. The pour is spheres and capsules; boxes and hulls collide with heightfields too, but this page does not pour them.',
  },
  {
    id: 'compounds', libraryExample: true, title: 'Compounds', group: 'contacts', kind: 'playable', engines: ['avbd'], requires: 'webgpu', dimension: '3D',
    description: 'Pour chairs, tables and jacks onto rolling hills. Each object combines several shapes into one body.',
    href: './compounds.html', source: 'examples/compounds.ts', thumb: 'compounds.svg', thumbKind: 'capture',
    thumbAlt: 'Wooden chairs and tables, red jacks and blue L-shaped blocks heaped on green hills',
    limits: 'Starts at 2,000 compounds. A pair of compounds collides its 4 deepest pairs of parts; 1 to 5 % of touching pairs have more. Up to 2,000 the parts left over stay within 1.5 cm; at 10,000, jacks interlocked with each other sink up to about 4 cm. Thin parts landing fast can pass through the ground, so the furniture is chunky and the pour two layers deep; a few in 10,000 still end with a leg through it.',
  },
  {
    id: 'kinematic-meshes', libraryExample: true, title: 'Kinematic meshes', group: 'contacts', kind: 'playable', engines: ['avbd'], requires: 'webgpu', dimension: '3D',
    description: 'Move a tray and spin a dish under loose boxes to compare two ways of driving a mesh.',
    href: './kinematic-meshes.html', source: 'examples/kinematic-meshes.ts', thumb: 'kinematic-meshes.svg', thumbKind: 'capture',
    thumbAlt: 'A grey walled tray and a brown round dish with a raised rim, each holding columns of blue and red boxes, arrows showing the tray sliding and the dish turning',
    limits: 'Starts at 2,000 boxes. Continuous collision treats a moving mesh as still, so a pan moving faster than about a box a step would pass through boxes; these move under 0.08 m a step. On a flat turntable 54 of 10,000 slid off the edge; the dish\'s rim keeps them.',
  },
  {
    id: 'cooked-props', libraryExample: true, title: 'Cooked props', group: 'contacts', kind: 'playable', engines: ['avbd'], requires: 'webgpu', dimension: '3D',
    links: [{ label: 'Try your GLB', href: './physics-lab.html?mode=mesh' }],
    description: 'Compare the simple colliders fitted by three-avbd/cook to rocks, cups, rings and other props.',
    href: './cooked-props.html', source: 'examples/cooked-props.ts', thumb: 'cooked-props.svg', thumbKind: 'capture',
    thumbAlt: 'Grey rocks, orange brackets, blue rings and green cups heaped in a walled yard, some drawn with their wireframe hull colliders',
    limits: 'Starts at 2,000 props. One convex collider each: a ring\'s hole and a cup\'s hollow are filled (a hull holds 1.2 and 3.6 times the mesh\'s volume), so nothing threads or nests. Capsules and hulls cannot share a World, so a capsule level applies to every model. Mass comes from the mesh but the body sits at the collider\'s centre.',
  },
  {
    id: 'flag-field', libraryExample: true, title: 'Flag field', group: 'fabric', kind: 'playable', engines: ['avbd'], requires: 'webgpu', dimension: '3D',
    description: 'Send gusts through up to 1,024 flags and watch the cloth respond to wind.',
    href: './flag-field.html', source: 'examples/flag-field.ts', thumb: 'flag-field.svg', thumbKind: 'capture',
    thumbAlt: 'Rows of coloured flags on thin poles streaming sideways in the wind over green ground',
    limits: 'Starts at 16 flags. Flags do not collide with each other or their poles, and there is no lift. The largest counts are slow.',
  },
  {
    id: 'rope-field', libraryExample: true, title: 'Rope field', group: 'joints', kind: 'playable', engines: ['avbd'], requires: 'webgpu', dimension: '3D',
    description: 'Sweep a bar through hanging ropes. Switch on thick ropes to see how contact changes the motion.',
    href: './rope-field.html', source: 'examples/rope-field.ts', thumb: 'rope-field.svg', thumbKind: 'capture',
    thumbAlt: 'Rows of pale ropes hanging from a dark ceiling, pushed aside by a grey bar crossing them, with a red ball flying through',
    limits: 'Starts at 256 ropes. Thin ropes pass through each other; the thick-ropes switch makes them collide. No bending stiffness or twist. Over a whole crossing of the bar at 4,096 ropes a step took 3.6 to 4.8 ms with thin ropes and 5.2 to 6.2 ms with thick colliding ones (worst stretches 9 to 12 ms), measured headless on an M4 Max only, not on older GPUs.',
  },
  {
    id: 'rope', libraryExample: true, title: 'Rope and crate', group: 'joints', kind: 'playable', engines: ['avbd'], requires: 'webgpu', dimension: '3D',
    description: 'Flick a crate over the beam, wrap the rope around a post or pull the red end to hoist the load.',
    href: './rope.html', source: 'examples/rope.ts', thumb: 'rope.svg', thumbKind: 'capture',
    thumbAlt: 'A tumbling crate pulling a gold rope into the air beside a steel beam',
    links: [{ label: 'AVBD paper', href: 'https://graphics.cs.utah.edu/research/projects/avbd/' }],
    limits: 'Particles and strain-limited distance constraints: no bending stiffness or twist. Pulled hard round the post with a 1,000× crate the rope sinks most of its radius into it, and a 240-segment heap lets some particles come within a radius of each other. A step took 1.6 to 1.8 ms of GPU time at best at 60 to 240 segments (more with other work on the GPU), measured headless on an M4 Max only, not on older GPUs.',
  },
  {
    id: 'tablecloth', libraryExample: true, title: 'Tablecloth pull', group: 'library', kind: 'playable', engines: ['avbd'], requires: 'webgpu', unlisted: true, dimension: '3D',
    description: 'Tables laid with plates, cups, bowls and boxes, the cloth pulled off by a target, 1 to 64 tables: one 64 × 64 cloth a table with a 2% strain limit, hull and box props.',
    href: './tablecloth.html', source: 'examples/tablecloth.ts', thumb: 'tablecloth.svg', thumbKind: 'capture',
    thumbAlt: 'A table laid with plates, cups and bowls, its cloth pulled off sideways from the near edge',
    limits: 'Unlisted: the fast pull misses (docs/FINDINGS.md, "The tablecloth pull"). Starts at 4 tables and a slow pull, which carries the props off; at 6 m/s the cloth overshoots its grip and drags most props too, where a real one would slide out from under them. Rigid friction runs weak.',
  },
  {
    id: 'cloth-pile', libraryExample: true, title: 'Cloth pile', group: 'fabric', kind: 'playable', engines: ['avbd'], requires: 'webgpu', dimension: '3D',
    links: [{ label: 'Robot towel fold', href: './physics-lab.html' }, { label: 'Friction grip', href: './physics-lab.html?mode=grip' },
      { label: 'Table pickup', href: './physics-lab.html?mode=pickup' }, { label: 'Servo arm', href: './physics-lab.html?mode=reach' }],
    description: 'Drop sheets onto a sphere and a box. Toggle self-contact mid-fall to inspect how the folds stack.',
    href: './cloth-pile.html', source: 'examples/cloth-pile.ts', thumb: 'cloth-pile.svg', thumbKind: 'capture',
    thumbAlt: 'Coloured sheets of cloth folded in a heap over a blue sphere and a brown box',
    limits: 'Starts at 8 sheets at 120 Hz. Self-collision is between particle spheres, so a fold rests about a particle diameter thick. Mid-fall, particles of two sheets can pass closer than their radius before they settle apart. At 64 sheets a step takes about 8.5 ms of GPU time on an M4 Max at 120 Hz, two steps a frame. Turned back on after sheets have passed through each other, about 12 steps are held while contact storage grows, then the overlapping layers part over a second or more.',
  },
  {
    id: 'jelly-pour', libraryExample: true, title: 'Jelly pour', group: 'soft', kind: 'playable', engines: ['avbd'], requires: 'webgpu', dimension: '3D',
    description: 'Lift, stretch and drop four jewel-toned jellies on a tasting tray, then pour a whole batch and inspect the tetrahedra.',
    href: './jelly-pour.html', source: 'examples/jelly-pour.ts', thumb: 'jelly-pour.svg', thumbKind: 'capture',
    thumbAlt: 'Four translucent moulded sweets on a dark tasting tray with gold accents.',
    limits: 'The decorative surfaces follow deformable cube lattices. Their ridges and rounded edges have no separate contacts. Batches over 64 use simplified moulds and can run in slow motion.',
  },
  {
    id: 'nedo-sheets', libraryExample: true, title: 'Sheets on a spinning sphere', group: 'fabric', kind: 'playable', engines: ['avbd'], requires: 'webgpu', dimension: '3D',
    description: 'Watch friction wrap five sheets around a spinning sphere in this NeDO study.',
    href: './nedo-sheets.html', source: 'examples/nedo-sheets.ts', thumb: 'nedo-sheets.svg', thumbKind: 'capture',
    thumbAlt: 'Five coloured sheets of cloth draped over a blue sphere on the ground, wound into a spiral around it',
    limits: 'Starts at one sphere, 300 Hz with 12 iterations. Not NeDO\'s cloth model or contact: particles of 11 mm radius, so layers rest about 21 mm apart where theirs start 8 mm apart, and edges stretch up to 30% where the sheets wind up. The winding needs the soft cloth, 300 Hz and at least 10 iterations; below that the sphere slips under the sheets. Headless on an M4 Max with other work on the GPU a frame took 26 ms at one sphere and 163 ms at nine, so it may run slower than real time.',
  },
  {
    id: 'nedo-beams', libraryExample: true, title: 'Banded beams', group: 'soft', kind: 'playable', engines: ['avbd'], requires: 'webgpu', dimension: '3D',
    description: 'Vary the mass and stiffness of alternating bands. Compare a hanging beam with a cantilever.',
    href: './nedo-beams.html', source: 'examples/nedo-beams.ts', thumb: 'nedo-beams.svg', thumbKind: 'capture',
    thumbAlt: 'Two striped soft beams: one hanging from a ceiling block, one a cantilever folded down at the wall',
    limits: 'Starts at 16 pairs and 100:1, 120 Hz with 30 iterations (NeDO: 15). The page does not use particle velocity damping (addParticles({ damping }), added after it), so the cantilever swings for seconds where NeDO\'s is at rest in 2 s. The page keeps the solver\'s start-at-rest rule for rigid bodies only (startAtRest: \'rigid\'); applied to particles too, the cantilever creeps instead of falling. At 1,000:1 the cantilever\'s tip swings to 1.8 m on a 0.4 m beam. Headless on an M4 Max under load a frame took 40 ms at one pair.',
  },
  {
    id: 'nedo-squishy', libraryExample: true, title: 'Squishy ball', group: 'soft', kind: 'playable', engines: ['avbd'], requires: 'webgpu', dimension: '3D',
    description: 'Drop a soft ball, watch it flatten and rebound, then fill the box with up to 256 balls.',
    href: './nedo-squishy.html', source: 'examples/nedo-squishy.ts', thumb: 'nedo-squishy.svg', thumbKind: 'capture',
    thumbAlt: 'A soft ball squashed flat against the ground where it lands, a second ball still falling above it',
    limits: 'Starts at one ball, 120 Hz with 10 iterations (NeDO: 300 Hz, 15). The ball comes back up 7 cm from a 0.5 m drop: the solver\'s step damps the bounce. Contact is a sphere at each of its 125 particles, not its surface. At landing its lowest point goes 2 cm into the ground.',
  },
  {
    id: 'nedo-twist', libraryExample: true, title: 'Twisting cloth', group: 'fabric', kind: 'playable', engines: ['avbd'], requires: 'webgpu', dimension: '3D',
    description: 'Twist a sheet through six turns and watch the crossing count rise as cloth passes through itself.',
    href: './nedo-twist.html', source: 'examples/nedo-twist.ts', thumb: 'nedo-twist.svg', thumbKind: 'capture',
    thumbAlt: 'A sheet of cloth held by its top and bottom rows and wrung into a twisted rope between them',
    limits: 'Cloth self-contact is vertex against vertex only (no vertex–triangle or edge–edge). With it on, no edge pierces the sheet for the first 2 of 6 turns; then layers pass through (4,571 crossings at the end). With it off the sheet passes through itself within half a turn. 240 Hz, 10 iterations (NeDO: 600 Hz); headless on an M4 Max under load one sheet took 7 to 21 ms a step, slower than real time.',
  },
  {
    id: 'self-contact', libraryExample: true, title: 'Triangle self-contact', group: 'fabric', kind: 'playable', engines: ['avbd'], requires: 'webgpu', experimental: true, dimension: '3D',
    description: 'Fold three sheets over turning spheres and compare crossing counts with different contact settings.',
    href: './self-contact.html', source: 'examples/self-contact.ts', thumb: 'self-contact.svg', thumbKind: 'capture',
    thumbAlt: 'Three coloured cloth sheets folded in layers over a blue sphere on the ground',
    limits: 'Starts at one stack, 120 Hz, the directional pad. Folds still cross: one stack ends its fall with 18 edges through triangles at 300 Hz and 36 at 120 Hz with the pad, 194 and 571 without, about 4,600 with self-contact off, and the turn adds more. Runs repeat exactly only with clashFallback \'serial\'. On an M4 Max with other work on the GPU a frame of one stack took 20 to 26 ms at 120 Hz and 50 to 60 ms at 300 Hz; not measured on older GPUs.',
  },
  {
    id: 'marble-collapse', libraryExample: true, title: 'Marble collapse', group: 'joints', kind: 'playable', engines: ['avbd'], requires: 'webgpu', dimension: '3D',
    description: 'Throw a ball at marble cut into Voronoi shards. Compare loose pieces, breakable bonds and stacked bricks.',
    href: './marble-collapse.html', source: 'examples/marble-collapse.ts', thumb: 'marble-collapse.svg', thumbKind: 'capture',
    thumbAlt: 'A white veined marble block broken into angular pieces, a steel ball knocking shards from its side onto a dark floor',
    limits: 'Starts at the 1k preset with loose cells. The pieces have density 1, as the other piles: at marble\'s 2,700 kg/m³ the loose block slumped and the glued one sagged. Loose at 10,000, about 0.4% of the pieces slide off the block\'s edges in the first 3 s. About 6% of the cells have more than the 32 corners a hull keeps and are simplified, a little smaller than their cell. The cut runs on the main thread at load: about 0.2 s at 1,000, 0.6 to 0.9 s at 4,000 and 1.6 to 3.1 s at 10,000 on a shared M4 Max. Headless on a shared M4 Max a step took 3.5 to 13 ms; not measured on older GPUs.',
  },
  {
    id: 'nedo-web-sim', libraryExample: true, title: 'NeDO-Web-Sim scenes', group: 'soft', kind: 'playable', engines: ['avbd'], requires: 'webgpu', dimension: '3D',
    description: 'The benchmark scenes of NeDO-Web-Sim (github.com/scottstts/NeDO-Web-Sim) built from their mesh generators and parameters and run by this solver: the squishy ball (6,000 tets) and the 10K hanging cloth.',
    href: './nedo-web-sim.html', source: 'examples/nedo-web-sim.ts', thumb: 'nedo-web-sim.svg', thumbKind: 'capture',
    thumbAlt: 'A faceted tet ball just touching a flat floor, a grid of its surface triangles drawn on it',
    limits: 'Our half of a same-scene benchmark only: their solver is not on the page. The plane is a box, contact is a sphere at each vertex (theirs a 2 mm barrier), 300 Hz and 5 iterations as theirs. The cloth is springs and Bergou bending fitted to their membrane, not their model (Poisson ratio 1/3 against 0.5). Headless on an M4 Max only.',
  },
  {
    id: 'ragdoll-cloth', libraryExample: true, title: 'Ragdolls on cloth', group: 'joints', kind: 'playable', engines: ['avbd'], requires: 'webgpu', dimension: '3D',
    description: 'Ragdolls dropped in layers onto a cloth pinned at its edges like a trampoline, 10 to 450 of them (110 to 4,950 bodies) on one 100 × 100 particle cloth.',
    href: './ragdoll-cloth.html', source: 'examples/ragdoll-cloth.ts', thumb: 'ragdoll-cloth.svg', thumbKind: 'capture',
    thumbAlt: 'Red ragdolls lying in a heap on a green cloth that sags between four pinned edges',
    limits: 'Starts at 100 ragdolls. They start lying down, and the World runs 30 iterations at 120 Hz: ragdolls landing feet first, or 10 to 20 iterations, let limbs pass between the cloth\'s particles. The cloth sags about 1.2 m at its 3% strain limit.',
  },
  {
    id: 'body-lifecycle', libraryExample: true, title: 'Body lifecycle', group: 'library', kind: 'headless', engines: ['avbd'], requires: 'webgpu',
    description: 'Enable, disable, reset and remove bodies, and watch a freed slot get reused. Prints the result; nothing is drawn.',
    href: './body-lifecycle.html', source: 'examples/body-lifecycle.ts', thumb: 'body-lifecycle.svg', thumbKind: 'resource',
    thumbAlt: 'A row of body slots, one crossed out and then refilled',
  },
  {
    id: 'body-pool', libraryExample: true, title: 'Body pool', group: 'library', kind: 'headless', engines: ['avbd'], requires: 'webgpu',
    description: 'A fixed-storage World recycling spheres through a BodyPool with no new GPU allocations. Prints the result.',
    href: './body-pool.html', source: 'examples/body-pool.ts', thumb: 'body-pool.svg', thumbKind: 'resource',
    thumbAlt: 'Spheres leaving and re-entering a fixed rack of slots',
  },
  {
    id: 'pose-playback', libraryExample: true, title: 'Pose playback', group: 'library', kind: 'playable', engines: ['avbd'], requires: 'webgpu', dimension: '3D',
    description: 'Open a captured JSON track to scrub recorded poses in Three.js without running the solver.',
    href: './pose-playback.html', source: 'examples/pose-playback.ts', thumb: 'pose-playback.svg', thumbKind: 'capture',
    thumbAlt: 'A saved track file feeding ghosted copies of a sphere along a bounce path',
    links: [{ label: 'Capture CLI (Node + Dawn)', href: sourceUrl('examples/pose-capture.ts') }, { label: 'User guide steps', href: sourceUrl('docs/USER_GUIDE.md#capture-poses-and-play-them-back') }],
    limits: 'Needs a track file you capture yourself on a hardware GPU; none ships with the site. Transforms only: no velocities, events or World state, so it cannot restore a World or claim a repeatable replay. Example-local, provisional format.',
  },
  {
    id: 'scene-file', libraryExample: true, title: 'Scene file', group: 'library', kind: 'playable', engines: ['avbd'], requires: 'webgpu', dimension: '3D',
    description: 'Edit a JSON scene, load it with World.load and save the running world back to a file.',
    href: './scene-file.html', source: 'examples/scene-file.ts', thumb: 'scene-file.svg', thumbKind: 'capture',
    thumbAlt: 'A JSON scene file loading into a box pyramid with a ball rolling at it',
    links: [{ label: 'Make your own scene file', href: sourceUrl('docs/USER_GUIDE.md#make-your-own-scene-file') }, { label: 'Scene spec reference', href: sourceUrl('docs/SCENE_SPEC.md') }],
    limits: 'Draws boxes, spheres, capsules, hulls, compounds\' box, sphere and capsule parts, and particles. Meshes and heightfields need asset files the page does not take, and cloth draws as particles.',
  },
  {
    id: 'static-projectile', libraryExample: true, title: 'Static projectile queries', group: 'library', kind: 'command', engines: ['avbd'], requires: 'node',
    description: 'Sweep spheres against static meshes on the CPU with three-avbd/queries; no browser or GPU needed.',
    command: 'node --experimental-transform-types --import ./scripts/use-source.ts examples/static-projectile.ts', source: 'examples/static-projectile.ts', thumb: 'static-projectile.svg', thumbKind: 'resource',
    thumbAlt: 'A sphere swept along a dashed path, stopping where it meets a wall',
  },
  {
    id: 'fresh-project', libraryExample: true, title: 'Fresh project setup', group: 'library', kind: 'guide', engines: ['avbd'], requires: 'webgpu',
    description: 'Follow the setup guide to install a locally built package in a new Vite project, then copy two files to check it works outside this repository.',
    href: sourceUrl('docs/SETUP.md#fresh-threejs-consumer'), source: 'examples/fresh-project/main.js', thumb: 'fresh-project.svg', thumbKind: 'resource',
    thumbAlt: 'An opened package box with a small cube inside',
  },
  {
    id: 'results', title: 'Results vs the paper', group: 'research', kind: 'benchmark', engines: ['avbd'], requires: 'none',
    description: "Recorded step times from saved machine reports beside the paper's reported times; paste your own report to add it.",
    href: '../results.html', source: 'src/results/main.ts', thumb: 'results.svg', thumbKind: 'resource',
    thumbAlt: 'Paired bars comparing recorded times to reference times',
    limits: 'Saved reports name their machine; they do not certify other hardware.',
  },
  {
    id: 'paper-cases', title: 'Paper cases: AVBD and VBD', group: 'research', kind: 'diagnostic', engines: ['avbd'], requires: 'none', dimension: '3D',
    description: "The paper's Fig. 2 and Fig. 4 spring-ratio cases and a hanging particle chain, with a switch to plain VBD and the measured extensions beside the view.",
    href: './paper-cases.html', source: 'examples/paper-cases.ts', thumb: 'paper-cases.svg', thumbKind: 'capture',
    thumbAlt: 'Two hanging block-and-spring chains side by side, one stretched far more than the other',
    limits: 'Runs on the CPU reference solver, not the GPU World (which has no VBD mode); WebGPU draws when present, else WebGL 2.',
  },
  {
    id: 'bench-3d', title: 'Benchmark your GPU (3D)', group: 'research', kind: 'benchmark', engines: ['avbd'], requires: 'webgpu',
    description: "Time the paper's 3D scenes on this machine and download the results for the Results page.",
    href: '../bench3d.html', source: 'src/bench3d/main.ts', thumb: 'bench.svg', thumbKind: 'resource',
    thumbAlt: 'A stopwatch next to a bar chart',
    links: [{ label: 'Headless: pnpm bench3d:gpu', href: sourceUrl('scripts/bench3d-gpu.ts') }],
  },
  {
    id: 'bench-2d', title: 'Benchmark your GPU (2D)', group: 'research', kind: 'benchmark', engines: ['avbd'], requires: 'webgpu', dimension: '2D',
    description: 'Time a fixed 2D scene suite on this GPU per solver phase and copy the numbers back.',
    href: '../bench.html', source: 'src/bench2d/main.ts', thumb: 'bench-2d.svg', thumbKind: 'resource',
    thumbAlt: 'Stacked timing bars split into solver phases',
  },
];

/** The entries the gallery shows: every entry but the unlisted. */
export const LISTED: Entry[] = ENTRIES.filter(e => !e.unlisted);

// Selected studies link to the same live pages as the full index.
export const FEATURED = [
  { id: 'marble-collapse', why: 'Fracture', title: 'Marble collapse' },
  { id: 'hair', why: 'Strand dynamics', title: 'Hair in motion' },
  { id: 'jelly-pour', why: 'Soft bodies', title: 'Jelly pour' },
  { id: 'rope', why: 'Constraints', title: 'Rope and crate' },
  { id: 'fashion-runway', why: 'Garment simulation', title: 'Fashion runway' },
  { id: 'sdf-gear-train', why: 'SDF contact', title: 'Gear train' },
  { id: 'nedo-sheets', why: 'Friction', title: 'Layers on a sphere' },
  { id: 'ragdoll-pile', why: 'Joint limits', title: 'Ragdoll staircase' },
  { id: 'showcase-mass-ratio', why: 'Mass ratios', title: 'Heavy on light' },
  { id: 'nedo-twist', why: 'Cloth', title: 'Twist' },
  { id: 'nedo-squishy', why: 'Elasticity', title: 'Squash and recover' },
  { id: 'contacts-2d', why: '2D balance', title: 'Card house', scene: 'Cards' },
];
