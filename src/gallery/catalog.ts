// The demo gallery (examples/index.html) and the shared demo navigation (./demo-nav.ts): every page,
// scene collection and command, as plain data. Deliberately imports nothing: the gallery must load
// without the solver, Three.js, Rapier or a GPU device. tests/gallery.test.ts checks this list against
// the real scene registries (src/avbd2d/sim.ts, src/avbd3d/sim.ts via src/ui/scene-menu.ts,
// src/comparison/scenes.ts, src/sdf-released/scenes.ts, examples/paper-cases-scene.ts) and the Vite
// page inputs, so a new scene or page without an entry fails. Adding a demo is one entry here: the
// gallery card, the section, the previous/next chain and the scene menu of the page's navigation bar
// all come from it.
//
// Links are relative to /examples/index.html. Only query parameters the pages actually read are used:
// `?scene=` on the 3D (/) and 2D (/2d.html) viewers, compare-side.html and sdf-released.html,
// `?preset=` on sdf.html, `?case=` and `?mode=` on examples/paper-cases.html. compare.html has no deep
// link and lists its contents with a `pick` hint.

/** Sections, in page order: what a visitor is looking for. Every entry belongs to exactly one. */
export type SectionId = 'avbd-paper' | 'vbd' | 'sdf' | 'rigid' | 'particles' | 'scale' | 'library' | 'rapier' | 'results';
/** How you use it: an interactive scene, a page or command that prints a result, a timing tool, or a written guide. */
export type Kind = 'playable' | 'headless' | 'benchmark' | 'guide';
/** Which solver the entry runs: three-avbd's AVBD, the plain-VBD switch of the paper cases, or Rapier beside AVBD. */
export type Solver = 'avbd' | 'vbd' | 'rapier';
/** What it needs: WebGPU; WebGPU for the large scenes but CPU for the small ones; Node (no GPU); Node with headless Dawn; nothing (a static page). */
export type Requirement = 'webgpu' | 'webgpu-or-cpu' | 'node' | 'node-gpu' | 'none';
export type Dimension = '2D' | '3D';
/** Papers whose figures or released scenes an entry reproduces. */
export type PaperId = 'avbd' | 'sdf';

export interface Section { id: SectionId; title: string; blurb: string }

/** A paper figure or released demo an entry or scene follows. `figure` is the paper's own label, e.g. "Fig. 1". */
export interface PaperRef { paper: PaperId; figure?: string; note?: string }

/** A named scene or preset inside an entry: a direct link when the page reads one, else where to pick it. */
export interface Item {
  label: string;
  href?: string;
  /** Searchable names the item also covers, e.g. the body-count variants of one comparison family. */
  covers?: string[];
  /** A very large scene: the link opens it paused and the chip is marked (see HEAVY_NOTE). */
  heavy?: boolean;
  /** The paper figure this scene follows, when the entry holds several figures. */
  figure?: string;
}

/** Shown with any entry that has heavy items. Paused does not bound the cost: the scene is still built in full. */
export const HEAVY_NOTE = 'Marked heavy: opens paused, but the whole scene is still built. Memory and time on your device are not qualified.';

export interface Link { label: string; href: string; note?: string }

/**
 * How to capture a real thumbnail of an entry from its own page (tools/capture-gallery.ts, run on a hardware
 * GPU; see docs/MEDIA.md). Its hash (capture.ts) ties a captured asset to these exact settings, so a changed
 * recipe falls back to the illustration until it is captured again. No page takes a camera parameter: each
 * capture uses the scene's own opening camera.
 */
export interface CaptureRecipe {
  /** The page and its scene parameters, relative to /examples/index.html. Capture parameters are added by the tool. */
  url: string;
  /**
   * When the frame is ready: after exactly `steps` simulation steps (pages that implement the step hook, the 3D
   * and 2D viewers), or `waitMs` after the first animation frames (any page; wall-clock, so not repeatable).
   */
  ready: { steps: number } | { waitMs: number };
  /** A still image, or a short muted loop (with a still poster) that starts at the ready point. */
  output: 'still' | 'loop';
  /** Loop length in seconds. */
  seconds?: number;
  /** Viewport in CSS pixels and the device pixel ratio the page sees. */
  size: [number, number];
  dpr: number;
  /** Clip to the page's largest canvas with the page's own UI hidden, or keep the whole viewport (text pages). */
  target: 'canvas' | 'page';
}

export interface Entry {
  id: string;
  title: string;
  /** One concrete sentence: what to try and what it shows. */
  description: string;
  section: SectionId;
  kind: Kind;
  solvers: Solver[];
  requires: Requirement;
  /** Under active development; behaviour and API may change. */
  experimental?: boolean;
  /** A measuring or inspection tool rather than a showpiece; listed after the showpieces of its section. */
  diagnostic?: boolean;
  /** 2D or 3D, where it matters. */
  dimension?: Dimension;
  /** The paper figure or released demo this entry reproduces, if any. */
  paper?: PaperRef;
  /** Primary action. Absent for commands, which show `command` instead. */
  href?: string;
  command?: string;
  /** Repository source path (shown as a "source" link). */
  source?: string;
  /** Static illustration in /public/gallery, shown (and labelled) until a matching capture exists. */
  thumb: string;
  thumbAlt: string;
  /** How to capture this entry's real thumbnail; absent with `noCapture` saying why. */
  capture?: CaptureRecipe;
  noCapture?: string;
  items?: Item[];
  /** Hint shown above `items` when they cannot be linked directly. */
  pick?: string;
  links?: Link[];
  /** Honest limits worth reading before drawing conclusions. */
  limits?: string;
  /** Paired study: the same physical intent built in each engine. */
  pair?: { rapier: string; avbd: string };
}

export const SECTIONS: Section[] = [
  { id: 'avbd-paper', title: 'AVBD paper', blurb: "Scenes after the AVBD paper's figures (Giles, Diaz & Yuksel, SIGGRAPH 2025), on your GPU. Each card names its figure; sizes and timings are not claims about your device." },
  { id: 'vbd', title: 'VBD comparison', blurb: "The AVBD paper's spring-ratio cases with a switch to plain VBD. The VBD paper's own elastic-body demos are not reproduced here." },
  { id: 'sdf', title: 'SDF collisions', blurb: 'Rings, gears and hollow shapes that keep their holes, through signed distance fields. Experimental.' },
  { id: 'rigid', title: 'Rigid bodies: contacts, joints, breaking', blurb: "Stacks, friction, ropes, bridges and joints that snap or bend, from the authors' 3D and 2D demos." },
  { id: 'particles', title: 'Particles and cloth-like sheets', blurb: 'Particles on distance constraints and sheets of linked rigid plates. Not a cloth or continuum solver.' },
  { id: 'scale', title: 'Scale', blurb: 'How many bodies your GPU keeps up with: piles, columns, paintings made of blocks and scenes you size yourself.' },
  { id: 'library', title: 'Build with the library', blurb: 'Small programs that use only the public package entries; copy them into your project.' },
  { id: 'rapier', title: 'Comparisons with Rapier', blurb: 'The same intent in Rapier and three-avbd. Check quality first; timings come second.' },
  { id: 'results', title: 'Benchmarks and results', blurb: "Timing tools and recorded results against the paper's reported times." },
];

export const KIND_LABELS: Record<Kind, string> = { playable: 'Playable', headless: 'Headless', benchmark: 'Benchmark', guide: 'Guide' };
export const SOLVER_LABELS: Record<Solver, string> = { avbd: 'AVBD', vbd: 'VBD comparison', rapier: 'Rapier' };
export const PAPER_LABELS: Record<PaperId, string> = { avbd: 'AVBD paper', sdf: 'SDF collision paper' };
export const REQUIREMENT_LABELS: Record<Requirement, string> = {
  webgpu: 'WebGPU', 'webgpu-or-cpu': 'Small scenes: CPU physics available', node: 'Node, no GPU', 'node-gpu': 'Node + headless WebGPU', none: 'No GPU needed',
};
/** "AVBD paper Fig. 1", "SDF collision paper", ... */
export const paperLabel = (p: PaperRef) => `${PAPER_LABELS[p.paper]}${p.figure ? ` ${p.figure}` : ''}`;

const scene3D = (name: string, figure?: string): Item => ({ label: name, href: `../index.html?scene=${encodeURIComponent(name)}`, ...(figure ? { figure } : {}) });
const scene2D = (name: string): Item => ({ label: name, href: `../2d.html?scene=${encodeURIComponent(name)}` });
/** A comparison case: the searchable case ID selects exactly the linked input. */
const side = (label: string, scene: string): Item => {
  const heavy = isHeavyCase(scene);
  return { label, href: `../compare-side.html?scene=${scene}${heavy ? '&paused=1' : ''}`, covers: [scene], ...(heavy ? { heavy } : {}) };
};
/** Comparison cases of 9k bodies and up (rest-grid-10k, pile-10k, ring-9k, ring-110k...), named by their `Nk` count. */
export function isHeavyCase(id: string): boolean {
  const thousands = /-(\d+)k(?:-|$)/.exec(id);
  return thousands !== null && Number(thousands[1]) >= 9;
}
const GITHUB = 'https://github.com/sbobyn/three-avbd/blob/main/';
const TWO_D_LIMITS = "The 2D solver is a TypeScript port of the authors' 2D demo for study, with a GPU backend. It is not part of the published three-avbd package, which is 3D.";
const PLATES = 'The "cloth" is a grid of thin rigid plates on ball joints, not a cloth simulation.';
export const sourceUrl = (path: string) => GITHUB + path;
/** New cards without an illustration of their own show a neutral placeholder until they are captured. */
const PENDING_ALT = 'Placeholder: no picture of this scene yet';

// Capture recipes. Sizes are 16:9 to match the 320 × 180 card frame; stills are drawn at twice the card
// width, loops at a size that keeps a few seconds of video small. Step counts assume each viewer's own
// timestep and are starting points to tune on the capture machine (docs/MEDIA.md).
const STILL: Pick<CaptureRecipe, 'output' | 'size' | 'dpr' | 'target'> = { output: 'still', size: [960, 540], dpr: 1, target: 'canvas' };
const LOOP: Pick<CaptureRecipe, 'output' | 'size' | 'dpr' | 'target' | 'seconds'> = { output: 'loop', seconds: 4, size: [640, 360], dpr: 1, target: 'canvas' };
const PAGE: Pick<CaptureRecipe, 'output' | 'size' | 'dpr' | 'target'> = { output: 'still', size: [960, 540], dpr: 1, target: 'page' };
const viewerLoop = (item: Item, steps: number): CaptureRecipe => ({ url: item.href!, ready: { steps }, ...LOOP });
const viewerStill = (item: Item, steps: number): CaptureRecipe => ({ url: item.href!, ready: { steps }, ...STILL });

const RING = [scene3D('Brick Ring (28k)', 'Fig. 1'), scene3D('Brick Ring (110k)', 'Fig. 1')];
const WALLS = [scene3D('Brick Walls (27k)', 'Fig. 3'), scene3D('Wall Smash (2k)', 'Fig. 1/3')];
const PENDULUM = [scene3D('Heavy Pendulum', 'Fig. 7')];
const CHAIN_MAIL = [scene3D('Chain Mail (1.6k)', 'Fig. 12')];
const BREAKABLE = [scene3D('Breakable Wall (600)', 'Fig. 13')];
const RAGDOLLS = [scene3D('Ragdolls on Cloth (24k)', 'Fig. 14'), scene3D('Jointed Drop (34k)', 'Fig. 14')];
const CONTACTS_3D = ['Pyramid', 'Stack', 'Stack Ratio', 'Dynamic Friction', 'Static Friction'].map(n => scene3D(n));
const CONTACTS_2D = ['Pyramid', 'Cards', 'Stack', 'Stack Ratio', 'Dynamic Friction', 'Static Friction'].map(scene2D);
const JOINTS_3D = ['Rope', 'Heavy Rope', 'Bridge', 'Breakable', 'Plastic Beam', 'Spring', 'Spring Ratio', 'Soft Body'].map(n => scene3D(n));
const JOINTS_2D = ['Rope', 'Heavy Rope', 'Hanging Rope', 'Rod', 'Spring', 'Spring Ratio', 'Soft Body', 'Joint Grid', 'Net', 'Motor', 'Fracture'].map(scene2D);
const FLAG = [scene3D('Flag in the Wind (1.5k)')];
const SCALE_3D = ['Jointed Drop (34k)', 'Box Pile (4k)', 'Box Pile (32k)', 'Box Columns (100k)'];
const PAINTINGS = ['Starry Night (20k)', 'Mona Lisa Tower (50k)'].map(n => scene3D(n));
const SCALE_2D = [
  'Pyramid 50 (1.3k)', 'Pyramid 100 (5k)', 'Box Rain 40x25 (1k)', 'Box Rain 100x50 (5k)', 'Joint Lattice 64x64 (4k)', 'Wrecking Ball 100x40 (4k)',
  'Pyramid 200 (20k)', 'Wrecking Ball 400x100 (40k)', 'Box Rain 900x100 (90k)', 'Joint Lattice 320x320 (100k)', 'Joint Lattice 512x512 (262k)',
].map(scene2D);
const PAPER_CASES: Item[] = [
  { label: 'Fig. 2: spring chain', href: './paper-cases.html?case=fig2', figure: 'Fig. 2', covers: ['fig2'] },
  { label: 'Fig. 4: chain between fixed blocks', href: './paper-cases.html?case=fig4', figure: 'Fig. 4', covers: ['fig4'] },
  { label: 'Hanging particle chain', href: './paper-cases.html?case=chain', covers: ['chain'] },
];
const SDF_PRESETS: Item[] = [
  { label: '01 · Rings', href: '../sdf.html?preset=rings' }, { label: '02 · Twisted solids', href: '../sdf.html?preset=warps' }, { label: '03 · Baked gears', href: '../sdf.html?preset=gears' },
];
const RELEASED = ['Box Stack', 'Gear Stack', 'Falling Boxes', 'Falling Boxes: Bend', 'Falling Boxes: Twist', 'Falling Boxes: Displace', 'Pile of Chairs', 'Spiky Wheel', 'Cows on Spikes', 'Bunny Pile', 'Primitives']
  .map((label, i): Item => ({ label, href: `../sdf-released.html?scene=${i}` }));

export const ENTRIES: Entry[] = [
  // --- AVBD paper: one card per figure -----------------------------------------------------------------
  {
    id: 'fig1-brick-ring', title: 'Brick ring smash', section: 'avbd-paper', kind: 'playable', solvers: ['avbd'], requires: 'webgpu', dimension: '3D',
    paper: { paper: 'avbd', figure: 'Fig. 1' },
    description: 'A sphere rolls in and topples a ring wall of bricks: the 28,000-brick quarter-size version, or the full 110,000.',
    href: RING[0].href, source: 'src/avbd3d/bench-scenes.ts', thumb: 'paper-3d.svg',
    thumbAlt: 'A circular ring of bricks, partly toppled, seen from above at an angle',
    capture: viewerLoop(RING[0], 30), items: RING,
    limits: "Scene layout follows the paper; its reported timings are not a claim about your device. See Results vs the paper.",
  },
  {
    id: 'fig3-brick-walls', title: 'Brick walls and wall smash', section: 'avbd-paper', kind: 'playable', solvers: ['avbd'], requires: 'webgpu', dimension: '3D',
    paper: { paper: 'avbd', figure: 'Fig. 3' },
    description: 'Two heavy spheres plough through a field of triangular brick walls, or one ball punches a 2,000-brick wall.',
    href: WALLS[0].href, source: 'src/avbd3d/bench-scenes.ts', thumb: 'pending.svg',
    thumbAlt: PENDING_ALT,
    capture: viewerLoop(WALLS[0], 30), items: WALLS,
    limits: 'Brick Walls is the paper scene at a twentieth of the bricks. Wall Smash is a smaller wall in the style of Figs. 1 and 3, not a figure of its own.',
  },
  {
    id: 'fig7-heavy-pendulum', title: 'Heavy pendulum', section: 'avbd-paper', kind: 'playable', solvers: ['avbd'], requires: 'webgpu', dimension: '3D',
    paper: { paper: 'avbd', figure: 'Fig. 7' },
    description: 'Fifty light links carry a block 50,000 times heavier and swing without stretching: the mass ratio AVBD is built for.',
    href: PENDULUM[0].href, source: 'src/avbd3d/bench-scenes.ts', thumb: 'pending.svg',
    thumbAlt: PENDING_ALT,
    capture: viewerLoop(PENDULUM[0], 30), items: PENDULUM,
  },
  {
    id: 'fig12-chain-mail', title: 'Chain mail', section: 'avbd-paper', kind: 'playable', solvers: ['avbd'], requires: 'webgpu', dimension: '3D',
    paper: { paper: 'avbd', figure: 'Fig. 12' },
    description: 'A 40 × 40 net of linked plates hung by its corners catches heavy balls; change their density in the scene panel.',
    href: CHAIN_MAIL[0].href, source: 'src/avbd3d/bench-scenes.ts', thumb: 'pending.svg',
    thumbAlt: PENDING_ALT,
    capture: viewerLoop(CHAIN_MAIL[0], 60), items: CHAIN_MAIL,
  },
  {
    id: 'fig13-breakable-wall', title: 'Breakable wall', section: 'avbd-paper', kind: 'playable', solvers: ['avbd'], requires: 'webgpu', dimension: '3D',
    paper: { paper: 'avbd', figure: 'Fig. 13' },
    description: 'Bricks welded by hard joints that break above a set force: fire the cannonball and watch the wall crack, not shatter.',
    href: BREAKABLE[0].href, source: 'src/avbd3d/bench-scenes.ts', thumb: 'pending.svg',
    thumbAlt: PENDING_ALT,
    capture: viewerStill(BREAKABLE[0], 2), items: BREAKABLE,
  },
  {
    id: 'fig14-ragdolls', title: 'Ragdolls on a sheet of plates', section: 'avbd-paper', kind: 'playable', solvers: ['avbd'], requires: 'webgpu', dimension: '3D',
    paper: { paper: 'avbd', figure: 'Fig. 14', note: 'stand-in' },
    description: 'Thousands of jointed ragdolls drop onto a pinned sheet; Jointed Drop drops jointed plates onto chain mail instead.',
    href: RAGDOLLS[0].href, source: 'src/avbd3d/bench-scenes.ts', thumb: 'pending.svg',
    thumbAlt: PENDING_ALT,
    capture: viewerLoop(RAGDOLLS[0], 60), items: RAGDOLLS,
    limits: `Stand-ins for Fig. 14 at about two-thirds of its bodies. ${PLATES}`,
  },

  // --- VBD comparison ---------------------------------------------------------------------------------
  {
    id: 'paper-cases', title: 'Paper cases: AVBD and VBD', section: 'vbd', kind: 'playable', solvers: ['avbd', 'vbd'], requires: 'none', dimension: '3D',
    paper: { paper: 'avbd', figure: 'Figs. 2 and 4' },
    description: "The paper's Fig. 2 and Fig. 4 spring-ratio cases and a hanging particle chain, with a switch to plain VBD and the measured extensions beside the view.",
    href: './paper-cases.html', source: 'examples/paper-cases.ts', thumb: 'paper-cases.svg',
    thumbAlt: 'Two hanging block-and-spring chains side by side, one stretched far more than the other',
    capture: { url: './paper-cases.html?case=fig2&mode=vbd', ready: { waitMs: 4000 }, ...STILL }, items: PAPER_CASES,
    limits: "Runs on the CPU reference solver, not the GPU World (which has no VBD mode); WebGPU draws when present, else WebGL 2. Plain VBD here is AVBD with its augmentation off, not the VBD paper's elastic-body solver.",
  },

  // --- SDF collisions -----------------------------------------------------------------------------------
  {
    id: 'sdf-playground', title: 'SDF playground', section: 'sdf', kind: 'playable', solvers: ['avbd'], requires: 'webgpu', experimental: true, dimension: '3D',
    description: 'Drop rings, twisted solids and baked gears into a pile and grab them. Rings hook through each other because their holes stay open.',
    href: '../sdf.html', source: 'src/sdf-showcase/main.ts', thumb: 'sdf-playground.svg',
    thumbAlt: 'Two tori linked through each other above a twisted block and a gear',
    capture: { url: SDF_PRESETS[0].href!, ready: { waitMs: 5000 }, ...LOOP }, items: SDF_PRESETS,
  },
  {
    id: 'sdf-gear-train', title: 'Gear train', section: 'sdf', kind: 'playable', solvers: ['avbd'], requires: 'webgpu', experimental: true, dimension: '3D',
    description: 'Turn one wheel and watch tooth contacts alone drive the rest of the train; no joints couple the gears.',
    href: '../sdf-gears.html', source: 'src/sdf-gears/main.ts', thumb: 'sdf-gear-train.svg',
    thumbAlt: 'Three meshing gears of different sizes with arrows showing opposite rotation',
    capture: { url: '../sdf-gears.html', ready: { waitMs: 5000 }, ...STILL },
  },
  {
    id: 'sdf-released', title: 'SDF collision studies', section: 'sdf', kind: 'playable', solvers: ['avbd'], requires: 'webgpu', experimental: true, dimension: '3D',
    paper: { paper: 'sdf', note: 'released demo scenes' },
    description: "Eleven scenes after the SDF collision paper's released demo: chairs, bunnies, spiky wheels. Compare mesh-quality and released contact settings.",
    href: '../sdf-released.html', source: 'src/sdf-released/scenes.ts', thumb: 'sdf-released.svg',
    thumbAlt: 'A wheel with spikes resting on a pile of small chair shapes',
    capture: { url: RELEASED[6].href!, ready: { waitMs: 6000 }, ...STILL }, items: RELEASED,
    limits: 'Reproductions, not paper parity: the original uses a CPU optimizer and a different solver. See docs/SDF_RELEASED_COMPARISON.md.',
  },
  {
    id: 'sdf-gear', title: 'Two meshing gears', section: 'sdf', kind: 'playable', solvers: ['avbd'], requires: 'webgpu', experimental: true, dimension: '3D',
    description: 'The smallest SDF example: bake a gear mesh, drive one gear kinematically and let its teeth push the other.',
    href: './sdf-gear.html', source: 'examples/sdf-gear.ts', thumb: 'sdf-gear.svg',
    thumbAlt: 'Two gears with clearly drawn teeth meshing at one point',
    capture: { url: './sdf-gear.html', ready: { waitMs: 4000 }, ...STILL },
  },
  {
    id: 'sdf-hollow', title: 'Balls in a torus', section: 'sdf', kind: 'playable', solvers: ['avbd'], requires: 'webgpu', experimental: true, dimension: '3D',
    description: 'Drop balls into an analytic torus field: they rest inside the tube and fall through the hole, which a convex hull would fill.',
    href: './sdf-hollow.html', source: 'examples/sdf-hollow.ts', thumb: 'sdf-hollow.svg',
    thumbAlt: 'A cut-away torus with balls lying inside its tube and one dropping through the centre hole',
    capture: { url: './sdf-hollow.html', ready: { waitMs: 4000 }, ...LOOP },
  },
  {
    id: 'sdf-from-mesh', title: 'SDF from a mesh', section: 'sdf', kind: 'playable', solvers: ['avbd'], requires: 'webgpu', experimental: true, dimension: '3D', diagnostic: true,
    description: 'Bake a field from a triangle mesh in a worker, read its mass properties and principal frame, and see where the API stops.',
    href: './sdf-from-mesh.html', source: 'examples/sdf-from-mesh.ts', thumb: 'sdf-from-mesh.svg',
    thumbAlt: 'A triangle mesh outline over a grid of distance samples with principal axes drawn through it',
    capture: { url: './sdf-from-mesh.html', ready: { waitMs: 5000 }, ...PAGE },
  },

  // --- Rigid bodies -----------------------------------------------------------------------------------------
  {
    id: 'playground-3d', title: '3D physics playground', section: 'rigid', kind: 'playable', solvers: ['avbd'], requires: 'webgpu-or-cpu', dimension: '3D',
    description: 'Drag blocks, press Space to fire a cannonball and switch scenes from the menu. A one-time GPU speed check picks the opening scene: a 28,000-brick ring, a 2,000-body wall or a Pyramid.',
    href: '../index.html', source: 'src/app3d/main.ts', thumb: 'playground-3d.svg',
    thumbAlt: 'Coloured blocks stacked in a pyramid with a cannonball flying towards it',
    noCapture: 'Its opening scene depends on the speed check; the scene cards below carry the captures.',
  },
  {
    id: 'contacts-3d', title: 'Stacks and friction in 3D', section: 'rigid', kind: 'playable', solvers: ['avbd'], requires: 'webgpu-or-cpu', dimension: '3D',
    description: 'Put a heavy block on a light one in Stack Ratio, or watch boxes hold and slide on Static and Dynamic Friction slopes.',
    href: CONTACTS_3D[0].href, source: 'src/avbd3d/ref/scenes.ts', thumb: 'contacts-3d.svg',
    thumbAlt: 'A tall stack with a large block resting on a small one, beside boxes on a slope',
    capture: viewerStill(CONTACTS_3D[0], 120), items: CONTACTS_3D,
  },
  {
    id: 'contacts-2d', title: 'Stacks and friction in 2D', section: 'rigid', kind: 'playable', solvers: ['avbd'], requires: 'webgpu-or-cpu', dimension: '2D',
    description: "The authors' 2D demo ported to TypeScript: build a house of Cards, then switch the backend between CPU and GPU to compare.",
    href: CONTACTS_2D[0].href, source: 'src/avbd2d/ref/scenes.ts', thumb: 'contacts-2d.svg',
    thumbAlt: 'A flat 2D pyramid of boxes next to a leaning house of cards',
    capture: viewerStill(CONTACTS_2D[1], 120), items: CONTACTS_2D,
    limits: TWO_D_LIMITS,
  },
  {
    id: 'joints-3d', title: 'Ropes, bridges and breakable joints', section: 'rigid', kind: 'playable', solvers: ['avbd'], requires: 'webgpu-or-cpu', dimension: '3D',
    description: 'Hang a heavy block on a rope, load a bridge, snap a Breakable chain or bend the Plastic Beam until it stays bent.',
    href: JOINTS_3D[2].href, source: 'src/avbd3d/ref/scenes.ts', thumb: 'joints-3d.svg',
    thumbAlt: 'A plank bridge sagging between two posts, with a broken chain hanging beside it',
    capture: viewerLoop(JOINTS_3D[2], 30), items: JOINTS_3D,
    limits: 'Soft Body is a grid of rigid boxes held by soft joints, not a continuum or finite-element soft body. The scene names follow the AVBD demos.',
  },
  {
    id: 'joints-2d', title: 'Ropes, nets and motors in 2D', section: 'rigid', kind: 'playable', solvers: ['avbd'], requires: 'webgpu-or-cpu', dimension: '2D',
    description: 'Shake a Net, drive the Motor, or break a jointed block apart in Fracture. Drag any body to pull it.',
    href: JOINTS_2D[0].href, source: 'src/avbd2d/ref/scenes.ts', thumb: 'joints-2d.svg',
    thumbAlt: 'A 2D net of jointed nodes sagging under a weight, next to a spinning motor',
    capture: viewerLoop(JOINTS_2D[8], 30), items: JOINTS_2D,
    limits: `Soft Body is a grid of rigid boxes held by soft joints, not a continuum soft body. ${TWO_D_LIMITS}`,
  },

  // --- Particles and cloth-like sheets ------------------------------------------------------------------
  {
    id: 'particle-sheet', title: 'Particle sheet', section: 'particles', kind: 'playable', solvers: ['avbd'], requires: 'webgpu', dimension: '3D',
    description: 'Particles on distance constraints: a sheet pinned at one corner and held at another to a circling kinematic target, draped over rigid shapes.',
    href: './particle-sheet.html', source: 'examples/particle-sheet.ts', thumb: 'particle-sheet.svg',
    thumbAlt: 'A grid of particles draped over a sphere, one corner on a circling marker',
    capture: { url: './particle-sheet.html', ready: { waitMs: 4000 }, ...LOOP },
  },
  {
    id: 'flag-pole', title: 'Flag on a jointed pole', section: 'particles', kind: 'playable', solvers: ['avbd'], requires: 'webgpu', dimension: '3D',
    description: 'A particle flag hard-attached to a sprung pole of rigid segments: throw balls at either, or sway the base on a kinematic target, and each moves the other.',
    href: './flag-pole.html', source: 'examples/flag-pole.ts', thumb: 'flag-pole.svg',
    thumbAlt: 'A cloth flag hanging from a segmented pole, a ball flying towards it',
    capture: { url: './flag-pole.html', ready: { waitMs: 4000 }, ...STILL },
    limits: 'No wind, so the flag hangs. Particles touch rigid bodies at their centres only, never each other; no cloth surface is drawn.',
  },
  {
    id: 'flag-wind', title: 'Flag in the wind', section: 'particles', kind: 'playable', solvers: ['avbd'], requires: 'webgpu', dimension: '3D',
    description: 'A flag of 1,500 linked rigid plates flaps on a pole; set the wind speed in its panel.',
    href: FLAG[0].href, source: 'src/avbd3d/bench-scenes.ts', thumb: 'pending.svg',
    thumbAlt: PENDING_ALT,
    capture: viewerLoop(FLAG[0], 120), items: FLAG,
    limits: PLATES,
  },

  // --- Scale -------------------------------------------------------------------------------------------------
  {
    id: 'showcase-scale', title: 'How many bodies?', section: 'scale', kind: 'playable', solvers: ['avbd'], requires: 'webgpu', dimension: '3D',
    description: 'Slide from 1,000 to 500,000 boxes and spheres poured into an arena, drawn straight from the solver; fire a heavy ball through the pile and read the frame time and steps per second.',
    href: './showcase-scale.html', source: 'examples/showcase-scale.ts', thumb: 'showcase-scale.svg',
    thumbAlt: 'A walled arena heaped with thousands of small boxes and spheres, a heavy ball arriving, and a slider above',
    capture: { url: './showcase-scale.html', ready: { waitMs: 8000 }, ...LOOP },
    limits: 'Starts at 20,000. The largest counts need a large GPU buffer limit and are slow on older GPUs. The public API has no GPU step timer, so the page shows frame time, steps per second and simulation speed.',
  },
  {
    id: 'showcase-mass-ratio', title: 'Heavy on light', section: 'scale', kind: 'playable', solvers: ['avbd'], requires: 'webgpu', dimension: '3D',
    description: 'Sixty-four towers of small blocks, each carrying a heavy slab 10 to 10,000 times the mass of one block: choose the ratio, see how far the slabs drift, then pull the supports out of a tower.',
    href: './showcase-mass-ratio.html', source: 'examples/showcase-mass-ratio.ts', thumb: 'showcase-mass-ratio.svg',
    thumbAlt: 'Three towers of small light blocks, each carrying a large dark slab; the right one has lost its lower supports and the slab is coming down',
    capture: { url: './showcase-mass-ratio.html', ready: { waitMs: 6000 }, ...STILL },
    limits: 'The ratio is the slab to ONE light block; each slab rests on sixteen piers, so each pier carries a sixteenth of it. A single column of blocks does not hold as much.',
  },
  {
    id: 'scale-3d', title: 'Scale tests in 3D', section: 'scale', kind: 'playable', solvers: ['avbd'], requires: 'webgpu', dimension: '3D',
    description: 'Push the body count: pile 32,000 boxes or stand 100,000 in columns, and read the step time in the timing panel.',
    href: '../index.html?scene=Box%20Pile%20(4k)', source: 'src/avbd3d/bench-scenes.ts', thumb: 'scale-3d.svg',
    thumbAlt: 'A dense heap of many small boxes beside tall thin columns',
    capture: viewerStill(scene3D('Box Columns (100k)'), 2),
    // Jointed Drop is also listed under Fig. 14; this card keeps every size test together
    items: SCALE_3D.map(n => scene3D(n)),
  },
  {
    id: 'paintings-3d', title: 'Paintings made of blocks', section: 'scale', kind: 'playable', solvers: ['avbd'], requires: 'webgpu', dimension: '3D',
    description: 'Knock down Starry Night built from 20,000 coloured blocks, or the 50,000-block Mona Lisa Tower.',
    href: PAINTINGS[0].href, source: 'src/avbd3d/painting.ts', thumb: 'paintings-3d.svg',
    thumbAlt: 'A wall of small coloured tiles forming swirling sky, with a tall tiled tower beside it',
    capture: viewerStill(PAINTINGS[0], 2), items: PAINTINGS,
  },
  {
    id: 'scale-2d', title: 'Scale tests in 2D', section: 'scale', kind: 'playable', solvers: ['avbd'], requires: 'webgpu-or-cpu', dimension: '2D',
    description: 'Rain thousands of boxes or swing a wrecking ball into a 40,000-box wall. The smaller sizes run on the CPU; the largest need the GPU backend.',
    href: SCALE_2D[0].href, source: 'src/avbd2d/bench-scenes.ts', thumb: 'scale-2d.svg',
    thumbAlt: 'A wrecking ball on a chain swinging into a wide wall of small boxes',
    capture: viewerLoop(SCALE_2D[5], 30), items: SCALE_2D,
    limits: TWO_D_LIMITS,
  },
  {
    id: 'custom', title: 'Build your own scene', section: 'scale', kind: 'playable', solvers: ['avbd'], requires: 'webgpu-or-cpu',
    description: 'Pick a scene type and body count from the Custom panel and find where your device stops keeping up.',
    href: '../index.html?scene=Custom', source: 'src/avbd3d/custom.ts', thumb: 'custom.svg',
    thumbAlt: 'A slider controlling how many blocks fill a scene',
    capture: { url: '../index.html?scene=Custom', ready: { steps: 120 }, ...STILL },
    items: [{ label: '3D Custom (WebGPU)', href: '../index.html?scene=Custom' }, { label: '2D Custom', href: '../2d.html?scene=Custom' }],
    limits: `The 2D Custom scene runs on the 2D solver. ${TWO_D_LIMITS}`,
  },

  // --- Build with the library --------------------------------------------------------------------------
  {
    id: 'basic-world', title: 'Basic world', section: 'library', kind: 'playable', solvers: ['avbd'], requires: 'webgpu', dimension: '3D',
    description: 'A box pyramid, raining spheres, convex-hull rocks and a breakable joint chain in one short file: the place to start your own scene.',
    href: './basic.html', source: 'examples/basic.ts', thumb: 'basic-world.svg',
    thumbAlt: 'A small box pyramid with spheres falling and rocks on the ground',
    capture: { url: './basic.html', ready: { waitMs: 4000 }, ...STILL },
  },
  {
    id: 'body-lifecycle', title: 'Body lifecycle', section: 'library', kind: 'headless', solvers: ['avbd'], requires: 'webgpu',
    description: 'Enable, disable, reset and remove bodies, and watch a freed slot get reused. Prints the result; nothing is drawn.',
    href: './body-lifecycle.html', source: 'examples/body-lifecycle.ts', thumb: 'body-lifecycle.svg',
    thumbAlt: 'A row of body slots, one crossed out and then refilled',
    capture: { url: './body-lifecycle.html', ready: { waitMs: 4000 }, ...PAGE },
  },
  {
    id: 'body-pool', title: 'Body pool', section: 'library', kind: 'headless', solvers: ['avbd'], requires: 'webgpu',
    description: 'A fixed-storage World recycling spheres through a BodyPool with no new GPU allocations. Prints the result.',
    href: './body-pool.html', source: 'examples/body-pool.ts', thumb: 'body-pool.svg',
    thumbAlt: 'Spheres leaving and re-entering a fixed rack of slots',
    capture: { url: './body-pool.html', ready: { waitMs: 4000 }, ...PAGE },
  },
  {
    id: 'pose-playback', title: 'Pose playback', section: 'library', kind: 'playable', solvers: ['avbd'], requires: 'webgpu', dimension: '3D',
    description: 'Play back a pose track you captured with the headless World in Node: choose the JSON file it wrote; plain Three.js draws it, with no physics in the page.',
    href: './pose-playback.html', source: 'examples/pose-playback.ts', thumb: 'pose-playback.svg',
    thumbAlt: 'A saved track file feeding ghosted copies of a sphere along a bounce path',
    noCapture: 'Shows nothing until you choose a track file you captured yourself.',
    links: [{ label: 'Capture CLI (Node + Dawn)', href: sourceUrl('examples/pose-capture.ts') }, { label: 'User guide steps', href: sourceUrl('docs/USER_GUIDE.md#capture-poses-and-play-them-back') }],
    limits: 'Needs a track file you capture yourself on a hardware GPU; none ships with the site. Transforms only: no velocities, events or World state, so it cannot restore a World or claim a repeatable replay. Example-local, provisional format.',
  },
  {
    id: 'static-projectile', title: 'Static projectile queries', section: 'library', kind: 'headless', solvers: ['avbd'], requires: 'node',
    description: 'Sweep spheres against static meshes on the CPU with three-avbd/queries; no browser or GPU needed.',
    command: 'node --experimental-transform-types examples/static-projectile.ts', source: 'examples/static-projectile.ts', thumb: 'static-projectile.svg',
    thumbAlt: 'A sphere swept along a dashed path, stopping where it meets a wall',
    noCapture: 'A terminal command; there is no page to capture.',
  },
  {
    id: 'fresh-project', title: 'Fresh project setup', section: 'library', kind: 'guide', solvers: ['avbd'], requires: 'webgpu',
    description: 'Follow the setup guide to install a locally built package in a new Vite project, then copy two files to check it works outside this repository.',
    href: sourceUrl('docs/SETUP.md#fresh-threejs-consumer'), source: 'examples/fresh-project/main.js', thumb: 'fresh-project.svg',
    thumbAlt: 'An opened package box with a small cube inside',
    noCapture: 'A written guide; there is no page to capture.',
  },

  // --- Comparisons with Rapier -------------------------------------------------------------------------
  {
    id: 'interlocking-pair', title: 'Interlocking sculpture: Rapier and AVBD', section: 'rapier', kind: 'playable', solvers: ['rapier', 'avbd'], requires: 'webgpu', experimental: true, dimension: '3D',
    description: 'Two linked rings hang on a peg with contact only, no joints. Push the lower ring in Rapier first, then do the same in the AVBD counterpart.',
    href: './interlocking-rapier.html', source: 'docs/PAIRED_STUDIES.md', thumb: 'interlocking-pair.svg',
    thumbAlt: 'Two linked rings hanging from a peg, drawn twice side by side',
    capture: { url: './interlocking-avbd.html', ready: { waitMs: 5000 }, ...STILL },
    pair: { rapier: './interlocking-rapier.html', avbd: './interlocking-avbd.html' },
    links: [{ label: 'Bounded trial CLI', href: sourceUrl('scripts/interlocking-trial.ts') }],
    limits: 'Same rings, peg, mass, push and camera, but different geometry: Rapier uses 16–64 convex pieces per ring, AVBD exact analytic torus fields. AVBD reads poses back asynchronously, has no native sleeping or CCD, does not model restitution, and its default SDF regularization can add drag. Observations, not a winner or a benchmark.',
  },
  {
    id: 'side-by-side', title: 'Rapier and AVBD side by side', section: 'rapier', kind: 'playable', solvers: ['rapier', 'avbd'], requires: 'webgpu', dimension: '3D', diagnostic: true,
    description: 'Run one scene in both engines at once with linked cameras; each scene says whether it is valid for a resting comparison.',
    href: '../compare-side.html', source: 'src/comparison/side.ts', thumb: 'side-by-side.svg',
    thumbAlt: 'A split view with the same pile of boxes on the left and right',
    capture: { url: '../compare-side.html?scene=pile-1k', ready: { waitMs: 6000 }, ...PAGE },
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
    id: 'quality-runner', title: 'Physics quality comparison', section: 'rapier', kind: 'headless', solvers: ['rapier', 'avbd'], requires: 'webgpu', diagnostic: true,
    description: 'Measure one case in both engines without drawing: floor and contact penetration checks, an exact replay and batched timing, with a raw JSON report.',
    href: '../compare.html', source: 'src/comparison/run.ts', thumb: 'quality-runner.svg',
    thumbAlt: 'Two overlaid error curves on a chart with a pass threshold line',
    noCapture: 'Shows a form until you run a case; a capture would show no result.',
    pick: 'Choose any of the side-by-side cases from the Scene menu on the page.',
    limits: 'Preliminary, physics only. Passing the penetration targets does not establish overall accuracy; compare timings only where both engines meet them. See docs/COMPARISON.md.',
  },
  {
    id: 'compare-cli', title: 'Comparison from the terminal', section: 'rapier', kind: 'headless', solvers: ['rapier', 'avbd'], requires: 'node-gpu', diagnostic: true,
    description: 'Run the same comparison cases headless in Node with Dawn and print or save the report.',
    command: 'pnpm compare:rapier', source: 'scripts/compare-rapier.ts', thumb: 'command.svg',
    thumbAlt: 'A terminal window printing a small table',
    noCapture: 'A terminal command; there is no page to capture.',
  },

  // --- Benchmarks and results ---------------------------------------------------------------------------
  {
    id: 'results', title: 'Results vs the paper', section: 'results', kind: 'benchmark', solvers: ['avbd'], requires: 'none',
    paper: { paper: 'avbd', note: 'reported timings' },
    description: "Recorded step times from saved machine reports beside the paper's reported times; paste your own report to add it.",
    href: '../results.html', source: 'src/results/main.ts', thumb: 'results.svg',
    thumbAlt: 'Paired bars comparing recorded times to reference times',
    capture: { url: '../results.html', ready: { waitMs: 2000 }, ...PAGE },
    limits: 'Saved reports name their machine; they do not certify other hardware.',
  },
  {
    id: 'bench-3d', title: 'Benchmark your GPU (3D)', section: 'results', kind: 'benchmark', solvers: ['avbd'], requires: 'webgpu', dimension: '3D',
    description: "Time the paper's 3D scenes on this machine and download the results for the Results page.",
    href: '../bench3d.html', source: 'src/bench3d/main.ts', thumb: 'bench.svg',
    thumbAlt: 'A stopwatch next to a bar chart',
    noCapture: 'Shows a start button until you run it; a capture would show no result.',
    links: [{ label: 'Headless: pnpm bench3d:gpu', href: sourceUrl('scripts/bench3d-gpu.ts') }],
  },
  {
    id: 'bench-2d', title: 'Benchmark your GPU (2D)', section: 'results', kind: 'benchmark', solvers: ['avbd'], requires: 'webgpu', dimension: '2D',
    description: 'Time a fixed 2D scene suite on this GPU per solver phase and copy the numbers back.',
    href: '../bench.html', source: 'src/bench2d/main.ts', thumb: 'bench-2d.svg',
    thumbAlt: 'Stacked timing bars split into solver phases',
    noCapture: 'Shows a start button until you run it; a capture would show no result.',
  },
];

/** The first row: a useful first pick of each sort. Ids of ENTRIES. */
export const FEATURED: { id: string; why: string }[] = [
  { id: 'playground-3d', why: 'See it move' },
  { id: 'interlocking-pair', why: 'Compare with Rapier' },
  { id: 'sdf-playground', why: 'Nonconvex shapes' },
  { id: 'basic-world', why: 'Write your own' },
];
