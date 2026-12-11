# Demo gallery design — STE-3288

Prepared 2026-11-09 on branch `feat/ste-3288-demo-gallery-20261109`, base
`34a8f78a1da40a69ed839bec09e44c32e6194490`. Parent: STE-3003 / M9.
**Status: implemented source candidate, lead-reviewed; not Steven-approved.** Routine spacing and copy
can change without another design round; structural changes should come back here.

## Paper

The Opus authoring session could not discover Paper tools; its original local design was
source-authored. During lead integration Paper was available. The lead created the project design home:
[Three AVBD — Demo Gallery](https://app.paper.design/file/01M70T16Q4HAQ4G6W2GG68F1EE/p-1-0).
The desktop reference artboard holds the identity, filter layout, four original thumbnails and
paired-study component; it is a representative reference, not a full-page or interactive export.

Transfer is **source → Paper**, manually mapped from `src/gallery/gallery.css`, `catalog.ts` and
`public/gallery/`, based on main34a8f78 plus this ticket's overlay. No live/two-way sync or
prior human approval is claimed. Paper system-ui was unavailable; the verified Arial400/700
reference differs from the app's system-ui400/600. Paper token aliases map `--color-paper` to
CSS `--paper`, `--color-ink` to `--ink`, etc. Source remains authoritative for behavior,
responsive layout and runtime styling. No private receipt or engine/paper artwork was uploaded.

## Goal

One page at `/examples/` (the existing route; no new Vite input) where Steven or a visitor can pick
a useful demo or paired study quickly, and where every existing human-selectable scene can still be
found. It replaces the previous bulleted examples list; all existing page URLs are unchanged.

## Directions explored

**A. Filterable catalog (implemented, recommended).** A short *Start here* row of four first picks
(see it move, compare with Rapier, nonconvex shapes, write your own), with a sticky search and filter
bar above it, then cards grouped by topic. Large scene collections are single cards whose scene chips each
open the scene directly. Strengths: everything is discoverable and searchable by scene name; dense
enough for Steven's repeated use; the first row still gives a newcomer a single obvious action.

**B. Guided paths.** Three large path panels (*Play*, *Compare with Rapier*, *Build with it*), each
expanding into a curated list, with the full index behind a "Show everything" link. Friendlier for
a first visit, but it hides most scenes behind a second click, makes scene-name search a separate
mode, and forces the paired study, SDF work and benchmarks into paths they only partly fit.

A keeps B's strength (the *Start here* row is B's three paths plus SDF) without hiding content.

## Structure

Groups, derived from the actual content and the viewers' own menu kinds (`src/ui/scene-menu.ts`):

| Group | Entries |
|---|---|
| Contacts and stacks | 3D playground, 3D and 2D stack/friction collections |
| Joints, springs and breaking | 3D ropes/bridge/breakable/plastic, 2D ropes/nets/motor/fracture |
| Large GPU scenes | Paper scenes, paintings, 3D and 2D scale tests, Custom (3D and 2D) |
| Nonconvex SDF collisions | SDF playground, gear train, released SDF studies, three focused SDF examples |
| Rapier comparisons | Interlocking pair, side by side (+ rendered workflow benchmark), quality runner, CLI |
| Build with the library | Basic world, body lifecycle, body pool, static projectile (Node), fresh project |
| Results and benchmarks | Results vs the paper, 3D and 2D GPU benchmarks |

Filters (combine with AND; pressing an active chip or *All* turns it off):
- **Search**: every word must prefix a word in the title, description, labels, command, source path or
  any contained scene name (case, accents and punctuation folded). Matched scene chips are highlighted.
- **Topic**: the seven groups. **Type**: Playable, Headless, Diagnostic, Benchmark, Command, Guide (a written
  procedure with no runnable command, e.g. Fresh project setup).
- **Engine**: *three-avbd only* or *Includes Rapier*.

Only the search row is sticky (about 60 px); the three filter rows scroll with the page, and `/` returns to search.
Result count is a polite live region; *Clear* appears only while filtered; the empty state names the
query and offers *Clear filters*. `/` focuses search and Escape clears it. Filter state is kept in the
query string (`?q=&group=&kind=&engine=`) so a filtered view can be linked; unknown values are ignored.

Cards: illustration (labelled *Illustration*), title, badges (type, Experimental, 2D/3D,
*Rapier + three-avbd*, requirement), one what-to-try sentence, then either the paired Rapier/AVBD
buttons, a command, or the scene chips, an optional *Limits* disclosure, and Open / extra links / Source.

## Coverage and links

- Every scene in the 3D and 2D viewer menus links directly with the existing `?scene=` parameter
  (`/` and `/2d.html`). The menus' unlisted sandboxes (`Ground`, `Empty`) are intentionally omitted.
- Every comparison case is reachable from the side-by-side card: 27 case chips each select their exact input
  with `compare-side.html?scene=`, and search matches every case id (e.g. `impact-1000`).
- Pages without a scene parameter (`sdf.html` presets, `sdf-released.html` scenes, `compare.html` cases)
  list their contents as plain names with *Choose with the Scene menu on the page*. The SDF pages'
  `?preset=` / `?scene=` parameters exist only in qualification mode (`?qualify=1`) and are not used.
- `compare-frame.html` is an internal diagnostic page; it appears only as a link on the side-by-side
  card, labelled *Rendered workflow benchmark*, not as its own demo.
- Proposed studies in `docs/DEMO_REFERENCES.md` are not listed; the page says planned studies appear
  only once they exist. The separate ship-demo repository is not linked or merged.

`tests/gallery.test.ts` enforces this against the real registries (`allScenes2D`, `allScenes3D` via
`sceneMenu`, `CASES`, `releasedScenes`, the static `<select>` options in `sdf.html` and
`sdf-released.html`) and the Vite page inputs, and checks that every link selects a scene the page
accepts, every thumbnail exists and is referenced, and the page imports only gallery code.

## Comparison honesty

Heavy comparison chips (cases of 9k bodies and up: `rest-grid-10k`, `pile-10k`, `pile-10k-settled`, `ring-9k`,
`ring-110k`) open with `&paused=1` and carry a visible *heavy* mark plus a line saying that paused still builds the
whole scene and that memory and time are not qualified. Labels that could imply features the library lacks carry a
Limits line: Soft Body is rigid boxes on soft joints, "cloth" is thin plates on ball joints, and the 2D solver is a
reference port outside the published package. Results needs no GPU.

The interlocking card leads with *1 Rapier first*, then *2 AVBD counterpart*, and its Limits state the
geometry difference (16–64 convex pieces vs analytic torus fields), async AVBD readback, no native
sleeping/CCD, restitution not modelled and SDF regularization drag, and that results are
observations, not a winner or benchmark. Comparison tools are typed *Diagnostic* and say quality
targets come before timing. The footer states thumbnails are illustrations, not screenshots or
measured results.

## Tokens (manual transfer source)

From `src/ui/page.css` and the brand mark `public/favicon.svg`. The values are now `--avbd-*` primitives in
`src/ui/tokens.css`: constants only, a light and a dark set, no `color-scheme`, background or element rule, so
importing the file changes nothing. `src/gallery/gallery.css` imports it, maps the light set to its own variables and
the dark set under its own `prefers-color-scheme`. The dark example pages take only link and focus colours from it.
`page.css`, `controls.css` and the SDF/comparison pages do not import it yet; viewers stay light and headless pages dark.

| Token | Light | Dark |
|---|---|---|
| paper / surface / sunk | `#f6f3ec` / `#fffdf9` / `#ece7dc` | `#12161b` / `#1a1f26` / `#232a33` |
| ink / muted | `#1f2328` / `#5b6168` | `#e8eaed` / `#a2aab3` |
| accent (brand floor) | `#b8503f` | `#e1795b` |
| link / focus (brand tile) | `#2e5a78` | `#9cc9ea` |
| badge hues (brand blocks) | playable `#b8d68e`, headless `#a3c1e8`, diagnostic `#ece08c`, benchmark `#f2bf8c`, command `#c4a5df`, experimental `#e79aa3` | same, dark ink |

Type: system UI stack, 15px base; h1 28px, group h2 20px, card h3 17px. Radius 12px cards, 999px chips.
Layout: 1200px max, 16px gutter, card grid `minmax(320px, 1fr)`, one column under 520px where
filter rows scroll horizontally and the toolbar stops being sticky; *Start here* is 4 → 2 columns.

## Thumbnails

28 original SVG illustrations in `public/gallery/` (320×180, brand palette, each with a `<title>`,
no scripts, images or external references), lazy-loaded. Drawn for this gallery; no screenshots,
engine/paper artwork, external images or generated imagery. They were produced once by a scratch
script and are committed as static files; edit them directly.

## Verification and limits

Worker verification: eight focused gallery tests, typecheck and site build passed. Lead review
corrected comparison-family links that selected a different size (all27 cases now have exact links),
moved filters above featured content, aligned featured heights and clarified runtime copy.

Lead `pnpm check` passes:331CPU +260actual DawnGPU tests, zero failures/skips, typecheck and both
builds. Actual adapter preflight: Apple M4 Max, Metal3, fallback=false, macOS26.6.2. Full GPU gate
~54.6s was the largest check cost; run once on Nov9, reuse its unchanged physics evidence.

Real static-gallery browser workflow:28cards/7groups, search `impact-1000` selects that exact case;
empty query result, Escape, combined IncludesRapier+Playable filter, Clear→search focus and `/`
shortcut work. All28SVGs+favicon return200. No canvas or Three/Rapier/WASM/solver resource loads.
Phone390×844, DPR2, dark mode: single card column, horizontal filter rows, no document overflow;
keyboard focus ring visible. Desktop light page and Paper reference inspected; final screenshot
capture extent is separately recorded in the receipt (host screenshot clipping is not layout overflow).
This did not open/run a physics scene or establish any new performance/physical/human acceptance.

No installations, CI changes or production deployment are part of local visual acceptance.
Current source/ticket/head/PR evidence is in the lead receipt; update this reference alongside
relevant gallery/catalog/token changes, without blanket regeneration or a new CI gate.


## Round-one consistency audit follow-through — 2026-11-09

Fable5.2High audited all20site entries at base da7c619, using qualified Apple Metal
browser DOM/source evidence; final pixel captures remained unavailable. Opus/Sonnet
implemented the bounded findings: shared brand primitives and readable controls,
consistent gallery links/titles/marks, explicit approximations and2D-package limits,
visible example startup failures with reverse-order cleanup, viewer settings kept on
3D backend changes, accessible dock/step/state/focus and persistent fallback notices,
SDF camera preservation, shared comparison labels and quiet study progress.

Corrected counts: both2D/3D registries contain31entries; each viewer lists29excluding
Ground/Empty. The gallery links29+29viewer scenes plus27comparison cases (85chips).
The earlier31+40listed claim was incorrect. The underlying scene names/physics remain.

No full SDF reskin or viewer dark-mode redesign is implied by shared primitives.
The gallery keeps its own light/dark mapping; full-canvas viewers stay light, examples
and comparisons stay dark. Touch orbit evidence (G24) and an in-page heavy-load
confirmation (G23) remain explicit followups, not claimed fixes. Heavy gallery links
open paused but still allocate their scenes; no capacity/performance acceptance.

All active UI findings are tracked under STE-3288; the original audit and lane notes
are in docs/audits/. The lead records final source/gates/runtime/merge in the receipt.
The next requested Fable pass rechecks these fixes and evaluates solver/API/realtime
and baked-workflow maturity; it is not a claim of industry feature or speed parity.

Final round-one disposition: G01–G07, G09–G11, G13–G17, G20–G22 and G25
implemented with focused checks. G08's catalog links are paused/marked heavy; a
page-side allocation guard remains proposed. G12's shared primitives/titles/marks
and G18's concrete navigation/search/docs-link polish are implemented; full SDF
reskin/viewer dark mode and optional group-name alignment remain proposals/taste.
G19's descriptive comparison labels are implemented without changing case IDs.
G23 remains a working native confirmation with an in-page version proposed; G24
needs actual touch evidence. The mobile gear legend stays visible in the scrollable
panel, so its load colours retain a readable key. No finding is treated as physical
or human acceptance, and no unbounded industry feature-parity build is implied.

## Local body meshes (STE-3785) — 2026-12-11

The humanoid demos (Ragdoll pile, Ragdolls on cloth, Cape crowd, Garment crowd, Fashion runway) can draw each figure as a skinned
SMPL body mesh in place of its capsules, **on a local dev server only**. SMPL is licensed for non-commercial
research only: its files are never committed, copied into `public/`, hosted or deployed, and nothing derived from
them (joint tables, thumbnails, screenshots) is in the repository. `.gitignore` refuses `smpl_*.glb` and
`/local-assets/` as a backstop.

- **Turning it on:** put `smpl/gltf/smpl_m_skin.glb` and `smpl/gltf/smpl_f_skin.glb` under
  `~/dev/three-avbd-assets/`, or under the directory named by `THREE_AVBD_LOCAL_ASSETS`, and run `pnpm dev`. The
  Vite dev server (and only it: `apply: 'serve'`, scripts/local-assets.ts) serves that directory read-only at
  `/local-assets/` (`.glb` files only; no listing, dot files, traversal or links out of it; anything else under the
  prefix is a 404).
- **On a page:** where both files load, the figures start as body meshes and a "Body: mesh | capsules" choice
  appears above the status, which also reports the triangles per figure and the last frame's draw calls. Where they
  do not (the public site, CI, a checkout without them) the page is unchanged: no toggle and one console info line
  on a dev server; a production build fetches nothing.
- **How it is drawn** (examples/smpl-retarget.ts, examples/smpl-bodies.ts): the skeleton is read from the file at
  load, fitted to the figure's bodies (each limb unbent from the figure's rest pose to the T-pose and stretched to
  its length, the spine to the neck, the head to the crown) and each vertex regrouped onto at most four driving
  bodies; collars, wrists, hands, ankles and feet follow their body, the lower spine and neck blend two. One
  instanced draw per model (figures alternate male and female by index), skinned in the vertex shader from the
  solver's body buffer: no readback, and the bodies, colliders and solver settings are the page's, unchanged. Above
  150 figures the index is welded on a 3.5 cm grid in memory (about 3,300 to 3,700 triangles instead of 13,776).
- **Cost, measured** 2026-12-11 on the dev Apple M4 Max (Metal, headless Dawn, 1920 × 1080, 4× MSAA; frame =
  `world.update` + render + GPU idle; the M1 and GTX 1080 targets not measured). Mesh against capsules, frames a
  second: Ragdoll pile 200 (default, shadows) −3 % at coarse detail (−21 to −24 % at full, hence the 150 threshold),
  1,000 and 4,000 +3 %; Ragdolls on cloth 100 (default) −1 %, 450 +1 %; Cape crowd 16 (default) −2 %, 1,024 −1 %,
  4,096 0 %; Garment crowd 16 (default) −1 %, 640 0 %. Draw calls are unchanged (two meshes replace the capsule and
  sphere meshes). So every page starts with the body meshes where the files are present.
- **Fashion runway:** one mannequin, so full detail and the female model; the hips, waist, head and limb proxies drive
  it (the chest, shoulder and neck proxies stay undrawn in mesh mode). The outfit collides with the proxies, not the
  mesh, so the body can show through close-fitting garments. Not measured separately (one figure).
- **Not checked in a browser** when written: limb alignment, twisting at the shoulders, elbows and wrists, skirts and
  capes against the wider body, feet and hands (which have no collider) through the floor. An offscreen coverage
  check on Dawn (numbers only, no image kept) found the mesh covering 82–98 % of the capsules' silhouettes, standing
  and posed.
