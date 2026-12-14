# Demo gallery design — STE-3288

Prepared 2026-11-09 on branch `feat/ste-3288-demo-gallery-20261109`, base
`34a8f78a1da40a69ed839bec09e44c32e6194490`. Parent: STE-3003 / M9.
**Status: implemented source candidate, lead-reviewed; not Steven-approved.** Routine spacing and copy
can change without another design round; structural changes should come back here.

## Interactive previews, December 14, 2026

Based on `40e4db87`. All three paths use the same static gallery bundle and existing
tokens. No GPU initialization, autoplay or third-party requests are needed for playback.

- Play switches among existing captures of fracture, jelly and hair. Each has
  a matching action, prompt and deep link, for example `?path=play&demo=hair`.
- Build replays two measured cargo drops. Only the crate density changes.
  The linked lab loads the same [three-part asset](../public/samples/cargo.glb).
- Research previews the middle block's drop from its starting height in Figure 2.
  The scrubber reads one sample every ten steps. The live experiment instead
  plots error against the case reference and can export both methods’ readings.

## Demo-first entry, December 14, 2026

Source exploration based on `b961a55d`, using the existing gallery and
`src/ui/tokens.css`. No Paper transfer or visual sign-off. The root still
hands off to the gallery. Highlights has three shareable starting points
(`?path=play`, `?path=build`, `?path=study`). All demos, active filters and
direct catalog links bypass the introduction. The gallery displays existing
captures and leaves renderer initialization to the selected demo.

- Play opens Marble collapse. The optional prompt is text only. Clipboard
  failure selects the text for manual copy.
- Build opens the local GLB lab, links the character editor and offers a
  separate rope tuning exercise.
- Research opens the CPU spring comparison. Paired runs advance together
  to step 1,200 and stop. Save JSON exports both sets of readings. Changing
  case or solver, or restarting, clears the pair. GPU benchmark links lead
  to a separate method and separate results.

For the next demo, define an action, a visible change and a way to verify
the outcome. Show the complete source or recipe and state which library
capability the demo exercises. Measure remix time and token cost on an
actual coding assistant before advertising either.

## Local review revision, 2026-12-11

On the combined review checkout at `4f6f8f82`, the front page opens the gallery.
Highlights offers twelve live scenes. All demos (`?view=all`) includes 57 entries, and
Compare (`?group=rapier`) narrows them to four comparison entries. Search spans the
entire catalog from every view. Filters start collapsed on small screens.
The staircase is the current ragdoll example. Tablecloth pull still misses its fast pull.
The copyable examples keep a separate `libraryExample` flag so changing a topic
does not remove coverage from the package import test.
 Every listed playable card uses a 720 × 405
WebP cropped from its own running page. Pose playback shows a generated motion fixture,
not a simulation recording. Jelly pour shows the four-piece tasting tray. The unlisted tablecloth
stays unlisted. Tools without a scene are text cards. The [original SVG design sources](https://github.com/sbobyn/three-avbd/tree/a6170608/public/gallery) are archived in Git history.
The November Paper reference and historical notes below predate this revision.

The default bodies are skinned Blender Studio mannequins. The runway loads one
30k-triangle body. Switch with the Female and Male links (reloads). Cape and garment
crowds have 9.5k bodies up to 40 figures and 3k above that. Ragdolls load only the 3k
models. Each vertex has at most four of the eleven body transforms. The body toggle
shows the collision proxies. `?body=proxy` selects the old procedural fallback.
The studio runway draws the complete skin. The public page uses the procedural walk. The GPU contact test accepts a local
`AVBD_RUNWAY_MOTION` path and `AVBD_CHECK_WARDROBE=1` for the full set.
The studio runway starts in a bias-draped silk dress or linen-style trousers with
a short-sleeve button shirt. The shirt is skinned and follows the rig. Only the
trousers consume simulated cloth particles in that look. The materials are art-directed.
Pause and enable the wireframe to compare
44 collision shapes with the mannequin. The sleeve and waist attachments help the cloth
follow the gait. Contact is approximate, especially near moving joints and hems.

To rebuild, extract human_base_meshes_bundle.blend from Blender Studio Human Base Meshes
1.4.1 (see [notices](../THIRD_PARTY_NOTICES.md)). In Blender 5.3 background mode run
`blender -b --factory-startup --disable-autoexec --python-exit-code 1 --python tools/studio-mannequins.py -- /path/to/bundle.blend /new/output`.
Keep the editable Mannequins.blend outside the web root. Only the six GLBs go into
`public/mannequins/`.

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
| Large GPU scenes | Paper scenes, Hair (experimental, 2026-12-11), paintings, 3D and 2D scale tests, Custom (3D and 2D) |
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

## Historical thumbnails (November 2026)

28 original SVG illustrations in `public/gallery/` (320×180, brand palette, each with a `<title>`,
no scripts, images or external references), lazy-loaded. Drawn for this gallery; no screenshots,
engine/paper artwork, external images or generated imagery. They were produced once by a scratch
script and are preserved in the historical revision linked above.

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

## Demo navigation, 2026-12-14

The update based on `acc82915` keeps Play, Build a game and Research in the masthead.
Play opens on jelly. Each featured scene updates the capture, launch link,
remix prompt and shareable URL together. The two labs share lab controls
and move them below the viewport on narrow screens. The full catalog remains
searchable with the slash shortcut.
