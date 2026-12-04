# Demo gallery audit — December 2026 (STE-3288)

Audited 2026-12-03 against `main` at `bc525ce`, by reading the catalogue (`src/gallery/catalog.ts`), the gallery page
and every page it links to. **Nothing was viewed in a browser**: browser automation, screenshots and software rendering
are not allowed on the audit machine, so every finding below comes from source and markup, and the changes were checked
by typecheck, build and tests only.

## Conclusion

1. **The catalogue was organised by mechanism, not by what a visitor looks for.** One card, "The paper's large
   scenes", held nine scenes from six AVBD paper figures plus one scene from no figure; the only VBD comparison sat
   under "Results and benchmarks"; diagnostics sat beside showpieces. It is now nine sections with one card per paper
   figure, a VBD comparison section, and diagnostic tools listed after each section's showpieces.
2. **No thumbnail showed the demo.** All 32 pictures were hand-drawn SVG illustrations (labelled as such). There is
   now a capture recipe for 32 of 40 entries, a capture mode on the pages, and a tool that captures them on a hardware
   GPU. The gallery shows a capture only when it was made from the current recipe and keeps the labelled illustration
   otherwise. **No capture has been made yet**; the 8 entries without a recipe say why.
3. **Navigation was ad hoc.** Every page had a "Demo gallery" link, but in five different places and styles (inside
   the collapsible 3D/2D title card, a header nav, a top paragraph, a note card, a site nav), and it always returned to
   the top of the gallery with filters lost. No page offered previous/next, said which section it belonged to, or
   exposed its scenes the same way. Every demo page now has one shared bar driven by the catalogue.
4. **Three pages had scene menus the gallery could not deep-link** (`sdf.html`, `sdf-released.html`,
   `examples/paper-cases.html`); they now read `?preset=`, `?scene=` and `?case=`/`?mode=` respectively, with
   unchanged defaults.
5. Nothing was removed. One card was split (paper scenes → six figure cards and *Flag in the wind*), four entries were
   marked diagnostic, and a placeholder replaces illustrations for the seven new cards until they are captured.

## Pages

25 built demo pages plus the gallery (`examples/index.html`); the two showcase pages arrived on `main` (#145) during this work and are included. `examples/startup-profile.html` is a dev-only probe,
not a Vite input, not listed and not changed. "Way back (before)" is where the page's gallery link was.

| Page | What it shows | Solver, dim | Paper figure | Scene selector | Way back (before) | Problems found |
|---|---|---|---|---|---|---|
| `index.html` | 3D playground: 29 menu scenes | AVBD GPU or CPU ref, 3D | Figs. 1, 3, 7, 12, 13, 14 (stand-ins) | Dock menu, `?scene=` | Link row inside the title card; hidden when the card collapses, at the bottom on phones | Bare URL opens a scene picked by a speed check, so the card it came from is not what it shows |
| `2d.html` | 2D port of the authors' demo: 29 menu scenes | AVBD 2D ref/GPU, 2D | Fig. 1 analogue (Wrecking Ball) | Dock menu, `?scene=` | Same title card | 2D solver not in the package (stated in limits) |
| `sdf.html` | SDF playground: rings, twisted solids, baked gears | AVBD + SDF, 3D | — | `<select id="preset">`; URL only in qualification mode | Header nav | Gallery could only list presets as plain names |
| `sdf-gears.html` | Gear train driven through tooth contact | AVBD + SDF, 3D | — | none | Header nav | — |
| `sdf-released.html` | 11 scenes after the SDF paper's released demo | AVBD + SDF, 3D | SDF paper released scenes | `<select id="scene">`; URL only in qualification mode | Header nav | Same as `sdf.html` |
| `compare-side.html` | Rapier and AVBD side by side, 27 cases | Rapier + AVBD, 3D | — | `?scene=` | Nav row | Diagnostic shown as a showpiece |
| `compare.html` | Headless quality runner | Rapier + AVBD | — | `<select id="case">`, no URL | Nav row | Shows a form until run |
| `compare-frame.html` | Rendered workflow benchmark | Rapier + AVBD, 3D | — | `<select id="case">`, no URL | Nav row | Reachable only from a side-by-side card link |
| `results.html` | Recorded step times vs the paper's | none (static) | Reported timings | none | Site nav | — |
| `bench3d.html` | 3D GPU benchmark | AVBD GPU, 3D | Paper scenes | none | Site nav | Shows a form until run |
| `bench.html` | 2D GPU benchmark | AVBD 2D GPU, 2D | — | none | Site nav | Shows a form until run |
| `examples/basic.html` | Basic world | AVBD, 3D | — | none | Note card | — |
| `examples/particle-sheet.html` | Particle sheet on distance constraints | AVBD particles, 3D | — | none | Note card | Listed under "Build with the library" beside headless demos |
| `examples/flag-pole.html` | Particle flag on a sprung pole | AVBD particles + rigid, 3D | — | none | Note card | Same |
| `examples/pose-playback.html` | Plays a pose track you capture yourself | none (Three.js only), 3D | — | file input | Note card | Empty until you supply a file |
| `examples/body-lifecycle.html` | Prints body enable/disable/reuse | AVBD, headless | — | none | Top paragraph "← Demo gallery" | — |
| `examples/body-pool.html` | Prints BodyPool recycling | AVBD, headless | — | none | Top paragraph | — |
| `examples/sdf-gear.html` | Two meshing baked gears | AVBD + SDF, 3D | — | none | Note card | Page title "SDF gears", card "Two meshing gears" |
| `examples/sdf-hollow.html` | Balls in an analytic torus | AVBD + SDF, 3D | — | none | Note card | — |
| `examples/sdf-from-mesh.html` | Bake an SDF from a mesh, read mass properties | AVBD SDF API, 3D | — | none | Note card | An API demonstration among showpieces |
| `examples/paper-cases.html` | Fig. 2 and Fig. 4 spring-ratio cases, AVBD/VBD switch | CPU ref AVBD and VBD, 3D | Figs. 2 and 4 | `<select id="case">` + mode radios, no URL | Note card | Filed under "Results and benchmarks"; no deep link to a figure |
| `examples/interlocking-rapier.html` | Interlocking rings, Rapier baseline | Rapier, 3D | — | none | Top paragraph | — |
| `examples/interlocking-avbd.html` | Same intent in AVBD SDF | AVBD + SDF, 3D | — | none | Top paragraph | — |
| `examples/showcase-scale.html` | 1,000 to 500,000 bodies in an arena | AVBD GPU, 3D | — | count slider, no URL | Note card | Filed under "Build with the library" |
| `examples/showcase-mass-ratio.html` | 64 towers carrying slabs 10–10,000× heavier | AVBD GPU, 3D | — | ratio control, no URL | Note card | Same |

## Catalogue entries

32 entries at `bc525ce`, 34 on `main` after the showcase pages (#145), 40 after. Thumbnail "before" is always a hand-drawn illustration (or the new placeholder);
"recipe" is what the capture tool will record.

| Entry (new id) | New section | Page(s) | Figure | Recipe | Change |
|---|---|---|---|---|---|
| `fig1-brick-ring` | AVBD paper | `/` Brick Ring 28k/110k | Fig. 1 | loop from step 30 | Split out of `paper-3d` |
| `fig3-brick-walls` | AVBD paper | `/` Brick Walls, Wall Smash | Fig. 3 (Wall Smash: Figs. 1/3 style) | loop | Split out |
| `fig7-heavy-pendulum` | AVBD paper | `/` Heavy Pendulum | Fig. 7 | loop | Split out |
| `fig12-chain-mail` | AVBD paper | `/` Chain Mail | Fig. 12 | loop | Split out |
| `fig13-breakable-wall` | AVBD paper | `/` Breakable Wall | Fig. 13 | still at step 2 | Split out |
| `fig14-ragdolls` | AVBD paper | `/` Ragdolls on Cloth, Jointed Drop | Fig. 14 (stand-ins) | loop | Split out |
| `paper-cases` | VBD comparison | `paper-cases.html?case=` | Figs. 2 and 4 | still, VBD Fig. 2 | Moved from Results; deep links per case |
| `sdf-playground` | SDF collisions | `sdf.html?preset=` | — | loop | Presets now deep links |
| `sdf-gear-train` | SDF collisions | `sdf-gears.html` | — | still | — |
| `sdf-released` | SDF collisions | `sdf-released.html?scene=` | SDF paper released scenes | still, Pile of Chairs | Scenes now deep links |
| `sdf-gear` | SDF collisions | `examples/sdf-gear.html` | — | still | — |
| `sdf-hollow` | SDF collisions | `examples/sdf-hollow.html` | — | loop | — |
| `sdf-from-mesh` | SDF collisions | `examples/sdf-from-mesh.html` | — | page still | Marked diagnostic |
| `playground-3d` | Rigid bodies | `/` | — | none: speed check picks its scene | Kept as the first *Start here* pick |
| `contacts-3d` | Rigid bodies | `/` 5 scenes | — | still | — |
| `contacts-2d` | Rigid bodies | `2d.html` 6 scenes | — | still, Cards | — |
| `joints-3d` | Rigid bodies | `/` 8 scenes | — | loop, Bridge | — |
| `joints-2d` | Rigid bodies | `2d.html` 11 scenes | — | loop, Net | — |
| `particle-sheet` | Particles and sheets | `examples/particle-sheet.html` | — | loop | Moved from library |
| `flag-pole` | Particles and sheets | `examples/flag-pole.html` | — | still | Moved from library |
| `flag-wind` | Particles and sheets | `/` Flag in the Wind | — | loop | Split out of `paper-3d` (no figure) |
| `showcase-scale` | Scale | `examples/showcase-scale.html` | — | loop | Moved from library |
| `showcase-mass-ratio` | Scale | `examples/showcase-mass-ratio.html` | — | still | Moved from library |
| `scale-3d` | Scale | `/` 4 scenes | — | still, Box Columns | — |
| `paintings-3d` | Scale | `/` 2 scenes | — | still | Moved from "Large GPU scenes" |
| `scale-2d` | Scale | `2d.html` 11 scenes | — | loop, Wrecking Ball | — |
| `custom` | Scale | `/` and `2d.html` Custom | — | still | — |
| `basic-world` | Library | `examples/basic.html` | — | still | — |
| `body-lifecycle` | Library | `examples/body-lifecycle.html` | — | page still | — |
| `body-pool` | Library | `examples/body-pool.html` | — | page still | — |
| `pose-playback` | Library | `examples/pose-playback.html` | — | none: empty until a file is chosen | — |
| `static-projectile` | Library | command | — | none: no page | — |
| `fresh-project` | Library | GitHub guide | — | none: no page | — |
| `interlocking-pair` | Rapier | both interlocking pages | — | still, AVBD side | — |
| `side-by-side` | Rapier | `compare-side.html?scene=` (+ `compare-frame.html`) | — | page still, pile-1k | Marked diagnostic |
| `quality-runner` | Rapier | `compare.html` | — | none: form until run | Was kind "diagnostic", now headless + diagnostic |
| `compare-cli` | Rapier | command | — | none: no page | Marked diagnostic |
| `results` | Benchmarks and results | `results.html` | Reported timings | page still | — |
| `bench-3d` | Benchmarks and results | `bench3d.html` | — | none: form until run | — |
| `bench-2d` | Benchmarks and results | `bench.html` | — | none: form until run | — |

## Duplicates and near-duplicates

- `playground-3d` and the 3D scene cards open the same page. Kept: it is the obvious first click, but it has no
  capture because its opening scene depends on the visitor's GPU.
- *Jointed Drop (34k)* is both a Fig. 14 stand-in and a scale test: listed on both cards. The bar keeps the card the
  visitor came from (session storage), else the first.
- *Wall Smash (2k)* is a smaller wall in the style of Figs. 1 and 3, not its own figure; it shares the Fig. 3 card and
  says so. *Wrecking Ball* (2D) is the 2D analogue of Fig. 1 and stays a scale test.
- Three gear demos: `sdf-gear` (smallest example), `sdf-gear-train` (showpiece) and the playground's *Baked gears*
  preset. Kept: different purposes, stated in the descriptions.
- Four views of the Rapier comparison cases (side by side, quality runner, terminal, rendered workflow benchmark):
  the latter three are tools; all four are now under *Diagnostic tools* except the interlocking pair.

## Dead or confusing entries

No dead links: the existing deployed-link test passes for all 26 built pages. Confusing ones:
- `pose-playback`, `quality-runner`, `bench-3d`, `bench-2d` show nothing useful until you act; their cards say so and
  they carry no capture recipe.
- "Large GPU scenes" mixed paper figures, paintings, scale tests and the Custom scene; "Results and benchmarks" held
  the only VBD comparison. Both are resolved by the sections below.
- Labels already honest about rigid plates ("cloth"), rigid-box "Soft Body" and the 2D port; kept and extended to the
  new cards.

## Navigation problems found by reading the pages

1. The way back sat in five different places and styles; on the 3D/2D viewers it is inside the title card, which
   collapses and moves to the bottom on phones.
2. It always opened the top of the gallery: section, filters and scroll position were lost.
3. No previous/next: seeing the next demo of a kind meant going back to the gallery each time.
4. No page said which gallery section it belonged to; some page titles differ from their card titles.
5. Scene selection was inconsistent: `?scene=` on the viewers and side-by-side; a menu without a URL on the SDF
   pages, paper cases and quality runner.
6. Cross-links between pages are hand-written per page (title card links, SDF header navs, bench/results site navs)
   and drift as pages are added.

## New structure and reasons

| Section | Entries | Why |
|---|---|---|
| AVBD paper | 6 | The paper is why most visitors come; one card per figure, each naming it |
| VBD comparison | 1 | The AVBD/VBD switch deserves its own place; says plainly that the VBD paper's elastic-body demos are not reproduced |
| SDF collisions | 6 | Experimental nonconvex work, one place |
| Rigid bodies: contacts, joints, breaking | 5 | The authors' demo scenes, 3D and 2D |
| Particles and cloth-like sheets | 3 | Particles and plate sheets, labelled as not cloth |
| Scale | 6 | The two showcase pages first, then size tests, paintings and the Custom scene |
| Build with the library | 6 | Copyable code |
| Comparisons with Rapier | 4 | Paired study first, then diagnostic tools |
| Benchmarks and results | 3 | Timing tools and recorded results |

Each entry carries tags the page filters on: **section**, **solver** (AVBD, VBD comparison, Rapier; a comparison
also runs AVBD), **dimension**, **paper and figure**, **kind** (playable, headless, benchmark, guide), **requires**,
**experimental** and **diagnostic**. Filter URLs are `?q=&section=&solver=&kind=&dim=`; the old `?group=` and
`?engine=` are ignored.

**Navigation** is one module (`src/gallery/demo-nav.ts`, `nav.ts`, `demo-nav.css`) included by every demo page:
back to the gallery (the saved filters and the card's anchor, from one `GALLERY_PATH` constant), section and title,
the entry's scenes or pair sides as a menu that opens deep links, and previous/next within the section. It is a 40 px
fixed bar; each page names its layout family on `<html data-demo-nav>` and only that family's top-anchored panels move
down by the bar's height. Canvases keep their size and empty parts of the bar pass clicks through. All controls are
native links and a native select, so they are keyboard reachable. No simulation default or existing URL parameter
changed; the three new deep-link parameters only preselect a menu the page already had.

**Thumbnails**: see [MEDIA.md](MEDIA.md#gallery-captures) for the recipe format, capture mode and the command to run on
the capture machine.

## Unverified

Layout on real screens (desktop and phone, light viewers and dark examples), the bar's position against each page's
panels, keyboard order in a browser, capture-mode hiding, the step hook's pause point and every recipe's timing were
not seen. They need a person in a browser and one capture run on the approved GPU machine.
