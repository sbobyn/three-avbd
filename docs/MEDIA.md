# README media provenance

`media/trailer.gif` is the existing 480×270, approximately 8.3 MiB Chrome showcase.
Git last changed it at `c1e427cff6b5a4b61716695de8fe482eb6d2794e` on 2026-09-24.
It shows the historical brick-ring/joints/columns demonstrations; it is not a capture of
`review-20261106-1` or the current dirty source. Original render device/settings and full
capture chain were not independently reverified in this documentation pass. Original upstream
project media is retained; no generated mockup, repainted branding or new asset is substituted.

The README labels this historical footage. A current exact-build screenshot/short capture and
visible-interface check remain release-page acceptance work under STE-3003, subject to actual
hardware/device and capture authorization. That gap does not prevent accurate setup instructions.
Hosted demos are linked for discovery; deployment/source parity has not been checked here.


## November 7 baseline identity

`public/favicon.svg` is the existing editable SVG stacked-body mark, reused without raster
embedding. `public/brand-banner.svg` reuses its shapes and colors with a high-contrast product
name/subtitle; this is code-native vector branding, not image-model output or a product screenshot.
The README and 3D/2D/SDF/example-index boundaries use the same name and mark. The standalone
consumer remains a minimal developer-owned scene rather than acquiring an app shell.


## Current basic example — captured 2026-11-07 18:31 UTC

`media/basic-20261107.png`: actual local `/examples/basic.html`, base main61a0f710 plus
initialization/timing and baseline-identity overlay. Vite8.3.6 serves this canonical source;
1124×800 capture, browser WebGPU adapter vendor apple/Metal-3/non-fallback (model withheld).
The example initialized157live bodies at observation with native hull capability and async
World readback. Random sphere/rock setup is illustrative, not deterministic fixture output.
No private inputs or generated assets. The only console warning observed was Three.Clock's
existing deprecation; no console errors. This is a bounded real render, not a throughput,
large-scene stability or cross-platform qualification. The examples-index identity/loaded
SVG was also inspected locally. Historical GIF remains preserved above, no longer loaded
as the primary README preview.


## Gallery captures

The gallery (`/examples/`) shows a render or short loop captured from each demo when one exists for the entry's
current capture recipe, and its labelled illustration otherwise. Captures are made on a hardware GPU by
`tools/capture-gallery.ts`, which drives an installed Chrome through the DevTools protocol (no extra dependency) and
**refuses to run on a software renderer** (SwiftShader, llvmpipe, softpipe, lavapipe, WARP / Microsoft Basic Render
Driver, or a fallback WebGPU adapter). It is a manual tool: not part of `pnpm check` and not run by CI.
**No capture has been made yet** (2026-12-03): the manifest in `public/gallery/captures/` is empty.

### Recipes and capture mode

Each catalog entry in `src/gallery/catalog.ts` has either a `capture` recipe or a `noCapture` reason. A recipe names
the page URL with its scene parameters, when the frame is ready (`steps` for the 3D and 2D viewers, which pause after
exactly that many simulation steps; `waitMs` of wall-clock time for every other page), still or loop (loops are
4 s, muted, 30 fps WebM recorded from the canvas, plus a still poster), viewport size, device pixel ratio, and whether
to clip to the canvas (page UI hidden) or keep the whole page (text pages). No page takes a camera parameter, so each
capture uses the scene's own opening camera.

The tool opens `<page>?<scene params>&capture=canvas|page&captureDpr=…&captureSteps=…|captureWait=…`. In that mode
the shared navigation bar is absent, `capture=canvas` hides everything but the canvas, `devicePixelRatio` is pinned,
and the page sets `<html data-avbd-capture-ready="1">` when its frame is ready (or `data-avbd-capture-error` on a page
error). Without `capture`, pages behave exactly as before.

The manifest (`public/gallery/captures/manifest.json`) records per entry: the recipe hash, file names, pixel size,
source commit (with `-dirty` for local changes), browser version, GPU adapter and date. Changing a recipe changes its
hash, so that card falls back to its illustration until it is captured again. `--list` prints every recipe and hash
without starting Chrome.

### Run it on the capture machine (Windows PC with an RTX 5080, or a Mac)

Needs Node 22.7 or later, pnpm, Google Chrome, and a desktop session on the GPU itself: **not Remote Desktop**, which
gives Chrome the Microsoft Basic Render Driver (the tool will refuse). Check `chrome://gpu` shows hardware acceleration
for WebGPU first. Keep the Chrome window the tool opens visible and the screen unlocked while it runs (hidden windows
throttle animation).

In one terminal (PowerShell or macOS Terminal), from a clean checkout of the commit to capture:

```sh
git switch main
git pull
pnpm install --frozen-lockfile
pnpm build
pnpm exec vite preview --host 127.0.0.1 --port 5317 --strictPort
```

In a second terminal, same folder:

```sh
node --experimental-transform-types tools/capture-gallery.ts --base http://127.0.0.1:5317
```

Use `127.0.0.1` or `localhost` (WebGPU needs a secure context). Chrome is found in its standard location
(`C:\Program Files\Google\Chrome\Application\chrome.exe`, `%LOCALAPPDATA%\Google\Chrome\Application\chrome.exe`, or
`/Applications/Google Chrome.app`); otherwise pass `--chrome "<path to chrome.exe>"` or set `CHROME_PATH`. Other
options: `--only fig1-brick-ring,joints-3d` to redo some entries, `--timeout 300` for slow scenes, `--headless` (often
loses the GPU, and is then refused). The tool prints its browser, adapter and source commit first, then one line per
entry; a failed entry does not stop the run and the exit code is 1.

Then review every file in `public/gallery/captures/` (open each `.webp` and `.webm`), check the manifest's `adapter`
names the RTX 5080 (or the Mac's GPU) and `commit` has no `-dirty`, and commit the folder on a short-lived branch
for a reviewed PR. Step counts and waits in the recipes are first guesses: if a frame is too early or too late, change
the recipe (its hash changes) and run `--only` for that entry.
