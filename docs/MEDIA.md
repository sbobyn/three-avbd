# README media provenance

The [September 24 trailer](https://github.com/sbobyn/three-avbd/blob/c1e427cff6b5a4b61716695de8fe482eb6d2794e/docs/media/trailer.gif)
shows historical brick-ring, joint and column demos. It is archived in Git
history. The current README uses the basic example capture documented below.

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

## Painting scenes

The gallery samples two images for block colours. Neither JPEG is in the npm package.

- Vincent van Gogh, *The Starry Night*, `public/paintings/starry-night.jpg`.
  [The importing commit](https://github.com/sbobyn/three-avbd/commit/39b54c08)
  credits Wikimedia Commons. It does not identify the exact file revision.
- Leonardo da Vinci, *Mona Lisa*, `public/paintings/mona-lisa.jpg`.
  [The importing commit](https://github.com/sbobyn/three-avbd/commit/3adb82e9)
  records the effect but does not identify the reproduction source.
  Verify that source before redistributing the image separately.
