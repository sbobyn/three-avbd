// A procedural, sculpted head for the hair viewer (STE-3657): drawing only. The head that collides is still the
// scene's sphere of radius R (examples/hair-eval-scene.ts), with the neck and shoulder capsules; this mesh follows the
// sphere body's pose from the body buffer. No external asset: it is a sphere displaced by a few smooth bumps and dents.
//
// Where hair grows (the scored scalp patch, θ ≤ 1.25 rad from the top, ψ within ±150° of the back) the surface stays
// inside the collision sphere, so the hair never passes through the drawn skull; the face (the front ±30°, below the
// hairline) and the jaw may stand out of it. Head frame: y up, +z the face (ψ = ±180°), metres from the sphere's centre.
// CC0 scanned heads that could replace it (not downloaded; listed in docs/RODS_DESIGN.md §8.10 for the owner).

import { mergeVertices } from 'three/addons/utils/BufferGeometryUtils.js';
import * as THREE from 'three/webgpu';

const G = (x: number, w: number) => Math.exp(-(x * x) / (2 * w * w));
const smooth = (a: number, b: number, x: number) => { const t = Math.max(0, Math.min(1, (x - a) / (b - a))); return t * t * (3 - 2 * t); };

/** The head surface at unit direction (x, y, z), in metres. */
function sculpt(x: number, y: number, z: number): [number, number, number] {
  const base = 0.0955;
  let px = x * base * 0.97, py = y * base * (y > 0 ? 1.03 : 1), pz = z * base;
  const front = smooth(0.15, 0.85, z);
  // The lower face: longer and narrower towards the chin in front, drawn in towards the neck behind
  const below = smooth(0.05, -0.95, y), jaw = smooth(-0.2, 0.6, z);
  py *= 1 + 0.55 * below * jaw;
  px *= 1 - 0.3 * below * (0.4 + 0.6 * front);
  if (z < 0) pz *= 1 - 0.28 * smooth(-0.25, -0.95, y);
  // Features, pushed out along +z on the face
  let d = 0;
  d += 0.006 * G(y - 0.3, 0.07) * G(x, 0.42); // brow
  for (const s of [-1, 1]) {
    d -= 0.011 * G(x - s * 0.33, 0.11) * G(y - 0.13, 0.08); // eye socket
    d += 0.0055 * G(x - s * 0.33, 0.085) * G(y - 0.115, 0.055); // closed lid
    d += 0.006 * G(x - s * 0.5, 0.14) * G(y + 0.04, 0.12); // cheekbone
    d += 0.005 * G(x - s * 0.1, 0.045) * G(y + 0.24, 0.04); // nostril wing
  }
  // Nose: a ridge growing from the bridge to the tip, then tucked under
  const along = Math.max(0, Math.min(1, (0.2 - y) / 0.44));
  d += 0.026 * along ** 1.4 * G(x, 0.055 + 0.05 * along) * (y < -0.24 ? G(y + 0.24, 0.035) : 1);
  d += 0.0065 * G(x, 0.17) * G(y + 0.41, 0.04); // upper lip
  d += 0.007 * G(x, 0.15) * G(y + 0.51, 0.045); // lower lip
  d -= 0.004 * G(x, 0.2) * G(y + 0.455, 0.014); // mouth line
  d += 0.011 * G(x, 0.22) * G(y + 0.74, 0.12); // chin
  pz += d * front;
  return [px, py, pz];
}

/**
 * The head as an indexed geometry in metres (head frame), smooth normals, `detail` segments around. Its scalp lies
 * within 0.1 m (the collision sphere) wherever the scored groom has roots.
 */
export function headGeometry(detail = 160): THREE.BufferGeometry {
  const sphere = new THREE.SphereGeometry(1, detail, Math.round(detail * 0.75));
  const pos = sphere.getAttribute('position') as THREE.BufferAttribute;
  for (let v = 0; v < pos.count; v++) pos.setXYZ(v, ...sculpt(pos.getX(v), pos.getY(v), pos.getZ(v)));
  sphere.deleteAttribute('normal');
  sphere.deleteAttribute('uv');
  // Weld the sphere's seam and poles so the normals are smooth across them
  const geometry = mergeVertices(sphere, 1e-7);
  sphere.dispose();
  geometry.computeVertexNormals();
  return geometry;
}

/** Skin and clothing colours (linear-ish sRGB hex, as THREE.Color takes them). */
export const SKIN = 0xc79a80, CLOTH = 0x2f3640;
