// A render skin in the rest coordinates of the regular tetrahedral lattice. Each
// sample uses the eight corners of its cell, including the deforming outer margin.
import { JELLY } from './jelly-pour-scene.ts';

export const MOULDS = ['Hibiscus', 'Yuzu', 'Pistachio', 'Blackcurrant'] as const;
export const MOULD_LIMIT = 64;

export function usesDenseMoulds(count: number): boolean {
  return count <= MOULD_LIMIT;
}

type Ring = [height: number, radius: number];
const profiles: Ring[][] = [
  // Twisted flutes, a small step at the crown and a shallow central well.
  [[0, .63], [.005, .84], [.025, .94], [.06, 1], [.11, 1], [.16, .97],
    [.76, .815], [.81, .78], [.835, .735], [.85, .67], [.875, .65],
    [.94, .61], [.97, .58], [.995, .53], [1, .42], [.99, .34], [.94, .25], [.93, .12]],
  // Round dome, two delicate citrus bands.
  [[0, .58], [.008, .78], [.03, .88], [.08, .955], [.14, .99], [.22, 1],
    [.31, .992], [.42, .97], [.51, .936], [.62, .88], [.71, .806], [.8, .71],
    [.872, .60], [.928, .48], [.966, .345], [.992, .19]],
  // Rounded square with a foot, soft shoulders and a glassy cap.
  [[0, .72], [.015, .87], [.045, .95], [.09, .99], [.16, 1], [.22, 1],
    [.26, .975], [.68, .94], [.75, .956], [.82, .954], [.88, .94],
    [.935, .9], [.97, .84], [.99, .74], [1, .56], [1, .25]],
  // Eight petal sides with a scalloped top around a raised button.
  [[0, .56], [.008, .77], [.03, .87], [.08, .955], [.14, .99], [.24, 1],
    [.66, .93], [.75, .9], [.81, .85], [.858, .76], [.89, .66], [.9, .55],
    [.88, .46], [.866, .38], [.875, .33], [.974, .28], [.994, .23], [1, .16]],
];
const glazes = [0xd81745, 0xff8909, 0x73bd75, 0x6735bc];
const creams = [0xffc2b7, 0xffefb7, 0xffefdc, 0xf9bddc];

function contour(kind: number, y: number, radius: number, angle: number) {
  const crown = Math.min(1, Math.max(0, (radius - .32) / .32));
  if (kind === 0) return 1 - .125 * crown * (.5 + .5 * Math.cos(12 * angle + 2.7 * y));
  if (kind === 1) return 1;
  if (kind === 2) return Math.pow(Math.cos(angle) ** 6 + Math.sin(angle) ** 6, -1 / 6);
  return 1 - .19 * crown * (.5 + .5 * Math.cos(8 * angle));
}

/** The cell's minimum corner and local fractions. At the margin we extrapolate
 * from the last cell rather than clamping a rounded surface into a flat face. */
export function latticePoint(x: number, y: number, z: number, radius: number) {
  const cell = JELLY.side / JELLY.cells;
  const corner = (v: number) => Math.max(0, Math.min(JELLY.cells - 1, Math.floor(v)));
  const n = JELLY.cells + 1;
  const u = (JELLY.side / 2 + radius) / cell;
  const a = x * u + JELLY.cells / 2, b = y * u + JELLY.cells / 2, c = z * u + JELLY.cells / 2;
  return [corner(a) + n * (corner(b) + n * corner(c)), a - corner(a), b - corner(b), c - corner(c)];
}

/** One closed indexed surface per sweet. Adjacent rings and both poles share
 * vertices, so the smooth normals have no polar or azimuthal seam. */
export function mould(kind: number, radius: number, hero: boolean, compact = false) {
  if (!Number.isInteger(kind) || !profiles[kind]) throw new RangeError('Unknown jelly mould');
  const sides = hero ? 120 : compact ? 24 : 48;
  const rings = profiles[kind];
  const position: number[] = [], binding: number[] = [], coat: number[] = [], index: number[] = [];
  function vertex(x: number, h: number, z: number) {
    const y = h * 2 - 1;
    position.push(x, y, z);
    binding.push(...latticePoint(x, y, z, radius));
    // Alternating gel and milk layers follow material coordinates through motion.
    const line = h + .012 * Math.sin(4 * x + 5 * z);
    const bands = [[.12, .185], [.185, .29], [.24, .715], [.69, .79]][kind];
    coat.push(line >= bands[0] && line <= bands[1] ? 1 : 0);
  }
  vertex(0, 0, 0);
  for (let j = 0; j < rings.length; j++) {
    const [h, r] = rings[j];
    for (let i = 0; i < sides; i++) {
      const angle = 2 * Math.PI * i / sides;
      const span = r * contour(kind, h, r, angle);
      vertex(Math.cos(angle) * span, h, Math.sin(angle) * span);
      const a = 1 + j * sides + i, b = 1 + j * sides + (i + 1) % sides;
      if (!j) index.push(0, a, b);
      else index.push(a - sides, a, b, a - sides, b, b - sides);
      if (j === rings.length - 1) index.push(1 + sides * rings.length, b, a);
    }
  }
  vertex(0, kind === 0 ? .93 : 1, 0);
  return { position, binding, coat, index, glaze: glazes[kind], cream: creams[kind] };
}
