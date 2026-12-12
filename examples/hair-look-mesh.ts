// A coarse, scalp-extruded hair mesh for the hair viewer (STE-3657): arm B's columns laid out as a hair mesh is
// modelled in Yuksel et al. 2009 ("Hair Meshes") and Yuksel and Youksell 2026 (their Figure 2a): a root layer of scalp
// polygons, extruded first along the scalp normal and then down, with each layer a cross-section of the whole volume.
// Viewer-only and unscored: the scored builder (examples/hair-eval-scene.ts, GRIDS) stays the default everywhere.
//
// Why another layout (2026-12-10). The scored groom samples every column at equal arc length, so layer k of a crown
// column is still on top of the head while layer k of a nape column hangs below the ear: the layer quads shear along
// the hair and each bundle is a thin sliver, not a prism with a cross-section. Here the layers are aligned instead:
// - layers 0–LIFT: out along the scalp normal, by a lift that is largest at the crown (the outer bundles);
// - layers LIFT–OVER: over the head along the meridian, every column reaching the equator at the same layer;
// - layers OVER–SEGMENTS: down, the same drop a layer for every column, flaring a little, so the falling layers are
//   level cross-sections.
// Columns keep VERTS vertices each (the viewer, the metrics and buildHairEval all assume it); their segment lengths
// differ from column to column (crown segments over the head are longest).

//
// meshSource (moved here from hair-look-strands.ts on 2026-12-11, unchanged): how the render-time hair picks a strand
// inside a hair mesh's face, so a page that draws guide strands only (the hair gallery page) does not bundle it.

import { acos, float, floor, min, mix } from 'three/tsl';
import type * as THREE from 'three/webgpu';
import { HEAD, normalAt, PSI, R, SEGMENTS, THETA, type Size, type V3, VERTS } from './hair-eval-scene.ts';
import type { MeshStrand, StrandSource } from './hair-look-strands.ts';

type F = THREE.Node<'float'>;

/**
 * Arm B's strand source for a column grid on the scored scalp patch: a root evenly by area on the patch (from the
 * strand's hashes), the face of the grid it falls in and (u, v) in it; the face's four columns blend bilinearly, as
 * Yuksel et al. 2009 generate strands inside a bundle, and clumps gather on a cells × cells grid in the face.
 */
export function meshSource(grid: [number, number]): StrandSource {
  const [nt, np] = grid;
  const blend = (r: (k: number) => F, look: { clumpCells: F }): MeshStrand => {
    // A root evenly by area on the patch: cos θ uniform, ψ uniform
    const c0 = Math.cos(THETA[0]), c1 = Math.cos(THETA[1]);
    const theta = acos(float(c0).sub(r(1).mul(c0 - c1)));
    const ft = theta.sub(THETA[0]).div(THETA[1] - THETA[0]).mul(nt - 1), fp = r(2).mul(np - 1);
    const i = min(floor(ft), nt - 2), j = min(floor(fp), np - 2);
    const u = ft.sub(i), w = fp.sub(j);
    const corners = [i.mul(np).add(j), i.add(1).mul(np).add(j), i.add(1).mul(np).add(j).add(1), i.mul(np).add(j).add(1)];
    const bilinear = (a: F, b: F) => [float(1).sub(a).mul(float(1).sub(b)), a.mul(float(1).sub(b)), a.mul(b), float(1).sub(a).mul(b)];
    const rootW = bilinear(u, w);
    // Clumps: a cells × cells grid in the face; a strand in a clump moves towards its cell's centre
    const cells = look.clumpCells;
    const cu = floor(u.mul(cells)).add(0.5).div(cells), cw = floor(w.mul(cells)).add(0.5).div(cells);
    const clumpedW = (a: F) => bilinear(mix(u, cu, a), mix(w, cw, a));
    const depth = i.add(u).div(nt - 1);
    return { corners, rootW, clumpedW, depth };
  };
  return { kind: 'mesh', grid, blend };
}

/** The coarse mesh's column grid (θ rows, ψ columns) a size: small 60 columns (1,500 particles), large 96 (2,400). */
export const COARSE_GRIDS: Record<Size, [number, number]> = { small: [5, 12], large: [6, 16] };
/** Layers out along the normal, and the layer every column reaches the equator at. */
const LIFT = 2, OVER = 8;
/** Lift at the nape row and at the crown row (m): the volume's thickness at the equator is their difference. */
const LIFT_NAPE = 0.008, LIFT_CROWN = 0.038;
/** How far the hair falls below the equator (m), and how far it flares out by its tips. */
const DROP = 0.21, FLARE = 0.025;

/** One column's vertices, root (on the scalp) to tip, for root (θ, ψ) on row fraction `u` (0 crown, 1 nape). */
function column(theta0: number, psi: number, u: number): V3[] {
  const lift = LIFT_CROWN + (LIFT_NAPE - LIFT_CROWN) * u;
  const out: V3[] = [];
  const onSphere = (theta: number, r: number): V3 => { const n = normalAt(theta, psi); return [HEAD[0] + r * n[0], HEAD[1] + r * n[1], HEAD[2] + r * n[2]]; };
  for (let k = 0; k < VERTS; k++) {
    if (k <= LIFT) out.push(onSphere(theta0, R + (lift * k) / LIFT));
    else if (k <= OVER) {
      // Eased so the bend out of the lift and into the fall is gradual (smoothstep in the layer fraction)
      const f = (k - LIFT) / (OVER - LIFT);
      const e = f * f * (3 - 2 * f) * 0.5 + f * 0.5;
      out.push(onSphere(theta0 + (Math.PI / 2 - theta0) * e, R + lift));
    } else {
      const f = (k - OVER) / (SEGMENTS - OVER);
      const r = R + lift + FLARE * f * f;
      out.push([HEAD[0] + r * Math.sin(psi), HEAD[1] - DROP * f, HEAD[2] - r * Math.cos(psi)]);
    }
  }
  return out;
}

/**
 * The coarse groom for `grid` (nt × np columns on the scored scalp patch, in buildHairEval's column order i·np + j),
 * as flat positions: pass it as buildHairEval's `start` with spec.grid = grid on arm B.
 */
export function coarseGroom(grid: [number, number]): Float32Array {
  const [nt, np] = grid;
  const positions = new Float32Array(nt * np * VERTS * 3);
  for (let i = 0; i < nt; i++) for (let j = 0; j < np; j++) {
    const theta = THETA[0] + (i * (THETA[1] - THETA[0])) / (nt - 1), psi = PSI[0] + (j * (PSI[1] - PSI[0])) / (np - 1);
    column(theta, psi, i / (nt - 1)).forEach((p, k) => positions.set(p, 3 * ((i * np + j) * VERTS + k)));
  }
  return positions;
}
