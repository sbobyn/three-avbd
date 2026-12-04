// Hull vertex contacts (STE-3702, docs/FINDINGS.md 2026-12-04 "Hull face contacts drop vertices"; on by default since
// 2026-12-04, layout.ts HULL_VERTEX_CONTACTS): a variant of the hull narrowphase (./wgsl-hull.ts hullFaceContact) in
// every contacts module that holds it, made by rewriting one block of its text (as ./wgsl-body-inertia.ts does the
// solve module's). A solver with `hullVertexContacts: false` compiles the modules of before, byte for byte. The
// rewrite names the exact block it extends and fails loudly if a later edit of ./wgsl-hull.ts moved it.
//
// A face contact clips one incident face, the other shape's most anti-parallel among those with its deepest
// vertex, to the reference face, and keeps the clipped points behind the reference plane. Every vertex behind the
// plane that is not on that face is dropped. A box's lowest corners share a face; an irregular hull's need not: a
// 20-point hull 2 mm or 3 cm into a box floor lost vertices behind the floor's top in 167 of 400 random poses, up
// to 3.0 cm deep, while the tetrahedron, octahedron and prism lost none. With the variant, the incident shape's
// other vertices behind the reference plane and inside the reference face's side planes are candidates too, chosen
// with the clipped points by the same rule (deepest, then farthest from those chosen; at most MAX_CONTACTS), their
// feature keys 128 + the vertex's index (clipped points keep 0-63). The CPU reference has no hull narrowphase (it
// collides a hull as its bounding box, ../shapes.ts), so this is checked against exact geometry
// (tests-gpu/hull-vertices.gpu.test.ts).
//
// Compound hull parts (STE-3343 WC-10, 2026-12-04): the geometry module's compound variant collides hull parts with
// the same hullFaceContact (wgsl-compound.ts), and compoundHullVertexContactsWGSL rewrites it there with the same
// option, keying the vertex contacts exactly (compound-keys.ts HULL_VERTEX_INDEX). With `hullVertexContacts: false`
// the geometry modules are those of before, byte for byte.

import { compoundHullVertexKeysWGSL, HULL_VERTEX_INDEX } from './compound-keys.ts';

/** The block of hullFaceContact the variant extends: the clipped points behind the reference plane. */
const KEPT = /* wgsl */ `  for (var m = 0u; m < n; m++) {
    let dist = dot(rn, poly[m]) - plane.w;
    if (dist <= PLANE_EPSILON) { tmp[keep] = poly[m]; depth[keep] = dist; index[keep] = m; keep++; }
  }
`;

/** Appended to it: the incident shape's vertices off the incident face, behind the plane and inside the side planes. */
const VERTICES = /* wgsl */ `  // Hull vertex contacts (wgsl-hull-vertices.ts): the incident shape's other vertices behind the reference plane
  // and inside the reference face's side planes
  for (var v = 0u; v < I.nv && keep < MAX_CLIP; v++) {
    var onIncident = false;
    for (var j = 0u; j < faceVertCount(I, inc); j++) { if (faceVert(I, inc, j) == v) { onIncident = true; break; } }
    if (onIncident) { continue; }
    let p = vert(I, v);
    let dist = dot(rn, p) - plane.w;
    if (dist > PLANE_EPSILON) { continue; }
    var inside = true;
    for (var j = 0u; j < k; j++) {
      let v0 = vert(R, faceVert(R, refFace, j));
      let v1 = vert(R, faceVert(R, refFace, (j + 1u) % k));
      var s = cross(v1 - v0, rn);
      let l = length(s);
      if (l < SAT_AXIS_EPSILON) { continue; }
      s /= l;
      if (dot(s, centre - v0) > 0.0) { s = -s; }
      if (dot(s, p - v0) > PLANE_EPSILON) { inside = false; break; }
    }
    if (!inside) { continue; }
    tmp[keep] = p;
    depth[keep] = dist;
    index[keep] = ${HULL_VERTEX_INDEX}u + v;
    keep++;
  }
`;

/**
 * A contacts module with hull vertex contacts when `on` (GpuSolverOptions.hullVertexContacts), else `code` unchanged.
 * Throws if `on` and the module does not hold hullFaceContact's kept-points block exactly once.
 */
export function hullVertexContactsWGSL(code: string, on: boolean): string {
  if (!on) return code;
  const parts = code.split(KEPT);
  if (parts.length !== 2) throw new Error(`hullVertexContactsWGSL: the contacts module no longer holds hullFaceContact's kept points (${parts.length - 1} found, 1 expected); update ./wgsl-hull-vertices.ts`);
  return parts.join(KEPT + VERTICES);
}

/**
 * A geometry module with hull vertex contacts for compound hull parts when `on` (GpuSolverOptions.hullVertexContacts and
 * the compound variant with hull parts), else `code` unchanged: hullVertexContactsWGSL, and repackHullFeature keying
 * the vertex contacts (compound-keys.ts compoundHullVertexKeysWGSL).
 */
export function compoundHullVertexContactsWGSL(code: string, on: boolean): string {
  return on ? compoundHullVertexKeysWGSL(hullVertexContactsWGSL(code, true)) : code;
}
