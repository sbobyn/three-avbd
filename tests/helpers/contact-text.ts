// STE-4444. Historical shader and command-log pins include the former world-space
// edge calculation. Match the complete replacement once per query before undoing it.
// An edit to either the replacement or its surrounding module still fails the pin.
import assert from 'node:assert/strict';
import { createHash } from 'node:crypto';

const localEdges = `      // Form each edge before rotating or translating it. Subtracting two rounded world
      // vertices can erase one component of a nearly parallel edge and change the winning axis.
      let va = vertLocal(A, ea.x);
      let vb = vertLocal(B, eb.x);
      let da = qrotate(A.q, vertLocal(A, ea.y) - va);
      let db = qrotate(B.q, vertLocal(B, eb.y) - vb);
      var n = cross(da, db);
      let l = length(n);
      // Parallel edges: their faces' normals already cover the axis
      if (l <= 1e-5 * length(da) * length(db)) { continue; }
      n /= l;
      let ra = qrotate(A.q, va);
      let rb = qrotate(B.q, vb);
      if (dot(n, ra) < 0.0) { n = -n; }
      let s = dot(n, (B.c - A.c) + (rb - ra));`;
const worldEdges = `      let pa = vert(A, ea.x);
      let qa = vert(A, ea.y);
      let pb = vert(B, eb.x);
      let qb = vert(B, eb.y);
      var n = cross(qa - pa, qb - pb);
      let l = length(n);
      // Parallel edges: their faces' normals already cover the axis
      if (l < 1e-5 * length(qa - pa) * length(qb - pb)) { continue; }
      n /= l;
      if (dot(n, pa - A.c) < 0.0) { n = -n; }
      let s = dot(n, pb - pa);`;

function beforeLocalEdges(code: string): string {
  const count = code.split('fn queryEdges(A: Poly, B: Poly)').length - 1;
  if (count === 0) return code;
  assert.equal(code.split(localEdges).length - 1, count, 'one local edge calculation per hull query');
  return code.replaceAll(localEdges, worldEdges);
}

// Preserve the old native collision fingerprints. Verify the full projection and its two
// call sites before undoing the change. The surface writers have their own complete pins.
const projection = `
fn contactProjection(basis: mat3x3f, d: vec3f) -> vec3f {
  let axis = transpose(basis);
  return fma(axis[2], vec3f(d.z), fma(axis[1], vec3f(d.y), axis[0] * d.x));
}
`;
const project = '    let gap = contactProjection(basis, d);\n';

export function beforeProjection(code: string): string {
  const native = code.split('fn copyContacts(prev: Manifold)').length - 1;
  const geometry = code.split('fn emitStaged(').length - 1;
  if (native + geometry === 0) return code;
  const writers = code.split(projection);
  assert.equal(writers.length - 1, native + geometry, 'shared projection in each contact writer');
  return writers.map((writer, index) => {
    if (index === 0) return writer;
    if (writer.includes('fn emitStaged(')) return projection + writer;
    assert.equal(writer.split(project).length - 1, 2, 'one projection per fresh or reused contact');
    for (const i of [0, 1, 2]) assert.ok(!writer.includes(`dot(basis[${i}], d)`), 'use the projected components throughout');
    return writer.replaceAll(project, '')
      .replaceAll('gap.x + ', 'dot(basis[0], d) + ')
      .replaceAll('&& gap.x ', '&& dot(basis[0], d) ')
      .replaceAll('gap.yz);', 'dot(basis[1], d), dot(basis[2], d));')
      .replaceAll('k.c0y = gap.y;', 'k.c0y = dot(basis[1], d);')
      .replaceAll('k.c0z = gap.z;', 'k.c0z = dot(basis[2], d);');
  }).join('');
}

// The original module pins cover both branches of the face clipper. Require
// the entire new axis selection and patch call before restoring those branches.
function beforeSharedClip(code: string): string {
  const count = code.split('fn queryEdges(A: Poly, B: Poly)').length - 1;
  if (!count) return code;
  const head = `/** Select the axis before clipping. Both face orders and a linear impact
 * share a single call to the clipper and its two 64-point polygons. */
fn polyAxis(A: Poly, B: Poly) -> Sat {
  var none: Sat;`;
  const tail = `  if (edgeWins) { return Sat(AXIS_EDGE, eq.ea, eq.eb, eq.sep, eq.n, true); }
  // A's face unless B's separates more, as collide does
  if (fb.sep > fa.sep) {
    return Sat(AXIS_FACE_B, 0u, fb.face, fb.sep, -facePlane(B, fb.face).xyz, true);
  }
  return Sat(AXIS_FACE_A, fa.face, 0u, fa.sep, facePlane(A, fa.face).xyz, true);
}

fn polyPatch(A: Poly, B: Poly, hit: Sat) -> Found {
  if (hit.kind == AXIS_EDGE) { return hullEdgeContact(A, B, EdgeQuery(hit.sep, hit.ia, hit.ib, hit.n, true)); }
  let first = hit.kind == AXIS_FACE_A;
  return hullFaceContact(A, B, first, select(hit.ib, hit.ia, first));
}

/** Collide two convex shapes (at least one a hull); sat.n from A towards B. */
fn collidePoly(A: Poly, B: Poly, sat: ptr<function, Sat>) -> Found {
  let hit = polyAxis(A, B);
  if (!hit.valid) { return Found(); }
  *sat = hit;
  return polyPatch(A, B, hit);
}`;
  assert.equal(code.split(head).length - 1, count);
  assert.equal(code.split(tail).length - 1, count);
  return code.replaceAll(head, `/** Collide two convex shapes (at least one a hull); sat.n from A towards B. */
fn collidePoly(A: Poly, B: Poly, sat: ptr<function, Sat>) -> Found {
  var none: Found;`).replaceAll(tail, `  if (edgeWins) {
    *sat = Sat(AXIS_EDGE, eq.ea, eq.eb, eq.sep, eq.n, true);
    return hullEdgeContact(A, B, eq);
  }
  // A's face unless B's separates more, as collide does
  if (fb.sep > fa.sep) {
    *sat = Sat(AXIS_FACE_B, 0u, fb.face, fb.sep, -facePlane(B, fb.face).xyz, true);
    return hullFaceContact(A, B, false, fb.face);
  }
  *sat = Sat(AXIS_FACE_A, fa.face, 0u, fa.sep, facePlane(A, fa.face).xyz, true);
  return hullFaceContact(A, B, true, fa.face);
}`);
}

export function beforeContactFixes(code: string): string {
  return beforeLocalEdges(beforeProjection(beforeSharedClip(code)));
}

/** The old command-log fingerprints cover shader text as well as writes and dispatches. */
export function projectionBaselineHash(input: string | readonly string[]): string {
  const text = typeof input === 'string' ? input : input.join('\n');
  return createHash('sha256').update(beforeProjection(text)).digest('hex');
}
