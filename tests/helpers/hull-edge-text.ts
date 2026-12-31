// STE-4444. Historical shader and command-log pins include the former world-space
// edge calculation. Match the complete replacement once per query before undoing it.
// An edit to either the replacement or its surrounding module still fails the pin.
import assert from 'node:assert/strict';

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

export function beforeLocalEdges(code: string): string {
  const count = code.split('fn queryEdges(A: Poly, B: Poly)').length - 1;
  if (count === 0) return code;
  assert.equal(code.split(localEdges).length - 1, count, 'one local edge calculation per hull query');
  return code.replaceAll(localEdges, worldEdges);
}
