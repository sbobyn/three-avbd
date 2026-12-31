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

export function beforeContactFixes(code: string): string {
  return beforeLocalEdges(beforeProjection(code));
}

/** The old command-log fingerprints cover shader text as well as writes and dispatches. */
export function projectionBaselineHash(input: string | readonly string[]): string {
  const text = typeof input === 'string' ? input : input.join('\n');
  return createHash('sha256').update(beforeProjection(text)).digest('hex');
}
