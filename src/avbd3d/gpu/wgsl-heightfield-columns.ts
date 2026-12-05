// Heightfield columns (STE-3747, 2026-12-04; docs/FINDINGS.md 2026-12-04 "A buried part has no contact"): opt-in
// `solidHeightfields: 'columns'`, solid heightfields (./wgsl-solid-heightfields.ts) plus this rewrite of the geometry
// module's box, hull and capsule routines (polyContacts, childPolyContacts, capsuleContacts, childCapsuleContacts). A solver with `true` or `false` compiles the
// modules it did, byte for byte. The rewrite names the exact text it changes and fails loudly if a later edit of
// ./wgsl-geometry-poly.ts or ./wgsl-ccd.ts moved it.
//
// Why: a box's or hull's contacts against a triangle come from the triangle's SAT (polyTriangle), which finds the
// triangle only when the shape's surface crosses it. A part under the ground is not crossing the triangles over it, so
// a foot partly buried under a triangle it does not cross had no point there (59 of the 2,450-pose grid, M4 Max), and
// a part wholly buried had no contact at all (588): the walk only visits triangles whose box meets the part's.
//
// The rule, against heightfield records only: each triangle owns the column of ground under it (its corners' plan
// along the heightfield's up). A triangle that made no point (any reason: its box missed the part's, the SAT
// separated, the part was past its thickness) gives the triangle's face contact to every vertex of the shape in its
// column and behind its plane, pushed out along its normal. The columns partition the ground in plan, so a point is
// under at most one triangle (two on a shared edge), and only when it is under the surface; a prism along a steep
// triangle's normal would reach through a thin ridge into the air beyond it. The walk also visits the triangles above
// the part (its box raised to the heightfield's top). A capsule's two segment ends are its vertices: an end in a
// triangle's column within its radius of the plane (or behind it) that the triangle's capsule test gave nothing takes
// the face point capsuleTriangle gives an end over the face (q the end, w = q - n s, the same key), so the depth
// convention (r - s) and keys are the existing ones and a triangle never gives both. Meshes and spheres are unchanged
// (docs/FINDINGS.md). It composes with CCD's rewrites (./wgsl-ccd.ts): it reads the walk, filter and capsule-test lines
// whatever their arguments; for boxes and hulls the column runs in the loop's continuing block, after CCD's filter's
// `continue` as after a triangle; for capsules the filter lets a triangle with a column point through.

/** The routines the rewrite changes. */
const ROUTINES = ['fn polyContacts(', 'fn childPolyContacts('];
const CAPSULE_ROUTINES = ['fn capsuleContacts(', 'fn childCapsuleContacts('];
/** The walk (the whole line, any box: CCD's sweeps it). */
const WALK = /^ {2}var walk = meshBoxWalk\(h, .*\);\n/gm;
const RAISE = '  // Columns (./wgsl-heightfield-columns.ts): also the triangles above the part, up to the heightfield\'s top\n  if (walk.hf.on) { walk = meshBoxWalk(h, walk.lo, vec3f(walk.hi.x, max(walk.hi.y, walk.hf.g.hi.y), walk.hi.z)); }\n';
/** The triangle's corners in the shape's frame: the points so far, before any `continue`. */
const CORNERS = '    let c = qrotate(qs, vc) + ts;\n';
const MARK = '    let mark = S.points;\n';
/** The loop's last statement. */
const LAST = '    polyTriangle(P, a, b, c, tv.w, meshDouble, thickness, t, &S);\n  }\n';
const COLUMN = [
  '    polyTriangle(P, a, b, c, tv.w, meshDouble, thickness, t, &S);',
  '    continuing {',
  '      // Columns: a heightfield triangle that made no point gives its face to the vertices under it',
  '      if (walk.hf.on && S.points == mark) {',
  '        S.triWorld = qrotate(qm, normalize(cross(vb - va, vc - va)));',
  '        polyColumn(P, a, b, c, qrotate(qs, vec3f(0.0, 1.0, 0.0)), t, &S);',
  '      }',
  '    }',
  '  }',
  '',
].join('\n');

/** PolySlots counts its points (polyPoint), so a triangle knows whether it made one. */
const SLOTS = 'struct PolySlots {\n  count: u32,\n  report: u32,\n';
const SLOTS_COLUMNS = 'struct PolySlots {\n  count: u32,\n  report: u32,\n  /** Points given so far (columns, ./wgsl-heightfield-columns.ts). */\n  points: u32,\n';
/** polyPoint's first lines (CCD's rewrite puts its own before them). */
const POINT = '  let at = i * POLY_POINTS;\n  let depth = dot(w - q, n);\n';
const POINT_COLUMNS = `${POINT}  (*S).points += 1u;\n`;
/** polyColumn goes before polyContacts. */
const BEFORE = '/** A box\'s or hull\'s geometry pair (body o against mesh body m)';
const POLY_COLUMN = `/**
 * Columns (./wgsl-heightfield-columns.ts): heightfield triangle (a, b, c) in the shape's frame, \`up\` the heightfield's
 * up there. The shape's vertices in its column (inside its corners' plan along up) and behind its plane take its face.
 */
fn polyColumn(P: GeoPoly, a: vec3f, b: vec3f, c: vec3f, up: vec3f, tri: u32, S: ptr<function, PolySlots>) {
  let cr = cross(b - a, c - a);
  let len = length(cr);
  if (!(len > 0.0)) { return; }
  let nf = cr / len;
  var cs = array<vec3f, 3>(a, b, c);
  var side: array<vec4f, 3>;
  for (var k = 0u; k < 3u; k++) {
    let o = cs[k];
    let m0 = cross(cs[(k + 1u) % 3u] - o, up);
    let l = length(m0);
    if (!(l > 0.0)) { return; }
    var m = m0 / l;
    if (dot(m, cs[(k + 2u) % 3u] - o) > 0.0) { m = -m; }
    side[k] = vec4f(m, dot(m, o));
  }
  let off = dot(a, nf);
  var slot = 0xffffffffu;
  var used = 0u;
  for (var v = 0u; v < P.nv; v++) {
    let p = polyVertex(P, v);
    let dist = dot(p, nf) - off;
    if (dist > POLY_PLANE_EPSILON) { continue; }
    var inside = true;
    for (var k = 0u; k < 3u; k++) { if (dot(side[k].xyz, p) - side[k].w > POLY_PLANE_EPSILON) { inside = false; } }
    if (!inside) { continue; }
    if (slot == 0xffffffffu) { slot = polySlotOf(S, nf); }
    polyPoint(S, slot, nf, (*S).triWorld, p, p - nf * dist, (tri << GEOMETRY_KEY_SHIFT) | polyTriKey(true, v, &used));
  }
}

`;

/** A capsule routine's filter and test (any arguments: CCD's sweep them). */
const CAPSULE_FILTER = /^ {4}if \(!obbTouches\((.*)\)\) \{ continue; \}\n/gm;
const CAPSULE_TEST = /^ {4}let hit = capsuleTriangle\((.*)\);\n/gm;
/** capsuleColumn goes before capsuleTriangle. */
const CAPSULE_BEFORE = '/** Capsule (segment p0 + t d, t in [0, 1], radius r) against one triangle';
const CAPSULE_COLUMN = `/**
 * Columns (./wgsl-heightfield-columns.ts): heightfield triangle (a, b, c) and capsule (segment p0 + t d, radius r), the
 * heightfield's frame (y up). Each end in the triangle's column (inside its corners' plan) and within r of its plane or
 * behind it takes the face point capsuleTriangle gives an end over the face.
 */
fn capsuleColumn(p0: vec3f, d: vec3f, r: f32, a: vec3f, b: vec3f, c: vec3f) -> SegmentHit {
  var out: SegmentHit;
  let cr = cross(b - a, c - a);
  let len = length(cr);
  if (!(len > 0.0) || !(cr.y > 0.0)) { return out; }
  let nf = cr / len;
  out.n = nf;
  var cs = array<vec3f, 3>(a, b, c);
  for (var e = 0u; e < 2u; e++) {
    let q = p0 + d * f32(e);
    let s = dot(q - a, nf);
    if (s > r) { continue; }
    var inside = true;
    for (var k = 0u; k < 3u; k++) {
      let o = cs[k];
      let ed = cs[(k + 1u) % 3u] - o;
      // The end's distance inside the edge in plan (the corners turn counterclockwise about y: cr.y > 0)
      if (ed.z * (q.x - o.x) - ed.x * (q.z - o.z) < -1.0e-5 * length(vec2f(ed.x, ed.z))) { inside = false; }
    }
    if (inside) { segmentHitAdd(&out, q, q - nf * s, f32(e), GEOMETRY_FACE | select(0u, GEOMETRY_SECOND_END, e == 1u)); }
  }
  return out;
}

`;

/** One capsule routine's body rewritten: the walk raised, the filter passing a column point, the test falling back to it. */
function capsuleRoutine(code: string, name: string): string {
  const start = code.indexOf(`\n${name}`);
  const end = code.indexOf('\n}\n', start);
  if (start < 0 || code.indexOf(`\n${name}`, start + 1) >= 0 || end < 0) throw new Error(`heightfieldColumnsWGSL: ${name}…) not found once; update ./wgsl-heightfield-columns.ts`);
  let body = code.slice(start, end + 3);
  for (const [re, what] of [[WALK, 'walks'], [CAPSULE_FILTER, 'filters'], [CAPSULE_TEST, 'tests']] as const) {
    const n = (body.match(re) ?? []).length;
    if (n !== 1) throw new Error(`heightfieldColumnsWGSL: ${name}…) ${what} ${n} times, not once; update ./wgsl-heightfield-columns.ts`);
  }
  body = body
    .replace(WALK, (line) => line + RAISE)
    .replace(CAPSULE_FILTER, (_, args: string) => `    // Columns: a heightfield triangle over an end of the capsule is a candidate whatever its box\n    var column: SegmentHit;\n    if (walk.hf.on) { column = capsuleColumn(p0, d, r, ta, tb, tc); }\n    if (!obbTouches(${args}) && column.count == 0u) { continue; }\n`)
    .replace(CAPSULE_TEST, (_, args: string) => `    var hit = capsuleTriangle(${args});\n    if (hit.count == 0u) { hit = column; }\n`);
  return code.slice(0, start) + body + code.slice(end + 3);
}

const once = (code: string, text: string, what: string): void => {
  const n = code.split(text).length - 1;
  if (n !== 1) throw new Error(`heightfieldColumnsWGSL: ${what} found ${n} times, not once; update ./wgsl-heightfield-columns.ts`);
};

/** One routine's body (from its signature to its closing brace) rewritten. */
function routine(code: string, name: string): string {
  const start = code.indexOf(`\n${name}`);
  const end = code.indexOf('\n}\n', start);
  if (start < 0 || code.indexOf(`\n${name}`, start + 1) >= 0 || end < 0) throw new Error(`heightfieldColumnsWGSL: ${name}…) not found once; update ./wgsl-heightfield-columns.ts`);
  let body = code.slice(start, end + 3);
  const walks = body.match(WALK) ?? [];
  if (walks.length !== 1) throw new Error(`heightfieldColumnsWGSL: ${name}…) walks ${walks.length} times, not once; update ./wgsl-heightfield-columns.ts`);
  once(body, CORNERS, `${name}…)'s corners`);
  once(body, LAST, `${name}…)'s loop end`);
  body = body.replace(WALK, (line) => line + RAISE).split(CORNERS).join(CORNERS + MARK).split(LAST).join(COLUMN);
  return code.slice(0, start) + body + code.slice(end + 3);
}

/**
 * A geometry module (makeGeometryContactsWGSL's text, after its other rewrites and solid heightfields) with heightfield
 * columns when `on` (GpuSolverOptions.solidHeightfields 'columns' and a module with heightfields), else `code`
 * unchanged. Throws if `on` and the module walks no heightfield records or its box and hull routines are not as expected.
 */
export function heightfieldColumnsWGSL(code: string, on: boolean): string {
  if (!on) return code;
  if (!code.includes('geometry[h].x != HEIGHTFIELD_KIND')) throw new Error('heightfieldColumnsWGSL: the geometry module walks no heightfield records');
  let out = code;
  const capsules = CAPSULE_ROUTINES.filter((name) => code.includes(`\n${name}`));
  if (capsules.length > 0) {
    once(code, CAPSULE_BEFORE, 'capsuleTriangle\'s comment');
    out = out.split(CAPSULE_BEFORE).join(CAPSULE_COLUMN + CAPSULE_BEFORE);
    for (const name of capsules) out = capsuleRoutine(out, name);
  }
  // A module without boxes or hulls (spheres and capsules only) has no more to rewrite
  const routines = ROUTINES.filter((name) => code.includes(`\n${name}`));
  if (routines.length === 0) return out;
  once(code, SLOTS, 'PolySlots');
  once(code, POINT, 'polyPoint');
  once(code, BEFORE, 'polyContacts\' comment');
  out = out.split(SLOTS).join(SLOTS_COLUMNS).split(POINT).join(POINT_COLUMNS).split(BEFORE).join(POLY_COLUMN + BEFORE);
  for (const name of routines) out = routine(out, name);
  return out;
}
