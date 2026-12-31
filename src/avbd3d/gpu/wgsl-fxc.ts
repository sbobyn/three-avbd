// Shader text for FXC, Microsoft's older shader compiler (STE-4419, 2026-12-30). Dawn in Node on Windows compiles for D3D12
// with it. FXC writes every helper out in full wherever it is called, and copies array arguments, so the narrowphase with
// hulls ran out of memory (E_OUTOFMEMORY after 79 s on an RTX 5080). Chrome on Windows uses the newer DXC and never did.
//
// `fxcWGSL` rewrites a finished module: each large hull helper is called from one place, the clipping of a face is written
// where it is used instead of passing two arrays, and helpers called inside loops have one exit. The arithmetic and its order are the same, so
// results are equal bit for bit (tests-gpu/fxc-shaders.gpu.test.ts, on Metal). It is applied as a module is made, before the
// World's units (./wgsl-units.ts names one of the lines written out here), and only where FXC compiles it (usesFxc) or when
// asked (GpuSolverOptions.fxcShaders). Otherwise a module is as written.

/** Lines of the hull helpers and what FXC gets instead. `helper`: the function that must hold them, if the module has it. */
interface Rewrite { helper: string; from: string; to: string }

/** The hulls' own buffer in a contacts module, the geometry buffer in a compound one. */
const faceVert = (buffer: 'hulls' | 'geometry'): Rewrite => ({
  helper: 'fn faceVert(',
  from: `  if (P.hull == NO_HULL) { return BOX_FACE_VERTS[f * 4u + j]; }
  let k = ${buffer}[P.fs + 2u * f + 1u].x + j;
  return ${buffer}[P.is + k / 4u][k % 4u];
`,
  to: `  // One exit: a return in the middle is copied into every loop over a face
  var v: u32;
  if (P.hull == NO_HULL) {
    v = BOX_FACE_VERTS[f * 4u + j];
  } else {
    let k = ${buffer}[P.fs + 2u * f + 1u].x + j;
    v = ${buffer}[P.is + k / 4u][k % 4u];
  }
  return v;
`,
});

const REWRITES: readonly Rewrite[] = [
  {
    helper: 'fn collidePoly(',
    from: `  let fa = queryFaces(A, B);
  if (fa.sep > 0.0) { return none; }
  let fb = queryFaces(B, A);
  if (fb.sep > 0.0) { return none; }
`,
    to: `  // One copy of the face and support loops. Test A first and stop on separation.
  var fa: FaceQuery;
  var fb: FaceQuery;
  var first = A;
  var second = B;
  for (var side = 0u; side < 2u; side++) {
    let face = queryFaces(first, second);
    if (side == 0u) { fa = face; } else { fb = face; }
    if (face.sep > 0.0) { break; }
    first = B;
    second = A;
  }
  if (fa.sep > 0.0 || fb.sep > 0.0) { return none; }
`,
  },
  // Keep the pair order and the test against B's bounding sphere. The two edits surround
  // that test because CCD extends its reach. FXC now sees the collision code inside one loop.
  {
    helper: 'fn collideHullPieces(',
    from: `  for (var i = 0u; i < na; i++) {
    var A: Piece;
    if (ca) { A = childPiece(a, ha, i); } else { A = bodyPiece(a); }
`,
    to: `  var A: Piece;
  var i = 0u;
  var nextB = nb;
  loop {
    if (nextB == nb) {
      if (i >= na || nb == 0u) { break; }
      if (ca) { A = childPiece(a, ha, i); } else { A = bodyPiece(a); }
      i++;
`,
  },
  {
    helper: 'fn collideHullPieces(',
    from: `    for (var j = 0u; j < nb; j++) {
      var B: Piece;
`,
    to: `      nextB = 0u;
    }
    {
      let j = nextB;
      nextB++;
      var B: Piece;
`,
  },
  {
    helper: 'fn hullFaceContact(',
    from: '    n = clipHull(&poly, n, &tmp, s, dot(s, v0));\n',
    to: `    // clipHull, written out (n > 0 here): as a call, both arrays are copied for every plane
    let offset = dot(s, v0);
    var count = 0u;
    var a = poly[n - 1u];
    var da = dot(s, a) - offset;
    for (var i = 0u; i < n; i++) {
      let b = poly[i];
      let db = dot(s, b) - offset;
      if ((da <= PLANE_EPSILON) != (db <= PLANE_EPSILON)) {
        var t = 0.0;
        if (abs(da - db) > SAT_AXIS_EPSILON) { t = clamp(da / (da - db), 0.0, 1.0); }
        if (count < MAX_CLIP) { tmp[count] = a + (b - a) * t; count++; }
      }
      if (db <= PLANE_EPSILON && count < MAX_CLIP) { tmp[count] = b; count++; }
      a = b;
      da = db;
    }
    n = count;
`,
  },
  {
    helper: 'fn collidePoly(',
    from: `  if (fb.sep > fa.sep) {
    *sat = Sat(AXIS_FACE_B, 0u, fb.face, fb.sep, -facePlane(B, fb.face).xyz, true);
    return hullFaceContact(A, B, false, fb.face);
  }
  *sat = Sat(AXIS_FACE_A, fa.face, 0u, fa.sep, facePlane(A, fa.face).xyz, true);
  return hullFaceContact(A, B, true, fa.face);
`,
    to: `  let useB = fb.sep > fa.sep;
  if (useB) {
    *sat = Sat(AXIS_FACE_B, 0u, fb.face, fb.sep, -facePlane(B, fb.face).xyz, true);
  } else {
    *sat = Sat(AXIS_FACE_A, fa.face, 0u, fa.sep, facePlane(A, fa.face).xyz, true);
  }
  return hullFaceContact(A, B, !useB, select(fa.face, fb.face, useB));
`,
  },
  {
    helper: ' else if (isHull(a) || isHull(b)) {',
    from: `      if (sphereA) {
        let h = sphereHull(A.c, A.h.x, polyOf(b));
        sat.n = h.n;
        if (h.hit) { addFound(&found, h.onSphere, h.onBox, SPHERE_FEATURE); }
      } else {
        let h = sphereHull(B.c, B.h.x, polyOf(a));
`,
    to: `      let h = sphereHull(select(B.c, A.c, sphereA), select(B.h.x, A.h.x, sphereA), polyOf(select(a, b, sphereA)));
      if (sphereA) {
        sat.n = h.n;
        if (h.hit) { addFound(&found, h.onSphere, h.onBox, SPHERE_FEATURE); }
      } else {
`,
  },
  {
    helper: 'fn collideHullPieces(',
    from: `  if (isSpherePiece(A)) {
    let h = sphereHull(A.b.c, A.b.h.x, polyOfPiece(B));
    (*sat).n = h.n;
    if (h.hit) { addFound(&found, h.onSphere, h.onBox, SPHERE_FEATURE); }
    return found;
  }
  if (isSpherePiece(B)) {
    let h = sphereHull(B.b.c, B.b.h.x, polyOfPiece(A));
    (*sat).n = -h.n;
    if (h.hit) { addFound(&found, h.onBox, h.onSphere, SPHERE_FEATURE); }
    return found;
  }
  // A capsule never meets a hull (World refuses them together)
  if (A.kind == PIECE_CAPSULE || B.kind == PIECE_CAPSULE) { return found; }
  return collidePoly(polyOfPiece(A), polyOfPiece(B), sat);
`,
    to: `  let sphereA = isSpherePiece(A);
  let PA = polyOfPiece(A);
  let PB = polyOfPiece(B);
  if (sphereA || isSpherePiece(B)) {
    var X = PA;
    if (sphereA) { X = PB; }
    let h = sphereHull(select(B.b.c, A.b.c, sphereA), select(B.b.h.x, A.b.h.x, sphereA), X);
    (*sat).n = select(-h.n, h.n, sphereA);
    if (h.hit) { addFound(&found, select(h.onBox, h.onSphere, sphereA), select(h.onSphere, h.onBox, sphereA), SPHERE_FEATURE); }
  } else if (A.kind != PIECE_CAPSULE && B.kind != PIECE_CAPSULE) { // a capsule never meets a hull (World refuses them together)
    found = collidePoly(PA, PB, sat);
  }
  return found;
`,
  },
];

/**
 * `code` with its hull helpers as FXC needs them when `on`; `code` itself otherwise, or without hulls. Throws if a helper no
 * longer holds the lines rewritten.
 */
export function fxcWGSL(code: string, on: boolean): string {
  if (!on) return code;
  let out = code;
  for (const { helper, from, to } of [faceVert(code.includes('return hulls[P.is') ? 'hulls' : 'geometry'), ...REWRITES]) {
    if (!out.includes(helper)) continue;
    const parts = out.split(from);
    if (parts.length !== 2) throw new Error(`fxcWGSL: ${parts.length - 1} places found, 1 expected, for the lines of "${helper.trim()}"; update ./wgsl-fxc.ts`);
    out = parts.join(to);
  }
  return out;
}

/** Whether this device's shaders are compiled by FXC: Dawn in Node on Windows. A browser there, or Electron, has DXC. */
export function usesFxc(device: GPUDevice): boolean {
  const host = (globalThis as { process?: { platform?: string; versions?: { node?: string; electron?: string } } }).process;
  // Not a stand-in for a device, which names no adapter
  return host?.platform === 'win32' && host.versions?.node !== undefined && host.versions.electron === undefined && 'adapterInfo' in device;
}
