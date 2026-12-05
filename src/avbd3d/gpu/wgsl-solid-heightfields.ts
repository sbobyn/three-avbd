// Solid heightfields (STE-3730, docs/FINDINGS.md 2026-12-04 "Compounds sink through terrain: one part let go by the
// one-sided thickness"; on by default since 2026-12-04, layout.ts SOLID_HEIGHTFIELDS): a variant of the geometry
// module in which a heightfield triangle lets a box, hull or capsule go only once all of it can be behind the
// triangle's plane. A solver with `solidHeightfields: false` compiles the modules of before, byte for byte, as does
// every module without heightfields. The rewrite names the exact lines it replaces and fails loudly if a later edit of
// ./wgsl-geometry-poly.ts or ./wgsl-geometry.ts moved them.
//
// Triangles are one-sided (docs/WORLD_COLLIDERS_DESIGN.md §1.5): a shape whose centre is more than `thickness` behind
// a triangle is let go rather than pushed back through the wrong face, `thickness` being the shape's smallest half
// extent capped at 10 cm (a capsule's radius). A mesh can have backs to approach; a heightfield cannot (it is the
// ground: solid below, one-sided up). A part landing at 3-7.5 m/s (5-12 cm a step at 1/60) put its centre past its 4-5
// cm in one step, was let go for good, and its body tipped about its other parts and carried it down: the compounds
// page's losses. Here, against heightfield records only, `thickness` is the shape's own extent: a box's or hull's half
// diagonal (of its box), a capsule's half length plus radius. Meshes and spheres (whose radius is their extent) keep
// the rule of before.

/** polyContacts' and childPolyContacts' thickness (./wgsl-geometry-poly.ts). */
const POLY = '  let thickness = min(min(min(P.h.x, P.h.y), P.h.z), GEOMETRY_THICKNESS);\n';
const SOLID_POLY = '  let thickness = select(min(min(min(P.h.x, P.h.y), P.h.z), GEOMETRY_THICKNESS), length(P.h), geometry[h].x == HEIGHTFIELD_KIND);\n';
/** capsuleContacts' and childCapsuleContacts' thickness (./wgsl-geometry.ts), after the segment they read. */
const CAPSULE = '  let d = u * (2.0 * halfLength);\n  let thickness = min(r, GEOMETRY_THICKNESS);\n';
const SOLID_CAPSULE = '  let d = u * (2.0 * halfLength);\n  let thickness = select(min(r, GEOMETRY_THICKNESS), halfLength + r, geometry[h].x == HEIGHTFIELD_KIND);\n';

/**
 * A geometry module (makeGeometryContactsWGSL's text, after its other rewrites) with solid heightfields when `on`
 * (GpuSolverOptions.solidHeightfields and a module with heightfields), else `code` unchanged. Throws if `on` and the
 * module walks no heightfield records, or holds a box, hull or capsule routine whose thickness is not the expected line.
 */
export function solidHeightfieldsWGSL(code: string, on: boolean): string {
  if (!on) return code;
  if (!code.includes('geometry[h].x != HEIGHTFIELD_KIND')) throw new Error('solidHeightfieldsWGSL: the geometry module walks no heightfield records');
  const routines = (code.match(/^fn (child)?(poly|capsule)Contacts\(/gim) ?? []).length;
  const poly = code.split(POLY).length - 1;
  const capsule = code.split(CAPSULE).length - 1;
  if (poly + capsule !== routines) throw new Error(`solidHeightfieldsWGSL: ${routines} box, hull and capsule routines but ${poly + capsule} thickness lines found; update ./wgsl-solid-heightfields.ts`);
  return code.split(POLY).join(SOLID_POLY).split(CAPSULE).join(SOLID_CAPSULE);
}
