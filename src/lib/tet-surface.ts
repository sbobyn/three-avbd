// A tet mesh's boundary (STE-3658 D5, item 1 step one of the soft-body roadmap, 2026-12-05): the faces that belong
// to exactly one tet, wound outward, for TetMesh (./mesh.ts) to draw from the particles. Any tet list: a face two
// tets share is interior and never drawn, and separate bodies in one list give separate closed surfaces. No Three.js
// here, so it is checked on the CPU (tests/tet-mesh.test.ts).

/** A tet list's boundary: its triangles in the tets' particle indices, and the same over its surface particles. */
export interface TetSurface {
  /** Boundary triangles, three particles each (the tets' indices), wound counter-clockwise seen from outside. */
  readonly triangles: Uint32Array;
  /** The particles on the boundary, ascending. */
  readonly particles: Uint32Array;
  /** The triangles again, each corner its particle's place in `particles`. */
  readonly local: Uint32Array;
}

/**
 * The boundary faces of `tets` (four particle indices a tet, each positively oriented, as World.addTets takes
 * and checks them): every face that no other tet shares, wound so that its normal points away from its tet's
 * fourth particle. A face shared by two tets is interior and left out (as is one shared by more, which a
 * conforming mesh does not have). In the order their tets come.
 */
export function tetSurface(tets: ArrayLike<number>): TetSurface {
  if (tets.length % 4) throw new RangeError(`tetSurface: four particle indices a tet, not ${tets.length}`);
  // For a positively oriented tet (a, b, c, d): (b, c, d), (a, d, c), (a, b, d), (a, c, b) face outward
  const FACES = [[1, 2, 3], [0, 3, 2], [0, 1, 3], [0, 2, 1]] as const;
  const seen = new Map<string, number>();
  const faces: number[] = [];
  for (let t = 0; t < tets.length; t += 4) {
    for (const f of FACES) {
      const tri = [tets[t + f[0]], tets[t + f[1]], tets[t + f[2]]];
      const key = [...tri].sort((x, y) => x - y).join(',');
      const at = seen.get(key);
      if (at === undefined) {
        seen.set(key, faces.length);
        faces.push(...tri);
      } else if (at >= 0) {
        // Shared: interior (marked so a third sharer stays out too)
        faces.fill(-1, at, at + 3);
        seen.set(key, -1);
      }
    }
  }
  const triangles = Uint32Array.from(faces.filter((v) => v >= 0));
  const particles = Uint32Array.from(new Set(triangles)).sort();
  const place = new Map<number, number>();
  particles.forEach((p, k) => place.set(p, k));
  const local = triangles.map((p) => place.get(p)!);
  return { triangles, particles, local };
}
