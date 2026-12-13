// Layered cuts in horizontal sections. Keep each side of the part separate
// and cycle lengths by lock rather than applying uncorrelated tip noise.
import { Vector3 } from 'three';
import { cookHairGuides, hairStrands } from 'three-avbd/cook';
import { guidePath, layeredCuts, type LayeredCut } from './hair-layered.ts';
import { HEAD, PIVOT, scalpEdge } from './hair-scene.ts';
import { normalAt } from './hair-eval-scene.ts';

export const guideRows = 18, guideColumns = 48;
export const guideCount = guideRows * guideColumns;
export const guideVerts = 17;

export function layeredGroom(cut: LayeredCut = layeredCuts[0]) {
  const guides: number[][] = [], groups: number[][] = [], pairs: [number,number][] = [];
  const north = new Vector3(0,1,0);
  for (let row = 0; row < guideRows; row++) {
    // Sample in angle so the first ring covers the pole. Equal-area
    // sampling left an empty cap nearly 40 mm across with this row count.
    const band = ((row+.32)/(guideRows-.68)) ** .8;
    const part = cut.id === 'quiff' || cut.id === 'pixie' ? -.18 + .13*band : 0;
    let group: number[] = [];
    for (let col = 0; col < guideColumns; col++) {
      // Azimuth from the face. The seam at the nape is hidden by the next layer.
      const flank = col < guideColumns/2 ? -1 : 1;
      const section = Math.abs(col+.5-guideColumns/2)-.5;
      const u = section/(guideColumns/2-1);
      // Keep the two edges close without bridging the part with a ribbon.
      const jitter = .012*Math.sin(17*row+col)*Math.sin(Math.PI*u);
      const a = part + flank*(.013+(Math.PI-.026)*u) + jitter;
      const psi = Math.atan2(Math.sin(a),-Math.cos(a));
      const theta = band*scalpEdge(psi);
      const n = new Vector3(...normalAt(theta,psi));
      const path = guidePath(cut.id,n,flank,Math.sin(col*1.34+.33*row),band,u);
      const curve: number[] = [];
      for (let j = 0; j <= 32; j++) {
        const p = path(j/32);
        p.addScaledVector(north,HEAD[1]-PIVOT[1]);
        curve.push(...p.toArray());
      }
      const index = guides.length;
      if (col === guideColumns/2) { groups.push(group); group = []; }
      if (group.length) pairs.push([index-1,index]);
      if (row) {
        pairs.push([index-guideColumns,index]);
        if (group.length) pairs.push(flank < 0 ? [index-guideColumns-1,index] : [index-guideColumns,index-1]);
      }
      group.push(index);
      guides.push(curve);
    }
    groups.push(group);
  }
  const asset = cookHairGuides(guides, { verts: guideVerts, linearDensity: .00011, stretchShear: 82, bendTwist: cut.bend });
  const rest = hairStrands(asset,{ position: [...PIVOT], rotation: [0,0,0,1] });
  return { rest, groups, pairs };
}
