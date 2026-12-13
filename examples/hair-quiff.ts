// A swept quiff in horizontal sections. Keep each side of the part separate
// and cycle lengths by lock rather than applying uncorrelated tip noise.
import { Vector3 } from 'three';
import { cookHairGuides, hairStrands } from 'three-avbd/cook';
import { HEAD, PIVOT, R, scalpEdge } from './hair-scene.ts';
import { normalAt } from './hair-eval-scene.ts';

export const quiffRows = 18, quiffColumns = 48;
export const quiffCount = quiffRows * quiffColumns;
export const quiffVerts = 17;

export function quiffGroom() {
  const guides: number[][] = [], groups: number[][] = [], pairs: [number,number][] = [];
  const north = new Vector3(0,1,0);
  for (let row = 0; row < quiffRows; row++) {
    const band = (row+.5)/quiffRows;
    const part = -.18 + .13*band;
    let group: number[] = [];
    for (let col = 0; col < quiffColumns; col++) {
      // Azimuth from the face. The seam at the nape is hidden by the next layer.
      const u = (col+.5)/quiffColumns;
      const a = (2*u-1)*Math.PI + part + .014*Math.sin(17*row+col);
      const psi = Math.atan2(Math.sin(a),-Math.cos(a));
      const theta = Math.acos(1-band*(1-Math.cos(scalpEdge(psi))));
      const n = new Vector3(...normalAt(theta,psi));
      const flank = col < quiffColumns/2 ? -1 : 1;
      const front = Math.max(0,n.z);
      const crest = Math.pow(n.y,1.5) * Math.min(1,.67+front);
      const wave = Math.sin(col*1.34+.33*row);
      const sweep = new Vector3(flank*(.22+.32*front)+.11*wave,-.25-.9*(1-n.y),-1);
      sweep.addScaledVector(n,-sweep.dot(n)).normalize();
      const side = new Vector3().crossVectors(n,sweep);
      const length = .047+.072*crest+.036*front+.006*wave;
      const lift = .006+(.031+.012*front)*crest*(1+.15*wave);
      const curve: number[] = [];
      for (let j = 0; j <= 32; j++) {
        const t = j/32, angle = length*t/(R+.6*lift);
        const roll = Math.sin(Math.PI*t);
        const height = lift*Math.sin(2.72*t)**1.2 + .004*(1-Math.exp(-t*30));
        const p = n.clone().multiplyScalar(Math.cos(angle)).addScaledVector(sweep,Math.sin(angle))
          .addScaledVector(side,roll*(.055*flank+.018*wave)).normalize().multiplyScalar(R+height);
        p.addScaledVector(north,HEAD[1]-PIVOT[1]);
        curve.push(...p.toArray());
      }
      const index = guides.length;
      if (col === quiffColumns/2) { groups.push(group); group = []; }
      if (group.length) pairs.push([index-1,index]);
      if (row) {
        pairs.push([index-quiffColumns,index]);
        if (group.length) pairs.push([index-quiffColumns-1,index]);
      }
      group.push(index);
      guides.push(curve);
    }
    groups.push(group);
  }
  const asset = cookHairGuides(guides, { verts: quiffVerts, linearDensity: .00011, stretchShear: 82, bendTwist: .000085 });
  const rest = hairStrands(asset,{ position: [...PIVOT], rotation: [0,0,0,1] });
  return { rest, groups, pairs };
}
