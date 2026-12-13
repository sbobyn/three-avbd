// Local guide paths for the gallery's layered cuts. The section layout and
// follower bindings are shared, so changing cuts does not change draw density.
import { Vector3 } from 'three';
import { salonCuts, salonPath } from './hair-collection.ts';
import { R } from './hair-scene.ts';

export const showcaseCuts = [
  { id: 'quiff', label: 'Quiff', camera: [-.33,1.68,.59], curl: .0015, frizz: .00065, bend: .001 },
  { id: 'coils', label: 'Coils', camera: [-.23,1.65,.78], curl: .0038, frizz: .0017, bend: .0012 },
  { id: 'mohawk', label: 'Mohawk', camera: [-.61,1.68,.47], curl: .0013, frizz: .001, bend: .001 },
  { id: 'pixie', label: 'Pixie', camera: [-.32,1.66,.60], curl: .0014, frizz: .0007, bend: .0013 },
  { id: 'buns', label: 'Double buns', camera: [-.16,1.67,.78], curl: .001, frizz: .0005, bend: .002 },
] as const;
export const layeredCuts = [...showcaseCuts, ...salonCuts];
export type LayeredCut = typeof layeredCuts[number];
export function selectedCut(search: string) {
  const id = new URLSearchParams(search).get('groom');
  return layeredCuts.find(cut => cut.id === id);
}

export function guidePath(cut: LayeredCut, n: Vector3, flank: number, wave: number, band: number, section: number) {
  if ('collection' in cut) return salonPath(cut,n,flank,wave,band,section);
  const id = cut.id;
  const front = Math.max(0,n.z);
  const crest = Math.pow(n.y,1.5) * Math.min(1,.67+front);
  const tangent = (v: Vector3) => v.addScaledVector(n,-v.dot(n)).normalize();
  const sweep = tangent(new Vector3(flank*(.10+.30*front)*Math.min(1,1+n.z)+.07*wave,-.25-.9*(1-n.y),-1));
  const side = new Vector3().crossVectors(n,sweep);
  if (id === 'coils') {
    // A widening helix grows from the surface normal. Neighbouring locks
    // turn together, with a slight phase drift through each section.
    const phase = 5*n.x+3*n.z+band*7;
    return (t: number) => {
      const a = phase+t*Math.PI*(4.5+.4*wave);
      const r = .009*Math.sin(t*2.3);
      return n.clone().multiplyScalar(R+t*(.047+.028*n.y+.006*wave))
        .addScaledVector(sweep,r*Math.cos(a)+.016*t*t).addScaledVector(side,r*Math.sin(a));
    };
  }
  if (id === 'mohawk') {
    const ridge = Math.exp(-((n.x/.30)**2))*(.45+.55*n.y);
    return (t: number) => {
      const p = n.clone().multiplyScalar(R+t*(.006+ridge*(.080+.009*wave)));
      p.x *= 1-.62*t*ridge;
      return p.addScaledVector(sweep,t*(.019+.031*ridge*t)).addScaledVector(side,.004*t*wave);
    };
  }
  if (id === 'buns') {
    // Draw the roots up to two high ties, then wrap around each tie with
    // a radius that swells through the middle and tucks in at the tip.
    const axis = new Vector3(.69*flank,.74,-.16).normalize();
    const across = new Vector3(axis.y,-axis.x,0).normalize();
    const around = new Vector3().crossVectors(axis,across);
    const phase = 2*Math.PI*(section+.55*band);
    const split = .18+.29*Math.acos(n.dot(axis));
    return (t: number) => {
      if (t < split) {
        const u = t/split;
        return n.clone().lerp(axis,u).normalize().multiplyScalar(R+.012*u+.005*Math.sin(Math.PI*u));
      }
      const u = (t-split)/(1-split), angle = phase+flank*5.8*u;
      const r = (.038+.004*wave)*Math.sin(Math.PI*u);
      return axis.clone().multiplyScalar(R+.012+.064*u)
        .addScaledVector(across,r*Math.cos(angle)).addScaledVector(around,r*Math.sin(angle));
    };
  }
  const pixie = id === 'pixie';
  const length = pixie ? .031+.046*crest+.016*front+.005*wave : .047+.072*crest+.036*front+.006*wave;
  const lift = pixie ? .004+.015*crest : .006+(.031+.012*front)*crest*(1+.15*wave);
  if (pixie) {
    // Rotate the swept tangent towards the right above the temples.
    // Projecting a fixed direction gives a singularity on the rear scalp.
    sweep.applyAxisAngle(n,-.62*n.y**4).normalize();
    side.crossVectors(n,sweep);
  }
  return (t: number) => {
    const angle = length*t/(R+.6*lift);
    const roll = Math.sin(Math.PI*t);
    const height = lift*Math.sin(2.72*t)**1.2 + .004*(1-Math.exp(-t*30));
    return n.clone().multiplyScalar(Math.cos(angle)).addScaledVector(sweep,Math.sin(angle))
      .addScaledVector(side,roll*(.055*flank+.018*wave)).normalize().multiplyScalar(R+height);
  };
}
