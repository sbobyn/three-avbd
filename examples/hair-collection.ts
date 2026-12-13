import { Vector3 } from 'three';
import { R } from './hair-scene.ts';

const lengths = ['Short', 'Medium', 'Long'] as const;
export const collections = ['Men', 'Women'] as const;
export const textures = ['Straight', 'Curly'] as const;
export const salonCuts = collections.flatMap(collection => textures.flatMap(texture => lengths.map((label, length) => {
  const curly = texture === 'Curly';
  const id = [collection,label,texture].join('-').toLowerCase();
  return {
    id, label, length, collection, texture,
    camera: [-.36,1.67,.65+.12*length] as const,
    curl: curly ? .004 : .00035, frizz: curly ? .00085 : .00025, bend: .0015,
  };
})));
export type SalonCut = typeof salonCuts[number];

export function salonPath(cut: SalonCut, n: Vector3, flank: number, wave: number, band: number, section: number) {
  const mens = cut.collection === 'Men', curly = cut.texture === 'Curly';
  const level = cut.length;
  const phase = section*8+band*3;
  const crown = Math.max(0, n.y-.45)/.55;
  // Track the part around the skull towards the ear, then fall down the back.
  // The shorter temple layers stop early, particularly on the men's taper.
  const azimuth = (mens ? 1.92 : 1.59) + (mens ? 1.10 : 1.46)*section;
  const horizontal = new Vector3(flank*Math.sin(azimuth),0,Math.cos(azimuth));
  const axis = new Vector3(-horizontal.z,0,horizontal.x);
  const volume = (mens ? .013 : .018)+.012*crown+(curly ? .014 : 0);
  const end = level === 0 ? (mens ? .18+.35*crown : .38+.36*crown) :
    level === 1 ? (mens ? .78+.12*crown : 1) : 1;
  const fall = (mens ? [0,.035,.132] : [0,.073,.188])[level]*(.77+.25*section+.08*wave);
  const sweep = .14*(1-band)*flank*(mens ? -1 : 1);
  return (t: number) => {
    const u = Math.min(1, t*(1+fall/.15));
    const q = u*end;
    const direction = n.clone().lerp(horizontal,q).normalize();
    const radius = Math.sin(Math.PI*t*.82);
    const angle = phase+t*Math.PI*(curly ? 4.8 : 1.2);
    const twist = (curly ? .009 : .001)*radius;
    const height = volume*(1-Math.exp(-8*t))*(1+.12*wave)+twist*Math.cos(angle);
    const p = direction.multiplyScalar(R+height);
    p.addScaledVector(axis,twist*Math.sin(angle)+sweep*.09*Math.sin(Math.PI*u));
    p.y -= Math.max(0,t*(.15+fall)-.15);
    return p;
  };
}
