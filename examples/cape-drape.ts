// Shared rest pattern for the runway and both crowds. +z is forward, y is up.
// Fit once in skeleton space, before the skin binding captures its local offsets.
import type { Vec3 } from 'three-avbd';
import type { StudioContact } from './studio-contact.ts';

export function capeDrape(fit: StudioContact | undefined, runway: boolean) {
  const arm = fit?.pivots.get('upperArmL');
  const half = arm ? arm[0] - .005 : runway ? .22 : .202;
  const shoulder = arm ? arm[1] + .061 : runway ? 1.49 : 1.47;
  const nape = arm ? 1.487 : 1.51;
  const back = arm ? -.112 : runway ? -.12 : -.134;

  // u runs from right shoulder (-1) to left (+1). Turn the first few rows
  // over the shoulder before dropping vertically, keeping the armholes open.
  function point(u: number, drop: number): Vec3 {
    const side = u * u;
    if (!runway) {
      const across = Math.abs(u);
      const t = Math.min(1, drop / .22);
      // Keep the original 9 by 15 intervals of 55 mm at the hem and centreline.
      const hemHalf = 9 * .055 / 2;
      const width = half + (hemHalf - half) * drop / (15 * .055);
      const y = nape + (shoulder - nape) * across * (1 - t);
      const z = back + ((arm ? -.015 : -.045) - back) * side;
      const travel = (arm ? -.18 : -.21) - z;
      return [u * width, y - drop + (.018 + .018 * side) * t, z + travel * t];
    }
    const arc = Math.min(1, drop / .165);
    const turn = arc * Math.PI / 2;
    const y = nape + (shoulder - nape) * Math.abs(u);
    const z = back + (-.015 - back) * side;
    const depth = (arm ? -.155 : -.185) + .06 * side;
    const flare = .42;
    const width = half + (flare - half) * Math.min(1, drop / 1.17);
    return [u * width, y - .115 * (1 - Math.cos(turn)) - Math.max(0, drop - .165),
      z + (depth - z) * Math.sin(turn) - (arm ? .11 : .025) * Math.min(1, drop / .32)];
  }
  return { half, point };
}
