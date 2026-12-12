// A lightweight articulated studio mannequin. Profiles use the rig pivots, not an external mesh.
import * as THREE from 'three/webgpu';
import { type HumanoidRig, type Role, type Vec3, rotate, SKIN_FLOATS } from './smpl-retarget.ts';

type Ring = [height: number, width: number, depth: number, forward?: number];

export function mannequin(rig: HumanoidRig, coarse: boolean) {
  const positions: number[] = [], indices: number[] = [], slots: number[] = [];
  const p = rig.points;
  const scale = (p.crown[1] - p.soleL[1]) / 1.795;
  const sides = coarse ? 8 : 16;
  // Sections run from bottom to top, with radii in metres at the crowd rig's scale.
  function part(role: Role, base: Vec3, top: number, profile: Ring[]) {
    const slot = rig.roles.indexOf(role);
    for (const [j, [h, w, d, z = 0]] of profile.entries()) {
      const first = slots.length;
      for (let i = 0; i < sides; i++) {
        const a = i * Math.PI * 2 / sides;
        positions.push(base[0] + scale * w * Math.cos(a), base[1] + (top - base[1]) * h,
          base[2] + scale * (z + d * Math.sin(a)));
        slots.push(slot);
        if (j) {
          const a = first + i, b = first + (i + 1) % sides;
          indices.push(a - sides, a, b, a - sides, b, b - sides);
        }
      }
    }
  }
  const hip = p.hipL[1], neck = p.neck[1];
  part('pelvis', [0, hip, 0], neck, [[-.13,0,0],[-.08,.129,.083],[.03,.153,.094],[.2,.122,.08],[.22,0,0]]);
  part('torso', [0, hip, 0], neck, [[.09,0,0],[.12,.116,.076],[.32,.11,.074],[.66,.151,.09],
    [.82,.183,.084],[.88,.155,.07],[.95,.047,.046],[1.1,.045,.044],[1.12,0,0]]);
  part('head', p.neck, p.crown[1], [[.14,0,0,.04],[.18,.041,.057,.034],[.4,.079,.093,.012],
    [.64,.086,.098],[.83,.078,.089,-.004],[.96,.046,.056],[1,0,0]]);
  // Rounded shoulder sockets overlap the arm even when the cloth rig spreads its hands.
  for (const s of ['L','R'] as const) {
    const wrist = p[`wrist${s}`], elbow = p[`elbow${s}`], knee = p[`knee${s}`], sole = p[`sole${s}`];
    const shoulder = p[`shoulder${s}`];
    part('torso', [shoulder[0] * .81, shoulder[1] - .075 * scale, shoulder[2]], shoulder[1] + .045 * scale,
      [[0,0,0],[.24,.06,.052],[.55,.075,.066],[.83,.058,.048],[1,0,0]]);
    part(`upperArm${s}`, elbow, p[`shoulder${s}`][1],
      [[-.1,0,0],[0,.035,.036],[.59,.047,.05],[.91,.054,.056],[1.09,.042,.046],[1.17,0,0]]);
    part(`forearm${s}`, wrist, elbow[1],
      [[-.48,0,0],[-.4,.023,.037,.012],[-.18,.028,.04],[0,.024,.026],[.65,.041,.044],[1,.034,.035],[1.1,0,0]]);
    part(`thigh${s}`, knee, hip,
      [[-.09,0,0],[0,.047,.053],[.62,.071,.073],[.94,.072,.076],[1.09,0,0]]);
    part(`shin${s}`, sole, knee[1],
      [[0,0,0,.05],[.01,.044,.111,.055],[.079,.046,.115,.059],[.16,.037,.055,.014],
        [.24,.031,.035],[.66,.052,.056,-.009],[.95,.045,.047],[1.07,0,0]]);
  }
  const g = new THREE.BufferGeometry();
  g.setAttribute('position', new THREE.Float32BufferAttribute(positions, 3));
  g.setIndex(indices);
  g.computeVertexNormals();
  const skin = new Float32Array(slots.length * SKIN_FLOATS);
  slots.forEach((slot, i) => {
    const { position, rotation: [x,y,z,w] } = rig.rest[slot];
    const q: [number,number,number,number] = [-x,-y,-z,w];
    const point = new THREE.Vector3().fromBufferAttribute(g.attributes.position, i).sub(new THREE.Vector3(...position));
    const normal = new THREE.Vector3().fromBufferAttribute(g.attributes.normal, i);
    if (!normal.lengthSq()) normal.set(0,1,0);
    skin.set([...rotate(q, point.toArray()), 1], i * SKIN_FLOATS);
    skin.set([...rotate(q, normal.toArray()), slot], i * SKIN_FLOATS + 16);
  });
  return { positions: Float32Array.from(positions), index: Uint32Array.from(indices), skin };
}
