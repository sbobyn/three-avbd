// Demo-only dense skins. No new solver records, renderer, readback or render loop.
import * as THREE from 'three/webgpu';
import { abs, attribute, color, cross, float, length, mix, mx_fractal_noise_float, normalGeometry, normalize, positionWorld, sin, smoothstep, transformNormalToView, varying, vec3 } from 'three/tsl';
import { MOULDS, mould } from './jelly-mould.ts';
import { JELLY } from './jelly-pour-scene.ts';

type V3 = THREE.Node<'vec3'>;
type Scalar = THREE.Node<'float'>;

/** Pack one indexed batch per wave. The solver slots in each ParticleSet are contiguous. */
export function mouldGeometry(firsts: number[], firstPiece: number, radius: number, hero: boolean, compact = false) {
  const shapes = MOULDS.map((_, i) => mould(i, radius, hero, compact));
  const positions: number[] = [], cells: number[] = [], tints: number[] = [], creams: number[] = [], layers: number[] = [], indices: number[] = [];
  firsts.forEach((slot, k) => {
    const s = shapes[(firstPiece + k) % shapes.length];
    const base = positions.length / 3;
    const gel = new THREE.Color(s.glaze), milk = new THREE.Color(s.cream);
    for (let i = 0; i < s.coat.length; i++) {
      const p = i * 3, q = i * 4;
      positions.push(s.position[p], s.position[p+1], s.position[p+2]);
      cells.push(slot + s.binding[q], s.binding[q+1], s.binding[q+2], s.binding[q+3]);
      tints.push(gel.r, gel.g, gel.b);
      creams.push(milk.r, milk.g, milk.b);
      layers.push(s.coat[i]);
    }
    for (const i of s.index) indices.push(base + i);
  });
  const g = new THREE.BufferGeometry();
  g.setAttribute('position', new THREE.Float32BufferAttribute(positions, 3));
  g.setAttribute('jellyCell', new THREE.Float32BufferAttribute(cells, 4));
  g.setAttribute('jellyColor', new THREE.Float32BufferAttribute(tints, 3));
  g.setAttribute('jellyCream', new THREE.Float32BufferAttribute(creams, 3));
  g.setAttribute('jellyLayer', new THREE.Float32BufferAttribute(layers, 1));
  g.setIndex(indices);
  g.computeVertexNormals();
  return g;
}

export function mouldMaterial(at: (slot: Scalar) => V3, opacity: Scalar, compact = false) {
  const material = new THREE.MeshPhysicalNodeMaterial({
    roughness: .11, clearcoat: compact ? 0 : .92, clearcoatRoughness: .075, metalness: 0, ior: 1.37,
    thickness: .055, attenuationDistance: .08, transmission: compact ? 0 : .48,
  });
  const cell = attribute('jellyCell', 'vec4');
  const n = JELLY.cells + 1;
  const [a,b,c,d,e,f,g,h] = [0,1,n,n+1,n*n,n*n+1,n*n+n,n*n+n+1].map(i => at(cell.x.add(i)));
  const x = cell.y, y = cell.z, z = cell.w;
  // Local trilinear interpolation and its three partial derivatives. The
  // cofactor transports normals correctly under nonuniform squash and shear.
  const ab = mix(a,b,x), cd = mix(c,d,x), ef = mix(e,f,x), gh = mix(g,h,x);
  const back = mix(ab,cd,y), front = mix(ef,gh,y);
  const dx = mix(mix(b.sub(a), d.sub(c), y), mix(f.sub(e), h.sub(g), y), z);
  const dy = mix(cd.sub(ab), gh.sub(ef), z);
  const dz = front.sub(back);
  const normal = cross(dy,dz).mul(normalGeometry.x)
    .add(cross(dz,dx).mul(normalGeometry.y)).add(cross(dx,dy).mul(normalGeometry.z));
  material.positionNode = mix(back, front, z);
  material.normalNode = transformNormalToView(normalize(varying(normal)));
  material.clearcoatNormalNode = material.normalNode;

  const tint = attribute('jellyColor', 'vec3');
  const cream = smoothstep(.43, .57, attribute('jellyLayer', 'float'));
  material.colorNode = mix(tint, attribute('jellyCream', 'vec3'), cream) as unknown as THREE.Node<'color'>;
  material.attenuationColorNode = mix(tint, vec3(1), .23);
  material.roughnessNode = mix(float(.115), float(.31), cream);
  if (compact) {
    material.transparent = true;
    material.opacityNode = mix(opacity, float(1), cream);
  } else material.transmissionNode = mix(float(1).sub(opacity).mul(2.7).min(.76), float(0), cream);
  material.emissiveNode = tint.mul(.055) as unknown as THREE.Node<'color'>;
  return material;
}

/** Ceramic plinth and brass inlay. Its flat top is registered to the y=0 floor. */
export function trayStage() {
  const ceramic = new THREE.MeshStandardNodeMaterial({ roughness: .29 });
  const radius = length(positionWorld.xz);
  // Dark celadon glaze, subtle concentric wheel marks and a near-black lip.
  const glaze = mix(color(0x1e4447), color(0x406669), float(1).sub(smoothstep(.045, .29, radius)));
  const rings = sin(radius.mul(1200)).mul(.028).add(.97);
  ceramic.colorNode = glaze.mul(rings) as unknown as THREE.Node<'color'>;
  const plinth = new THREE.Mesh(new THREE.CylinderGeometry(.317, .289, .032, 160), ceramic);
  plinth.position.y = -.016;
  function brass(r: number, thickness: number, height: number) {
    const gold = new THREE.MeshStandardNodeMaterial({ color: 0xeab16c, roughness: .3, metalness: .72 });
    const ring = new THREE.Mesh(new THREE.TorusGeometry(r, thickness, 12, 160), gold);
    ring.rotation.x = -Math.PI / 2;
    ring.position.y = height;
    return ring;
  }
  const counter = new THREE.Mesh(new THREE.PlaneGeometry(40, 40), new THREE.MeshStandardNodeMaterial({ roughness: .62 }));
  counter.rotation.x = -Math.PI / 2;
  counter.position.y = -.032;
  // Fine mineral veins, mottling and a soft pool of light on the slate worktop.
  const p = positionWorld.mul(4);
  const grain = mx_fractal_noise_float(p.mul(2.6), 4, 2, .54);
  const vein = abs(sin(p.x.mul(2.4).add(p.z.mul(1.5)).add(grain.mul(1.1))));
  const stone = mix(color(0x16131b), color(0x52423e), grain.mul(.36).add(.48));
  const polish = mix(stone, color(0x927660), float(1).sub(smoothstep(.006, .035, vein)).mul(.24));
  const falloff = mix(float(1.25), float(.29), smoothstep(.26, .81, radius));
  counter.material.colorNode = polish.mul(falloff) as unknown as THREE.Node<'color'>;
  return [counter, plinth, brass(.297, .0013, 0), brass(.291, .00052, 0), brass(.315, .0022, -.003)];
}
