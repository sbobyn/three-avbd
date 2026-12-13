import * as T from 'three';
import { mergeGeometries } from 'three/addons/utils/BufferGeometryUtils.js';
import type { CharacterRecipe } from 'three-avbd/cook';

// Small, original articulated suit. One rigid influence per shell.
export function sampleRig() {
  const root = new T.Group(), bones: T.Bone[] = [], parts: T.BufferGeometry[] = [];
  function shell(name: string, radius: number, length: number, x: number, y: number, z = 0) {
    const g = new T.CapsuleGeometry(radius, length, 8, 24).translate(x, y, z);
    const n = g.attributes.position.count;
    const ids = new T.Uint16BufferAttribute(new Uint16Array(n * 4), 4);
    const weights = new T.Float32BufferAttribute(new Float32Array(n * 4), 4);
    for (let i = 0; i < n; i++) { ids.setX(i, bones.length); weights.setX(i, 1); }
    g.setAttribute('skinIndex', ids).setAttribute('skinWeight', weights);
    const b = new T.Bone();
    b.name = name;
    b.position.set(x, y, z);
    if (bones.length) { b.position.sub(bones[0].position); bones[0].add(b); }
    bones.push(b);
    parts.push(g);
  }
  shell('Chest', .21, .29, 0, 1.15);
  shell('Helmet', .164, .065, 0, 1.67);
  for (const s of [-1, 1]) {
    const side = s < 0 ? 'Left' : 'Right';
    shell(side + ' shoulder', .084, .23, s * .296, 1.26);
    shell(side + ' forearm', .071, .24, s * .304, .87);
    shell(side + ' hip', .103, .24, s * .116, .65);
    shell(side + ' shin', .088, .25, s * .117, .222);
  }
  const suit = new T.SkinnedMesh(mergeGeometries(parts));
  parts.forEach(g => g.dispose());
  suit.name = 'Suit';
  suit.add(bones[0]);
  suit.bind(new T.Skeleton(bones));
  const cape = new T.Mesh(new T.PlaneGeometry(.82, 1.07, 20, 26));
  cape.name = 'Cape';
  cape.position.set(0, .895, -.252);
  const badge = new T.Mesh(new T.BoxGeometry(.15, .085, .026));
  badge.name = 'Insignia';
  badge.position.set(0, 1.29, .222);
  const pad = new T.Mesh(new T.IcosahedronGeometry(.108, 1));
  pad.name = 'Shoulder pad';
  pad.position.set(.303, 1.455, .038);
  root.add(suit, cape, badge, pad);
  root.updateMatrixWorld(true);
  const recipe: CharacterRecipe = { skin: 'Suit', inset: .85, regions: [
    { mesh: 'Cape', kind: 'cloth', preset: 'canvas', pins: [
      { bone: 'Left shoulder', vertices: [2, 3, 4] }, { bone: 'Chest', vertices: [8, 9, 10, 11, 12] },
      { bone: 'Right shoulder', vertices: [16, 17, 18] },
    ] },
    { mesh: 'Insignia', kind: 'rigid', preset: 'metal', bone: 'Chest' },
    { mesh: 'Shoulder pad', kind: 'soft', preset: 'foam', pins: [{ bone: 'Right shoulder',
      vertices: Array.from({ length: pad.geometry.attributes.position.count }, (_, i) => i)
        .filter(i => pad.geometry.attributes.position.getY(i) < -.065) }] },
  ] };
  return { root, recipe };
}
