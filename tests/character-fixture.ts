import * as T from 'three';
import type { CharacterRecipe } from '../src/lib/cook.ts';

export function character() {
  const root = new T.Group();
  const g = new T.BoxGeometry(.2, .8, .2).translate(0, .4, 0);
  const n = g.attributes.position.count;
  g.setAttribute('skinIndex', new T.Uint16BufferAttribute(new Uint16Array(n * 4), 4));
  const weights = new T.Float32BufferAttribute(new Float32Array(n * 4), 4);
  for (let i = 0; i < n; i++) weights.setX(i, 1);
  g.setAttribute('skinWeight', weights);
  const skin = new T.SkinnedMesh(g);
  skin.name = 'Body';
  const bone = new T.Bone();
  bone.name = 'Chest';
  skin.add(bone);
  skin.bind(new T.Skeleton([bone]));
  const cape = new T.Mesh(new T.PlaneGeometry(.4, .5, 3, 3));
  cape.position.set(0, .5, -.25);
  cape.name = 'Cape';
  const pad = new T.Mesh(new T.BoxGeometry(.15, .15, .15));
  pad.position.set(.4, .6, 0);
  pad.name = 'Pad';
  const badge = new T.Mesh(new T.BoxGeometry(.1, .15, .05));
  badge.position.set(0, .5, .2);
  badge.name = 'Badge';
  root.add(skin, badge, cape, pad);
  const recipe: CharacterRecipe = { skin: 'Body', regions: [
    { mesh: 'Badge', kind: 'rigid', bone: 'Chest', preset: 'metal' },
    { mesh: 'Cape', kind: 'cloth', pins: [{ bone: 'Chest', vertices: [0, 1, 2, 3] }], preset: 'silk' },
    { mesh: 'Pad', kind: 'soft', pins: [{ bone: 'Chest', vertices: [0] }], preset: 'foam' },
  ] };
  return { root, skin, bone, badge, cape, pad, recipe };
}
