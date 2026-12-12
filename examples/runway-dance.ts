import { AnimationMixer, Quaternion, Vector3, type AnimationClip, type Bone, type Object3D } from 'three/webgpu';

export const motionPath = '/local-assets/studio-1211/rumba.glb';

// The dev-only clip contains world-space rotations relative to Mixamo's T pose.
// Convert to the mannequin's relaxed rest arms, then into each parent's frame.
export function runwayDance(source: Object3D, clip: AnimationClip) {
  const mixer = new AnimationMixer(source);
  mixer.clipAction(clip).play();
  const joint = (name:string) => {
    const j = source.getObjectByName(name);
    if (!j) throw new Error('Missing motion joint '+name);
    return j;
  };
  const hips = joint('Hips');
  const targets = new Map<string,Quaternion>();
  const tracks = [['hips','Hips'],['spine','Spine2'],['head','Head']];
  for (const side of ['Left','Right']) {
    const s = side[0];
    tracks.push(['arm'+s,side+'Arm'],['forearm'+s,side+'ForeArm'],['thigh'+s,side+'UpLeg'],['shin'+s,side+'Leg']);
  }
  const links = tracks.map(([name,key]) => {
    const q = new Quaternion();
    targets.set(name,q);
    const arm = name.includes('arm');
    const rest = new Quaternion().setFromAxisAngle(new Vector3(0,0,1),arm ? (name.endsWith('L')?1:-1)*Math.PI/2 : 0);
    return {name,src:joint(key),q,rest};
  });
  const foot = new Vector3();
  const inverse = new Quaternion();
  return (bones: readonly Bone[]) => {
    const byName = new Map(bones.map(b => [b.name,b]));
    const driven = links.map(l => {
      const bone = byName.get(l.name)!;
      let p = bone.parent;
      while (p && !targets.has(p.name)) p = p.parent;
      return {...l,bone,parent:p && targets.get(p.name)};
    });
    const start = bones.map(b => b.quaternion.clone());
    const legs = bones.filter(b=>b.name.startsWith('shin'));
    const root = bones[0].parent!;
    const origin = bones[0].position.clone();
    let time = 0;
    return (dt:number) => {
      time += dt;
      const u = Math.min(time/.65,1), blend = u*u*(3-2*u);
      mixer.setTime(Math.max(0,time-.65)%clip.duration);
      for (const l of driven) l.q.copy(l.src.quaternion).multiply(l.rest);
      for (const l of driven) {
        if (l.parent) l.bone.quaternion.copy(inverse.copy(l.parent).invert()).multiply(l.q);
        else l.bone.quaternion.copy(l.q);
      }
      bones.forEach((b,i)=>b.quaternion.slerp(start[i],1-blend));
      bones[0].position.copy(origin);
      bones[0].position.x += blend*hips.position.x;
      bones[0].position.z += blend*hips.position.z;
      root.updateMatrixWorld(true);
      // Plant the lower foot on the catwalk. The compact rig has no ankle.
      let bottom = Infinity;
      for (const leg of legs) for (const z of [-.01,.102]) {
        bottom = Math.min(bottom,foot.set(0,-.395,z).applyMatrix4(leg.matrixWorld).y-.038);
      }
      bones[0].position.y += blend*(root.position.y-bottom);
      root.updateMatrixWorld(true);
    };
  };
}
