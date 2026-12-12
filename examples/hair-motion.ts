import { AnimationMixer, LoopOnce, Quaternion, type AnimationClip, type Object3D } from 'three/webgpu';
import type { Pose } from './hair-scene.ts';

export const takeLabels = { shake:'Shake', nod:'Nod', glance:'Quick glance', scan:'Shoulder check' };
export type Take = keyof typeof takeLabels;

/** Chest-relative takes from tools/hair-motion.mjs. No root travel. Sample on
 * simulation steps so slowing the solver never skips the hair's forcing. */
export function hairMotion(rig: Object3D, clips: AnimationClip[], accent = 1) {
  const head = rig.getObjectByName('Head'), neck = rig.getObjectByName('Neck');
  if (!head || !neck) throw new Error('Missing head or neck in local motion');
  const mixer = new AnimationMixer(rig);
  const actions = new Map((Object.keys(takeLabels) as Take[]).map(key => {
    const clip = clips.find(c => c.name === key);
    if (!clip || !(clip.duration > 0) || !['Neck','Head'].every(name =>
      clip.tracks.some(t => t.name === name+'.quaternion' && t.validate()))) throw new Error('Invalid motion: '+key);
    const action = mixer.clipAction(clip).setLoop(LoopOnce,1);
    action.clampWhenFinished = true;
    return [key,action];
  }));
  const rest = new Quaternion(), skull = new Quaternion(), cervical = new Quaternion();
  const targetHead = new Quaternion(), targetNeck = new Quaternion();
  const startHead = new Quaternion(), startNeck = new Quaternion();
  const smooth = (v:number) => { const u=Math.max(0,Math.min(1,v)); return u*u*(3-2*u); };
  let playing: Take | null = null;
  function reset() {
    mixer.stopAllAction();
    playing = null;
    skull.identity();
    cervical.identity();
  }
  return {
    get playing() { return playing; },
    reset,
    play(key:Take) {
      startHead.copy(skull);
      startNeck.copy(cervical);
      mixer.stopAllAction();
      playing = key;
      actions.get(key)!.reset().play();
    },
    advance(dt:number, pose:Pose) {
      if (playing) {
        const action = actions.get(playing)!;
        // Keep the expressive timing of the capture. Give the two quick
        // turns more time to decelerate before the return to neutral.
        const turn = playing === 'glance' || playing === 'scan';
        mixer.update(dt*(turn ? .84 : 1));
        const remaining = action.getClip().duration-action.time;
        const enter = smooth(action.time/.2), exit = smooth(1-remaining/(turn ? .42 : .25));
        // Accentuate the recorded target before crossfading, so switching
        // gestures never multiplies the pose already on screen.
        targetHead.slerpQuaternions(rest,head.quaternion,turn ? 1 : accent);
        targetNeck.slerpQuaternions(rest,neck.quaternion,turn ? 1 : 1+(accent-1)*.6);
        skull.slerpQuaternions(startHead,targetHead,enter).slerp(rest,exit);
        if (turn) skull.slerp(rest,.12*enter);
        cervical.slerpQuaternions(startNeck,targetNeck,enter).slerp(rest,exit);
        if (playing === 'glance') cervical.slerp(rest,.39*enter);
        if (remaining <= 0) reset();
      }
      const lean = new Quaternion(...pose.rotation);
      pose.rotation = skull.clone().multiply(lean).toArray();
      return cervical.clone().multiply(rest.clone().slerp(lean,.5));
    },
    dispose() { reset(); mixer.uncacheRoot(rig); },
  };
}
