import { test } from 'node:test';
import assert from 'node:assert/strict';
import { AnimationClip, Bone, Group, QuaternionKeyframeTrack } from 'three/webgpu';
import { hairMotion, takeLabels } from '../examples/hair-motion.ts';
import { BustMotion } from '../examples/hair-scene.ts';

function fixture() {
  const rig = new Group();
  for (const name of ['Neck','Head']) {
    const bone = new Bone();
    bone.name = name;
    rig.add(bone);
  }
  const track = (name:string, angle:number) => new QuaternionKeyframeTrack(name+'.quaternion',
    [0, .5, 1], [0,0,0,1, 0,Math.sin(angle/2),0,Math.cos(angle/2), 0,0,0,1]);
  const clips = Object.keys(takeLabels).map(key =>
    new AnimationClip(key,1,[track('Head',.6),track('Neck',.2)]));
  return {rig,clips};
}

test('sample independent chest-relative head and neck rotations and release to neutral', () => {
  const { rig, clips } = fixture(), player = hairMotion(rig,clips);
  const pose = () => new BustMotion().advance(0);
  player.play('shake');
  const mid = pose(), neck = player.advance(.5,mid);
  assert.ok(Math.abs(neck.y-Math.sin(.1)) < 1e-6);
  assert.ok(Math.abs(mid.rotation[1]-Math.sin(.3)) < 1e-6);
  player.play('nod');
  const switched = pose();
  player.advance(0,switched);
  assert.deepEqual(switched.rotation,mid.rotation);
  const end = pose();
  player.advance(1,end);
  assert.equal(player.playing,null);
  assert.deepEqual(end.rotation,pose().rotation);
  player.dispose();
});

test('reset preserves the drag pose and incomplete local takes are refused', () => {
  const {rig,clips} = fixture(), player = hairMotion(rig,clips);
  player.play('scan');
  player.advance(.5,new BustMotion().advance(0));
  player.reset();
  const pose = new BustMotion().advance(0);
  pose.rotation = [0,0,.6,.8];
  const neck = player.advance(.1,pose);
  assert.deepEqual(pose.rotation,[0,0,.6,.8]);
  assert.ok(neck.z > 0 && neck.z < .6);
  player.dispose();
  clips[0].tracks.pop();
  assert.throws(()=>hairMotion(rig,clips),/Invalid motion/);
});

test('accent increases shake and nod only and does not amplify an interruption', () => {
  for (const key of ['shake','nod','scan','glance'] as const) {
    const {rig,clips}=fixture();
    const player=hairMotion(rig,clips,1.14);
    const pose=()=>new BustMotion().advance(0);
    player.play(key);
    const mid=pose(), turn=key==='scan'||key==='glance';
    player.advance(turn ? .5/.84 : .5,mid);
    assert.ok(Math.abs(mid.rotation[1]-Math.sin(.3*(turn ? .88 : 1.14)))<1e-6);
    player.play('nod');
    const switched=pose();
    player.advance(0,switched);
    assert.deepEqual(switched.rotation,mid.rotation);
    player.dispose();
  }
});

test('release overshoots once visibly and settles within the existing reach', () => {
  const motion=new BustMotion();
  motion.hold([.18,0,0]);
  for(let i=0;i<120;i++) motion.advance(1/120);
  motion.release();
  let min=0;
  for(let i=0;i<240;i++) min=Math.min(min,motion.advance(1/120).offset[0]);
  assert.ok(min<-.005 && min>-.02);
  assert.ok(Math.abs(motion.offset[0])<.001);
});
