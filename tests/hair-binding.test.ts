import test from 'node:test';
import assert from 'node:assert/strict';
import { PlaneGeometry, Quaternion, Vector3 } from 'three';
import { bindHairMesh, deformHairMesh } from '../src/cook/hair-binding.ts';

const groom = { verts: 3, positions: Float32Array.of(0, 0, 0, 0, 1, 0, 0, 2, 0) };
function read(xyz: ArrayLike<number>) {
  const positions = new Float32Array(xyz.length / 3 * 4);
  for (let i = 0; i < xyz.length; i++) positions[4 * Math.floor(i / 3) + i % 3] = xyz[i];
  return { positions };
}
function near(actual: Float32Array, expected: number[]) {
  assert.equal(actual.length, expected.length);
  expected.forEach((x, i) => assert.ok(Math.abs(actual[i] - x) < 1e-6, `${i}: ${actual[i]} vs ${x}`));
}

test('Three card rest identity, reusable output and bending without width scaling', () => {
  const mesh = new PlaneGeometry(0.25, 2, 1, 2).translate(0, 1, 0);
  const attr = mesh.getAttribute('position'), uv = mesh.getAttribute('uv').array.slice(), index = mesh.index!.array.slice();
  const xyz = attr.array as Float32Array, original = xyz.slice();
  const binding = bindHairMesh(groom, xyz, 0.125);
  assert.equal(binding.worstDistance, 0.125);
  assert.deepEqual(deformHairMesh(binding, read(groom.positions)), original);
  const bent = read([2, 0, 0, 2, 1, 0, 4, 1, 0]);
  assert.equal(deformHairMesh(binding, bent, xyz), xyz);
  near(xyz, [4, 1.125, 0, 4, 0.875, 0, 1.875, 1, 0, 2.125, 1, 0, 1.875, 0, 0, 2.125, 0, 0]);
  assert.deepEqual(deformHairMesh(binding, read(groom.positions), xyz), original);
  assert.deepEqual(mesh.index!.array, index);
  assert.deepEqual(mesh.getAttribute('uv').array, uv);
});

test('baked interpolation and offset survive source mutation, stretch, and opposite rotations', () => {
  const positions = groom.positions.slice(), render = [0.1, 1.25, 0];
  const binding = bindHairMesh({ verts: 3, positions }, render, 0.2);
  positions.fill(0);
  render.fill(0);
  near(deformHairMesh(binding, read([0, 0, 0, 0, 1, 0, 0, 1, 2])), [0.1, 1, 0.5]);
  const reversed = deformHairMesh(binding, read([0, 0, 0, 0, 1, 0, 0, -1, 0]));
  assert.ok(Math.abs(Math.hypot(reversed[0], reversed[2]) - 0.1) < 1e-6);
  assert.equal(reversed[1], 0.5);
});

test('matching rest and live quaternion frames transfer axial twist with either sign', () => {
  const rot = (angle: number) => new Quaternion().setFromAxisAngle(new Vector3(0, 1, 0), angle).toArray();
  const orientations = Float32Array.of(...rot(0), ...rot(1), 0, 0, 0, 0);
  const binding = bindHairMesh({ ...groom, orientations }, [0.1, 1.25, 0], 0.11);
  const current = { ...read(groom.positions), orientations };
  near(deformHairMesh(binding, current), [0.1, 1.25, 0]);
  orientations.set(rot(1 + Math.PI / 2).map(x => -x), 4);
  near(deformHairMesh(binding, current), [0, 1.25, -0.1]);
  assert.throws(() => deformHairMesh(binding, read(groom.positions)), /read orientations/);
  orientations.fill(0);
  assert.throws(() => deformHairMesh(binding, current), /orientation/);
  assert.throws(() => bindHairMesh({ ...groom, orientations }, [0, 0, 0], 0), /orientation/);
});

test('separate guides, deterministic ties and authored clump selection across BVH leaves', () => {
  const positions = Float32Array.from(Array.from({ length: 10 }, (_, x) => [x, 0, 0, x, 1, 0]).flat());
  const guides = { verts: 2, positions };
  const binding = bindHairMesh(guides, [0.5, 0.5, 0, 9, 0.5, 0], 0.5);
  assert.deepEqual([...binding.starts], [0, 18]);
  assert.throws(() => bindHairMesh(guides, [0.5, 0.5, 0], 0.1), /outside binding/);
  const assigned = bindHairMesh(guides, [0.5, 0.5, 0], 0.5, [1]);
  positions[8] = positions[11] = 1;
  near(deformHairMesh(assigned, read(positions)), [0.5, 0.5, 1]);
  assert.throws(() => bindHairMesh(guides, [0, 0, 0], 0.2, [1]), /outside binding/);
});

test('invalid geometry, assignments, limits and topology are refused', () => {
  for (const verts of [0, 1, 1.5, 2, 65]) assert.throws(() => bindHairMesh({ ...groom, verts }, [0, 0, 0], 1));
  for (const p of [[], [0, 0], [0, 0, NaN], [Infinity, 0, 0]]) assert.throws(() => bindHairMesh(groom, p, 1));
  for (const d of [-1, Infinity, NaN]) assert.throws(() => bindHairMesh(groom, [0, 0, 0], d));
  for (const ids of [[], [1], [-1], [0.5]]) assert.throws(() => bindHairMesh(groom, [0, 0, 0], 1, ids));
  assert.throws(() => bindHairMesh({ ...groom, positions: new Float32Array(9) }, [0, 0, 0], 1), /segment length/);
});

test('invalid read, aliasing and damaged binding cannot silently cross guide boundaries', () => {
  const binding = bindHairMesh(groom, [0, 0.5, 0], 0), current = read(groom.positions);
  assert.throws(() => deformHairMesh(binding, groom), /read positions/);
  assert.throws(() => deformHairMesh(binding, current, new Float32Array(4)), /output shape/);
  for (const out of [binding.frames, binding.offsets, current.positions.subarray(0, 3)]) {
    assert.throws(() => deformHairMesh(binding, current, out), /alias/);
  }
  assert.throws(() => deformHairMesh(binding, read(new Float32Array(9))), /length/);
  current.positions[1] = NaN;
  assert.throws(() => deformHairMesh(binding, current));
  binding.starts[0] = 2;
  assert.throws(() => deformHairMesh(binding, read(groom.positions)), /segment binding/);
  binding.starts[0] = 0;
  binding.t[0] = NaN;
  assert.throws(() => deformHairMesh(binding, read(groom.positions)), /segment binding/);
});

test('a near bounding box cannot hide a closer segment outside the first search radius', () => {
  const positions: number[] = [];
  for (let i=0;i<16;i++) {
    // First group is inside the 4 mm cube but farther than 5 mm diagonally.
    const x = i < 8 ? .0039 : -.0045, z = i < 8 ? .0039 : 0;
    positions.push(x,0,z,x,1,z);
  }
  const binding = bindHairMesh({ verts: 2, positions: new Float32Array(positions) },[0,.5,0],.055);
  assert.equal(binding.starts[0],16);
  assert.ok(Math.abs(binding.worstDistance-.0045)<1e-8);
});
