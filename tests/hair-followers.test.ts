import test from 'node:test';
import assert from 'node:assert/strict';
import { Quaternion, Vector3 } from 'three';
import { deformHairMesh } from '../src/cook/hair-binding.ts';
import { createHairFollowers } from '../src/cook/hair-followers.ts';

function makeGroom(xs: number[]) {
  return { verts: 3, positions: Float32Array.from(xs.flatMap(x => [x, 0, 0, x, 1, 0, x, 2, 0])) };
}

function read(positions: Float32Array, map: (point: Vector3, i: number) => Vector3 = p => p) {
  const packed = new Float32Array(positions.length / 3 * 4), point = new Vector3();
  for (let i = 0; i < packed.length / 4; i++) map(point.fromArray(positions, i * 3), i).toArray(packed, i * 4);
  return { positions: packed };
}

function near(a: number, b: number) {
  assert.ok(Math.abs(a - b) < 2e-6, `${a} vs ${b}`);
}

test('followers use only consecutive guides within each explicit group', () => {
  const groom = makeGroom([0, 1, 2, 3, 4]);
  const { geometry, bindingA, bindingB, blend } = createHairFollowers(groom, [[2, 0, 4], [1, 3]], {
    followersPerPair: 2, densityVariation: 0,
  });
  const count = geometry.getAttribute('position').count;
  assert.equal(count, 36);
  assert.equal(geometry.getAttribute('normal').count, count);
  assert.equal(geometry.getAttribute('uv').count, count);
  assert.equal(geometry.index!.count, 72);
  assert.equal(blend.length, count);
  for (const [pair, [a, b]] of [[2, 0], [0, 4], [1, 3]].entries()) {
    for (let i = 0; i < 12; i++) {
      const k = pair * 12 + i, j = Math.floor((i % 6) / 2);
      assert.equal(bindingA.starts[k], a * groom.verts + Math.min(j, 1));
      assert.equal(bindingB.starts[k], b * groom.verts + Math.min(j, 1));
      assert.equal(bindingA.t[k], j === 2 ? 1 : 0);
      assert.equal(bindingB.t[k], bindingA.t[k]);
      assert.ok(blend[k] >= 0 && blend[k] <= 1);
      assert.equal(blend[k], blend[k ^ 1]);
    }
  }
  const xyz = geometry.getAttribute('position').array;
  for (const binding of [bindingA, bindingB]) {
    const actual = deformHairMesh(binding, read(groom.positions));
    xyz.forEach((x, i) => near(actual[i], x));
  }
});

test('mixed deformation follows each guide independently and can carry a common twist', () => {
  const groom = makeGroom([0, 0.2]);
  const orientations = new Float32Array(24);
  for (const particle of [0, 1, 3, 4]) orientations[particle * 4 + 3] = 1;
  const { geometry, bindingA, bindingB, blend } = createHairFollowers({ ...groom, orientations }, [[0, 1]]);
  assert.ok(bindingA.twist && bindingB.twist);
  const xyz = geometry.getAttribute('position').array;
  const moved = { ...read(groom.positions, (p, i) => p.setZ(i < 3 ? 0.1 : 0.6)), orientations };
  const a = deformHairMesh(bindingA, moved), b = deformHairMesh(bindingB, moved);
  blend.forEach((w, i) => near((1 - w) * a[3 * i + 2] + w * b[3 * i + 2], xyz[3 * i + 2] + 0.1 + 0.5 * w));

  const turn = new Quaternion().setFromAxisAngle(new Vector3(0, 1, 0), Math.PI / 2);
  const turnedFrames = orientations.slice();
  for (const particle of [0, 1, 3, 4]) turn.toArray(turnedFrames, particle * 4);
  const turned = { ...read(groom.positions, p => p.applyQuaternion(turn)), orientations: turnedFrames };
  for (const binding of [bindingA, bindingB]) {
    const actual = deformHairMesh(binding, turned);
    const expected = new Vector3();
    for (let i = 0; i < xyz.length; i += 3) {
      expected.fromArray(xyz, i).applyQuaternion(turn);
      near(actual[i], expected.x);
      near(actual[i+1], expected.y);
      near(actual[i+2], expected.z);
    }
  }
});

test('density, clumping and taper respond independently and reproduce from a seed', () => {
  const groom = makeGroom([0, 0.1, 0.2, 0.3]);
  const groups = [[0, 1, 2, 3]], options = { seed: 9, followersPerPair: 10, densityVariation: 0.8, width: 0.002 };
  const first = createHairFollowers(groom, groups, options);
  const again = createHairFollowers(groom, groups, options);
  const changed = createHairFollowers(groom, groups, { ...options, seed: 10 });
  const uniform = createHairFollowers(groom, groups, { ...options, densityVariation: 0 });
  const loose = createHairFollowers(groom, groups, { ...options, clumping: 0 });
  const untapered = createHairFollowers(groom, groups, { ...options, taper: 0, axis: [0, 1, 0] });
  const pairCounts = (starts: Uint32Array) => [0, 1, 2].map(guide =>
    starts.reduce((n, start) => n + Number(Math.floor(start / 3) === guide), 0) / 6);
  assert.deepEqual(pairCounts(uniform.bindingA.starts), [10, 10, 10]);
  assert.ok(new Set(pairCounts(first.bindingA.starts)).size > 1);
  const vertices = first.geometry.getAttribute('position');
  assert.deepEqual(vertices.array, again.geometry.getAttribute('position').array);
  assert.deepEqual(first.blend, again.blend);
  assert.notDeepEqual(first.blend, changed.blend);
  const point = new Vector3(), other = new Vector3();
  const tipWidths = new Set<number>();
  for (let i = 0; i < first.blend.length; i += 6) {
    const root = first.blend[i], tip = first.blend[i + 4];
    const nearest = root < 0.5 ? 0 : 1;
    assert.ok(Math.abs(tip - nearest) < Math.abs(root - nearest));
    near(loose.blend[i], root);
    near(loose.blend[i + 4], root);
    const width = point.fromBufferAttribute(vertices, i + 4).distanceTo(other.fromBufferAttribute(vertices, i + 5));
    assert.ok(width > 0 && width < options.width);
    tipWidths.add(Math.round(width * 1e6));
    const uncut = untapered.geometry.getAttribute('position');
    near(point.fromBufferAttribute(uncut, i + 4).distanceTo(other.fromBufferAttribute(uncut, i + 5)), options.width);
  }
  assert.ok(tipWidths.size > 1);
});

test('malformed guide groups, frames and excessive output are rejected', () => {
  const groom = makeGroom([0, 1]);
  for (const groups of [[], [[0]], [[0, 0]], [[0, 2]], [[0, 1.5]]]) {
    assert.throws(() => createHairFollowers(groom, groups), /hair follower/);
  }
  assert.throws(() => createHairFollowers(groom, [[0, 1]], { followersPerPair: 1 << 20 }), /count per pair/);
  assert.throws(() => createHairFollowers(groom, [[0, 1, 0]], { followersPerPair: 100_000, densityVariation: 0 }), /vertex count/);
  assert.throws(() => createHairFollowers(groom, [[0, 1]], { width: NaN }), /width/);
  assert.throws(() => createHairFollowers({ ...groom, orientations: new Float32Array(24) }, [[0, 1]]), /orientation/);
  groom.positions.set([0, 0, 0], 3);
  assert.throws(() => createHairFollowers(groom, [[0, 1]]), /segment length/);
});
