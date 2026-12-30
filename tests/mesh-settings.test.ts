import test from 'node:test';
import assert from 'node:assert/strict';
import { BoxGeometry, PlaneGeometry } from 'three';
import { defaultTuning, readPreset, savePreset, presetBytes, type Part } from '../examples/mesh-settings.ts';

function fixture(): Part[] {
  return [
    { name: 'Block', geometry: new BoxGeometry(.55, .35, .45), mode: 'box' },
    { name: 'Fabric', geometry: new PlaneGeometry(1.2, 1.2, 20, 20), mode: 'cloth' },
  ];
}

test('mesh lab preset restores tuning against fresh geometry, independent of file and part names', () => {
  const parts = fixture();
  const tuning = parts.map(p => defaultTuning(p.mode));
  tuning[0] = { mode: 'sphere', density: 4, friction: 0 };
  assert.equal(tuning[1].density, .3);
  const saved = savePreset(parts, tuning);
  const replacement = fixture();
  replacement[1].name = 'Renamed cloth';
  const loaded = readPreset(replacement, saved);
  assert.deepEqual(loaded, tuning);
  assert.equal(savePreset(replacement, loaded), saved);
  loaded[0].density = 7;
  assert.equal(tuning[0].density, 4);
  assert.doesNotMatch(saved, /Block|Fabric|position|vertices/);
});

test('mesh lab preset checks part order, normalized coordinates and topology', () => {
  const parts = fixture();
  const saved = savePreset(parts, parts.map(p => defaultTuning(p.mode)));
  assert.throws(() => readPreset(parts.slice(1), saved), /loaded asset/);
  assert.throws(() => readPreset([...parts].reverse(), saved), /Geometry differs/);
  const moved = fixture();
  moved[1].geometry.translate(0, .0001, 0);
  assert.throws(() => readPreset(moved, saved), /part 2/);
  parts[1].geometry.index!.setX(0, 1);
  assert.throws(() => readPreset(parts, saved), /part 2/);
});

test('mesh lab refuses unusable presets before applying any settings', () => {
  const parts = fixture();
  const saved = savePreset(parts, parts.map(p => defaultTuning(p.mode)));
  for (const patch of [{ mode: 'unknown' }, { density: 0 }, { density: 10001 }, { friction: -1 }, { friction: '1' }, { friction: null }]) {
    const doc = JSON.parse(saved);
    Object.assign(doc.parts[1], patch);
    assert.throws(() => readPreset(parts, JSON.stringify(doc)));
  }
  assert.throws(() => readPreset(parts, ' '.repeat(presetBytes + 1)), /too large/);
  assert.throws(() => readPreset(parts, saved.replace('mesh-lab/1', 'mesh-lab/2')), /preset/);
  assert.throws(() => savePreset(parts, [defaultTuning('hull'), defaultTuning('capsule')]), /hulls or capsules/);
  assert.throws(() => savePreset(parts, parts.map(() => defaultTuning('skip'))), /at least one/);
});
