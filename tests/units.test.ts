// World units (STE-4434; src/avbd3d/gpu/units.ts, wgsl-units.ts): the option completed and checked, and the shaders' variant.
import assert from 'node:assert/strict';
import { readdirSync, readFileSync } from 'node:fs';
import test from 'node:test';
import { MAX_ITERATION_MOVE, REUSE_LIN_TOL } from '../src/avbd3d/gpu/layout.ts';
import { checkUnits, unitScale, unitsWGSL } from '../src/avbd3d/gpu/units.ts';
import { CONSTANTS, FRAGMENTS, markUnitsWGSL, RESPELLED, scaleMarksWGSL, UNITS } from '../src/avbd3d/gpu/wgsl-units.ts';
import { IMPACT_SPEED } from '../src/avbd3d/ref/restitution.ts';

const G = 9.81;

test('units: mass and time follow from length and gravity', () => {
  assert.equal(checkUnits(undefined, G, 'w'), null);
  assert.deepEqual({ ...checkUnits({}, G, 'w') }, { length: 1, mass: 1, time: 1 });
  assert.deepEqual({ ...checkUnits({ length: 4 }, G, 'w') }, { length: 4, mass: 64, time: 2 });
  // The same scene written in centimetres: gravity is 981, so a second stays a second
  assert.deepEqual({ ...checkUnits({ length: 100 }, 100 * G, 'w') }, { length: 100, mass: 1e6, time: 1 });
  assert.deepEqual({ ...checkUnits({ length: 4, mass: 3, time: 5 }, G, 'w') }, { length: 4, mass: 3, time: 5 });
  assert.equal(checkUnits({ length: 4 }, 0, 'w')!.time, 1);
});

test('units: what is refused', () => {
  for (const bad of [0, -1, NaN, Infinity, '1' as unknown as number]) for (const key of ['length', 'mass', 'time']) assert.throws(() => checkUnits({ [key]: bad }, G, 'World.create'), new RegExp(`World\\.create: units\\.${key}`));
  assert.throws(() => checkUnits(null as unknown as object, G, 'w'), /units must be an object/);
  for (const size of [1e-9, 1e9]) assert.throws(() => checkUnits({ length: size }, G, 'w'), /32-bit floats/);
  for (const size of [1e-3, 1e-2, 1, 1e2, 1e3]) assert.ok(checkUnits({ length: size }, G, 'w'));
});

test('units: a module is the text it was without them, and has its numbers scaled with them', () => {
  const u = checkUnits({ length: 2, mass: 3, time: 4 }, G, 'w')!;
  assert.equal(unitScale(u, 1, 1, -2), 6 / 16);
  const code = 'const PENALTY_MIN = 1.0;\nconst MAX_LINKS = 8.0;\n  if (I >= BIG) { return PENALTY_MIN; }\n  let edgeWins = 0.95 * edge.sep > face.sep + 0.01;\n  if (dist > 1e-9) { x = 0.01; }\n';
  assert.equal(unitsWGSL(code, null), code);
  assert.equal(unitsWGSL(code, undefined), code);
  assert.equal(
    unitsWGSL(code, u),
    `const PENALTY_MIN = 0.1875;\nconst MAX_LINKS = 8.0;\n  if (I >= BIG) { return (PENALTY_MIN * 0.25); }\n  let edgeWins = 0.95 * edge.sep > face.sep + ${Math.fround(0.02)};\n  if (dist > ${Math.fround(2e-9)}) { x = 0.01; }\n`,
  );
  // Units of 1 change no number
  assert.equal(scaleMarksWGSL('0.5/*m*/ + k.pen/*1/Nm*/', () => 1), '0.5 + (k.pen * 1.0)');
});

test('units: every entry of the variant still finds the text it names, once', () => {
  const numbers: Record<string, string> = { 'REUSE_LIN_TOL': String(REUSE_LIN_TOL), 'IMPACT_SPEED': String(IMPACT_SPEED), 'MAX_ITERATION_MOVE.toFixed(1)': MAX_ITERATION_MOVE.toFixed(1), 'SEGMENT_EPS': '1e-12' };
  let text = '';
  for (const dir of ['src/avbd3d/gpu', 'src/hair', 'src/lib']) {
    for (const file of readdirSync(dir).filter((f) => f.endsWith('.ts') && f !== 'wgsl-units.ts')) text += readFileSync(`${dir}/${file}`, 'utf8');
  }
  text = text.replace(/\$\{([^{}]*)\}/g, (whole, name: string) => numbers[name] ?? whole);
  const plain = (marked: string) => marked.replace(/\/\*[^\s*]+\*\//g, '');
  // What ./wgsl-joint-tuning.ts puts into the hinge's lines is found only in the module it makes of them
  text = text + text.replaceAll('PENALTY_MIN), floor), PENALTY_MAX)', 'PENALTY_MIN), max(floor, hingeLimitMassFloor(a, b))), PENALTY_MAX)');
  for (const name of Object.keys(CONSTANTS)) assert.match(text, new RegExp(`const ${name} = `), name);
  for (const f of FRAGMENTS) assert.ok(text.includes(plain(f)), `no shader holds ${plain(f)}`);
  for (const [was] of RESPELLED) assert.ok(text.includes(was), `no shader holds ${was}`);
  // Each fragment has a mark of a known unit, and none is found inside another: no number is marked twice
  for (const f of FRAGMENTS) {
    for (const [, unit] of f.matchAll(/\/\*([^\s*]+)\*\//g)) assert.ok(unit in UNITS, `${f}: ${unit}`);
    assert.notEqual(plain(f), f);
    assert.equal(markUnitsWGSL(plain(f)), f);
  }
  assert.doesNotMatch(markUnitsWGSL(text), /\*\/\/\*(?:m|N|1|kg)/);
});
