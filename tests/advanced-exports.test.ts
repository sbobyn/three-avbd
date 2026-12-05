// three-avbd/advanced: what readbacks of the raw buffers and hull bodies need is exported
// (three-destruction reads contacts and counters itself and builds hull bodies through it).
import assert from 'node:assert/strict';
import { test } from 'node:test';
import * as advanced from '../src/lib/advanced.ts';

test('advanced exports the contact and counter layout and hull shapes', () => {
  // Record layouts: field offsets inside their stride, 4-word aligned (vec4 fields)
  for (const k of [advanced.K_RA, advanced.K_RB, advanced.K_PEN, advanced.K_LAM]) assert.ok(k % 4 === 0 && k + 4 <= advanced.CONTACT_WORDS);
  assert.equal(new Set([advanced.K_RA, advanced.K_RB, advanced.K_PEN, advanced.K_LAM]).size, 4);
  for (const m of [advanced.M_IDS, advanced.M_GEO]) assert.ok(m % 4 === 0 && m + 4 <= advanced.MANIFOLD_WORDS);
  assert.equal(advanced.STICK_BIT >>> 0, 0x80000000);
  // Counters are distinct words within the counter block
  const counters = [advanced.C_PAIRS, advanced.C_CONTACTS, advanced.C_PREV_CONTACTS, advanced.C_OVERFLOW, advanced.C_CLASHES, advanced.C_NUM_COLORS, advanced.C_MANIFOLDS, advanced.C_PREV_MANIFOLDS];
  assert.equal(new Set(counters).size, counters.length);
  for (const c of counters) assert.ok(c >= 0 && c < advanced.COUNTER_WORDS);
  // A unit cube's hull, from points and from triangles
  const cube = [0, 0, 0, 1, 0, 0, 0, 1, 0, 1, 1, 0, 0, 0, 1, 1, 0, 1, 0, 1, 1, 1, 1, 1];
  const h = advanced.convexHull(cube);
  assert.ok(h);
  assert.ok(Math.abs(h.volume - 1) < 1e-9);
  // The same cube from its 12 triangles (outward winding)
  const quads = [[0, 2, 3, 1], [4, 5, 7, 6], [0, 1, 5, 4], [2, 6, 7, 3], [0, 4, 6, 2], [1, 3, 7, 5]];
  const t = advanced.hullFromTriangles(cube, quads.flatMap(([a, b, c, d]) => [a, b, c, a, c, d]));
  assert.ok(t);
  assert.ok(Math.abs(t.volume - 1) < 1e-9);
  // A hull body of density 2 weighs twice the volume
  const body = advanced.hull(new advanced.Solver(), h, 2, 0.5, [0, 0, 5]);
  assert.ok(Math.abs(body.mass - 2) < 1e-9);
  assert.equal(advanced.NO_COLOR, 255);
  // A sail is a marked box, tagged SHAPE_SAIL in the body record (STE-3750)
  const box = new advanced.Rigid(new advanced.Solver(), [1, 1, 0.05], 1, 0.5, [0, 0, 5]);
  assert.equal(advanced.sail(box), box);
  assert.equal(advanced.SHAPE_SAIL, 2);
});

test('advanced exports the joint record layout (40 floats since 0.3) and decodes a joint read back', () => {
  // Field offsets inside the record, 4-word aligned (vec4 fields), the rest quaternions last
  const fields = [advanced.J_PEN_LIN, advanced.J_PEN_ANG, advanced.J_LAM_LIN, advanced.J_LAM_ANG, advanced.J_RA, advanced.J_RB, advanced.J_REST, advanced.J_REST_START];
  for (const f of fields) assert.ok(f % 4 === 0 && f + 4 <= advanced.JOINT_FLOATS, `field at ${f}`);
  assert.equal(new Set(fields).size, fields.length);
  assert.equal(advanced.J_REST + 4, advanced.J_REST_START);
  assert.equal(advanced.J_REST_START + 4, advanced.JOINT_FLOATS);
  assert.equal(advanced.JOINT_FLOATS, 40);
  // The yield threshold is a word of its own, the last of C0's angular vec4: inside no field above
  assert.ok(advanced.J_YIELD < advanced.JOINT_FLOATS && advanced.J_YIELD % 4 === 3);
  assert.ok(!fields.some((f) => advanced.J_YIELD >= f && advanced.J_YIELD < f + 4), 'J_YIELD is in no listed field');
  // ...and the bend limit the spare word after B's anchor
  assert.equal(advanced.J_BREAK_BEND, advanced.J_RB + 3);
  const raw = new Float32Array(advanced.JOINT_FLOATS);
  raw.set([0, 0, 0, 1], advanced.J_REST);
  raw.set([0, 0, 0, 1], advanced.J_REST_START);
  raw[advanced.J_PEN_LIN + 3] = 3e38;
  assert.deepEqual(advanced.decodeJoint(raw, 0), { linear: 0, angular: 0, broken: false, rest: [0, 0, 0, 1], bend: 0 });
});

test('standard contact metadata declares the sensor flag without changing feature or stick bits', () => {
  assert.equal(advanced.STANDARD_CONTACT_METADATA_VERSION, 1);
  assert.equal(advanced.STANDARD_CONTACT_FEATURE_MASK, 0x03ffffff);
  assert.equal(advanced.STANDARD_SENSOR_BIT, 0x04000000);
  const key = (3 << 24) | advanced.STANDARD_SENSOR_BIT | advanced.STICK_BIT;
  assert.equal(key & advanced.STANDARD_CONTACT_FEATURE_MASK, 3 << 24);
  assert.equal(key & advanced.STANDARD_SENSOR_BIT, advanced.STANDARD_SENSOR_BIT);
  assert.equal(advanced.STANDARD_CONTACT_FEATURE_MASK & advanced.STANDARD_SENSOR_BIT, 0);
});

// Opt-in extension is explicit: legacy rows retain zero and both record strides stay intact.
test('advanced names world-anchor info metadata without changing record strides', () => {
  assert.equal(advanced.WORLD_ANCHOR_METADATA_VERSION, 1);
  assert.equal(advanced.WORLD_ANCHOR_LEGACY, 0);
  assert.equal(advanced.WORLD_ANCHOR_INERTIAL_HARD, 1);
  assert.equal(advanced.JOINT_FLOATS, 40);
  assert.equal(advanced.BODY_FLOATS, 40);
});

test('advanced exports the particle tag and the reference Particle', () => {
  assert.equal(advanced.SHAPE_PARTICLE, -1);
  assert.equal(new advanced.Particle(new advanced.Solver(), 1, 0.1, [0, 0, 1]).particle, true);
});

test('advanced exports the joint-table types and the distance element\'s fields inside the joint record', () => {
  assert.deepEqual([advanced.T_JOINT, advanced.T_SPRING, advanced.T_DISTANCE], [1, 2, 3]);
  // Single words in the joint record's vec4 fields: penalty and stiffness in penLin, λ in lamLin,
  // C(x-) in c0Lin, the rest length beside anchor A
  assert.deepEqual([advanced.J_DIST_PENALTY, advanced.J_DIST_STIFFNESS], [advanced.J_PEN_LIN, advanced.J_PEN_LIN + 3]);
  assert.equal(advanced.J_DIST_LAMBDA, advanced.J_LAM_LIN);
  assert.equal(advanced.J_DIST_REST, advanced.J_RA + 3);
  const words = [advanced.J_DIST_PENALTY, advanced.J_DIST_STIFFNESS, advanced.J_DIST_LAMBDA, advanced.J_DIST_C0, advanced.J_DIST_REST];
  assert.equal(new Set(words).size, words.length);
  for (const w of words) assert.ok(w >= 0 && w < advanced.JOINT_FLOATS);
  const D = advanced.DISTANCE_RECORD;
  assert.equal(D.words, advanced.JOINT_FLOATS);
  assert.deepEqual([D.fields.penalty.offset, D.fields.stiffness.offset, D.fields.lambda.offset, D.fields.c0.offset, D.fields.rest.offset], words);
  assert.deepEqual([D.fields.rA.offset, D.fields.rB.offset], [advanced.J_RA, advanced.J_RB]);
  // A distance record read back decodes as a joint: its force is |λ|, broken when switched off
  const raw = new Float32Array(advanced.JOINT_FLOATS);
  raw[advanced.J_DIST_LAMBDA] = -12;
  raw[advanced.J_DIST_STIFFNESS] = 3e38;
  const state = advanced.decodeJoint(raw, 0);
  assert.deepEqual([state.linear, state.broken], [12, false]);
});

test('advanced exports the buffer descriptor beside the existing layout names, which it agrees with', () => {
  assert.equal(advanced.BUFFER_DESCRIPTOR_VERSION, 2);
  const D = advanced.SOLVER_BUFFERS_3D;
  assert.deepEqual(Object.values(D).filter((r) => r.stability === 'stable').map((r) => r.name).sort(), ['bodies', 'contacts', 'counters', 'filters', 'hulls', 'jointInfo', 'joints', 'manifolds', 'targets']);
  assert.deepEqual(advanced.bufferLabels(D.contacts), ['contacts 3d 0', 'contacts 3d 1']);
  // The records restate the exported offsets
  assert.equal(advanced.BODY_RECORD.words, advanced.BODY_FLOATS);
  assert.deepEqual([advanced.BODY_RECORD.fields.pos.offset, advanced.BODY_RECORD.fields.rot.offset, advanced.BODY_RECORD.fields.size.offset], [advanced.B_POS, advanced.B_ROT, advanced.B_SIZE]);
  assert.equal(advanced.JOINT_RECORD.words, advanced.JOINT_FLOATS);
  assert.equal(advanced.JOINT_RECORD.fields.rest.offset, advanced.J_REST);
  assert.equal(advanced.CONTACT_RECORD.words, advanced.CONTACT_WORDS);
  assert.deepEqual([advanced.CONTACT_RECORD.fields.rA.offset, advanced.CONTACT_RECORD.fields.key.offset, advanced.CONTACT_RECORD.fields.lam.offset], [advanced.K_RA, advanced.K_RA + 3, advanced.K_LAM]);
  assert.equal(advanced.MANIFOLD_RECORD.words, advanced.MANIFOLD_WORDS);
  assert.equal(advanced.MANIFOLD_RECORD.fields.ids.offset, advanced.M_IDS);
  assert.equal(advanced.COUNTER_RECORD.words, advanced.COUNTER_WORDS);
  assert.deepEqual([advanced.COUNTER_RECORD.fields.manifolds.offset, advanced.COUNTER_RECORD.fields.tailBodies.offset], [advanced.C_MANIFOLDS, advanced.C_TAIL_BODIES]);
});

test('the Params flag bits and contact key bits in use are listed, disjoint, and take bits 0-7 of the flags', () => {
  const flags = advanced.PARAMS_FLAG_BITS_3D.bits.map((b) => b.mask);
  assert.deepEqual(flags.slice().sort((a, b) => a - b), [1, 2, 4, 8, 16, 32, 64, 128]);
  assert.equal(advanced.PARAMS_FLAG_BITS_3D.word, 6);
  const key = advanced.CONTACT_KEY_BITS_3D.map((b) => b.mask >>> 0);
  key.forEach((m, i) => key.slice(i + 1).forEach((n) => assert.equal((m & n) >>> 0, 0)));
  assert.equal(key.reduce((a, m) => (a | m) >>> 0, 0), (advanced.STANDARD_CONTACT_FEATURE_MASK | advanced.STANDARD_SENSOR_BIT | 0x20000000 | advanced.STICK_BIT) >>> 0);
});
