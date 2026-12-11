// STE-3288 (2026-12-10): BodyOptions.minContactImpulse. A light tap (a 1 kg box set down from 2 cm: about 0.6 N·s, and
// a step of gravity, 0.16 N·s) is held back under a 2 N·s threshold, with its end; a hard drop (1.25 m: 5 N·s) is
// reported. A control box with the default threshold shows the tap does begin.

import assert from 'node:assert/strict';
import { type Body, type ContactEvent, World } from '../src/lib/index.ts';
import { gpuTest } from './device.ts';

function steps(world: World, n: number): void {
  for (let i = 0; i < n; i++) world.step();
}

gpuTest('three-avbd: minContactImpulse holds back a light tap (and its end) and reports a hard drop', async (device) => {
  const world = await World.create({ device, maxBodies: 16 });
  const ground = world.addBox({ size: [40, 1, 40], position: [0, -0.5, 0], fixed: true })!;
  const tap = world.addBox({ size: [1, 1, 1], position: [-3, 0.52, 0], reportContacts: true, minContactImpulse: 2 })!;
  const drop = world.addBox({ size: [1, 1, 1], position: [3, 1.75, 0], reportContacts: true, minContactImpulse: 2 })!;
  const control = world.addBox({ size: [1, 1, 1], position: [0, 0.52, 3], reportContacts: true })!;
  assert.strictEqual(tap.minContactImpulse, 2);
  assert.strictEqual(control.minContactImpulse, 0, 'default 0');
  const events: ContactEvent[] = [];
  world.onContact((e) => events.push(e));
  steps(world, 120);
  await world.read();
  const of = (b: Body) => events.filter((e) => e.a === b || e.b === b);
  assert.strictEqual(of(tap).length, 0, `the tap is held back: ${of(tap).map((e) => `${e.type} ${e.impulse}`)}`);
  const [hit] = of(drop);
  assert.ok(of(drop).length === 1 && hit.type === 'begin' && (hit.a === ground || hit.b === ground), `the drop begins once: ${of(drop).map((e) => e.type)}`);
  assert.ok(hit.impulse > 4 && hit.impulse < 6.5, `how hard: ${hit.impulse} N·s (m v = 5)`);
  const [touch] = of(control);
  assert.ok(of(control).length === 1 && touch.type === 'begin', 'the control tap begins');
  assert.ok(touch.impulse > 0 && touch.impulse < 2, `the tap is under the threshold: ${touch.impulse} N·s`);
  // Lifted off: the drop and the control end; the tap's end is held back with its begin
  events.length = 0;
  for (const b of [tap, drop, control]) b.set({ position: [b.position[0], 3, b.position[2]], velocity: [0, 0, 0] });
  steps(world, 5);
  await world.read();
  assert.deepStrictEqual([tap, drop, control].map((b) => of(b).map((e) => e.type)), [[], ['end'], ['end']], 'ends: the reported pairs only');
  // Lowered at run time: the tap's next landing (a 2.5 m fall) is heard
  events.length = 0;
  tap.minContactImpulse = 0;
  steps(world, 120);
  await world.read();
  assert.deepStrictEqual(of(tap).map((e) => e.type), ['begin'], 'reported once the threshold is lowered');
  assert.throws(() => { tap.minContactImpulse = -1; }, RangeError);
  assert.strictEqual(tap.minContactImpulse, 0, 'unchanged by a refused value');
  assert.strictEqual(world.droppedContactEvents, 0);
  world.destroy();
});
