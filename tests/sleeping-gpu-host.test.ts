// GPU sleeping (S3, STE-3332), host side, on a recording fake device (no GPU).
//
// Without `sleep` a solver or World must make, write, compile, bind and dispatch exactly what it
// did before S3: each scenario's whole log is fingerprinted, and the fingerprints were recorded on
// origin/main 6613509 before any S3 source change (tests/helpers/sleep-scenarios.ts). With `sleep`,
// what is added is the sleep stage's own (buffers, modules, layouts, pipelines, bind groups, writes
// and dispatches) and nothing of the default changes; its layouts stay within 8 storage buffers.

import assert from 'node:assert/strict';
import { createHash } from 'node:crypto';
import { test } from 'node:test';
import { GpuSolver3D } from '../src/avbd3d/gpu/solver.ts';
import { makeSleepDirectWGSL, makeSleepEndWGSL } from '../src/avbd3d/gpu/sleeping.ts';
import { defaultSleep } from '../src/avbd3d/ref/sleep.ts';
import { fakeDevice } from './helpers/fake-gpu-log.ts';
import { jointScene, rigidScene, rigidWorld, solverScenarios } from './helpers/sleep-scenarios.ts';
import { INDIRECT } from './helpers/dispatch.ts';

const sha = (log: string[]): string => createHash('sha256').update(log.join('\n')).digest('hex');

// Recorded on origin/main 6613509 (before any S3 change): [sha256 of the log joined by newlines, lines].
// `joints` re-recorded on origin/main 4815b92 (these helpers copied onto a clean checkout of it): its
// hinge-limit fix (STE-3697) changed the hinge module; on 6613509 it was 3d9b90e6…ad86, 1246 lines.
const PINNED: Record<string, [string, number]> = {
  rigid: ['5b131396504a32aa5f3ce8875e15750ca083cc4957e8bed6f34d7eba0b48d5e9', 1386], // until 2026-12-30 (STE-3003, scan pipelines once per device): 355dce059b53740eb03c66985040ffee8e0abd2e5bedc5335317523593da465f, 1406 // until 2026-12-08 (STE-3768, pending colour search): 5f6fc26a7b786151cae6dce9b14c69a3eba1c504a9d7a291f8c2c5e24819fa40 // until 2026-12-06 (STE-3768, adjacency sort): 9a505c13a0ab64eb161bcb33b56672ec1f662796772b23dc70211a12253d693c
  particles: ['bb077d558f9ae326770c1382b97d98218731b3901e5e063c4efc6d6b5e78d8de', 1295], // until 2026-12-30 (STE-3003, scan pipelines once per device): 4fe46b0eeda58aa97b71041741cd1a0bdfaa36e52e721d8917a17a3fd2ca2466, 1307 // until 2026-12-08 (STE-3768, pending colour search): 014caf02c797d3ca95caa3f414a469a64023127ab930c8bc5ce9833b5724f6d5 // until 2026-12-06 (STE-3768, adjacency sort): 31a234b8b6b00e05a4bfeefc3f32dce8fc6b46cd8f6a185f8f979e189b65b020
  joints: ['ffc4d696d21dadfea45ccdfd24c04d85dbb6c48a0ad40c6fa9563bfb6c2e136b', 1234], // until 2026-12-30 (STE-3003, scan pipelines once per device): 5aaeb3c7dc568c1ea7837608e602896a76b57fff1dc5612927e438fa6743853e, 1246 // until 2026-12-08 (STE-3768, pending colour search): 64876d72d42cc65fad85fa436e7b8dee94caf38630fc6612a4cd2945080dc34f // until 2026-12-06 (STE-3768, adjacency sort): a95dbdf61107567c78805d06526fcdbce11e88fdd8617f0ea562a199e7cf2339
  world: ['844e49573d2642ebe5061645271517bec9e58ce2d02c9c19be76f5afa6774aa7', 2754], // until 2026-12-30 (STE-3003, scan pipelines once per device): 2547fe26f0ac3d2adf9ec4a2aa35bd48840b9ca585feb175e0f5e07fb4255c6d, 2770 // until 2026-12-08 (STE-3773, moving support default): ff0b64a93922ac479607e80551e95d42890a234eff7ad18eb8dacb16e7b31ae2, 2766 // until 2026-12-08 (STE-3768, pending colour search): 99f4cc915498191c4da417e7f58ac189dacb74cff81eda48b60685239a4aad60 // until 2026-12-06 (STE-3768, adjacency sort): ebcbc381c4824a4555e143e0601511dd96db3422af4d7fa99744252eafb43304
};

// 2026-12-04, lead-authorised: update guard and hull vertex contacts on by default, STE-3702. PINNED is now
// the opt-outs' (OPT_OUT, asserted below to reproduce it exactly); DEFAULT is the default solver's and World's, whose
// solve and particle modules hold the guard's lines.
const OPT_OUT = { stability: { updateGuard: false }, hullVertexContacts: false };
const DEFAULT: Record<string, [string, number]> = {
  rigid: ['4a9ee914ca9b615f677fee74ee6de458572428cd697f2402a0227163c40f774f', 1386], // until 2026-12-30 (STE-3003, scan pipelines once per device): e531c505ea10c0e8b3a557aa2c8ec0d0cd79a37a1790ac468efa2ed1390ba0c8, 1406 // until 2026-12-08 (STE-3768, pending colour search): d940aba935d658a1d9ace1ac2de23737db424183a83f30fa7ab979e5de328040 // until 2026-12-06 (STE-3768, adjacency sort): 6291f680a626dbad9555f4cf9d052f33b150fc1ea5a489b87cd9dfb99151e565
  particles: ['fd7dccf0d079bfc187f332503961135f3bc361cc4cbd213838fc38c4df066196', 1295], // until 2026-12-30 (STE-3003, scan pipelines once per device): c42ee848f4f9048063f63503f5fadf51d0d9e1f6a576804fd355c706532298a7, 1307 // until 2026-12-08 (STE-3768, pending colour search): c1e19502f4517a7d9730ceb2f6fc14df4a8ce17d2b9b23762da4afa2f06f33af // until 2026-12-06 (STE-3768, adjacency sort): 53d97e0a82decc33e3a0c36e7a9146f613f0997702f00452ccbde761957473cc
  joints: ['52f1920cc5a854cc3a967b32bf4e0016ef02bd716b08ce7dd2e2dbfedae52f58', 1234], // until 2026-12-30 (STE-3003, scan pipelines once per device): 2e7904ff236d1fd479d81ac3720de4808117b95299b100221484b6dc2568e2d6, 1246 // until 2026-12-08 (STE-3768, pending colour search): b5c7c0a9136e1a0a26f3d71765deff267af628a7feb4bba4a91bc7078b216756 // until 2026-12-06 (STE-3768, adjacency sort): 429db2f93923e1a02fd070abf69159a925bc0c10da269d216853541f34b3994f
  world: ['9261b5e392b099d2fd13824c801823b5b2e6d52c72ec0e856d92c24978d2b2ae', 2754], // until 2026-12-30 (STE-3003, scan pipelines once per device): 7d89829f417ad0b1b61e39c29b573d82787386facb83f8a82bb6d4c7a4530076, 2770 // until 2026-12-08 (STE-3773, moving support default): 9b72f7f7beea7dc2cc145c6073300fb70c1019782f14ff7397cec260ec69fd0f, 2766 // until 2026-12-08 (STE-3768, pending colour search): 33f9a722b3d37c5b0de60e74c2e69c0aeb3b8c5cf2beeaef9e31ca04c06e3b54 // until 2026-12-06 (STE-3768, adjacency sort): 2ec458277b5e3d65052dd9d157c3bc0fbffa580fc57c5ca2df79da44a8ca3efa
};

// 2026-12-04, lead-authorised: overflow guard 'rewind' by default (adaptive storage without sleep), STE-3729.
// PINNED.world and DEFAULT.world are now its opt-out's (HOLD, asserted below to reproduce them exactly); REWIND_WORLD
// is the default World's, whose guard also rewinds colours and contacts. A solver has no guard unless asked (its pins
// are unchanged), and a World with sleep keeps 'hold': the two composition cases below compare it with the World
// without sleep under HOLD (they compared it with the default World before).
const HOLD = { contactOverflowGuard: 'hold' } as const;
const REWIND_WORLD: [string, number] = ['9ab853c2bab86ace76ebab98cc5f5629c4e5f0a5b95162fae8d7cb8230f5a558', 2783]; // until 2026-12-30 (STE-3003, scan pipelines once per device): f3bcb88b07516a889119e6147ec99f5bcba090406c27a83c783495d4d3ce7151, 2799 // until 2026-12-08 (STE-3773, moving support default): 0509c1381770228b8f1fc5088ec651c784965d7113dc42993563469b36342a86, 2795 // until 2026-12-08 (STE-3768, pending colour search): 33ef9c2f56019fc8376309788606c778067f2e91cf51406fbfb3b022d9958a39 // until 2026-12-06 (STE-3768, adjacency sort): cb96e8789cde7ff22df1966544a84c9a043e7635633805f25157b784f7e5b1df

// 2026-12-04, lead-authorised: 'rewind' the sleep World's default too, STE-3729. The two composition cases below run
// as before under HOLD (each compares the sleep World with the World without sleep, both holding), and again with each
// World's default, both rewinding; asking for 'rewind' reproduces the default sleep World exactly.
const GUARDS = [['hold', HOLD], ['default (rewind)', {}]] as const;

test('without sleep, a solver makes, writes, compiles, binds and dispatches exactly what main did', () => {
  for (const [name, run] of Object.entries(solverScenarios)) {
    for (const extra of [{}, { sleep: undefined }]) {
      const log = run({ ...extra, ...OPT_OUT });
      assert.deepEqual([sha(log), log.length], PINNED[name], `${name} with ${JSON.stringify(extra)}`);
      const plain = run(extra);
      assert.deepEqual([sha(plain), plain.length], DEFAULT[name], `${name} with ${JSON.stringify(extra)}, default`);
    }
  }
});

test('without sleep, a World makes, writes, compiles, binds and dispatches exactly what main did', async () => {
  const log = await rigidWorld({ ...OPT_OUT, ...HOLD, ...INDIRECT });
  assert.deepEqual([sha(log), log.length], PINNED.world);
  const held = await rigidWorld({ ...HOLD, ...INDIRECT });
  assert.deepEqual([sha(held), held.length], DEFAULT.world);
  const plain = await rigidWorld(INDIRECT);
  assert.deepEqual([sha(plain), plain.length], REWIND_WORLD);
});

test('a World made with sleep undefined or false is the World made without it (S3 part 2)', async () => {
  for (const extra of [{ sleep: undefined }, { sleep: false }]) {
    const log = await rigidWorld({ ...extra, ...OPT_OUT, ...HOLD, ...INDIRECT });
    assert.deepEqual([sha(log), log.length], PINNED.world, JSON.stringify(extra));
    const held = await rigidWorld({ ...extra, ...HOLD, ...INDIRECT });
    assert.deepEqual([sha(held), held.length], DEFAULT.world, `${JSON.stringify(extra)}, hold`);
    const plain = await rigidWorld({ ...extra, ...INDIRECT });
    assert.deepEqual([sha(plain), plain.length], REWIND_WORLD, `${JSON.stringify(extra)}, default`);
  }
});

const SLEEP_ENTRIES = new Set(['sleepBegin', 'wakeRequests', 'probeMovers', 'wakeApply', 'wakeArgs', 'unparkContacts', 'unparkJoints', 'sleepFlip', 'sleepInit', 'sleepEdges', 'sleepFlatten', 'sleepTally', 'sleepDecide', 'parkArgs', 'parkContacts', 'parkJoints',
  // S4: a sleeping World's contact watch holds pairs across sleep (src/lib/contacts.ts heldWGSL)
  'holdNote', 'holdCarry']);
const SLEEP_BUFFERS = new Set(['sleep state', 'sleep args', 'parked contacts', 'contact slots']);
const SLEEP_LAYOUTS = new Set(['sleep start 3d', 'sleep end 3d', 'sleep probe 3d', 'sleep args 3d', 'contact events held']);

/** The log without the sleep stage's own lines (and the dispatches of its pipelines, and its request pass). */
function withoutSleep(log: string[]): { rest: string[]; sleep: string[] } {
  const rest: string[] = [];
  const sleep: string[] = [];
  let inSleepPipe = false;
  let inSleepPass = false;
  for (const line of log) {
    const [kind, ...words] = line.split(' ');
    const label = words.join(' ');
    let mine = false;
    if (kind === 'begin') {
      inSleepPass = label === 'sleep requests 3d';
      inSleepPipe = false;
      mine = inSleepPass;
    } else if (kind === 'pipe') {
      inSleepPipe = SLEEP_ENTRIES.has(label);
      mine = inSleepPipe || inSleepPass;
    } else if (kind === 'group' || kind === 'd' || kind === 'i') mine = inSleepPipe || inSleepPass;
    else if (kind === 'module') mine = /fn (sleepBegin|wakeApply|sleepInit|probeMovers|holdCarry)\(/.test(line);
    else if (kind === 'pipeline') mine = SLEEP_ENTRIES.has(words[1]);
    else if (kind === 'layout') mine = [...SLEEP_LAYOUTS].some((l) => line.startsWith(`layout ${l} `));
    else if (kind === 'bind') mine = [...SLEEP_LAYOUTS].some((l) => line.startsWith(`bind ${l} `));
    else if (kind === 'buf' || kind === 'w' || kind === 'clear') mine = [...SLEEP_BUFFERS].some((b) => label.startsWith(`${b} `));
    else if (kind === 'copy') mine = [...SLEEP_BUFFERS].some((b) => label.includes(`${b} @`));
    (mine ? sleep : rest).push(line);
  }
  return { rest, sleep };
}

// 2026-12-04, lead-authorised (STE-3738): a sleep solver's topology module is the no-sleep one with exactly these rewrites
// (makeTopologyWGSL uncolouredApart): a body not yet coloured keeps no colour for the next step and is counted neither as
// a colour in use nor as a clash. The three composition cases below asserted the no-sleep module unchanged (`rest`
// equal to the plain log); they now apply this rewrite to the plain log's topology modules, so any other drift fails.
const UNCOLOURED_APART: [string, string][] = [
  [`    if ((s & PENDING) != 0u) { atomicAdd(&counters[C_CLASHES], 1u); }
    if (col == NO_COLOR) { col = params.colorCap - 1u; }
    atomicStore(&color[b], col | (s & PENDING));
    atomicMax(&counters[C_NUM_COLORS], col + 1u);
`, `    let uncoloured = col == NO_COLOR;
    if ((s & PENDING) != 0u && !uncoloured) { atomicAdd(&counters[C_CLASHES], 1u); }
    if (uncoloured) { col = params.colorCap - 1u; }
    atomicStore(&color[b], select(col, NO_COLOR, uncoloured) | (s & PENDING));
    if (!uncoloured) { atomicMax(&counters[C_NUM_COLORS], col + 1u); }
`],
  [`  if (b >= params.bodyCount || !dynamicBody(i32(b))) { return; }
  let col = state(0u, b) & 0xffu;
`, `  if (b >= params.bodyCount || !dynamicBody(i32(b))) { return; }
  var col = state(0u, b) & 0xffu;
  if (col == NO_COLOR) { col = params.colorCap - 1u; }
`],
];
// 2026-12-04, lead-authorised (STE-3738 follow-up): a sleeping body also keeps its colour (makeTopologyWGSL
// keepColours), so these two rewrites apply too, each matching the no-sleep topology module once. Before, the three
// composition cases applied UNCOLOURED_APART alone.
const KEEP_COLOURS: [string, string][] = [
  [`  if (!dynamicBody(i32(b))) { atomicStore(&color[dst + b], NO_COLOR); return; }
  var col = state(0u, b) & 0xffu;
`, `  if (!dynamicBody(i32(b))) { atomicStore(&color[dst + b], state(0u, b) & 0xffu); return; }
  var col = state(0u, b) & 0xffu;
  if (col >= params.colorCap) { col = NO_COLOR; }
`],
  [`  if (!dynamicBody(i32(b))) { atomicStore(&color[b], NO_COLOR); return; }
  var pending`, `  if (!dynamicBody(i32(b))) { atomicStore(&color[b], col); return; }
  var pending`],
];
const isTopology = (l: string) => l.startsWith('module') && l.includes('fn colorCount(');
/** The plain log with UNCOLOURED_APART and KEEP_COLOURS applied to each topology module (each rewrite matching exactly once). */
function uncolouredApart(log: string[]): string[] {
  let modules = 0;
  const out = log.map((l) => {
    if (!isTopology(l)) return l;
    modules++;
    for (const [from, to] of [...UNCOLOURED_APART, ...KEEP_COLOURS]) {
      assert.equal(l.split(from).length, 2, 'each rewrite matches the no-sleep topology module once');
      l = l.replace(from, to);
    }
    return l;
  });
  assert.ok(modules > 0, 'a topology module');
  return out;
}

test('with sleep, everything a solver did without it is still done, in order; what is added is the sleep stage\'s', () => {
  // (The rigid scenario steps with manifold reuse, which sleep ignores, and fixed colours, which it refuses)
  for (const name of ['particles', 'joints']) {
    const plain = solverScenarios[name]({});
    const { rest, sleep } = withoutSleep(solverScenarios[name]({ sleep: defaultSleep() }));
    assert.deepEqual(rest, uncolouredApart(plain), `${name}: the default's lines`);
    assert.ok(sleep.some((l) => l.startsWith('pipe sleepDecide')) && sleep.some((l) => l.startsWith('buf parked contacts')), `${name}: the sleep stage ran`);
  }
});

// 2026-12-04, "sleep Worlds default to directPrimal, lead decision": this case was `rigidWorld({ sleep: true })`;
// it reproduces with the opt-out, `dispatch: { directPrimal: false }`, and is kept as the opt-out's pin. The
// default sleep World is pinned against the no-sleep World with directPrimal in the case after it.
test('a World with sleep: everything it did without is still done, in order; the pushes read a sleeping body\'s kept mass', async () => {
  for (const [guard, g] of GUARDS) {
    const plain = await rigidWorld({ ...g, ...INDIRECT });
    const asleep = await rigidWorld({ sleep: true, dispatch: { directPrimal: false }, ...g });
    if (guard !== 'hold') assert.deepEqual(await rigidWorld({ sleep: true, dispatch: { directPrimal: false }, contactOverflowGuard: 'rewind' }), asleep, 'rewind is the sleep World\'s default');
    const { rest, sleep } = withoutSleep(asleep);
    // The one default module that changes with sleep: the pushes, which bind the sleep state (a fourth
    // binding) and read a sleeping body's kept mass in place of the 0 its record holds; nothing else
    const isPush = (l: string) => l.startsWith('module') && l.includes('struct Push');
    const pushPlain = plain.find(isPush)!.split('\n');
    const pushSleep = rest.find(isPush)!.split('\n');
    assert.deepEqual(pushPlain.filter((l) => !pushSleep.includes(l)), ['  let mass = bodies[b + 4u].w;']);
    assert.deepEqual(pushSleep.filter((l) => !pushPlain.includes(l)).map((l) => l.replace(/\d+u \+ slot/g, 'Nu + slot')), [
      '@group(0) @binding(3) var<storage, read> sleep: array<u32>;',
      '  var mass = bodies[b + 4u].w;',
      '  let slot = bitcast<u32>(p.lin.w);',
      '  if (mass <= 0.0 && (sleep[Nu + slot] & 1u) != 0u) { mass = bitcast<f32>(sleep[Nu + slot]); }',
    ]);
    const normal = (log: string[]) => log.map((l) => (isPush(l) ? 'module pushes' : l === 'bind auto bodies 3d,pushes,push count,sleep state' ? 'bind auto bodies 3d,pushes,push count' : l));
    assert.deepEqual(normal(rest), normal(uncolouredApart(plain)), guard);
    assert.ok(sleep.some((l) => l.startsWith('pipe sleepDecide')), 'the sleep stage ran');
  }
});

test('a World with sleep (directPrimal by default since 2026-12-04): what the World without sleep and with directPrimal did, plus the sleep stage', async () => {
  for (const [guard, g] of GUARDS) {
    // directDual: false: the World without sleep's dual is indirect (its default until 2026-12-11, STE-3690)
    const plain = await rigidWorld({ dispatch: { directPrimal: true, directDual: false }, ...g });
    const split = withoutSleep(await rigidWorld({ sleep: true, ...g }));
    // (With sleep, the direct primal brings the direct dual: its own module and pipeline, compiled only there;
    // 2026-12-04, the primal tail's pipeline, counted here as a third line, is removed: STE-3332)
    const isDualDirect = (l: string) => (l.startsWith('module') && l.includes('fn dualDirect(')) || l.startsWith('pipeline dualDirect ');
    // (and the sleep stage's direct variants: their modules hold the sleep stage's, so they are sleep lines already)
    const directSleep = ['unparkContactsDirect', 'unparkJointsDirect', 'sleepEdgesDirect', 'parkContactsDirect', 'parkJointsDirect'];
    const isDirectSleep = (l: string) => directSleep.some((e) => l.startsWith(`pipeline ${e} `));
    const rest = split.rest.filter((l) => !isDualDirect(l) && !isDirectSleep(l));
    const sleep = split.sleep;
    assert.equal(split.rest.filter(isDualDirect).length, 2, 'the direct dual compiled');
    assert.equal(split.rest.filter(isDirectSleep).length, directSleep.length, 'the sleep stage\'s direct variants compiled');
    const isPush = (l: string) => l.startsWith('module') && l.includes('struct Push');
    const normal = (log: string[]) => log.map((l) => (isPush(l) ? 'module pushes' : l === 'bind auto bodies 3d,pushes,push count,sleep state' ? 'bind auto bodies 3d,pushes,push count' : l));
    assert.deepEqual(normal(rest), normal(uncolouredApart(plain)), guard);
    // (Compiled; its dispatches start once a counters readback sizes them, which this fake device never returns)
    assert.ok(rest.some((l) => l.startsWith('module') && l.includes('fn primalDirect(')), 'the direct primal compiled');
    assert.ok(sleep.some((l) => l.startsWith('pipe sleepDecide')), 'the sleep stage ran');
  }
});

test('S4: a sleeping World\'s contact watch is the same watch (its module, layout and dispatches) plus its held-pairs pass, at 7 storage buffers', async () => {
  const plain = await rigidWorld({});
  const slept = await rigidWorld({ sleep: true });
  const watch = (log: string[]) => log.filter((l) => l.startsWith('module') && l.includes('fn touching('));
  assert.equal(watch(plain).length, 1);
  assert.deepEqual(watch(slept), watch(plain), 'the event module is byte-identical');
  const { sleep } = withoutSleep(slept);
  const held = sleep.find((l) => l.startsWith('layout contact events held '))!;
  const entries: GPUBindGroupLayoutEntry[] = JSON.parse(held.slice('layout contact events held '.length));
  assert.deepEqual(entries.map((e) => e.buffer!.type), ['read-only-storage', 'read-only-storage', 'read-only-storage', 'read-only-storage', 'storage', 'storage', 'read-only-storage', 'uniform']);
  // In the events pass, between touching and ended, every step that reports
  const order = slept.filter((l) => /^pipe (touching|holdNote|holdCarry|ended)$/.test(l));
  assert.ok(order.length >= 4);
  for (let k = 0; k < order.length; k += 4) assert.deepEqual(order.slice(k, k + 4), ['pipe touching', 'pipe holdNote', 'pipe holdCarry', 'pipe ended']);
  assert.ok(sleep.some((l) => l.startsWith('buf contact slots ')));
});

test('with sleep, its layouts stay within 8 storage buffers, and the solve and topology layouts are unchanged', () => {
  const plain = fakeDevice(8);
  new GpuSolver3D(plain.device, jointScene(), { spatialSort: false }).step();
  const f = fakeDevice(8);
  new GpuSolver3D(f.device, jointScene(), { spatialSort: false, sleep: defaultSleep() }).step();
  const storage = (l: { entries: GPUBindGroupLayoutEntry[] }) => l.entries.filter((e) => e.buffer && e.buffer.type !== 'uniform').length;
  const sleepLayouts = f.layouts.filter((l) => SLEEP_LAYOUTS.has(l.label));
  assert.deepEqual(sleepLayouts.map((l) => [l.label, storage(l)]), [['sleep start 3d', 7], ['sleep end 3d', 8], ['sleep probe 3d', 4], ['sleep args 3d', 3]]);
  assert.deepEqual(f.layouts.filter((l) => !SLEEP_LAYOUTS.has(l.label)), plain.layouts);
});

test('refusals: fixed storage, custom shaders, sensorProof, fixed colours, a collision backend, bad thresholds; sleep calls without sleep', async () => {
  const make = (options: object) => new GpuSolver3D(fakeDevice().device, rigidScene(), { spatialSort: false, ...options });
  const fixed = { growth: 'fixed', pairs: 4096, contacts: 8192, manifolds: 4096, joints: 256, hullVec4s: 4096 } as const;
  assert.throws(() => make({ sleep: defaultSleep(), fixed }), /sleep is refused with fixed storage/);
  assert.throws(() => make({ sleep: defaultSleep(), shaders: {} }), /sleep needs the built-in shaders/);
  assert.throws(() => make({ sleep: defaultSleep(), sensorProof: true, hulls: false }), /sleep is refused with sensorProof/);
  const gpu = make({ sleep: defaultSleep() });
  gpu.fixedColors = gpu.sequentialColors();
  assert.throws(() => gpu.step(), /fixed colours are refused with sleep/);
  gpu.fixedColors = null;
  assert.throws(() => gpu.setCollisionBackend({} as never), /collision backends \(SDF\) are refused with sleep/);
  for (const bad of [{ linear: -1, angular: 0.05, time: 0.5 }, { linear: 0.05, angular: 0.05 }, { ...defaultSleep(), smooth: 0.5 }, { ...defaultSleep(), quorum: 2 }, { ...defaultSleep(), warm: 1 }, { ...defaultSleep(), extra: 1 }, null]) {
    assert.throws(() => make({ sleep: bad }), /sleep/, JSON.stringify(bad));
  }
  const plain = make({});
  for (const call of [() => plain.wake([1]), () => plain.wakeAll(), () => plain.setAllowSleep([1], false)]) assert.throws(call, /made without sleep/);
  await assert.rejects(plain.readSleep(), /made without sleep/);
  assert.equal(plain.sleeping, false);
  assert.equal(plain.sleepParams, null);
  // Out-of-range slots
  assert.throws(() => gpu.wake([10_000]), RangeError);
  assert.throws(() => gpu.setAllowSleep([-1], true), RangeError);
});

test("a sleep World's end passes with overflowGuard 'rewind' differ from 'hold''s by the held-step lines alone (STE-3729)", () => {
  // 'hold' (a sleep World's default) compiles the text it did before; 'rewind' adds a return to the edge passes on a held
  // step and keeps S_FELL through one (src/avbd3d/gpu/sleeping.ts REWIND_HELD_EDGES)
  const held = '  if (counters[C_STEP_HELD] != 0u) { return; }\n';
  for (const n of [64, 4096]) {
    assert.equal(makeSleepEndWGSL(n, false), makeSleepEndWGSL(n));
    const [hold, rewind] = [makeSleepEndWGSL(n) + makeSleepDirectWGSL(false), makeSleepEndWGSL(n, true) + makeSleepDirectWGSL(false, true)];
    assert.equal(rewind.split(held).length - 1, 2, 'sleepEdges and sleepEdgesDirect return on a held step');
    const fell = 'select(S_FELL, 0u, counters[C_STEP_HELD] != 0u)';
    assert.equal(rewind.split(held).join('').replace(fell, 'S_FELL'), hold);
  }
  assert.equal(makeSleepDirectWGSL(true, true), makeSleepDirectWGSL(true), 'the start passes are the same');
});
