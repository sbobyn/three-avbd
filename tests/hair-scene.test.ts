// The hair gallery page's CPU side (examples/hair-scene.ts): its settings, the groom each style gets, the material at
// every guide count, the bust's motion and the wind; and that the page's modules never reach the hair-mesh method (arm B,
// whose release status is undecided). The simulation itself runs in tests-gpu/hair-gallery.gpu.test.ts.
import assert from 'node:assert/strict';
import { readFileSync } from 'node:fs';
import { test } from 'node:test';
import { MAX_STRAND_COLLIDERS } from '../src/hair/strand-wgsl.ts';
import { A_MAX_GUIDES, BustMotion, DEFAULTS, DT, formatSettings, GESTURES, GROOM_CLEARANCE, groom, GUIDE_CHOICES, HEAD, material, MOTION, NECK_CAPSULE, parseSettings, R, REST_POSE, SCRIPT, scriptedPose, SHOULDERS, strandColliders, STYLE_ORDER, STYLES, toCapsule, TORSO, WIND, windAt } from '../examples/hair-scene.ts';

const root = new URL('../', import.meta.url);
const read = (path: string) => readFileSync(new URL(path, root), 'utf8');

test('hair: settings come from the URL, unknown values fall back, and the library rods stop at their guide limit', () => {
  assert.deepEqual(parseSettings(''), DEFAULTS);
  assert.equal(formatSettings(DEFAULTS), '');
  for (const s of [{ style: 'long', guides: 20000, method: 'S', wind: 0.35 }, { style: 'short', guides: 500, method: 'A', wind: 0 }] as const) assert.deepEqual(parseSettings(formatSettings(s)), s);
  assert.deepEqual(parseSettings('?style=mohawk&guides=1234&method=B&wind=900'), { ...DEFAULTS, wind: 1 });
  assert.equal(parseSettings('?method=A&guides=20000').guides, A_MAX_GUIDES);
  assert.ok((GUIDE_CHOICES as readonly number[]).includes(DEFAULTS.guides) && (GUIDE_CHOICES as readonly number[]).includes(A_MAX_GUIDES));
});

test('hair: every style\'s groom has its length in equal chords, starts on the scalp and never inside the head or body', () => {
  const guides = 400;
  for (const style of STYLE_ORDER) {
    const preset = STYLES[style];
    const { positions, dirs } = groom(style, guides);
    const verts = preset.verts, seg = preset.length / (verts - 1);
    assert.equal(positions.length, 3 * guides * verts);
    for (let c = 0; c < guides; c++) {
      const at = (k: number): [number, number, number] => [positions[3 * (c * verts + k)], positions[3 * (c * verts + k) + 1], positions[3 * (c * verts + k) + 2]];
      const root = at(0);
      assert.ok(Math.abs(Math.hypot(root[0] - HEAD[0], root[1] - HEAD[1], root[2] - HEAD[2]) - R) < 1e-6, `${style} ${c}: root on the scalp`);
      const dir = [dirs[3 * c], dirs[3 * c + 1], dirs[3 * c + 2]];
      assert.ok(Math.abs(Math.hypot(dir[0], dir[1], dir[2]) - 1) < 1e-9);
      for (let k = 1; k < verts; k++) {
        const p = at(k), q = at(k - 1);
        assert.ok(Math.abs(Math.hypot(p[0] - q[0], p[1] - q[1], p[2] - q[2]) - seg) < 1e-6, `${style} ${c}.${k}: chord`);
        assert.ok(Math.hypot(p[0] - HEAD[0], p[1] - HEAD[1], p[2] - HEAD[2]) >= R + 0.002, `${style} ${c}.${k}: outside the head`);
        for (const body of [SHOULDERS, TORSO, NECK_CAPSULE]) assert.ok(toCapsule(p, body).distance >= body.r + GROOM_CLEARANCE - 1e-6, `${style} ${c}.${k}: outside the body`);
      }
    }
  }
  // The long style reaches the shoulders and drapes over them; the short one stays on the head
  const lowest = (style: 'short' | 'long') => { const { positions } = groom(style, 200); let y = Infinity; for (let i = 1; i < positions.length; i += 3) y = Math.min(y, positions[i]); return y; };
  assert.ok(lowest('long') < SHOULDERS.a[1] && lowest('short') > HEAD[1] - R);
});

test('hair: a guide stands for V / guides hairs, so the hair\'s total mass and stiffness are the same at every count', () => {
  for (const style of STYLE_ORDER) {
    const totals = GUIDE_CHOICES.map((g) => { const m = material(style, g); return [m.mass * (STYLES[style].verts - 1) * g, m.stretchShear * g, m.bendTwist * g]; });
    for (const t of totals) for (let i = 0; i < 3; i++) assert.ok(Math.abs(t[i] / totals[0][i] - 1) < 1e-9, `${style}: totals`);
  }
  // Mass per length is the same for every style: §8.3's 0.03 kg for 20,000 hairs of 0.3 m at 1/V of it a hair
  const perMetre = STYLE_ORDER.map((s) => (material(s, 2000).mass * (STYLES[s].verts - 1)) / STYLES[s].length);
  for (const m of perMetre) assert.ok(Math.abs(m / perMetre[0] - 1) < 1e-9);
});

test('hair: the bust follows a held point within reach and never faster than its limit, then springs home; shake and nod end level', () => {
  const motion = new BustMotion();
  let fastest = 0;
  motion.hold([1, -1, 0.05]);
  for (let n = 0; n < 240; n++) { motion.advance(DT); fastest = Math.max(fastest, Math.hypot(...motion.velocity)); }
  assert.ok(Math.abs(motion.offset[0] - MOTION.reach[0]) < 1e-3 && Math.abs(motion.offset[1] + MOTION.reach[1]) < 1e-3 && Math.abs(motion.offset[2] - 0.05) < 1e-3, `held at ${motion.offset}`);
  assert.ok(fastest <= MOTION.maxSpeed + 1e-9, `fastest ${fastest}`);
  motion.release();
  for (let n = 0; n < 240; n++) motion.advance(DT);
  assert.ok(Math.hypot(...motion.offset) < 1e-3, 'home again');
  for (const kind of ['shake', 'nod'] as const) {
    motion.play(kind);
    let turned = 0, pose = REST_POSE;
    for (let n = 0; n < Math.ceil(GESTURES[kind].seconds / DT) + 2; n++) { pose = motion.advance(DT); turned = Math.max(turned, 2 * Math.acos(Math.min(1, Math.abs(pose.rotation[3])))); }
    assert.ok(Math.abs((turned * 180) / Math.PI - GESTURES[kind].degrees) < 1.5, `${kind}: ${(turned * 180) / Math.PI}°`);
    assert.equal(motion.playing, null);
    assert.ok(Math.abs(pose.rotation[3]) > 1 - 1e-9, `${kind} ends level`);
  }
});

test('hair: the scripted shake moves the bust, then leaves it at rest by its end; the colliders move with it', () => {
  const motion = new BustMotion();
  let farthest = 0, pose = REST_POSE;
  for (let n = 1; n <= SCRIPT.steps; n++) { pose = scriptedPose(motion, n); farthest = Math.max(farthest, Math.abs(pose.offset[0])); }
  assert.ok(farthest > 0.1, `the drag reaches ${farthest} m`);
  assert.ok(Math.hypot(...pose.offset) < 1e-4 && Math.abs(pose.rotation[3]) > 1 - 1e-9, 'at rest at the end');
  const colliders = strandColliders({ offset: [0.1, 0, -0.05], rotation: [0, 0, 0, 1] });
  assert.equal(colliders.length, MAX_STRAND_COLLIDERS);
  assert.deepEqual(colliders.map((c) => c.attached), [true, true, false, false]);
  assert.ok(Math.abs(colliders[2].a[0] - (SHOULDERS.a[0] + 0.1)) < 1e-12 && Math.abs(colliders[3].b[2] - (TORSO.b[2] - 0.05)) < 1e-12);
});

test('hair: the wind is off at 0, finite and bounded at full strength, and gusts', () => {
  assert.deepEqual(windAt(3, 0), [0, 0, 0]);
  let lo = Infinity, hi = 0;
  for (let t = 0; t < 60; t += 0.05) {
    const w = windAt(t, 1);
    const size = Math.hypot(...w);
    assert.ok(w.every(Number.isFinite));
    lo = Math.min(lo, size); hi = Math.max(hi, size);
  }
  assert.ok(hi <= 1.02 * WIND.accel + 1e-9 && lo >= 0.2 * WIND.accel && hi - lo > 0.4 * WIND.accel, `${lo}–${hi}`);
});

test('hair: the page never reaches the hair-mesh method (arm B) or the research viewer', () => {
  // Every examples/ module the page loads, through relative imports
  const seen = new Set<string>();
  const queue = ['examples/hair.ts'];
  const imports = new Map<string, string[]>();
  while (queue.length) {
    const file = queue.pop()!;
    if (seen.has(file)) continue;
    seen.add(file);
    const source = read(file);
    for (const m of source.matchAll(/^(?:import|export)\s([^'"]*?)\bfrom\s*['"](\.\.?\/[^'"]+\.ts)['"]/gm)) {
      const path = new URL(m[2], new URL(file, root)).pathname.slice(new URL(root).pathname.length);
      if (!/^import\s+type\b/.test(m[0])) imports.set(path, [...(imports.get(path) ?? []), m[1]]);
      if (!/^import\s+type\b/.test(m[0]) && path.startsWith('examples/')) queue.push(path);
    }
  }
  const modules = [...seen].sort();
  for (const used of ['examples/hair-arms.ts', 'examples/hair-strand-arm.ts', 'examples/hair-look-strands.ts', 'examples/hair-eval-scene.ts']) assert.ok(modules.includes(used), `the walk finds ${used}`);
  for (const banned of ['examples/hair-look-mesh.ts', 'examples/hair-eval.ts', 'examples/hair-look-controls.ts']) assert.ok(!modules.includes(banned), `the page reaches ${banned}`);
  // From the evaluation's scene it takes constants and the groom's helpers, never a World arm's builder or B's grid
  const named = (imports.get('examples/hair-eval-scene.ts') ?? []).join(' ');
  assert.match(named, /\brootAt\b/);
  for (const b of ['buildHairEval', 'GRIDS', 'scoredSpec', 'stepTo', 'hairWorldOptions']) assert.doesNotMatch(named, new RegExp(`\\b${b}\\b`), b);
  // The page offers two methods and names no hair mesh
  const page = read('examples/hair.ts') + read('examples/hair.html');
  assert.match(read('examples/hair-scene.ts'), /export type Method = 'S' \| 'A';/);
  assert.doesNotMatch(page, /hair mesh|meshSource|kind: 'mesh'/i);
});
