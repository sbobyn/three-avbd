// Cooks colliders with three-avbd/cook and writes their sidecars (docs/MESH_INGEST_DESIGN.md §6, decision 6): for
// each model, `<name>.collider.json` holding the scene spec's records, the mesh's hash, the options and the report.
// The input is the cooked props page's nine meshes made in code (examples/cooked-props-scene.ts); no model file is
// read. Reading a real .glb or .gltf needs what a later slice adds and this one does not have: a reader of the glTF
// JSON chunk and its POSITION and index accessors (interleaved and sparse ones included, node transforms applied),
// with no new dependency, and one collider per named node. Until then a page cooks from the geometry its own
// GLTFLoader gives it (cookCollider takes a THREE.BufferGeometry).
//
// A sidecar already there, cooked from the same mesh with the same options by the same cooker version, is left
// alone (`kept`); anything else is written again. A sidecar's bytes do not depend on when or where it was cooked
// (times are left out of it), so a second run changes nothing. Each one written is read back and checked.
//
// Also prints, for every model at every level, what the report says: volume ratio, surface distances as a share of
// the mesh's bounding diagonal, principal moment error, centre of mass shift, cook and report times. CPU only.
//
// Usage: node --experimental-transform-types --no-warnings scripts/cook-collider.ts
//          [--out <directory>] [--level box|sphere|capsule|hull] [--max-vertices 4..32] [--samples n] [--seed n]
//          [--json docs/measurements/<file>.json]
// Without --out nothing is written. Times are one run on the machine named in the output, with whatever else it
// was doing; they say nothing about an M1 or a GTX 1080.

import { existsSync, mkdirSync, readFileSync, writeFileSync } from 'node:fs';
import { cpus, loadavg } from 'node:os';
import { join } from 'node:path';
import { buildModels, LEVELS } from '../examples/cooked-props-scene.ts';
import { COOKER_VERSION, COOK_LEVELS, colliderSidecar, cookCollider, readColliderSidecar, sidecarName, sidecarToJSON, type ColliderSidecar, type CookLevel, type CookOptions } from '../src/lib/cook.ts';

const args = process.argv.slice(2);
const arg = (name: string): string | undefined => {
  const i = args.indexOf(`--${name}`);
  if (i < 0) return undefined;
  const v = args[i + 1];
  if (v === undefined || v.startsWith('--')) throw new Error(`--${name} needs a value`);
  return v;
};
const number = (name: string): number | undefined => {
  const v = arg(name);
  if (v === undefined) return undefined;
  if (!Number.isFinite(Number(v))) throw new Error(`--${name} must be a number`);
  return Number(v);
};

const level = (arg('level') ?? 'hull') as CookLevel;
if (!COOK_LEVELS.includes(level)) throw new Error(`--level must be one of ${COOK_LEVELS.join(', ')}`);
const out = arg('out');
const json = arg('json');
const shared: Omit<CookOptions, 'level'> = {};
const maxVertices = number('max-vertices'), samples = number('samples'), seed = number('seed');
if (maxVertices !== undefined) shared.maxVertices = maxVertices;
if (samples !== undefined) shared.samples = samples;
if (seed !== undefined) shared.seed = seed;

const models = buildModels();
const pct = (v: number | null | undefined, digits = 2) => (v == null ? '—' : `${(100 * v).toFixed(digits)}%`);

// The table: every model at every level
const rows = [];
for (const m of models) {
  for (const l of LEVELS) {
    const c = cookCollider(m, { ...shared, level: l });
    const r = c.report, d = r.surface.diagonal;
    rows.push({
      model: m.name, triangles: r.triangles.welded, closed: r.mesh.closed, level: l, hullVertices: r.hullVertices[0] ?? null,
      simplified: r.simplified, volumeRatio: r.volume.ratio, momentError: r.mass.momentError, massSource: r.mass.source,
      centerOfMassShift: r.mass.centerOfMassShift == null ? null : r.mass.centerOfMassShift / d, productsDropped: r.mass.productsDropped,
      meshToColliderMax: r.surface.meshToCollider.max / d, meshToColliderMean: r.surface.meshToCollider.mean / d,
      colliderToMeshMax: r.surface.colliderToMesh.max / d, colliderToMeshMean: r.surface.colliderToMesh.mean / d,
      meshBeyondCollider: r.surface.meshBeyondCollider / d, colliderBeyondMesh: r.surface.colliderBeyondMesh == null ? null : r.surface.colliderBeyondMesh / d,
      cookMs: r.timeMs.cook, reportMs: r.timeMs.report,
    });
  }
}
console.log('Each model at each level (distances as a share of the mesh\'s bounding diagonal):');
console.table(rows.map((r) => ({
  model: r.model, tris: r.triangles, level: r.level, verts: r.hullVertices ?? '', 'volume ×': r.volumeRatio?.toFixed(3) ?? '—', 'moment err': pct(r.momentError, 1),
  'com shift': pct(r.centerOfMassShift), 'mesh→col max': pct(r.meshToColliderMax), 'mean': pct(r.meshToColliderMean),
  'col→mesh max': pct(r.colliderToMeshMax), 'mean ': pct(r.colliderToMeshMean), 'mesh out': pct(r.meshBeyondCollider), 'col out': pct(r.colliderBeyondMesh),
  'cook ms': r.cookMs.toFixed(1), 'report ms': r.reportMs.toFixed(1),
})));

// The sidecars
const written: { file: string; state: 'written' | 'kept'; bytes: number }[] = [];
if (out) {
  mkdirSync(out, { recursive: true });
  for (const m of models) {
    const cooked = cookCollider(m, { ...shared, level });
    const sidecar = colliderSidecar(cooked, { name: m.name });
    const text = sidecarToJSON(sidecar);
    const file = join(out, sidecarName(`${m.name}.glb`));
    let state: 'written' | 'kept' = 'written';
    if (existsSync(file)) {
      try {
        const old = JSON.parse(readFileSync(file, 'utf8')) as ColliderSidecar;
        if (old.cooker?.version === COOKER_VERSION && old.source?.hash === sidecar.source.hash && JSON.stringify(old.options) === JSON.stringify(sidecar.options)) state = 'kept';
      } catch { /* not a sidecar: written again */ }
    }
    if (state === 'written') writeFileSync(file, text);
    // Read back against the mesh: a stale or malformed sidecar throws here
    const back = readColliderSidecar(readFileSync(file, 'utf8'), { source: m });
    if (!back.colliders[m.name]) throw new Error(`${file}: no collider named ${m.name}`);
    written.push({ file, state, bytes: readFileSync(file).length });
  }
  console.log(`Sidecars at level ${level}:`);
  console.table(written);
} else {
  console.log('No --out directory: no sidecar written.');
}

if (json) {
  const machine = { cpu: cpus()[0]?.model ?? 'unknown', cores: cpus().length, loadavg: loadavg().map((v) => +v.toFixed(2)), node: process.version };
  writeFileSync(json, `${JSON.stringify({ script: 'scripts/cook-collider.ts', date: new Date().toISOString().slice(0, 10), machine, cookerVersion: COOKER_VERSION, options: shared, rows, sidecars: written.map((w) => ({ ...w, file: w.file.replace(/^.*[\\/]/, '') })) }, null, 1)}\n`);
  console.log(`wrote ${json}`);
}
