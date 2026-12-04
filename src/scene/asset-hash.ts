// Scene assets (STE-3733, 2026-12-04; docs/SCENE_SPEC.md "Version 4"): the geometry a spec names by id and content
// hash instead of holding it (a static mesh's triangles, a heightfield's grid), and the hash: SHA-256 over the
// asset's source arrays in a fixed little-endian layout, written `sha256:` and 64 lowercase hex digits. It is
// synchronous (a plain SHA-256 here, no dependency and no WebCrypto), so `world.describe()` can hash, and the same
// in Node and browsers. This file imports no solver code.
//
// Layout (every count a u32, every number little-endian):
//   mesh:        "three-avbd mesh 1\0", vertex count, index count (0: no indices, every three vertices a
//                triangle), positions as f64 (x, y, z per vertex), indices as u32
//   heightfield: "three-avbd heightfield 1\0", rows, columns, hole count (0: no holes, else (rows − 1) ×
//                (columns − 1)), heights as f64 (row-major), holes as u8 (1: a hole, 0: not; nonzero is a hole)
// Positions and heights are hashed as the f64 numbers given (an f32 array's values are exact in f64), so a
// Float32Array and the same values in a plain array hash alike.

/** A static mesh's source arrays (World.addStaticMesh's { positions, indices? }). */
export interface MeshAsset {
  type: 'mesh';
  /** x, y, z per vertex. */
  positions: ArrayLike<number>;
  /** Three vertex indices per triangle; omitted: every three vertices are a triangle. */
  indices?: ArrayLike<number>;
}

/** A heightfield's grid (World.addHeightfield's heights, rows, columns and holes). */
export interface HeightfieldAsset {
  type: 'heightfield';
  rows: number;
  columns: number;
  /** rows × columns heights in metres, row-major: row i along z, column j along x. */
  heights: ArrayLike<number>;
  /** One per cell ((rows − 1) × (columns − 1)): nonzero is a hole. */
  holes?: ArrayLike<number>;
}

/** What a spec names by `asset` and `hash`: the geometry World.load resolves through its `assets` option. */
export type SceneAsset = MeshAsset | HeightfieldAsset;

/** The form of an asset hash: `sha256:` and 64 lowercase hex digits. */
export const ASSET_HASH = /^sha256:[0-9a-f]{64}$/;

const K = new Uint32Array([
  0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5, 0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3,
  0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174, 0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
  0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967, 0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13,
  0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85, 0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
  0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3, 0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208,
  0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2,
]);

/** SHA-256 (FIPS 180-4) of `bytes`, as 64 lowercase hex digits. */
export function sha256(bytes: Uint8Array): string {
  const h = new Uint32Array([0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19]);
  // The message, a 1 bit, zeros, and its length in bits (64-bit big-endian), to a multiple of 64 bytes
  const blocks = Math.ceil((bytes.length + 9) / 64);
  const m = new Uint8Array(blocks * 64);
  m.set(bytes);
  m[bytes.length] = 0x80;
  const view = new DataView(m.buffer);
  const bits = bytes.length * 8;
  view.setUint32(m.length - 8, Math.floor(bits / 2 ** 32));
  view.setUint32(m.length - 4, bits >>> 0);
  const w = new Uint32Array(64);
  for (let b = 0; b < blocks; b++) {
    for (let t = 0; t < 16; t++) w[t] = view.getUint32(64 * b + 4 * t);
    for (let t = 16; t < 64; t++) {
      const x = w[t - 15], y = w[t - 2];
      const s0 = ((x >>> 7) | (x << 25)) ^ ((x >>> 18) | (x << 14)) ^ (x >>> 3);
      const s1 = ((y >>> 17) | (y << 15)) ^ ((y >>> 19) | (y << 13)) ^ (y >>> 10);
      w[t] = (w[t - 16] + s0 + w[t - 7] + s1) >>> 0;
    }
    let [a, bb, c, d, e, f, g, hh] = h;
    for (let t = 0; t < 64; t++) {
      const S1 = ((e >>> 6) | (e << 26)) ^ ((e >>> 11) | (e << 21)) ^ ((e >>> 25) | (e << 7));
      const ch = (e & f) ^ (~e & g);
      const t1 = (hh + S1 + ch + K[t] + w[t]) >>> 0;
      const S0 = ((a >>> 2) | (a << 30)) ^ ((a >>> 13) | (a << 19)) ^ ((a >>> 22) | (a << 10));
      const maj = (a & bb) ^ (a & c) ^ (bb & c);
      const t2 = (S0 + maj) >>> 0;
      hh = g; g = f; f = e; e = (d + t1) >>> 0; d = c; c = bb; bb = a; a = (t1 + t2) >>> 0;
    }
    h[0] += a; h[1] += bb; h[2] += c; h[3] += d; h[4] += e; h[5] += f; h[6] += g; h[7] += hh;
  }
  return Array.from(h, (x) => x.toString(16).padStart(8, '0')).join('');
}

const count = (n: number, what: string): number => {
  if (!(Number.isInteger(n) && n >= 0 && n <= 0xffffffff)) throw new TypeError(`sceneAssetHash: ${what} must be a whole number from 0 to 4294967295, not ${String(n)}`);
  return n;
};
const array = (a: unknown, what: string): ArrayLike<number> => {
  if (!a || typeof (a as ArrayLike<number>).length !== 'number') throw new TypeError(`sceneAssetHash: ${what} must be an array of numbers`);
  return a as ArrayLike<number>;
};

/** An asset's bytes in the layout above. Throws a TypeError on arrays of the wrong shape (numbers not finite, indices not u32). */
export function sceneAssetBytes(asset: SceneAsset): Uint8Array {
  if (!asset || typeof asset !== 'object') throw new TypeError('sceneAssetHash: an asset is { type: "mesh", positions, indices? } or { type: "heightfield", rows, columns, heights, holes? }');
  const mesh = asset.type === 'mesh';
  if (!mesh && asset.type !== 'heightfield') throw new TypeError(`sceneAssetHash: an asset's type is 'mesh' or 'heightfield', not ${String((asset as { type?: unknown }).type)}`);
  const tag = new TextEncoder().encode(mesh ? 'three-avbd mesh 1\0' : 'three-avbd heightfield 1\0');
  let header: number[], floats: ArrayLike<number>, tail: ArrayLike<number> | undefined, tailBytes: 1 | 4;
  if (mesh) {
    const positions = array(asset.positions, 'positions');
    if (positions.length % 3) throw new TypeError(`sceneAssetHash: positions must be x, y, z per vertex (${positions.length} numbers)`);
    const indices = asset.indices === undefined ? undefined : array(asset.indices, 'indices');
    header = [positions.length / 3, indices?.length ?? 0];
    floats = positions;
    tail = indices;
    tailBytes = 4;
  } else {
    const rows = count(asset.rows, 'rows'), columns = count(asset.columns, 'columns');
    const heights = array(asset.heights, 'heights');
    if (heights.length !== rows * columns) throw new TypeError(`sceneAssetHash: heights must be rows × columns (${rows * columns}), not ${heights.length}`);
    const holes = asset.holes === undefined ? undefined : array(asset.holes, 'holes');
    if (holes && holes.length !== Math.max(0, rows - 1) * Math.max(0, columns - 1)) throw new TypeError(`sceneAssetHash: holes must be one per cell ((rows − 1) × (columns − 1)), not ${holes.length}`);
    header = [rows, columns, holes?.length ?? 0];
    floats = heights;
    tail = holes;
    tailBytes = 1;
  }
  const out = new Uint8Array(tag.length + 4 * header.length + 8 * floats.length + tailBytes * (tail?.length ?? 0));
  const view = new DataView(out.buffer);
  out.set(tag);
  let at = tag.length;
  for (const n of header) { view.setUint32(at, n, true); at += 4; }
  for (let i = 0; i < floats.length; i++) {
    const x = floats[i];
    if (typeof x !== 'number' || !Number.isFinite(x)) throw new TypeError(`sceneAssetHash: ${mesh ? 'positions' : 'heights'}[${i}] is not a finite number`);
    view.setFloat64(at, x, true);
    at += 8;
  }
  for (let i = 0; i < (tail?.length ?? 0); i++) {
    const x = tail![i];
    if (mesh) {
      view.setUint32(at, count(x, `indices[${i}]`), true);
      at += 4;
    } else out[at++] = x ? 1 : 0;
  }
  return out;
}

/**
 * The content hash a spec names an asset by (`sha256:` and 64 hex digits): SHA-256 of its bytes in the layout at
 * the top of this file. Compute it for a spec written by hand; World.load checks every asset against it, and
 * world.describe() writes it for a mesh or heightfield added with an `asset` id.
 */
export const sceneAssetHash = (asset: SceneAsset): string => `sha256:${sha256(sceneAssetBytes(asset))}`;
