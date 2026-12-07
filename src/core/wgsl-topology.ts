// Per-step topology on the GPU: per-body constraint adjacency (degree count with atomics,
// prefix scan, atomic scatter, then each body's list sorted into a fixed order so the solve
// sums its constraints the same way every run) and incremental Jones-Plassmann colouring, a port of
// ../soa/coloring.ts with the same hashed priorities, so it reproduces the CPU colouring.
//
// Constraint ids: joints (incl. springs, motors) are 0 .. jointCount-1, contacts follow.
// Colour state per body: colour in the low 8 bits (NO_COLOR = none) plus a PENDING bit.
// Rounds read one state buffer and write the other (Jacobi), so bodies never see a
// neighbour's colour from the same round.
//
// Dimension-agnostic: the 3D solver builds it from its own prelude and accessors.

import { COLOR_WG } from './gpu-layout.ts';

/**
 * A 3D particle solver's colour histogram (docs/DEFORMABLES_DESIGN.md §2.3): the particle region
 * starts at workgroup particleGroup() (Params pad0 holds particleBase, a multiple of COLOR_WG), and
 * the (colour, workgroup) entries are ordered rigid workgroups of colours 0..63, then particle
 * workgroups of colours 0..63, instead of colour-major. Scanned, each colour's rigid part is then
 * contiguous with the next colour's, so the colour starts (and everything that reads them: primal,
 * primalSparse, the rigid arguments) cover the rigid bodies alone, unchanged; each colour's particle
 * part is read from the scanned entries (c, particleGroup()) and (c + 1, particleGroup()) of the
 * second half. Within a part, buckets keep index order, as before.
 */
export const PARTICLE_HISTOGRAM_WGSL = /* wgsl */ `
fn particleGroup() -> u32 { return u32(params.pad0) / COLOR_WG; }

fn histIndex(c: u32, g: u32) -> u32 {
  let p = particleGroup();
  if (g < p) { return c * p + g; }
  return MAX_COLORS * p + c * (params.colorGroups - p) + g - p;
}
`;

/**
 * Colour c's particle part (start into the colour buckets, size) after colorScatter, for modules
 * binding the colours as array<u32> (the args and particle primal kernels).
 */
export const PARTICLE_BUCKET_WGSL = /* wgsl */ `
fn particleBucket(c: u32) -> vec2u {
  let p = u32(params.pad0) / COLOR_WG;
  let h = params.colorHistOffset + MAX_COLORS * p;
  let start = color[h + c * (params.colorGroups - p)];
  return vec2u(start, color[h + (c + 1u) * (params.colorGroups - p)] - start);
}
`;

/**
 * Adjacency and colouring kernels over a prelude defining Params, Body and Joint, plus
 * accessors defining TopoItem (the per-step constraint record after the joints: a contact in
 * 2D, a contact pair in 3D; ids.xy = bodies), topoCount(), topoSecondary(u32) (what tells
 * one pair's records apart), dynamicBody(i32) and jointActive(u32).
 * clashingColors optionally reserves two counter words for a dimension's pending-colour mask;
 * omitted, the 2D shader output is unchanged. particleHistogram (3D particle solvers only,
 * docs/DEFORMABLES_DESIGN.md §2.3) lays the colour histogram out as every colour's rigid
 * workgroups, then every colour's particle workgroups (PARTICLE_HISTOGRAM_WGSL); off, the output
 * is unchanged.
 * uncolouredApart (3D solvers with sleep, STE-3738): a body not yet coloured (just woken, or added) is solved in
 * the cap's last colour as before, but keeps no colour for the next step's colouring (it had kept the last one, so
 * every wake left bodies there) and is counted neither as a colour in use nor as a clash, so a wake's readback does
 * not grow the cap; off, the output is unchanged.
 * keepColours (3D solvers with sleep, STE-3738): a body that is not dynamic (asleep, or disabled) keeps its colour, so
 * a woken body is checked against its awake neighbours and recoloured only on a clash, not coloured afresh; a kept
 * colour at or above the cap (shrunk since) counts as none. Off, the output is unchanged.
 * rotatingCompaction (3D solvers, opt-in, STE-3748; needs Params.step): compaction's test of whether a body beats all
 * its neighbours uses a priority re-hashed with the step number, so every body passes it now and then and drops to its
 * lowest free colour. With the fixed priority the same few bodies pass it while the contacts stay put, and a resting
 * scene keeps the colours it had while it moved. The Jones-Plassmann order and the pending test keep the fixed
 * priority. Off, the output is unchanged.
 */
export const makeTopologyWGSL = (prelude: string, accessors: string, colorStats = '', clashingColors?: number, particleHistogram = false, uncolouredApart = false, keepColours = false, rotatingCompaction = false): string => /* wgsl */ `
${prelude}
${accessors}
${particleHistogram ? PARTICLE_HISTOGRAM_WGSL : ''}
@group(0) @binding(0) var<uniform> params: Params;
@group(0) @binding(1) var<storage, read> bodies: array<Body>;
@group(0) @binding(2) var<storage, read> joints: array<Joint>;
@group(0) @binding(3) var<storage, read> info: array<vec4i>;
@group(0) @binding(4) var<storage, read> contacts: array<TopoItem>;
@group(0) @binding(5) var<storage, read_write> counters: array<atomic<u32>>;
// Adjacency: degree -> start[bodies + 1] | fill[bodies] | list
@group(0) @binding(6) var<storage, read_write> adj: array<atomic<u32>>;
// Colours: stateA[bodies] | stateB[bodies] | start[65] | bodies[bodies] | hist[64 * groups + 1]
@group(0) @binding(7) var<storage, read_write> color: array<atomic<u32>>;


fn endpoints(id: u32) -> vec2i {
  if (id < params.jointCount) { return info[id].yz; }
  let ids = contacts[id - params.jointCount].ids;
  return vec2i(i32(ids.x), i32(ids.y));
}

// --- Adjacency ----------------------------------------------------------------------------

fn countEndpoints(id: u32) {
  let e = endpoints(id);
  if (dynamicBody(e.x)) { atomicAdd(&adj[e.x], 1u); }
  if (dynamicBody(e.y)) { atomicAdd(&adj[e.y], 1u); }
}

fn fillEndpoints(id: u32) {
  let e = endpoints(id);
  for (var s = 0; s < 2; s++) {
    let x = e[s];
    if (!dynamicBody(x)) { continue; }
    let slot = atomicLoad(&adj[x]) + atomicAdd(&adj[params.adjFillOffset + u32(x)], 1u);
    atomicStore(&adj[params.adjListOffset + slot], id);
  }
}

@compute @workgroup_size(64)
fn degreeJoints(@builtin(global_invocation_id) gid: vec3u) {
  if (gid.x >= params.jointCount || !jointActive(gid.x)) { return; }
  countEndpoints(gid.x);
}

@compute @workgroup_size(64)
fn degreeContacts(@builtin(global_invocation_id) gid: vec3u) {
  if (gid.x >= topoCount()) { return; }
  countEndpoints(params.jointCount + gid.x);
}

@compute @workgroup_size(64)
fn fillJoints(@builtin(global_invocation_id) gid: vec3u) {
  if (gid.x >= params.jointCount || !jointActive(gid.x)) { return; }
  fillEndpoints(gid.x);
}

@compute @workgroup_size(64)
fn fillContacts(@builtin(global_invocation_id) gid: vec3u) {
  if (gid.x >= topoCount()) { return; }
  fillEndpoints(params.jointCount + gid.x);
}

/**
 * Where constraint \`id\` goes in body b's list, independent of run-to-run order: joints first
 * by id, then contacts by the other body and topoSecondary. (Contact ids are the order the
 * narrowphase appended them in, which atomics make vary from run to run.)
 */
fn adjKey(b: u32, id: u32) -> vec2u {
  if (id < params.jointCount) { return vec2u(0u, id); }
  let e = endpoints(id);
  let other = select(e.x, e.y, e.x == i32(b));
  return vec2u(u32(other + 2), topoSecondary(id - params.jointCount));
}

fn keyLess(a: vec2u, b: vec2u) -> bool {
  return a.x < b.x || (a.x == b.x && a.y < b.y);
}

/**
 * Sort each body's list. The atomic fill leaves it in a different order each run, and the primal
 * solve sums a body's constraints in list order: floating point then rounds differently, and a
 * chaotic pile of bodies amplifies that into a different outcome. Sorted, the same scene steps to
 * the same bits every time.
 *
 * The order is the stable one by adjKey: constraints with equal keys keep the order the fill left
 * them in. A list of up to SORT_SHORT constraints (every body but one in every shipped scene) is
 * insertion-sorted, as every list was until 2026-12-06. That costs the square of the length, and a
 * body touching hundreds of others (Brick Ring's ball: 736) held the whole step up
 * (docs/FINDINGS.md 2026-12-06), so a longer list is cut into runs of SORT_RUN, each
 * insertion-sorted, and the runs are merged pairwise, widths doubling: a stable merge, so the
 * result is the insertion sort's for every list, ties included. A merge copies its right run out
 * first; the room for that is the adjacency's fill counters, which nothing reads once the lists
 * are filled (the host clears them before the next step's count). The first of them is the cursor
 * the long lists claim their room with: every thread knows what the fill left in it (body 0's
 * degree), so it needs no pass to reset it. A list that finds no room left (the long lists
 * together hold more than twice the body capacity) is insertion-sorted whole, as before. Which
 * list gets which room differs from run to run, so each list writes its room's counters back
 * when it is done: the buffer ends the same every run (the cursor holds body 0's degree plus
 * what the long lists asked for).
 */
const SORT_SHORT = 32u;
const SORT_RUN = 16u;

/** Stable insertion sort of adj[list + lo .. list + hi), body b's keys. */
fn sortRun(b: u32, lo: u32, hi: u32) {
  let list = params.adjListOffset;
  for (var i = lo + 1u; i < hi; i++) {
    let id = atomicLoad(&adj[list + i]);
    let key = adjKey(b, id);
    var j = i;
    loop {
      if (j <= lo) { break; }
      let prev = atomicLoad(&adj[list + j - 1u]);
      if (!keyLess(key, adjKey(b, prev))) { break; }
      atomicStore(&adj[list + j], prev);
      j--;
    }
    atomicStore(&adj[list + j], id);
  }
}

/**
 * Stable merge of the sorted runs adj[list + lo .. list + mid) and adj[list + mid .. list + hi),
 * both non-empty, through adj[room ..], which holds the right run meanwhile. From the back: of
 * two equal keys the right run's goes last.
 */
fn mergeRuns(b: u32, lo: u32, mid: u32, hi: u32, room: u32) {
  let list = params.adjListOffset;
  for (var c = mid; c < hi; c++) { atomicStore(&adj[room + c - mid], atomicLoad(&adj[list + c])); }
  var i = mid;       // one past the left run's last unplaced
  var j = hi - mid;  // one past the right run's last unplaced, in the room
  var k = hi;        // one past the next place to fill
  var left = atomicLoad(&adj[list + i - 1u]);
  var leftKey = adjKey(b, left);
  var right = atomicLoad(&adj[room + j - 1u]);
  var rightKey = adjKey(b, right);
  loop {
    k--;
    if (keyLess(rightKey, leftKey)) {
      atomicStore(&adj[list + k], left);
      i--;
      if (i <= lo) { break; }
      left = atomicLoad(&adj[list + i - 1u]);
      leftKey = adjKey(b, left);
    } else {
      atomicStore(&adj[list + k], right);
      j--;
      // What is left of the left run is in place
      if (j == 0u) { return; }
      right = atomicLoad(&adj[room + j - 1u]);
      rightKey = adjKey(b, right);
    }
  }
  loop {
    if (j == 0u) { break; }
    k--;
    j--;
    atomicStore(&adj[list + k], atomicLoad(&adj[room + j]));
  }
}

@compute @workgroup_size(64)
fn sortAdjacency(@builtin(global_invocation_id) gid: vec3u) {
  let b = gid.x;
  if (b >= params.bodyCount) { return; }
  let lo = atomicLoad(&adj[b]);
  let hi = atomicLoad(&adj[b + 1u]);
  let n = hi - lo;
  if (n <= SORT_SHORT) {
    sortRun(b, lo, hi);
    return;
  }
  // Room for the largest right run (at most half the list), claimed from the fill counters
  let fill = params.adjFillOffset;
  let need = n / 2u;
  let at = atomicAdd(&adj[fill], need) - (atomicLoad(&adj[1]) - atomicLoad(&adj[0]));
  if (at + need + 1u > params.adjListOffset - fill) {
    sortRun(b, lo, hi);
    return;
  }
  let room = fill + 1u + at;
  for (var a = lo; a < hi; a += SORT_RUN) { sortRun(b, a, min(a + SORT_RUN, hi)); }
  for (var w = SORT_RUN; w < n; w *= 2u) {
    for (var a = lo; a + w < hi; a += 2u * w) { mergeRuns(b, a, a + w, min(a + 2u * w, hi), room); }
  }
  // Give the counters back their counts: which list got which room differs from run to run
  for (var j = at + 1u; j <= at + need; j++) {
    var count = 0u;
    if (j < params.bodyCount) { count = atomicLoad(&adj[j + 1u]) - atomicLoad(&adj[j]); }
    atomicStore(&adj[fill + j], count);
  }
}

// --- Colouring ----------------------------------------------------------------------------

fn priority(i: u32) -> u32 {
  return hash32(i + 0x9e3779b9u);
}

fn beats(i: u32, j: u32) -> bool {
  let pi = priority(i);
  let pj = priority(j);
  return pi > pj || (pi == pj && i > j);
}
${rotatingCompaction ? `
// Compaction's priority (rotatingCompaction): re-hashed each step, so the bodies that beat all their neighbours change
fn compactionBeats(i: u32, j: u32) -> bool {
  let seed = hash32(params.step * 0x9e3779b9u);
  let pi = hash32(i ^ seed);
  let pj = hash32(j ^ seed);
  return pi > pj || (pi == pj && i > j);
}
` : ''}
fn neighbour(b: u32, e: u32) -> i32 {
  let ends = endpoints(atomicLoad(&adj[params.adjListOffset + e]));
  let other = select(ends.x, ends.y, ends.x == i32(b));
  return select(-1, other, dynamicBody(other));
}

fn state(offset: u32, i: u32) -> u32 {
  return atomicLoad(&color[offset + i]);
}

/**
 * Smallest colour not used by b's neighbours (optionally skipping pending ones); colorCap or
 * more when every colour below the cap is taken.
 */
fn smallestFree(b: u32, src: u32, skipPending: bool) -> u32 {
  var lo = 0u;
  var hi = 0u;
  for (var e = atomicLoad(&adj[b]); e < atomicLoad(&adj[b + 1u]); e++) {
    let j = neighbour(b, e);
    if (j < 0) { continue; }
    let s = state(src, u32(j));
    if (skipPending && (s & PENDING) != 0u) { continue; }
    let col = s & 0xffu;
    if (col == NO_COLOR) { continue; }
    if (col < 32u) { lo |= 1u << col; } else { hi |= 1u << (col - 32u); }
  }
  var free = ${clashingColors === undefined ? 'MAX_COLORS - 1u' : 'MAX_COLORS'};
  if (~lo != 0u) { free = countTrailingZeros(~lo); }
  else if (~hi != 0u) { free = 32u + countTrailingZeros(~hi); }
  return free;
}

// 1. Compaction: a body whose priority beats all neighbours may drop to a smaller free colour.
@compute @workgroup_size(64)
fn colorCompact(@builtin(global_invocation_id) gid: vec3u) {
  let b = gid.x;
  if (b >= params.bodyCount) { return; }
  let dst = params.stateBOffset;
  if (!dynamicBody(i32(b))) { atomicStore(&color[dst + b], ${keepColours ? 'state(0u, b) & 0xffu' : 'NO_COLOR'}); return; }
  var col = state(0u, b) & 0xffu;
${keepColours ? `  if (col >= params.colorCap) { col = NO_COLOR; }
` : ''}  if (col != NO_COLOR) {
    var isMax = true;
    for (var e = atomicLoad(&adj[b]); e < atomicLoad(&adj[b + 1u]) && isMax; e++) {
      let j = neighbour(b, e);
      if (j >= 0 && !${rotatingCompaction ? 'compactionBeats' : 'beats'}(b, u32(j))) { isMax = false; }
    }
    if (isMax) { col = min(col, smallestFree(b, 0u, false)); }
  }
  atomicStore(&color[dst + b], col);
}

// 2. Pending: no colour, or the same colour as a higher-priority neighbour.
@compute @workgroup_size(64)
fn colorMark(@builtin(global_invocation_id) gid: vec3u) {
  let b = gid.x;
  if (b >= params.bodyCount) { return; }
  let src = params.stateBOffset;
  let col = state(src, b) & 0xffu;
  if (!dynamicBody(i32(b))) { atomicStore(&color[b], ${keepColours ? 'col' : 'NO_COLOR'}); return; }
  var pending = col == NO_COLOR;
  for (var e = atomicLoad(&adj[b]); e < atomicLoad(&adj[b + 1u]) && !pending; e++) {
    let j = neighbour(b, e);
    if (j >= 0 && (state(src, u32(j)) & 0xffu) == col && beats(u32(j), b)) { pending = true; }
  }
  atomicStore(&color[b], col | select(0u, PENDING, pending));
}

// 3. Jones-Plassmann round: a pending body beating all pending neighbours takes the smallest
// colour its settled neighbours leave free. Winners are never adjacent.
//
// A body that beat them and found no colour under the cap is SEARCHED: later rounds of the step
// copy it through. Searching again gave the same answer every round (a body touching hundreds
// of others walked its list twice a round for it: Brick Ring's ball, 12 ms a step,
// docs/FINDINGS.md 2026-12-06): the neighbours it beats stay pending while it does, and a
// settled body keeps its colour through the rounds, so nothing it reads changes. The bit lives
// in the body's colouring state word, beside PENDING; colorCompact and colorMark write the word
// afresh each step and colorCount stores the colour and PENDING alone, so it never leaves the
// rounds.
const SEARCHED = 512u;

fn round(b: u32, src: u32, dst: u32) {
  let s = state(src, b);
  if ((s & (PENDING | SEARCHED)) != PENDING) { atomicStore(&color[dst + b], s); return; }
  var isMax = true;
  for (var e = atomicLoad(&adj[b]); e < atomicLoad(&adj[b + 1u]) && isMax; e++) {
    let j = neighbour(b, e);
    if (j >= 0 && (state(src, u32(j)) & PENDING) != 0u && !beats(b, u32(j))) { isMax = false; }
  }
  if (isMax) {
    // No colour left below the cap: take the last one but stay pending, so the clash is
    // counted and the host grows the cap (committing it hid clashes between neighbours)
    let free = smallestFree(b, src, true);
    atomicStore(&color[dst + b], select(free, (params.colorCap - 1u) | PENDING | SEARCHED, free >= params.colorCap));
  } else { atomicStore(&color[dst + b], s); }
}

@compute @workgroup_size(64)
fn colorRoundAB(@builtin(global_invocation_id) gid: vec3u) {
  if (gid.x >= params.bodyCount) { return; }
  round(gid.x, 0u, params.stateBOffset);
}

@compute @workgroup_size(64)
fn colorRoundBA(@builtin(global_invocation_id) gid: vec3u) {
  if (gid.x >= params.bodyCount) { return; }
  round(gid.x, params.stateBOffset, 0u);
}

// 4-6. Bucket bodies by colour, keeping each colour's bodies in (chunked) index order so a
// colour's primal pass reads memory coherently (measured 4-21% faster than an atomic scatter).
// Each workgroup of COLOR_WG bodies counts its bodies per colour; a prefix scan over the
// colour-major (colour, workgroup) counts turns them into slot offsets and colour starts; then
// each workgroup writes its bodies contiguously.

var<workgroup> hist: array<atomic<u32>, 64>;
var<workgroup> chunkColors: array<u32, ${COLOR_WG}>;

// 4. Per-workgroup colour histogram; each body's rank within it goes to stateB. Bodies still
// pending keep a clashing colour (counted). Dispatched over the whole capacity so every
// histogram entry is rewritten each step.
@compute @workgroup_size(${COLOR_WG})
fn colorCount(@builtin(global_invocation_id) gid: vec3u, @builtin(local_invocation_id) lid: vec3u, @builtin(workgroup_id) wid: vec3u) {
  if (lid.x < MAX_COLORS) { atomicStore(&hist[lid.x], 0u); }
  let b = gid.x;
  var col = NO_COLOR;
  if (b < params.bodyCount && dynamicBody(i32(b))) {
    let s = state(0u, b);
    col = s & 0xffu;
${uncolouredApart ? `    let uncoloured = col == NO_COLOR;
    if ((s & PENDING) != 0u && !uncoloured) { atomicAdd(&counters[C_CLASHES], 1u); }
    if (uncoloured) { col = params.colorCap - 1u; }
    atomicStore(&color[b], select(col, NO_COLOR, uncoloured)${clashingColors === undefined ? '' : ' | (s & PENDING)'});
    if (!uncoloured) { atomicMax(&counters[C_NUM_COLORS], col + 1u); }
` : `    if ((s & PENDING) != 0u) { atomicAdd(&counters[C_CLASHES], 1u); }
    if (col == NO_COLOR) { col = params.colorCap - 1u; }
    atomicStore(&color[b], col${clashingColors === undefined ? '' : ' | (s & PENDING)'});
    atomicMax(&counters[C_NUM_COLORS], col + 1u);
`}  }
  chunkColors[lid.x] = col;
  workgroupBarrier();
  if (col != NO_COLOR) {
    // Stable rank: same-colour bodies earlier in this chunk (keeps index order in the bucket)
    var rank = 0u;
    for (var j = 0u; j < lid.x; j++) { rank += select(0u, 1u, chunkColors[j] == col); }
    atomicStore(&color[params.stateBOffset + b], rank);
    atomicAdd(&hist[col], 1u);
  }
  workgroupBarrier();
  if (lid.x < MAX_COLORS) {
    atomicStore(&color[params.colorHistOffset + ${particleHistogram ? 'histIndex(lid.x, wid.x)' : 'lid.x * params.colorGroups + wid.x'}], atomicLoad(&hist[lid.x]));
  }
  // The entry after the last one becomes the total once scanned
  if (gid.x == 0u) { atomicStore(&color[params.colorHistOffset + MAX_COLORS * params.colorGroups], 0u); }
}

// 5. After the histogram scan: colour c starts at its first workgroup's offset.
@compute @workgroup_size(64)
fn colorStarts(@builtin(local_invocation_id) lid: vec3u) {
  let c = lid.x;
  atomicStore(&color[params.colorStartOffset + c], atomicLoad(&color[params.colorHistOffset + c * ${particleHistogram ? 'particleGroup()' : 'params.colorGroups'}]));
  if (c == 0u) {
    atomicStore(&color[params.colorStartOffset + MAX_COLORS], atomicLoad(&color[params.colorHistOffset + MAX_COLORS * ${particleHistogram ? 'particleGroup()' : 'params.colorGroups'}]));
    ${colorStats}${clashingColors === undefined ? '' : `
    atomicStore(&counters[${clashingColors}u], 0u);
    atomicStore(&counters[${clashingColors + 1}u], 0u);`}
  }
}

// 6. Scatter: workgroup offset for the body's colour plus its rank within the workgroup.
@compute @workgroup_size(${COLOR_WG})
fn colorScatter(@builtin(global_invocation_id) gid: vec3u, @builtin(workgroup_id) wid: vec3u) {
  let b = gid.x;
  if (b >= params.bodyCount || !dynamicBody(i32(b))) { return; }
${uncolouredApart ? `  var col = state(0u, b) & 0xffu;
  if (col == NO_COLOR) { col = params.colorCap - 1u; }
` : `  let col = state(0u, b) & 0xffu;
`}  let slot = atomicLoad(&color[params.colorHistOffset + ${particleHistogram ? 'histIndex(col, wid.x)' : 'col * params.colorGroups + wid.x'}]) + state(params.stateBOffset, b);
  atomicStore(&color[params.colorBodiesOffset + slot], b);${clashingColors === undefined ? '' : `
  if ((state(0u, b) & PENDING) != 0u) { atomicOr(&counters[${clashingColors}u + (col >> 5u)], 1u << (col & 31u)); }`}
}
`;
