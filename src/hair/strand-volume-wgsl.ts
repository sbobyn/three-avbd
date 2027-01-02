// Local, density-driven guide motion, independent of the segment contact pass.
// Uniform-grid buckets hold point ids. Six low bits encode the cell mod 4
// on each axis: the 27 buckets visited by a point cannot alias each other.
// Distant hash collisions are rejected by distance. A saturated hash disables
// internal forces for the whole step, never just one side of a pair.
export const VOLUME_THREADS = 64;
export const VOLUME_LANES = 8;
export const VOLUME_COUNTERS = 6;
export const VOLUME_BUCKET_LIMIT = 512;

export const strandVolumeWGSL = /* wgsl */ `
struct Params {
  count: u32, verts: u32, mask: u32, invSupport: f32,
  pressure: f32, exchange: f32, drag: f32, cap: f32,
  wind: vec3f, curl: f32,
  phase: f32,
}
struct Bucket { head: atomic<u32>, count: atomic<u32> }
struct Sample {
  velocity: vec3f, next: u32,
  tangent: vec3f, rest: f32,
  density: f32, compression: f32,
}
struct Counters {
  overflow: atomic<u32>, dropped: atomic<u32>, restDropped: atomic<u32>,
  compressed: atomic<u32>, peak: atomic<u32>, changed: atomic<u32>,
}
@group(0) @binding(0) var<uniform> p: Params;
@group(0) @binding(1) var<storage, read> pos: array<vec4f>;
@group(0) @binding(2) var<storage, read_write> vel: array<vec4f>;
@group(0) @binding(3) var<storage, read_write> buckets: array<Bucket>;
@group(0) @binding(4) var<storage, read_write> samples: array<Sample>;
@group(0) @binding(5) var<storage, read_write> stats: Counters;

const END = 0xffffffffu;
const LIMIT = ${VOLUME_BUCKET_LIMIT}u;
// Order independent sums: 27 buckets × 512 entries × 32768 fits i32.
const SCALE = 32768.0;

fn hash(c: vec3i) -> u32 {
  let u = bitcast<vec3u>(c);
  let lo = (u.x & 3u) | ((u.y & 3u) << 2u) | ((u.z & 3u) << 4u);
  let h = (u.x * 73856093u) ^ (u.y * 19349663u) ^ (u.z * 83492791u);
  return ((h & ~63u) | lo) & p.mask;
}
fn cell(i: u32) -> vec3i { return vec3i(floor(pos[i].xyz * p.invSupport)); }
fn free(i: u32) -> bool { return i < p.count && i % p.verts != 0u && pos[i].w > 0.0; }
fn tangent(i: u32) -> vec3f {
  let end = select(i + 1u, i, i % p.verts == p.verts - 1u);
  let t = pos[end].xyz - pos[i-1u].xyz;
  return t * inverseSqrt(max(dot(t, t), 1e-16));
}
fn bounded(v: vec3f) -> vec3f {
  return v * min(1.0, p.cap / max(length(v), 1e-9));
}

@compute @workgroup_size(${VOLUME_THREADS})
fn clear(@builtin(global_invocation_id) gid: vec3u) {
  let i = gid.x;
  if (i <= p.mask) {
    atomicStore(&buckets[i].head, END);
    atomicStore(&buckets[i].count, 0u);
  }
  if (i == 0u) {
    atomicStore(&stats.overflow, 0u);
    atomicStore(&stats.dropped, 0u);
    atomicStore(&stats.compressed, 0u);
    atomicStore(&stats.peak, 0u);
    atomicStore(&stats.changed, 0u);
  }
}

@compute @workgroup_size(${VOLUME_THREADS})
fn insert(@builtin(global_invocation_id) gid: vec3u) {
  let i = gid.x;
  if (!free(i)) { return; }
  let b = hash(cell(i));
  let count = atomicAdd(&buckets[b].count, 1u);
  if (count >= LIMIT) {
    if (count == LIMIT) { atomicAdd(&stats.overflow, 1u); }
    atomicAdd(&stats.dropped, 1u);
    return;
  }
  samples[i].next = atomicExchange(&buckets[b].head, i);
}

// The kernel gives each nearby free vertex of another guide a C2 weight.
// Store only a scalar rest value, never a positional target. Rigid motion
// of a groom leaves this reference unchanged.
const LANES = ${VOLUME_LANES}u;
const THREADS = ${VOLUME_THREADS}u;
var<workgroup> partial: array<vec3i, THREADS>;

// Keep the same x dispatch as insert. The extra workgroups in y
// divide its block of 64 points into strips of eight.
fn pointIndex(group: vec3u, lane: u32) -> u32 {
  return group.x * THREADS + (group.y * THREADS + lane) / LANES;
}

fn gather(i: u32, force: bool, first: u32) -> vec3i {
  let start = cell(i) - vec3i(1);
  let a = pos[i];
  var count = 0u;
  var total = vec3i(0);
  // Each lane streams every eighth bucket, advancing independently.
  var j = END;
  var c = i32(first);
  loop {
    if (j == END) {
      if (c >= 27) { break; }
      let offset = vec3i(c % 3, (c / 3) % 3, c / 9);
      j = atomicLoad(&buckets[hash(start + offset)].head);
      c += i32(LANES);
    } else {
      let d = (a.xyz - pos[j].xyz) * p.invSupport;
      let r = 1.0 - dot(d, d);
      if (r > 0.0 && i / p.verts != j / p.verts) {
        let q = u32(round(r * r * r * SCALE));
        if (force) {
          // Symmetric shares keep the internal impulses equal and opposite
          // up to fixed point rounding, even on unequal-mass guides.
          let share = min(a.w, pos[j].w) / a.w;
          let w = (f32(q) / SCALE) / max(0.5, max(samples[i].density, samples[j].density));
          let push = 2.0 * p.pressure * (samples[i].compression + samples[j].compression) * d;
          let relative = samples[j].velocity - samples[i].velocity;
          let s = samples[i].tangent;
          let t = samples[j].tangent;
          // Average the tangent projectors. Axial slip gets 15% of the
          // transverse coupling between two parallel guides.
          let flow = relative - 0.425 * (dot(relative, s) * s + dot(relative, t) * t);
          let delta = bounded(push + p.exchange * flow);
          total += vec3i(round(delta * (w * share * SCALE / p.cap)));
        } else {
          count += q;
        }
      }
      j = samples[j].next;
    }
  }
  return select(vec3i(i32(count)), total, force);
}

// All lanes, including pinned and out-of-range points, reach the barrier.
// The first lane of each point adds the bounded integers before any f32
// conversion. Only this lane may update a sample, velocity or counter.
fn neighbours(i: u32, lane: u32, force: bool, enabled: bool) -> vec3i {
  if (enabled) { partial[lane] = gather(i, force, lane % LANES); }
  workgroupBarrier();
  if (!enabled || lane % LANES != 0u) { return vec3i(0); }
  var sum = partial[lane];
  for (var k = 1u; k < LANES; k++) { sum += partial[lane + k]; }
  return sum;
}

@compute @workgroup_size(${VOLUME_THREADS})
fn reference(@builtin(workgroup_id) group: vec3u, @builtin(local_invocation_index) lane: u32) {
  let i = pointIndex(group, lane);
  let dropped = atomicLoad(&stats.dropped);
  if (i == 0u && lane == 0u) { atomicStore(&stats.restDropped, dropped); }
  let enabled = free(i) && dropped == 0u;
  let sum = neighbours(i, lane, false, enabled);
  if (enabled && lane % LANES == 0u) { samples[i].rest = f32(sum.x) / SCALE; }
}

fn saturated() -> bool { return atomicLoad(&stats.dropped) != 0u || atomicLoad(&stats.restDropped) != 0u; }

@compute @workgroup_size(${VOLUME_THREADS})
fn measure(@builtin(workgroup_id) group: vec3u, @builtin(local_invocation_index) lane: u32) {
  let i = pointIndex(group, lane);
  let enabled = free(i) && !saturated();
  let sum = neighbours(i, lane, false, enabled);
  if (!enabled || lane % LANES != 0u) { return; }
  let rho = f32(sum.x) / SCALE;
  samples[i].velocity = vel[i].xyz;
  samples[i].tangent = tangent(i);
  samples[i].density = rho;
  // Small dead band keeps authored clumps quiet through f32 roundoff.
  let excess = rho - (1.03 * samples[i].rest + 0.01);
  let compression = select(0.0, max(0.0, excess) / max(0.5, rho), p.pressure > 0.0);
  samples[i].compression = compression;
  if (compression > 0.0) {
    atomicAdd(&stats.compressed, 1u);
    atomicMax(&stats.peak, bitcast<u32>(compression));
  }
}

fn breeze(x: vec3f) -> vec3f {
  if (p.curl == 0.0) { return p.wind; }
  // Each component is independent of its own coordinate, hence zero
  // divergence. The phase is caller driven, never a hidden frame count.
  let gust = sin(x.yzx * vec3f(23, 19, 13) + x.zxy * vec3f(12, -11, 16)
                 + vec3f(1, -2, 3) * p.phase);
  return p.wind + (0.577350269 * p.curl) * gust;
}

@compute @workgroup_size(${VOLUME_THREADS})
fn applyVolume(@builtin(workgroup_id) group: vec3u, @builtin(local_invocation_index) lane: u32) {
  let i = pointIndex(group, lane);
  let sum = neighbours(i, lane, true, free(i) && !saturated());
  if (lane % LANES == 0u && free(i)) {
    applyChange(i, vec3f(sum) * (p.cap / SCALE));
  }
}

@compute @workgroup_size(${VOLUME_THREADS})
fn dragOnly(@builtin(global_invocation_id) gid: vec3u) {
  if (free(gid.x)) { applyChange(gid.x, vec3f(0)); }
}

fn applyChange(i: u32, internal: vec3f) {
  let old = vel[i];
  var change = internal;
  if (p.drag > 0.0) {
    let relative = breeze(pos[i].xyz) - (old.xyz + change);
    let t = tangent(i);
    change += p.drag * (relative - 0.85 * dot(t, relative) * t);
  }
  if (any(change != vec3f(0))) {
    vel[i] = vec4f(old.xyz + bounded(change), old.w);
    atomicAdd(&stats.changed, 1u);
  }
}
`;
