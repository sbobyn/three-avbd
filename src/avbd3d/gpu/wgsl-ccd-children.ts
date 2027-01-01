// With both child loops around the conservative advance, a single GPU
// invocation can run 16 × 16 × 40 feature searches. Give each child pair
// one lane. The parent still owns four slots, chosen in child order.
// The second indirect triple is free until stagedArgs writes it for emit.
export const TURN_LANES = 16 * 16;

export function rotationArgsWGSL(code: string): string {
  const site = '  gargs[2] = 1u;';
  if (!code.includes(site)) throw new Error('angular compound CCD: no geometry argument site');
  return code.replace(site, `${site}
  gargs[3] = min(g, 65535u);
  gargs[4] = (g + 65534u) / 65535u;
  gargs[5] = 1u;`);
}

// Share the exact linear fallback, tread keys and stage format of the
// serial variant. Mesh and particle handling stay in geometryContacts.
export function parallelTurnsWGSL(plain: string, serial: string): string {
  const start = serial.indexOf('fn compoundContacts(');
  const cut = (from: string, to: string) => {
    const a = serial.indexOf(from, start);
    const b = serial.indexOf(to, a);
    if (a < 0 || b < 0) throw new Error(`angular compound CCD: missing ${from} to ${to}`);
    return serial.slice(a, b);
  };
  const pads = cut('  // CCD (WC-13): a sweeping body', '  let capacity =');
  const contact = cut('      var ccd = 0.0;', '      var s: u32;').replaceAll('continue;', 'return;');
  const stage = cut('      let at = s * STAGED_VEC4S;', '\n    }\n  }\n  if ((turning');
  const write = '      staging[at] = vec4u(a, b, found.count, ';
  const flags = cut(write, ');').slice(write.length);
  const plainStart = plain.indexOf('  var ha = 0u;', plain.indexOf('fn compoundContacts('));
  if (plainStart < 0 || !stage.includes(write + flags + ');')) throw new Error('angular compound CCD: no staging site');
  return plain.slice(0, plainStart) + '  if (turnFast(a, b)) { return; }\n' + plain.slice(plainStart) + /* wgsl */ `

// Only counts and depths cross lanes. Anchors and features stay local.
var<workgroup> turnGroup: vec4u;
var<workgroup> turnCounts: array<u32, ${TURN_LANES}>;
var<workgroup> turnDepths: array<f32, ${TURN_LANES}>;
var<workgroup> turnSlots: array<u32, ${TURN_LANES}>;
var<workgroup> turnPoints: u32;

fn turnGroupFor(k: u32) -> vec4u {
  let cap = params.pairCapacity;
  if (k >= min(atomicLoad(&counters[C_GEOMETRY_PAIRS]), cap)) { return vec4u(0u); }
  let pr = pairs[cap - 1u - k];
  let a = max(pr.x, pr.y);
  let b = min(pr.x, pr.y);
  let ca = isCompound(a);
  let cb = isCompound(b);
  if ((!ca && !cb) || (!ca && isGeometry(a)) || (!cb && isGeometry(b)) || !turnFast(a, b)) { return vec4u(0u); }
  var na = 1u;
  var nb = 1u;
  if (ca) { na = geometry[u32(SHAPE_GEOMETRY - bodies[a].angVel.w + 0.5)].y; }
  if (cb) { nb = geometry[u32(SHAPE_GEOMETRY - bodies[b].angVel.w + 0.5)].y; }
  return vec4u(a, b, na, nb);
}

fn turnPiece(i: u32, child: u32) -> Piece {
  if (isGeometry(i)) { return childPiece(i, u32(SHAPE_GEOMETRY - bodies[i].angVel.w + 0.5), child); }
  return bodyPiece(i);
}

struct TurnPatch {
  found: Found,
  normal: vec3f,
  flags: u32,
}

fn turnChild(a: u32, b: u32, A: Piece, B: Piece, lane: u32, result: ptr<function, TurnPatch>) {
  let turning = true;
  let particleA = false;
  let particleB = false;
  let pad = 0.0;
${pads}
${contact}
  (*result).found = found;
  (*result).normal = sat.n;
  (*result).flags = ${flags};
  // Low byte for selection, next byte for the swept points sharing a penalty.
  turnCounts[lane] = found.count | ((*result).flags & 0xff00u);
  turnDepths[lane] = depth;
}

// Same strict depth comparison and first-shallowest tie break as the
// serial loop, including the shared penalty after an earlier hit is evicted.
fn retainTurns(count: u32) {
  var kept: array<u32, GEOMETRY_SLOTS>;
  var made = 0u;
  var report = 0u;
  for (var j = 0u; j < count; j++) {
    if (turnCounts[j] == 0u) { continue; }
    if (made < GEOMETRY_SLOTS) {
      kept[made] = j;
      made++;
    } else {
      report = STAGED_SLOTS;
      var low = 0u;
      for (var k = 1u; k < GEOMETRY_SLOTS; k++) {
        if (turnDepths[kept[k]] < turnDepths[kept[low]]) { low = k; }
      }
      if (turnDepths[j] > turnDepths[kept[low]]) { kept[low] = j; }
    }
  }
  if (made == 0u) { return; }
  if (report != 0u) { atomicOr(&counters[C_STAGED], report); }
  let base = atomicAdd(&counters[C_STAGED], made) & STAGED_MASK;
  let capacity = arrayLength(&staging) / STAGED_VEC4S;
  if (base + made > capacity) { atomicOr(&counters[C_OVERFLOW], OVERFLOW_GEOMETRY); }
  for (var s = 0u; s < made && base + s < capacity; s++) {
    let j = kept[s];
    turnSlots[j] = base + s + 1u;
    turnPoints += turnCounts[j] >> 8u;
  }
}

@compute @workgroup_size(${TURN_LANES})
fn turnChildren(@builtin(workgroup_id) group: vec3u, @builtin(local_invocation_index) lane: u32) {
  if (lane == 0u) { turnGroup = turnGroupFor(group.x + 65535u * group.y); }
  let pair = workgroupUniformLoad(&turnGroup);
  let count = pair.z * pair.w;
  if (count == 0u) { return; }
  let a = pair.x;
  let b = pair.y;
  var A: Piece;
  var B: Piece;
  var result: TurnPatch;
  if (lane < count) {
    A = turnPiece(a, lane / pair.w);
    B = turnPiece(b, lane % pair.w);
    turnChild(a, b, A, B, lane, &result);
  }
  workgroupBarrier();
  if (lane == 0u) { retainTurns(count); }
  workgroupBarrier();
  if (turnSlots[lane] == 0u) { return; }
  let s = turnSlots[lane] - 1u;
  let found = result.found;
  var sat: Sat;
  sat.n = result.normal;
  var flags = result.flags;
  if ((flags >> 8u) != 0u) { flags = (flags & 255u) | (turnPoints << 8u); }
  ${serial.includes('fn polyOfPiece(') ? '' : 'let rolling = A.kind != PIECE_BOX || B.kind != PIECE_BOX;'}
${stage.replace(write + flags + ');', write + 'flags);')}
}
`;
}
