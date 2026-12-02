// The 2D instantiation of the shared topology kernels (../../core/wgsl-topology.ts).

import { makeTopologyWGSL } from '../../core/wgsl-topology.ts';
import { PRELUDE } from './layout.ts';

/** 2D record accessors the topology kernels need (see makeTopologyWGSL). */
const ACCESSORS_2D = /* wgsl */ `
alias TopoItem = Contact;

fn topoCount() -> u32 {
  return min(atomicLoad(&counters[C_CONTACTS]), params.contactCapacity);
}

/** Tells apart a body pair's contacts (up to two per pair in 2D): the contact's feature key. */
fn topoSecondary(i: u32) -> u32 {
  return contacts[i].ids.z;
}

fn dynamicBody(i: i32) -> bool {
  return i >= 0 && bodies[i].shape.z > 0.0;
}

/** A joint takes part unless it was disabled (fracture, released drag). */
fn jointActive(j: u32) -> bool {
  let s = joints[j].stiff;
  return info[j].x != T_NONE && (s.x != 0.0 || s.y != 0.0 || s.z != 0.0);
}
`;

export const topologyWGSL = makeTopologyWGSL(PRELUDE, ACCESSORS_2D);
