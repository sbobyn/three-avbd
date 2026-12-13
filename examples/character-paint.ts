import { Vector3, type Mesh } from 'three';
import type { CharacterRegion } from 'three-avbd/cook';

type Pins = Exclude<CharacterRegion, { kind: 'rigid' }>['pins'];

// Paint a sphere on the selected rest mesh only. UV duplicates at the same point move together.
export function paint(mesh: Mesh, pins: Pins, center: Vector3, radius: number, bone: string, weight: number): Pins {
  const p = mesh.geometry.attributes.position, v = new Vector3();
  const hit = new Set<number>();
  let closest = -1, best = Infinity;
  for (let i = 0; i < p.count; i++) {
    const d = v.fromBufferAttribute(p, i).distanceToSquared(center);
    if (d <= radius * radius) hit.add(i);
    if (d < best) { best = d; closest = i; }
  }
  if (!hit.size && closest >= 0) {
    const point = new Vector3().fromBufferAttribute(p, closest);
    for (let i = 0; i < p.count; i++) if (v.fromBufferAttribute(p, i).equals(point)) hit.add(i);
  }
  const result = pins.map(pin => ({ ...pin, vertices: pin.vertices.filter(i => !hit.has(i)) }))
    .filter(pin => pin.vertices.length);
  if (weight > 0) {
    const group = result.find(pin => pin.bone === bone && (pin.weight ?? 1) === weight);
    if (group) group.vertices.push(...hit);
    else result.push({ bone, weight, vertices: [...hit] });
  }
  return result;
}
