// CPU lifetime bookkeeping; the watch word reserves bit 31 for reporting.
export const MAX_BODY_ID = 0x7fffffff;

export class BodyIds {
  private next = 1;
  get remaining(): number { return MAX_BODY_ID - this.next + 1; }
  allocate(): number {
    if (this.next > MAX_BODY_ID) throw new Error('Body lifetime IDs exhausted');
    return this.next++;
  }
}

export function assertOwner(world: unknown, body: { world: unknown }): void {
  if (body.world !== world) throw new Error('Body belongs to another world');
}

export function sameReadStep(submitted: number, reading: number): boolean {
  return submitted === reading;
}

/** Keep removed identities through the next step's end pass, not merely the next read.
 * Eviction forgets an identity; loss is counted per unverifiable event, not per eviction. */
export class RetiredBodies<T extends { id: number; index: number }> {
  private readonly slots = new Map<number, { body: T; step: number }[]>();
  private readonly capacity: number;
  constructor(capacity = 8) { this.capacity = capacity; }
  retire(body: T, step: number): void {
    const list = this.slots.get(body.index) ?? [];
    list.push({ body, step });
    if (list.length > this.capacity) list.shift();
    this.slots.set(body.index, list);
  }
  snapshot(live: readonly T[]): Map<number, T> {
    const result = new Map(live.map(body => [body.id, body]));
    for (const list of this.slots.values()) for (const { body } of list) result.set(body.id, body);
    return result;
  }
  /** @internal World.save. Keep the original ID/step pairs readable by older builds. */
  snapshotEntries(): { retired: [number, number][]; retiredSlots?: number[] } {
    const retired: [number, number][] = [], retiredSlots: number[] = [];
    for (const [slot, list] of this.slots) for (const { body, step } of list) {
      retired.push([body.id, step]);
      retiredSlots.push(slot);
    }
    return retired.length ? { retired, retiredSlots } : { retired };
  }
  /**
   * @internal World.restore: keep only the saved identities (this World's bodies with those IDs,
   * removed the same way), with the saved removal steps. The IDs not found, if any (nothing changed then).
   */
  restoreEntries(saved: readonly [number, number][], slots?: readonly number[]): number[] {
    const step = new Map(saved);
    const found = this.snapshot([]);
    const missing = saved.filter(([id], i) => !found.has(id) || (slots && slots[i] !== found.get(id)!.index)).map(([id]) => id);
    if (missing.length) return missing;
    for (const [index, list] of this.slots) {
      const kept = list.filter(({ body }) => step.has(body.id)).map(({ body }) => ({ body, step: step.get(body.id)! }));
      if (kept.length) this.slots.set(index, kept);
      else this.slots.delete(index);
    }
    return [];
  }
  drain(step: number): void {
    for (const [index, list] of this.slots) {
      const retained = list.filter(entry => entry.step >= step);
      if (retained.length) this.slots.set(index, retained);
      else this.slots.delete(index);
    }
  }
}

/**
 * Ends, begins, then force samples within a step. Events of one step and type keep the order of the read
 * (ContactWatch.read: by the bodies' ids since STE-3772). Resolve before invoking listeners.
 */
export function orderedEvents<T extends { step: number; kind: number }>(events: readonly T[]): T[] {
  return [...events].sort((a, b) => a.step - b.step || b.kind - a.kind);
}
