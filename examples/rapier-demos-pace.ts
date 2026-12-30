// Keeps a simulation at real time where it can, and says how near it gets (rapier-demos.ts, both sides).

/** Most time (s) a side may owe before the rest is let go, so a slow scene plays slowly instead of freezing. */
const LAG = 0.1;
const WINDOW = 1000;

export class Pace {
  private readonly dt: number;
  private from = 0;
  private done = 0;
  private started = false;
  /** Wall time of each recent step. */
  private at: number[] = [];
  private times: number[] = [];
  private begun = 0;
  constructor(dt: number) { this.dt = dt; }

  /** Start (or start again after a pause) at wall time `now` (ms). */
  restart(now: number): void { this.from = now; this.done = 0; this.at = []; this.begun = now; this.started = true; }

  /** Steps owed at `now`. */
  due(now: number): number {
    if (!this.started) this.restart(now);
    const owed = (now - this.from) / 1000 - this.done * this.dt;
    if (owed > LAG) this.from += (owed - LAG) * 1000;
    return Math.floor(Math.min(owed, LAG) / this.dt + 1e-6);
  }

  /** A step ran, and took `ms` (null: not measured). */
  stepped(ms: number | null, now = performance.now()): void {
    this.done++;
    this.at.push(now);
    if (ms !== null) this.took(ms);
  }
  took(ms: number): void { this.times.push(ms); if (this.times.length > 60) this.times.shift(); }

  /** Mean step time over the last 60 measured (ms); NaN before the first. */
  get ms(): number { return this.times.length ? this.times.reduce((a, b) => a + b, 0) / this.times.length : NaN; }

  /** Simulated seconds per second over the last second; NaN until half a second has run. */
  get rate(): number {
    const now = performance.now();
    while (this.at.length && this.at[0] < now - WINDOW) this.at.shift();
    const span = Math.min(WINDOW, now - this.begun);
    return span < WINDOW / 2 ? NaN : (this.at.length * this.dt * 1000) / span;
  }
}
