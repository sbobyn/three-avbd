// Step pacing for the hair viewer (STE-3657): how many steps a frame runs, given the time since the last frame and how
// many frames' steps the GPU still holds. Apart from the page so tests/hair-eval-pacing.test.ts can run it against a
// modelled display and GPU.
//
// Why it changed (2026-12-10). The page ran a frame's steps only once the GPU had finished the last frame's, and it
// counted a frame's time only on a frame that stepped. On a 120 Hz display, B small's step (6.31 ms in the browser) plus
// the callback's way back misses the next frame, so every other frame waited and its 8.3 ms were dropped: one step every
// two frames, ×0.5 real time, whatever the GPU could do (measured ×0.51; side by side ×0.48). Now:
// - time owed accrues on every frame, waiting or not, up to `maxSteps` steps: a wait is made up on the next frame;
// - up to `maxInFlight` frames of steps may be on the GPU (2 on the page), so a step that takes longer than one frame but
//   less than two still runs every frame.
// A GPU slower than real time still gives slow motion, never bigger steps or a growing queue: at most `maxInFlight`
// frames of at most `maxSteps` steps are ever submitted and unfinished.

export interface PacerOptions {
  /** The step (s). */
  dt: number;
  /** Most steps one frame runs, and the most time owed that is kept (in steps). */
  maxSteps: number;
  /** Most frames of steps submitted and not yet finished by the GPU. */
  maxInFlight: number;
}

export class StepPacer {
  private owed = 0;
  private flights = 0;
  private readonly options: PacerOptions;
  constructor(options: PacerOptions) {
    this.options = options;
  }

  /** Frames of steps the GPU has not finished. */
  get inFlight(): number {
    return this.flights;
  }

  /**
   * A frame `seconds` after the last one: the steps to run now. 0 while the GPU holds `maxInFlight` frames of steps or
   * `hold` is set (the caller's own reason to wait); the time still counts, up to `maxSteps` steps.
   */
  frame(seconds: number, hold = false): number {
    const { dt, maxSteps, maxInFlight } = this.options;
    this.owed = Math.min(this.owed + seconds, maxSteps * dt);
    if (hold || this.flights >= maxInFlight) return 0;
    const steps = Math.min(maxSteps, Math.floor(this.owed / dt + 1e-9));
    this.owed -= steps * dt;
    return steps;
  }

  /** `steps` that frame() handed out were not run after all: they are owed again. */
  refund(steps: number): void {
    this.owed = Math.min(this.owed + steps * this.options.dt, this.options.maxSteps * this.options.dt);
  }

  /** A frame's steps were submitted: they are in flight until landed(). */
  submitted(): void {
    this.flights++;
  }

  /** The GPU finished one submitted frame's steps. */
  landed(): void {
    if (this.flights > 0) this.flights--;
  }

  /** Forget the time owed and the steps in flight (a rebuild, a pause, a dropped run). */
  reset(): void {
    this.owed = 0;
    this.flights = 0;
  }
}
