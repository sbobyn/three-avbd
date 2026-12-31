// The sound of examples/sweets.html, made here from nothing recorded: a sweet clicks when its motion changes suddenly, and rings
// what it struck: the glass, the wood or another sweet. Works on a live AudioContext and an offline one.
import type { Body } from 'three-avbd';
import { JAR, jarPose, TRAY } from './sweets-scene.ts';

type Struck = 'glass' | 'wood' | 'sweet';
export interface Click { struck: Struck; /** The change in speed, m/s. */ jolt: number; /** -1 left to 1 right. */ pan: number }

/** What each rings with: its tones (Hz), how long the lowest lasts (s) and how loud it is. The jar is full of sweets, which damp it. */
const VOICES: Record<Struck, { tones: number[]; ring: number; loud: number }> = {
  glass: { tones: [1730, 2890, 4380, 6120, 8350], ring: 0.075, loud: 0.62 },
  wood: { tones: [310, 545, 860, 1390, 2260], ring: 0.04, loud: 0.62 },
  sweet: { tones: [2650, 4100, 6700], ring: 0.011, loud: 0.42 },
};
const TAKES = 6;

export class SweetSound {
  readonly out: GainNode;
  private readonly takes: Record<Struck, AudioBuffer[]>;
  private readonly before = new Map<Body, number[]>();
  private readonly ctx: BaseAudioContext;
  private seed = 5;

  constructor(ctx: BaseAudioContext) {
    this.ctx = ctx;
    const level = ctx.createDynamicsCompressor();
    level.threshold.value = -14;
    level.ratio.value = 4;
    level.attack.value = 0.002;
    level.release.value = 0.1;
    level.connect(ctx.destination);
    this.out = ctx.createGain();
    // A small room: a quarter of a second of fading noise
    const room = ctx.createConvolver(), wet = ctx.createGain(), dry = ctx.createGain(), echo = ctx.createBuffer(2, Math.ceil(0.25 * ctx.sampleRate), ctx.sampleRate);
    for (const side of [0, 1]) { const d = echo.getChannelData(side); for (let i = 0; i < d.length; i++) d[i] = (this.rand() * 2 - 1) * Math.exp((-i / d.length) * 6); }
    room.buffer = echo;
    wet.gain.value = 0.22;
    dry.gain.value = 1.7;
    this.out.connect(dry).connect(level);
    this.out.connect(room).connect(wet).connect(level);
    this.takes = Object.fromEntries(Object.entries(VOICES).map(([k, v]) => [k, Array.from({ length: TAKES }, () => this.strike(v.tones, v.ring))])) as Record<Struck, AudioBuffer[]>;
  }

  private rand(): number { return (this.seed = (this.seed * 1664525 + 1013904223) >>> 0) / 2 ** 32; }

  /** One blow: a tick of noise, then the tones, the high ones dying first. No two are tuned alike. */
  private strike(tones: number[], ring: number): AudioBuffer {
    const rate = this.ctx.sampleRate, n = Math.ceil(ring * 7 * rate), buffer = this.ctx.createBuffer(1, n, rate), data = buffer.getChannelData(0);
    const size = 0.93 + 0.14 * this.rand(), parts = tones.map((f, i) => ({ w: 2 * Math.PI * f * size * (0.985 + 0.03 * this.rand()), fall: (1 + 0.55 * i) / ring, much: (0.4 + 0.6 * this.rand()) / (1 + 0.45 * i), at: this.rand() * 6.28 }));
    let most = 0;
    for (let i = 0; i < n; i++) {
      const t = i / rate;
      data[i] = Math.min(1, t / 0.0004) * (parts.reduce((sum, p) => sum + p.much * Math.exp(-t * p.fall) * Math.sin(p.w * t + p.at), 0) + 0.7 * (this.rand() * 2 - 1) * Math.exp(-t / 0.0011));
      most = Math.max(most, Math.abs(data[i]));
    }
    for (let i = 0; i < n; i++) data[i] /= most;
    return buffer;
  }

  /**
   * The blows since the last call, `seconds` of the World's time ago, from the sweets' velocities as last read. `angle`: the jar's
   * tip; `right`: the camera's right, for left and right.
   */
  clicks(sweets: Body[], angle: number, seconds: number, right: readonly number[]): Click[] {
    // The jar tips about z alone; `up` is its axis
    const { at } = jarPose(angle), up = [Math.sin(angle), Math.cos(angle)], found: Click[] = [];
    for (const body of sweets) {
      const v = body.velocity, was = this.before.get(body);
      this.before.set(body, v);
      if (!was || !seconds) continue;
      // Neither lying still nor in free fall
      const dx = v[0] - was[0], dy = v[1] - was[1], dz = v[2] - was[2], jolt = Math.min(Math.hypot(dx, dy, dz), Math.hypot(dx, dy + 9.81 * seconds, dz));
      if (jolt < 0.1) continue;
      const p = body.position, x = p[0] * 100, y = p[1] * 100, z = p[2] * 100, d = [x - at[0], y - at[1], z - at[2]], along = d[0] * up[0] + d[1] * up[1];
      const off = Math.hypot(d[0] - along * up[0], d[1] - along * up[1], d[2]), inJar = along > 0 && along < JAR.height && off < JAR.radius;
      const struck: Struck = inJar && (off > JAR.radius - 1.5 || along < JAR.floor + 1.3) ? 'glass' : y < 1.1 && Math.abs(x) < TRAY.long / 2 + 1 ? 'wood' : 'sweet';
      found.push({ struck, jolt, pan: Math.max(-0.8, Math.min(0.8, (x * right[0] + y * right[1] + z * right[2]) / 24)) });
    }
    return found;
  }

  /** Forget the last velocities: the sweets were put somewhere else. */
  forget(): void { this.before.clear(); }

  /** Play the strongest `clicks`, spread over `spread` seconds from `when`. `speed`: below 1 for slow motion. */
  play(clicks: Click[], when: number, spread: number, speed = 1): void {
    for (const struck of ['glass', 'wood', 'sweet'] as const) {
      const voice = VOICES[struck];
      for (const click of clicks.filter((c) => c.struck === struck).sort((a, b) => b.jolt - a.jolt).slice(0, 4)) {
        const source = this.ctx.createBufferSource(), soft = this.ctx.createBiquadFilter(), gain = this.ctx.createGain(), pan = this.ctx.createStereoPanner(), hard = Math.min(1, click.jolt / 1.4);
        source.buffer = this.takes[struck][Math.floor(this.rand() * TAKES)];
        source.playbackRate.value = speed * (0.94 + 0.12 * this.rand());
        // A soft blow is duller, not only quieter
        soft.frequency.value = 1400 + 15000 * hard;
        gain.gain.value = voice.loud * hard ** 1.4;
        pan.pan.value = click.pan;
        source.connect(soft).connect(gain).connect(pan).connect(this.out);
        source.start(when + spread * this.rand());
      }
    }
  }
}
