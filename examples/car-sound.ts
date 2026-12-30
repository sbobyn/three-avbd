// What examples/car.html sounds like: the engine, the tyres and the road are synthesized, every blow is a recording
// (examples/car/sounds, CC0, credits there; the footsteps are rendered by audio-lab). Works on any audio context at a given time, so a film is mixed from the same cues.
// The engine, the punch and the room are adapted from Three Destruction b799cdd2 (Steven Bobyn, MIT), apps/examples/src/crash/audio.ts.

export type CueKind = 'slam' | 'collapse' | 'concrete' | 'brick' | 'crate' | 'step-dirt' | 'step-stone' | 'step-wood' | 'step-metal';
/** Something struck at a point, `power` 0 to 1. */
export interface Cue { kind: CueKind; at: readonly number[]; power: number }
/** What sounds all the time. `rate`: how fast the scene runs against real time. */
export interface Levels {
  at: readonly number[]; velocity: readonly number[];
  /** Engine speed and load, 0 to 1; road speed and tyre slide in m/s. */
  rev: number; load: number; speed: number; slide: number; rate: number;
  ear: { at: readonly number[]; right: readonly number[] };
}

const files = import.meta.glob<string>('./car/sounds/*.mp3', { eager: true, query: '?url&no-inline', import: 'default' });
const clips = Object.entries(files).map(([path, url]) => ({ name: path.split('/').pop()!, url }));

interface Heard { near: number; pan: number; late: number }
interface Take { offset?: number; length?: number; low?: number; high?: number }

export class CarSound {
  readonly out: GainNode;
  private readonly wet: GainNode;
  private readonly noise: AudioBuffer;
  private readonly bank = new Map<string, AudioBuffer>();
  private seed = 4242;
  private readonly ear: { at: readonly number[]; right: readonly number[] } = { at: [0, 2, -8], right: [-1, 0, 0] };
  private rate = 1;
  private readonly motor: Record<'gain' | 'road' | 'skid' | 'squeal', AudioParam> & { pan: AudioParam; cut: AudioParam; tone: AudioParam; growl: AudioParam; roar: AudioParam; whine: AudioParam };

  readonly ctx: BaseAudioContext;

  constructor(ctx: BaseAudioContext) {
    this.ctx = ctx;
    const trim = ctx.createGain(), master = ctx.createDynamicsCompressor(), soft = ctx.createWaveShaper(), curve = new Float32Array(2049);
    trim.gain.value = 0.6;
    master.threshold.value = -10; master.ratio.value = 4; master.knee.value = 8; master.attack.value = 0.007; master.release.value = 0.2;
    // The last stage rounds peaks off, as a camera's microphone does
    for (let i = 0; i < curve.length; i++) curve[i] = (Math.tanh((i / 1024 - 1) * 1.25) / Math.tanh(1.25)) * 0.86;
    soft.curve = curve; soft.oversample = '2x';
    this.out = ctx.createGain();
    this.out.connect(trim).connect(master).connect(soft).connect(ctx.destination);
    // Open ground: a short, quiet tail
    const room = ctx.createConvolver(), length = Math.floor(ctx.sampleRate * 1.3), ir = ctx.createBuffer(2, length, ctx.sampleRate);
    for (let c = 0; c < 2; c++) { const d = ir.getChannelData(c); for (let i = 0; i < length; i++) d[i] = (this.random() * 2 - 1) * Math.exp((-i / ctx.sampleRate) * 6) * 0.5; }
    room.buffer = ir;
    this.wet = ctx.createGain(); this.wet.gain.value = 0.16;
    this.wet.connect(room).connect(this.out);
    this.noise = ctx.createBuffer(1, ctx.sampleRate * 3, ctx.sampleRate);
    const w = this.noise.getChannelData(0);
    for (let i = 0; i < w.length; i++) w[i] = this.random() * 2 - 1;
    this.motor = this.engine();
    const [wind, band] = [this.loop(1), this.band('lowpass', 340, 0.3)], level = this.gain(0.03);
    wind.connect(band).connect(level).connect(this.out);
  }

  async load(): Promise<void> {
    await Promise.all(clips.map(async ({ name, url }) => { const r = await fetch(url); if (r.ok) this.bank.set(name, await this.ctx.decodeAudioData(await r.arrayBuffer())); }));
  }

  private random(): number { this.seed = (Math.imul(this.seed, 1664525) + 1013904223) >>> 0; return this.seed / 4294967296; }
  private gain(v: number): GainNode { const g = this.ctx.createGain(); g.gain.value = v; return g; }
  private band(type: BiquadFilterType, frequency: number, q: number): BiquadFilterNode { const b = this.ctx.createBiquadFilter(); b.type = type; b.frequency.value = frequency; b.Q.value = q; return b; }
  private loop(rate: number): AudioBufferSourceNode { const s = this.ctx.createBufferSource(); s.buffer = this.noise; s.loop = true; s.playbackRate.value = rate; s.start(0, this.random() * 2); return s; }

  private engine(): CarSound['motor'] {
    const c = this.ctx, cut = this.band('lowpass', 900, 0.7), gain = this.gain(0), pan = c.createStereoPanner();
    cut.connect(gain).connect(pan); pan.connect(this.out); pan.connect(this.wet);
    // Eight cylinders firing unevenly: strong halves of the firing rate
    const real = new Float32Array(20), imag = new Float32Array(20);
    [0, 0.5, 0.75, 0.32, 1, 0.3, 0.42, 0.2, 0.62, 0.16, 0.24, 0.12, 0.36, 0.1, 0.14, 0.08, 0.2].forEach((a, i) => { imag[i] = a * Math.cos(i * 1.7); real[i] = a * Math.sin(i * 1.7); });
    const tone = c.createOscillator(), growl = c.createOscillator(), drive = c.createWaveShaper(), curve = new Float32Array(513);
    tone.setPeriodicWave(c.createPeriodicWave(real, imag)); growl.type = 'sawtooth';
    for (let i = 0; i < 513; i++) curve[i] = Math.tanh((i / 256 - 1) * 3.2 + 0.2) - Math.tanh(0.2);
    drive.curve = curve;
    tone.connect(drive); growl.connect(this.gain(0.22)).connect(drive); drive.connect(cut); tone.start(); growl.start();
    const layer = (source: AudioNode, band: BiquadFilterNode) => { const g = this.gain(0); source.connect(band).connect(g).connect(pan); return g.gain; };
    const roar = this.loop(0.6), road = layer(roar, this.band('bandpass', 1150, 0.35));
    const skid = layer(this.loop(1.2), this.band('bandpass', 2300, 1.4));
    const whine = c.createOscillator(); whine.type = 'sawtooth'; whine.start();
    const squeal = layer(whine, this.band('bandpass', 1250, 5));
    return { gain: gain.gain, pan: pan.pan, cut: cut.frequency, tone: tone.frequency, growl: growl.frequency, road, roar: roar.playbackRate, skid, whine: whine.frequency, squeal };
  }

  private heard(at: readonly number[]): Heard {
    const e = this.ear, d = [0, 1, 2].map((i) => at[i] - e.at[i]), far = Math.hypot(...d) || 1;
    return { near: 1 / (1 + Math.max(0, far - 5) * 0.09), pan: Math.max(-0.8, Math.min(0.8, ((d[0] * e.right[0] + d[2] * e.right[2]) / far) * 0.9)), late: far / 343 };
  }

  /** What sounds all the time, from `when` on. */
  set(l: Levels, when: number): void {
    this.ear.at = l.ear.at; this.ear.right = l.ear.right; this.rate = l.rate;
    const m = this.motor, h = this.heard(l.at), slow = Math.max(0.3, l.rate ** 0.6), glide = (p: AudioParam, v: number, t = 0.03) => p.setTargetAtTime(v, when, t);
    const fire = (34 + l.rev * 140) * slow;
    glide(m.tone, fire); glide(m.growl, fire * 0.5); glide(m.cut, (380 + l.rev * 1300 + l.load * 1700) * slow);
    glide(m.gain, (0.04 + l.rev * 0.08 + l.load * 0.07) * h.near * 1.2); glide(m.pan, h.pan);
    glide(m.road, Math.min(0.26, (l.speed / 26) ** 1.5 * 0.26) * h.near); glide(m.roar, (0.45 + l.speed / 34) * slow);
    glide(m.skid, Math.min(0.26, Math.max(0, l.slide - 0.8) * 0.03) * h.near);
    glide(m.whine, (980 + l.slide * 14) * slow, 0.05); glide(m.squeal, l.slide > 2.5 ? Math.min(0.09, (l.slide - 2.5) * 0.012) * h.near : 0, 0.04);
  }

  private play(name: string, when: number, h: Heard, level: number, rate = 1, { offset = 0, length, low, high }: Take = {}): void {
    const takes = [...this.bank.keys()].filter((k) => k.startsWith(name));
    if (!takes.length || level < 0.004) return;
    const c = this.ctx, s = c.createBufferSource(), g = this.gain(0), p = c.createStereoPanner(), start = when + h.late;
    s.buffer = this.bank.get(takes[Math.floor(this.random() * takes.length)])!;
    s.playbackRate.value = rate * (0.92 + this.random() * 0.16) * Math.max(0.42, this.rate ** 0.5);
    p.pan.value = h.pan;
    g.gain.setValueAtTime(level * h.near, start);
    if (length) { g.gain.setValueAtTime(level * h.near, start + length * 0.5); g.gain.linearRampToValueAtTime(0, start + length); }
    let node: AudioNode = s;
    if (low) node = node.connect(this.band('lowpass', low, 0.7));
    if (high) node = node.connect(this.band('highpass', high, 0.7));
    node.connect(g).connect(p); p.connect(this.out); p.connect(this.wet);
    s.start(start, offset);
    if (length) s.stop(start + length + 0.02);
  }

  /** The weight of a blow: a falling low note and a crack of noise. */
  private punch(when: number, h: Heard, power: number): void {
    const c = this.ctx, o = c.createOscillator(), g = this.gain(0), t = when + h.late;
    o.frequency.setValueAtTime(112, t); o.frequency.exponentialRampToValueAtTime(31, t + 0.34);
    g.gain.setValueAtTime(0, t); g.gain.linearRampToValueAtTime(1.1 * power * h.near, t + 0.006); g.gain.exponentialRampToValueAtTime(0.001, t + 0.62);
    o.connect(g).connect(this.out); o.start(t); o.stop(t + 0.65);
    const n = c.createBufferSource(), b = this.band('bandpass', 3000, 0.5), ng = this.gain(0);
    n.buffer = this.noise; b.frequency.setValueAtTime(3000, t); b.frequency.exponentialRampToValueAtTime(380, t + 0.12);
    ng.gain.setValueAtTime(0.9 * power * h.near, t); ng.gain.exponentialRampToValueAtTime(0.001, t + 0.17);
    n.connect(b).connect(ng); ng.connect(this.out); ng.connect(this.wet); n.start(t, this.random() * 2); n.stop(t + 0.2);
  }

  cue({ kind, at, power: p }: Cue, when: number): void {
    const h = this.heard(at), r = () => this.random();
    switch (kind) {
      case 'slam':
        this.punch(when, h, p);
        this.play('metal-landing-large', when, h, 0.75 * p, 0.62); this.play('metal-dent', when + r() * 0.02, h, 0.5 * p, 0.8);
        if (p > 0.4) { this.play('scrap-metal', when + 0.012, h, 0.5 * p, 0.8, { length: 1 }); this.play('metal-impact', when, h, 0.4 * p, 0.74); }
        break;
      case 'collapse':
        this.punch(when, h, p * 0.5);
        this.play('big-falling-debris', when, h, 0.9 * p, 0.9); this.play('smashed-demolished', when + 0.05, h, 0.7 * p, 0.95); this.play('fall-debris', when + 0.12, h, 0.5 * p, 1.1, { high: 220 });
        break;
      case 'concrete':
        this.play(p > 0.5 ? 'stone-impact-rubble' : 'impact-stone', when + r() * 0.012, h, 0.2 + 0.7 * p, 0.62 + 0.2 * r(), p < 0.3 ? { low: 2600 } : {});
        if (p > 0.6) this.play('bricks-stones', when + 0.08, h, 0.35 * p, 0.85, { offset: r() * 2, length: 1.2 });
        break;
      case 'brick':
        this.play(r() < 0.6 ? 'impact-stone' : 'concrete-breaks', when + r() * 0.012, h, 0.16 + 0.55 * p, 0.95 + 0.4 * r());
        if (p > 0.6) this.play('brick-falling', when + 0.05, h, 0.4 * p, 1.05, { length: 1.1 });
        break;
      case 'crate':
        this.play(p > 0.5 ? 'wood-break-planks-single' : 'impact-wood', when + r() * 0.012, h, 0.25 + 0.75 * p, 0.62 + 0.25 * r());
        if (p > 0.7) this.play(r() < 0.5 ? 'wood-break-planks-multiple' : 'wood-impact-multiple', when + 0.03, h, 0.5 * p, 0.85);
        break;
      default:
        // A footfall
        this.play(kind, when, h, 0.1 + 0.3 * p, 0.94 + 0.12 * r());
    }
  }
}
