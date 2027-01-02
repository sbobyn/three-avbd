// Uses the car example's CC0 recordings (car/sounds/CREDITS.md). The motor and airflow
// follow the moving cap. Contact sounds come from the same observations as the plot.
import { DT, type Sample } from './force-plate-scene.ts';

const clips = [
  new URL('./car/sounds/metal-impact-container-1-1-569409.mp3', import.meta.url),
  new URL('./car/sounds/step-metal-2.mp3', import.meta.url),
  new URL('./car/sounds/metal-dent-2.mp3', import.meta.url),
];

export async function createPressSound(ctx: BaseAudioContext) {
  const [body, rim, latch] = await Promise.all(clips.map(async url => {
    const response = await fetch(url);
    if (!response.ok) throw new Error('Could not load the press sounds');
    return ctx.decodeAudioData(await response.arrayBuffer());
  }));
  const out = ctx.createDynamicsCompressor();
  out.threshold.value = -17;
  out.ratio.value = 4;
  out.attack.value = 0.002;
  out.release.value = 0.12;
  out.connect(ctx.destination);
  const air = ctx.createBufferSource(), buffer = ctx.createBuffer(1, ctx.sampleRate * 2, ctx.sampleRate);
  let seed = 47;
  const data = buffer.getChannelData(0);
  for (let i = 0; i < data.length; i++) {
    seed = (Math.imul(1664525, seed) + 1013904223) >>> 0;
    data[i] = seed / 2147483648 - 1;
  }
  air.buffer = buffer;
  air.loop = true;
  const vent = ctx.createBiquadFilter(), hiss = ctx.createGain();
  vent.type = 'bandpass';
  vent.Q.value = 1.4;
  hiss.gain.value = 0;
  const port = ctx.createStereoPanner();
  port.pan.value = 0.28;
  air.connect(vent).connect(hiss).connect(port).connect(out);
  air.start();
  const drive = ctx.createOscillator(), winding = ctx.createGain(), cutoff = ctx.createBiquadFilter();
  drive.type = 'sawtooth';
  cutoff.frequency.value = 470;
  winding.gain.value = 0;
  const motor = ctx.createStereoPanner();
  motor.pan.value = -0.22;
  drive.connect(cutoff).connect(winding).connect(motor).connect(out);
  drive.start();
  const play = (clip: AudioBuffer, when: number, level: number, rate: number) => {
    const src = ctx.createBufferSource(), gain = ctx.createGain();
    src.buffer = clip;
    src.playbackRate.value = rate;
    gain.gain.value = level;
    src.connect(gain).connect(out);
    src.start(when);
  };
  let previous: number | undefined;
  return (sample: Sample, when: number) => {
    const speed = Math.abs(sample.cap - (previous ?? sample.cap)) / DT;
    previous = sample.cap;
    const power = Math.min(1, sample.load / 70);
    const glide = (param: AudioParam, value: number) => param.setTargetAtTime(value, when, 0.035);
    glide(vent.frequency, 620 + speed * 1120);
    glide(hiss.gain, speed * 0.3);
    glide(drive.frequency, 74 + speed * 42 - power * 10);
    glide(winding.gain, speed * 0.062 + power * 0.038);
    if (sample.edge === 'begin') {
      play(body, when, 0.8 * power, 1.42);
      play(rim, when + 0.004, 0.33 * power, 1.28 - 0.13 * power);
    } else if (sample.edge === 'end') play(latch, when, 0.12, 1.25);
  };
}
