// Runs Rapier off the page's main thread, at real time or as near as it gets (rapier-demos.ts).
import { POSE_FLOATS, RapierSide } from './rapier-demos-rapier.ts';
import { demo, type BodySpec } from './rapier-demos-scenes.ts';
import { Pace } from './rapier-demos-pace.ts';

export type ToWorker =
  | { type: 'build'; run: number; id: string; n: number; dt: number; sleep: boolean; spare: number }
  | { type: 'play'; on: boolean }
  | { type: 'steps'; count: number }
  | { type: 'add'; body: BodySpec }
  | { type: 'poses'; buffer: Float32Array<ArrayBuffer> };
export type FromWorker =
  | { type: 'built'; run: number }
  | { type: 'poses'; run: number; buffer: Float32Array<ArrayBuffer>; steps: number; ms: number; pace: number }
  | { type: 'error'; run: number; message: string };

const post = (m: FromWorker, move: Transferable[] = []) => (self as unknown as Worker).postMessage(m, move);
let side: RapierSide | null = null, run = 0, playing = false, extra = 0, room = 0;
let pace = new Pace(1 / 60);
let buffers: Float32Array<ArrayBuffer>[] = [];
let queued = false, timer: ReturnType<typeof setTimeout> | undefined;

// An immediate task that still lets messages in, unlike a 4 ms setTimeout
const soon = new MessageChannel();
soon.port1.onmessage = () => { queued = false; loop(); };
const again = () => { if (!queued) { queued = true; soon.port2.postMessage(0); } };

function show(): void {
  const buffer = buffers.pop();
  if (!side || !buffer) return;
  side.poses(buffer);
  post({ type: 'poses', run, buffer, steps: side.steps, ms: pace.ms, pace: pace.rate }, [buffer.buffer]);
}
function loop(): void {
  clearTimeout(timer);
  if (!side) return;
  if (extra > 0) {
    extra--;
    pace.stepped(side.step());
    if (extra === 0) show();
    again();
  } else if (playing) {
    const now = performance.now();
    if (pace.due(now) > 0) {
      pace.stepped(side.step());
      show();
      again();
    } else timer = setTimeout(loop, 2);
  }
}

self.onmessage = async ({ data }: MessageEvent<ToWorker>) => {
  try {
    if (data.type === 'build') {
      run = data.run;
      side?.destroy();
      side = null;
      playing = false;
      extra = 0;
      const mine = data.run, made = await RapierSide.create(demo(data.id).build(data.n), data);
      if (mine !== run) { made.destroy(); return; }
      side = made;
      pace = new Pace(data.dt);
      room = side.bodies.length + data.spare;
      buffers = [0, 1, 2].map(() => new Float32Array(room * POSE_FLOATS));
      post({ type: 'built', run });
      show();
    } else if (data.type === 'play') {
      playing = data.on;
      pace.restart(performance.now());
      again();
    } else if (data.type === 'steps') {
      extra += data.count;
      again();
    } else if (data.type === 'add') {
      if (side && side.bodies.length < room) side.add(data.body);
    } else if (data.buffer.length === room * POSE_FLOATS) buffers.push(data.buffer);
  } catch (error) {
    side = null;
    post({ type: 'error', run, message: error instanceof Error ? error.message : String(error) });
  }
};
