// Fig. 2 CPU reference. Middle block drop in mm every 10 steps at 60 Hz.
// Keep this preview independent of the solver. tests/gallery-trace.test.ts checks every sample.
export const dropMm = {
  avbd: [
    0, 127, 322, 353, 205, 70, 101, 241, 318, 254, 138, 108, 187, 273, 269, 191,
    134, 159, 229, 260, 224, 167, 155, 196, 238, 235, 196, 167, 179, 214, 231, 214,
    185, 176, 196, 219, 220, 201, 184, 187, 205, 216, 210, 194, 187, 196, 208, 212,
    203, 193, 192, 201, 208, 207, 199, 193, 196, 203, 206, 203, 197, 195, 199, 204,
    204, 201, 197, 197, 201, 203, 203, 199, 197, 199, 201, 203, 201, 199, 198, 200,
    202, 202, 200, 199, 199, 200, 201, 201, 200, 199, 199, 201, 201, 201, 200, 199,
    200, 201, 201, 200, 200, 199, 200, 201, 200, 200, 200, 200, 200, 200, 200, 200,
    200, 200, 200, 200, 200, 200, 200, 200, 200,
  ],
  vbd: [
    0, 20, 122, 327, 580, 818, 1024, 1189, 1306, 1368, 1372, 1320, 1214, 1059, 863, 635,
    388, 132, -105, -234, -128, 257, 849, 1455, 1996, 2448, 2788, 3001, 3076, 3012, 2810, 2483,
    2047, 1523, 937, 318, -298, -773, -945, -793, -328, 425, 1346, 2225, 3001, 3637, 4103, 4377,
    4447, 4309, 3973, 3455, 2781, 1985, 1106, 187, -705, -1411, -2062, -2646, -2967, -2973, -2665, -2050,
    -1175, -124, 1172, 2487, 3685, 4708, 5506, 6043, 6293, 6245, 5904, 5287, 4426, 3363, 2152, 852,
    -471, -1675, -2733, -2965, -2635, -2001, -1112, -72, 1198, 2480, 3644, 4636, 5407, 5921, 6155, 6097,
    5754, 5142, 4293, 3248, 2061, 789, -502, -1665, -2676, -2955, -2606, -1954, -1054, 18, 1320, 2615,
    3786, 4777, 5540, 6041, 6255, 6173, 5801, 5159, 4279,
  ],
} as const;

export function initTrace(showroom: HTMLElement) {
  // Replay recorded samples only. No timer until the visitor requests playback.
  const time = showroom.querySelector<HTMLInputElement>('#time')!;
  const playTrace = showroom.querySelector<HTMLButtonElement>('#play-trace')!;
  const last = dropMm.avbd.length - 1;
  time.max = String(last);
  const x = (i: number) => 44 + 480 * i / last;
  const y = (mm: number) => 74 + 18 * mm / 1000;
  const methods = ['avbd', 'vbd'] as const;
  for (const method of methods) {
    const points = dropMm[method].map((mm, i) => x(i) + ',' + y(mm)).join(' ');
    document.getElementById(method + '-line')!.setAttribute('points', points);
  }
  let timer: number | undefined;
  function scrub(i: number) {
    time.value = String(i);
    const stamp = (i / 6).toFixed(2) + ' s';
    document.getElementById('stamp')!.textContent = stamp;
    const cursor = document.getElementById('cursor')!;
    cursor.setAttribute('x1', String(x(i)));
    cursor.setAttribute('x2', String(x(i)));
    const values = methods.map(method => {
      const mm = dropMm[method][i];
      const point = document.getElementById(method + '-point')!;
      point.setAttribute('cx', String(x(i)));
      point.setAttribute('cy', String(y(mm)));
      const label = (mm / 1000).toFixed(3) + ' m';
      document.getElementById(method + '-drop')!.textContent = label;
      return method.toUpperCase() + ' ' + label;
    });
    time.setAttribute('aria-valuetext', [stamp, ...values].join(', '));
    playTrace.textContent = timer !== undefined ? 'Pause' : i === last ? 'Replay' : 'Play';
  }
  function pauseTrace() {
    if (timer === undefined) return;
    window.clearInterval(timer);
    timer = undefined;
    scrub(time.valueAsNumber);
  }
  time.addEventListener('input', () => { pauseTrace(); scrub(time.valueAsNumber); });
  playTrace.addEventListener('click', () => {
    if (timer !== undefined) return pauseTrace();
    timer = window.setInterval(() => {
      scrub(time.valueAsNumber + 1);
      if (time.valueAsNumber === last) pauseTrace();
    }, 1000 / 6);
    scrub(time.valueAsNumber === last ? 0 : time.valueAsNumber);
  });
  document.addEventListener('visibilitychange', () => { if (document.hidden) pauseTrace(); });
  scrub(last);
  return pauseTrace;
}
