// XY projections of public/samples/cargo.glb on M4 Max Dawn, 2026-12-14.
// Every fourth World step at 120 Hz, in millimetres. The gallery never starts a simulation.
// See tests-gpu/cargo.gpu.test.ts for the setup and effect of changing only crate density.
const runs = [
  [
    [-588, 913, 632, 570], [-588, 906, 632, 564], [-588, 889, 632, 546], [-579, 884, 632, 517],
    [-567, 877, 632, 478], [-552, 868, 632, 427], [-534, 858, 632, 366], [-512, 846, 632, 294],
    [-487, 832, 632, 211], [-459, 816, 632, 117], [-427, 798, 632, 66], [-393, 779, 632, 66],
    [-355, 758, 632, 66], [-313, 735, 632, 66], [-269, 710, 632, 65], [-222, 684, 632, 65],
    [-171, 656, 632, 65], [-117, 626, 632, 65], [-58, 612, 632, 65], [2, 587, 632, 65],
    [61, 551, 632, 64], [121, 504, 632, 64], [180, 446, 632, 64], [239, 378, 632, 64],
    [299, 298, 632, 64], [358, 208, 632, 64], [418, 106, 632, 64], [476, 80, 632, 63],
    [509, 82, 651, 63], [534, 82, 677, 63], [557, 81, 700, 63], [578, 81, 721, 63],
    [597, 81, 739, 63], [614, 80, 755, 63], [629, 80, 770, 63], [641, 80, 781, 63],
    [651, 79, 791, 62], [658, 79, 799, 62], [664, 79, 804, 62], [667, 79, 807, 62],
    [667, 78, 807, 62], [667, 78, 807, 62], [667, 78, 807, 62], [667, 78, 807, 62],
    [667, 77, 807, 62], [667, 77, 807, 62], [667, 77, 807, 62], [667, 77, 807, 62],
    [667, 77, 807, 62], [667, 76, 807, 62], [667, 76, 807, 62], [666, 76, 807, 62],
    [666, 76, 807, 61], [666, 76, 807, 61], [666, 76, 807, 61], [666, 75, 807, 61],
    [666, 75, 807, 61], [666, 75, 807, 61], [666, 75, 807, 61], [666, 75, 807, 61],
    [666, 75, 807, 61],
  ],
  [
    [-588, 913, 632, 570], [-588, 906, 632, 564], [-588, 889, 632, 546], [-579, 884, 632, 517],
    [-567, 877, 632, 478], [-552, 868, 632, 427], [-534, 858, 632, 366], [-512, 846, 632, 294],
    [-487, 832, 632, 211], [-459, 816, 632, 117], [-427, 798, 632, 66], [-393, 779, 632, 66],
    [-355, 758, 632, 66], [-313, 735, 632, 65], [-269, 710, 632, 65], [-222, 684, 632, 65],
    [-171, 656, 632, 65], [-117, 626, 632, 65], [-58, 612, 632, 65], [2, 587, 632, 64],
    [61, 551, 632, 64], [121, 504, 632, 64], [180, 446, 632, 64], [239, 378, 632, 64],
    [299, 298, 632, 64], [358, 208, 632, 63], [418, 106, 632, 63], [476, 80, 632, 63],
    [495, 85, 636, 63], [498, 84, 639, 63], [497, 80, 638, 63], [497, 80, 638, 63],
    [497, 80, 638, 63], [497, 79, 638, 63], [497, 79, 638, 63], [497, 79, 638, 62],
    [497, 79, 638, 62], [496, 78, 638, 62], [496, 78, 638, 62], [496, 78, 638, 62],
    [496, 78, 638, 62], [496, 77, 638, 62], [496, 77, 638, 62], [496, 77, 638, 62],
    [496, 77, 638, 62], [496, 77, 638, 62], [496, 76, 638, 62], [496, 76, 638, 62],
    [496, 76, 638, 62], [495, 76, 638, 62], [495, 76, 638, 61], [495, 76, 638, 61],
    [495, 76, 638, 61], [495, 75, 638, 61], [495, 75, 638, 61], [495, 75, 638, 61],
    [495, 75, 638, 61], [495, 75, 638, 61], [495, 75, 638, 61], [495, 75, 638, 61],
    [495, 75, 638, 61],
  ],
];

export function mountCargo(container: HTMLElement) {
  // Side view, 340 pixels per metre. The static ramp stays 0.5 m above the lab floor.
  container.innerHTML = `
    <svg viewBox="0 0 640 404" width="100%" role="img" aria-label="Recorded side view of a ball rolling down a ramp and hitting a crate" style="border-radius:var(--radius);display:block">
      <defs>
        <pattern id="marks" width="34" height="34" patternUnits="userSpaceOnUse" x="286" y="358">
          <path d="M0 34V0H34" fill="none" stroke="#394457" stroke-width="1"/>
        </pattern>
        <radialGradient id="cargo-light" cx=".3" cy=".22" r=".8">
          <stop stop-color="#cdfff3"/><stop offset=".5" stop-color="#4ad9b9"/><stop offset="1" stop-color="#108d86"/>
        </radialGradient>
      </defs>
      <rect width="640" height="404" fill="#141d2a"/>
      <rect width="640" height="358" fill="url(#marks)"/>
      <path fill="#465973" stroke="#91a5c1" d="M51 188V67L243 172V188Z"/>
      <path d="M0 358H640" stroke="#91a5c1"/>
      <circle r="28" fill="url(#cargo-light)"/>
      <g data-crate stroke="#7d3925" stroke-width="3">
        <rect x="-21" y="-24" width="42" height="48" rx="3" fill="#ff9966"/>
        <path d="M-16 -18L16 18M16 -18L-16 18M-16 -18H16V18H-16Z" fill="none"/>
      </g>
      <text x="20" y="387" fill="#d4e1f4" font-family="monospace" font-size="17">RECORDED · 120 Hz · 10 cm grid</text>
      <text data-distance x="620" y="387" text-anchor="end" fill="#ffbf94" font-size="18" font-family="monospace"></text>
    </svg>
    <div class="cargo-actions">
      <button type="button" class="btn">Play impact</button>
      <label>Crate density <select><option>1×</option><option>4×</option></select></label>
    </div>`;
  const ball = container.querySelector('circle')!;
  const crate = container.querySelector('[data-crate]')!;
  const distance = container.querySelector('[data-distance]')!;
  const play = container.querySelector('button')!;
  const density = container.querySelector('select')!;
  let frame = 0;
  function draw(i: number) {
    const samples = runs[density.selectedIndex];
    const [x, y, cx, cy] = samples[i];
    ball.setAttribute('cx', String(286 + x * .34));
    ball.setAttribute('cy', String(358 - y * .34));
    crate.setAttribute('transform', `translate(${286 + cx * .34} ${358 - cy * .34})`);
    distance.textContent = 'Crate travel ' + (cx - samples[0][2]) + ' mm';
  }
  function replay() {
    cancelAnimationFrame(frame);
    const start = performance.now();
    function tick(now: number) {
      const i = Math.min(60, Math.floor(Math.max(0, now - start) * .03));
      draw(i);
      if (i < 60 && container.getClientRects().length) frame = requestAnimationFrame(tick);
      else draw(60);
    }
    frame = requestAnimationFrame(tick);
  }
  play.onclick = replay;
  density.onchange = () => {
    if (!matchMedia('(prefers-reduced-motion: reduce)').matches) replay();
    else { cancelAnimationFrame(frame); draw(60); }
  };
  draw(60);
}
