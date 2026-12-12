// The hair viewer's look controls (STE-3657): the render-time strands, their styling and shading, the cage, the head
// and the coarse hair mesh. Sliders write the shared look uniforms directly (no rebuild); the coarse mesh rebuilds.

import { HAIR_COLOURS } from './hair-look-shading.ts';
import { type LookShared, MAX_STRANDS } from './hair-look-strands.ts';

/** How the hair is drawn: render-time strands as lines or ribbons, or the old line meshes (the Draw select). */
export type LookMode = 'lines' | 'ribbons' | 'off';
export interface LookState { mode: LookMode; strands: number; cage: boolean; head: boolean; coarse: boolean }

/** A slider on one uniform: label, unit shown, range, and the factor from shown value to uniform value. */
interface Slider { key: keyof LookShared['look']; label: string; unit: string; min: number; max: number; step: number; value: number; factor: number }
const SLIDERS: Slider[] = [
  { key: 'width', label: 'Ribbon width', unit: 'mm', min: 0.05, max: 1, step: 0.05, value: 0.25, factor: 1e-3 },
  { key: 'clump', label: 'Clump', unit: '', min: 0, max: 1, step: 0.05, value: 0.75, factor: 1 },
  { key: 'clumpExp', label: 'Clump root→tip exponent', unit: '', min: 0.1, max: 4, step: 0.1, value: 0.6, factor: 1 },
  { key: 'clumpCells', label: 'Clumps across a bundle', unit: '', min: 1, max: 8, step: 1, value: 3, factor: 1 },
  { key: 'clumpShare', label: 'Strands in clumps', unit: '%', min: 0, max: 100, step: 5, value: 85, factor: 0.01 },
  { key: 'curl', label: 'Curl radius', unit: 'mm', min: 0, max: 15, step: 0.5, value: 4, factor: 1e-3 },
  { key: 'curlExp', label: 'Curl root→tip exponent', unit: '', min: 0.1, max: 4, step: 0.1, value: 1.4, factor: 1 },
  { key: 'curlFreq', label: 'Curl frequency', unit: 'turns/m', min: 2, max: 60, step: 1, value: 18, factor: 1 },
  { key: 'frizz', label: 'Frizz', unit: 'mm', min: 0, max: 10, step: 0.25, value: 2.5, factor: 1e-3 },
  { key: 'frizzExp', label: 'Frizz root→tip exponent', unit: '', min: 0.1, max: 5, step: 0.1, value: 2.5, factor: 1 },
  { key: 'lengthVar', label: 'Length variation', unit: '%', min: 0, max: 60, step: 1, value: 18, factor: 0.01 },
  { key: 'density', label: 'Shadow density', unit: 'hairs/cm', min: 0, max: 40, step: 0.5, value: 9, factor: 100 },
];

/**
 * Fill `root` with the look controls; `changed` runs after any setting that needs the page to act (mode, count,
 * cage, head), `rebuild` after the coarse-mesh switch. Returns the current state (read it at any time).
 */
export function mountLookControls(root: HTMLElement, shared: LookShared, initial: Partial<LookState>, changed: () => void, rebuild: () => void): LookState {
  const state: LookState = { mode: 'lines', strands: 20000, cage: false, head: true, coarse: false, ...initial };
  // The page is told of changes only once this returns (it reads the returned state)
  let ready = false;
  const notify = () => { if (ready) changed(); };
  const row = (html: string) => { const div = document.createElement('div'); div.className = 'row'; div.innerHTML = html; root.append(div); return div; };
  const mode = row(`<label for="lookMode">Hair</label><select id="lookMode">
      <option value="lines">Render-time strands, lines</option><option value="ribbons">Render-time strands, ribbons</option>
      <option value="off">Old line meshes (the Draw setting)</option></select>`).querySelector('select')!;
  mode.value = state.mode;
  const countRow = row(`<label for="lookStrands">Strands</label><input type="range" id="lookStrands" min="1000" max="${MAX_STRANDS}" step="1000"><output></output>`);
  const count = countRow.querySelector('input')!, countText = countRow.querySelector('output')!;
  count.value = String(state.strands);
  const toggles = row(`<label for="lookShading">Shading</label><input type="checkbox" id="lookShading" checked>
      <label for="lookCage">Cage</label><input type="checkbox" id="lookCage">
      <label for="lookHead">Head mesh</label><input type="checkbox" id="lookHead">
      <label for="lookCoarse">Coarse hair mesh (B)</label><input type="checkbox" id="lookCoarse">`);
  const [shading, cage, head, coarse] = [...toggles.querySelectorAll('input')];
  cage.checked = state.cage; head.checked = state.head; coarse.checked = state.coarse;
  const colour = row(`<label for="lookColour">Colour</label><select id="lookColour">${Object.entries(HAIR_COLOURS).map(([k, c]) => `<option value="${k}">${c.label}</option>`).join('')}</select>`).querySelector('select')!;
  colour.value = 'brown';
  const light = row(`<label for="lookLight">Light</label><input type="range" id="lookLight" min="-180" max="180" step="5" value="35"><output></output>`);
  const lightInput = light.querySelector('input')!, lightText = light.querySelector('output')!;
  const sliders = document.createElement('details');
  sliders.innerHTML = '<summary>Styling and shadow sliders</summary>';
  root.append(sliders);
  for (const s of SLIDERS) {
    const div = document.createElement('div');
    div.className = 'row';
    div.innerHTML = `<label>${s.label}</label><input type="range" min="${s.min}" max="${s.max}" step="${s.step}" value="${s.value}"><output></output>`;
    sliders.append(div);
    const input = div.querySelector('input')!, out = div.querySelector('output')!;
    const apply = () => {
      const value = Number(input.value);
      (shared.look[s.key] as { value: number }).value = value * s.factor;
      out.value = `${value}${s.unit ? ` ${s.unit}` : ''}`;
    };
    input.addEventListener('input', apply);
    apply();
  }
  const update = () => {
    state.mode = mode.value as LookMode;
    state.strands = Number(count.value);
    state.cage = cage.checked;
    state.head = head.checked;
    countText.value = `${state.strands.toLocaleString('en-US')} × 32 points`;
    shared.look.shaded.value = shading.checked ? 1 : 0;
    notify();
  };
  for (const el of [mode, count, cage, head, shading]) el.addEventListener('input', update);
  coarse.addEventListener('change', () => { state.coarse = coarse.checked; rebuild(); });
  colour.addEventListener('change', () => shared.look.hair.load(colour.value));
  // The light circles the head at 50° elevation: 0° is from the front (+z, where the camera starts), ±180° from behind
  const aim = () => {
    const a = (Number(lightInput.value) * Math.PI) / 180, e = (50 * Math.PI) / 180;
    shared.look.toLight.value.set(Math.cos(e) * Math.sin(a), Math.sin(e), Math.cos(e) * Math.cos(a)).normalize();
    lightText.value = `${lightInput.value}° around`;
    notify();
  };
  lightInput.addEventListener('input', aim);
  aim();
  update();
  ready = true;
  return state;
}
