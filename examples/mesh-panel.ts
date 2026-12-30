import { modes, type Mode } from './mesh-import.ts';
import { defaultTuning, savePreset, type Part, type Tuning } from './mesh-settings.ts';

export function meshPanel(changed: () => void) {
  const tools = document.querySelector<HTMLFieldSetElement>('#mesh-tools')!;
  const part = tools.querySelector<HTMLSelectElement>('#part')!;
  const model = tools.querySelector<HTMLSelectElement>('#model')!;
  const density = tools.querySelector<HTMLInputElement>('#density')!;
  const friction = tools.querySelector<HTMLInputElement>('#friction')!;
  const stats = tools.querySelector<HTMLOutputElement>('#part-stats')!;
  const save = tools.querySelector<HTMLButtonElement>('#save-settings')!;
  const colliders = tools.querySelector<HTMLInputElement>('#colliders')!;
  let parts: Part[] = [], settings: Tuning[] = [], reports: string[] = [];
  const current = () => settings[part.selectedIndex];
  for (const mode of modes) model.add(new Option(mode, mode));

  function refresh() {
    const index = part.selectedIndex;
    const { mode, density: rho, friction: mu } = current();
    model.value = mode;
    density.valueAsNumber = rho;
    friction.valueAsNumber = mu;
    density.parentElement!.hidden = mode === 'static' || mode === 'skip';
    friction.parentElement!.hidden = mode === 'skip';
    tools.querySelector('#density-unit')!.textContent = mode === 'cloth' ? 'Surface density · kg/m²' : 'Density · kg/m³';
    stats.value = reports[index] ?? 'Reset or drop to apply edits';
  }

  function edited() {
    reports = [];
    save.disabled = true;
    stats.value = 'Reset or drop to apply edits';
    changed();
  }

  part.onchange = refresh;
  model.onchange = () => {
    const mode = model.value as Mode;
    const old = current();
    // Preserve mass tuning between rigid proxies, never carry kg/m² into kg/m³.
    const sameFamily = (m: Mode) => ['box', 'sphere', 'capsule', 'hull'].includes(m);
    const next = defaultTuning(mode);
    if (sameFamily(mode) && sameFamily(old.mode)) next.density = old.density;
    if (mode !== 'skip') next.friction = old.friction;
    settings[part.selectedIndex] = next;
    edited();
    refresh();
  };
  density.oninput = () => { current().density = density.valueAsNumber; edited(); };
  friction.oninput = () => { current().friction = friction.valueAsNumber; edited(); };
  save.onclick = () => {
    const link = document.createElement('a');
    link.download = 'mesh-lab.json';
    link.href = URL.createObjectURL(new Blob([savePreset(parts, settings)], { type: 'application/json' }));
    link.click();
    setTimeout(() => URL.revokeObjectURL(link.href), 1000);
  };

  return {
    tools, colliders,
    settings: () => settings,
    set(models: Part[], preset = models.map(p => defaultTuning(p.mode))) {
      parts = models;
      settings = preset;
      part.replaceChildren(...models.map(({ name }, i) => new Option((i + 1) + ' · ' + name, String(i))));
      edited();
      refresh();
    },
    select(i: number) {
      if (i < settings.length) part.selectedIndex = i;
      refresh();
    },
    applied(info: string[]) {
      reports = info;
      save.disabled = false;
      refresh();
    },
    dispose() {
      tools.disabled = true;
      part.onchange = model.onchange = density.oninput = friction.oninput = save.onclick = null;
      parts = []; settings = []; reports = [];
    },
  };
}
