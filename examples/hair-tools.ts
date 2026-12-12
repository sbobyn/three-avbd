export type HairTool = 'head' | 'grab' | 'comb' | 'wind';

const HELP: Record<HairTool, string> = {
  head: 'Drag the head to swing the hair. Drag the background to orbit or scroll to zoom.',
  grab: 'Drag a lock of hair to pull it. Release to let it fall.',
  comb: 'Sweep through the hair to brush it in the direction you drag.',
  wind: 'Drag across the hair to blow it in the direction you drag.',
};

export function hairTools(onChange: () => void) {
  const buttons = (Object.keys(HELP) as HairTool[]).map(
    (tool) => [tool, document.querySelector<HTMLButtonElement>(`#hair-tool-${tool}`)!] as const,
  );
  const help = document.querySelector<HTMLElement>('#hair-tool-help')!;
  const ring = document.querySelector<HTMLElement>('#hair-tool-cursor')!;
  const listeners = new AbortController();
  let tool: HairTool = 'head';

  const hide = () => { ring.hidden = true; };
  const select = (next: HairTool) => {
    if (tool === next) return;
    tool = next;
    for (const [mode, button] of buttons) button.setAttribute('aria-pressed', String(mode === tool));
    help.textContent = HELP[tool];
    hide();
  };

  for (const [mode, button] of buttons) {
    button.addEventListener('click', () => {
      if (button.disabled || mode === tool) return;
      select(mode);
      onChange();
    }, { signal: listeners.signal });
  }

  return {
    get tool() { return tool; },
    setEnabled(enabled: boolean) {
      for (const [mode, button] of buttons) button.disabled = !enabled && mode !== 'head';
      if (!enabled) {
        const changed = tool !== 'head';
        select('head');
        help.textContent = 'Drag the head to swing the hair. Brush tools require the Strand kernel.';
        if (changed) onChange();
      } else if (tool === 'head') {
        help.textContent = HELP.head;
      }
    },
    cursor(x: number, y: number, radiusPx: number, active: boolean) {
      if (tool === 'head') return;
      const diameter = `${2 * radiusPx}px`;
      ring.style.left = `${x}px`;
      ring.style.top = `${y}px`;
      ring.style.width = diameter;
      ring.style.height = diameter;
      ring.toggleAttribute('data-active', active);
      ring.hidden = false;
    },
    hide,
    dispose() {
      hide();
      listeners.abort();
    },
  };
}
