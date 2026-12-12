import type { ParamKey, View } from './jelly-pour-params.ts';

export const settings: Record<ParamKey, [string, string]> = {
  youngs: ['Firmness', 'Lower for a soft wobble, higher for a firmer bite. This is Young’s modulus.'],
  poisson: ['Keep volume', 'Higher values make jelly spread sideways instead of shrinking when squashed. This is Poisson’s ratio.'],
  friction: ['Grip', 'Increase to resist sliding against the tray and other sweets.'],
  damping: ['Wobble decay', 'Higher values calm motion faster. The first use may pause briefly to prepare the shader.'],
  density: ['Density', 'Makes the same size sweet heavier. At the same firmness, a denser jelly sags more under gravity.'],
  radius: ['Contact size', 'Radius of each collision particle relative to cell width. Smaller particles can leave gaps.'],
  margin: ['Overlap', 'Allowed overlap between sweets as a fraction of particle radius. Does not change the plate.'],
  iterations: ['Solve passes', 'More passes per step can steady stiff jelly and deep piles but cost more GPU time.'],
  opacity: ['Opacity', 'Higher values transmit less light through the glaze. Changes appearance only.'],
  strain: ['Colour range', 'Smaller percentages reveal subtler volume changes in the strain view.'],
};
export const views: Record<View, string> = {
  surface: 'Moulded jelly. The ridges follow a soft cube inside each sweet.',
  particles: 'Collision particles. Each sweet has 64 small spheres.',
  tets: 'The edges of the 135 tetrahedra inside each sweet.',
  strain: 'The cube inside each mould. Blue shows compression and red shows expansion.',
};

export function addHelp(node: HTMLElement, message: string) {
  const tooltip = document.getElementById('tooltip')!;
  const control = node.querySelector('input') ?? node;
  control.setAttribute('aria-description', message);
  const hide = () => { tooltip.hidden = true; };
  const show = () => {
    const box = node.getBoundingClientRect();
    tooltip.textContent = message;
    tooltip.hidden = false;
    const x = node.closest('aside')!.getBoundingClientRect().right + 10;
    const fits = x + tooltip.offsetWidth < innerWidth - 8;
    tooltip.style.left = Math.max(8, fits ? x : Math.min(box.left, innerWidth - tooltip.offsetWidth - 8)) + 'px';
    const y = fits ? box.top : box.bottom + 6;
    tooltip.style.top = Math.max(8, y + tooltip.offsetHeight > innerHeight ? box.top - tooltip.offsetHeight - 6 : y) + 'px';
  };
  node.addEventListener('pointerenter', show);
  node.addEventListener('pointerleave', hide);
  node.addEventListener('pointerdown', hide);
  control.addEventListener('focus', show);
  control.addEventListener('blur', hide);
  control.addEventListener('keydown', event => { if (event.key === 'Escape') hide(); });
}
