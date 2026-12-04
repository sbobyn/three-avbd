// The home page (index.html). Static apart from the feature list, rendered from ./features.ts.
// Never imports the solver, Three.js or Rapier and never requests a GPU device.

import { el } from './dom.ts';
import { FEATURE_GROUPS, FEATURES } from './features.ts';
import { legacyPlaygroundUrl } from './legacy-redirect.ts';

// Old links to the playground at the root (/?scene=...) go on to its new page first
const moved = legacyPlaygroundUrl(location.search, location.hash);
if (moved) {
  location.replace(moved);
} else {
  const target = document.getElementById('feature-groups')!;
  target.replaceChildren(...FEATURE_GROUPS.map(g => {
    const items = FEATURES.filter(f => f.status === g.status);
    return el('section', { class: `feature-group status-${g.status}`, 'aria-labelledby': `fg-${g.status}` },
      el('h3', { id: `fg-${g.status}` }, g.title),
      el('p', { class: 'muted' }, g.blurb),
      el('ul', { class: 'feature-list' }, ...items.map(f => el('li', {},
        el('strong', {}, f.title), ' ', el('span', {}, f.detail),
        f.doc ? el('a', { class: 'more', href: f.doc, 'aria-label': `${f.title}: documentation` }, 'Docs') : null))));
  }));
}
