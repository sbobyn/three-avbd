// The project page (project.html): renders ./roadmap.ts. No solver, Three.js, Rapier or GPU.

import { el, formatDate } from './dom.ts';
import { IN_DEVELOPMENT, lastUpdated, type RoadmapItem, UPCOMING, UPDATE_LOG } from './roadmap.ts';

const REPO = 'https://github.com/sbobyn/three-avbd';

const items = (list: RoadmapItem[]) => el('ul', { class: 'roadmap' }, ...list.map(i => el('li', {}, el('strong', {}, i.title), ' ', el('span', {}, i.detail))));

const updated = document.getElementById('last-updated')!;
updated.replaceChildren(el('time', { datetime: lastUpdated }, formatDate(lastUpdated)));
document.getElementById('in-development')!.replaceChildren(items(IN_DEVELOPMENT));
document.getElementById('upcoming')!.replaceChildren(items(UPCOMING));
document.getElementById('update-log')!.replaceChildren(el('ol', { class: 'log' }, ...UPDATE_LOG.map(e => el('li', {},
  el('time', { datetime: e.date }, formatDate(e.date)),
  el('div', {},
    el('h3', {}, e.title),
    el('p', {}, e.detail),
    e.prs.length ? el('p', { class: 'prs' }, 'Pull requests: ', ...e.prs.flatMap((n, i) => [i ? ', ' : '', el('a', { href: `${REPO}/pull/${n}` }, `#${n}`)])) : null)))));
