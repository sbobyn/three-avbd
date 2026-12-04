// The 3D playground used to be the site root (/). It moved to /playground.html (STE-3693), and
// the root became the home page. Old links such as /?scene=Pyramid&backend=gpu still reach the
// playground: the home page sends a root URL that carries any query parameter the playground
// reads (src/app3d/main.ts) on to /playground.html with the same query and hash.

/** Query parameters the 3D playground reads from its URL (src/app3d/main.ts). */
export const PLAYGROUND_PARAMS = ['scene', 'backend', 'paused', 'shadows', 'ao'] as const;

export const PLAYGROUND_PATH = '/playground.html';

/**
 * Where a home-page URL should go instead, or null to stay. `search` and `hash` are
 * `location.search` and `location.hash`; both are kept unchanged on the new URL. The hash alone
 * never redirects: the playground reads none, and the home page has its own section anchors.
 */
export function legacyPlaygroundUrl(search: string, hash: string): string | null {
  const params = new URLSearchParams(search);
  if (!PLAYGROUND_PARAMS.some(p => params.has(p))) return null;
  return PLAYGROUND_PATH + (search.startsWith('?') ? search : `?${search}`) + hash;
}
