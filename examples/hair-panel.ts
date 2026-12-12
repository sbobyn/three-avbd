import { A_MAX_GUIDES, type Settings } from './hair-scene.ts';

// The page keeps the orbit target in the clear area of the canvas. Scale the
// projection, not the camera distance, so a resize preserves the user's zoom.
export function hairFrame(width: number, height: number, panel: { right: number; bottom: number }, open: boolean) {
  const w = Math.max(1, width), h = Math.max(1, height);
  const left = open && w > 780 ? panel.right : 0;
  const top = open && w <= 780 ? panel.bottom : 0;
  const zoom = Math.min(1, Math.max(1, w - left) / (.82 * h), Math.max(1, h - top) / h);
  return { w, h, left, top, zoom };
}

// A method, style and guide count may all change during the same async build.
// Compose the next request from the pending values before applying the cap.
export function nextHairSettings(current: Settings, pending: Settings | null, patch: Partial<Settings>): Settings {
  const next = { ...(pending ?? current), ...patch };
  if (next.method === 'A') next.guides = Math.min(next.guides, A_MAX_GUIDES);
  return next;
}
