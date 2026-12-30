// A lab preset references the exact normalized geometry in part order. It does not
// contain a GLB, a snapshot of the current poses, or a cooked collider sidecar.
import { sceneAssetHash } from 'three-avbd';
import { modes, type Mode, type readProps } from './mesh-import.ts';

export type Part = Awaited<ReturnType<typeof readProps>>[number];
export type Tuning = { mode: Mode; density: number; friction: number };
export const presetBytes = 32 * 1024;
const format = 'three-avbd.mesh-lab/1';

export function defaultTuning(mode: Mode): Tuning {
  return { mode, density: mode === 'cloth' ? .3 : mode === 'soft' ? 500 : 1, friction: .5 };
}

export function validateTuning(settings: Tuning[]) {
  for (const [i, entry] of settings.entries()) {
    if (!entry || !modes.includes(entry.mode)) throw new Error('Unknown mode on part ' + (i + 1));
    const { density, friction } = entry;
    if (!Number.isFinite(density) || density < .01 || density > 10000)
      throw new Error('Part ' + (i + 1) + ' needs density between 0.01 and 10,000');
    if (!Number.isFinite(friction) || friction < 0 || friction > 2)
      throw new Error('Part ' + (i + 1) + ' needs friction between 0 and 2');
  }
  if (settings.every(s => s.mode === 'skip')) throw new Error('Choose a physics mode for at least one part');
  if (settings.some(s => s.mode === 'hull') && settings.some(s => s.mode === 'capsule'))
    throw new Error('Choose hulls or capsules in one world');
}

function hash(part: Part) {
  const g = part.geometry;
  return sceneAssetHash({ type: 'mesh', positions: g.attributes.position.array, indices: g.index?.array });
}

export function savePreset(parts: Part[], settings: Tuning[]) {
  if (parts.length !== settings.length) throw new Error('Part count mismatch');
  validateTuning(settings);
  return JSON.stringify({ format, parts: parts.map((part, i) => ({ hash: hash(part), ...settings[i] })) }, null, 2);
}

export function readPreset(parts: Part[], text: string): Tuning[] {
  if (text.length > presetBytes) throw new Error('Settings file too large');
  const doc = JSON.parse(text);
  if (doc?.format !== format || !Array.isArray(doc.parts) || doc.parts.length !== parts.length)
    throw new Error('Choose a mesh lab preset for the loaded asset');
  const settings = parts.map((part, i) => {
    const record = doc.parts[i];
    if (record?.hash !== hash(part)) throw new Error('Geometry differs at part ' + (i + 1) + '. Load the matching asset first.');
    return { mode: record.mode, density: record.density, friction: record.friction };
  });
  validateTuning(settings);
  return settings;
}
