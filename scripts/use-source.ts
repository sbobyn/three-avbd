// Node: resolve 'three-avbd' and its subpaths to src/lib (scripts/source-entries.ts) instead of build/lib, so
// a library example (which imports the package by name) runs from source and shares one copy of the library
// with code that imports src/lib directly. Load it first: node --import ./scripts/use-source.ts ... (the
// `test` and `test:gpu` scripts do). Without it, Node resolves the package's own name to build/lib (pnpm
// build:lib), a separate and possibly stale copy.
import { registerHooks } from 'node:module';
import { pathToFileURL } from 'node:url';
import { sourceEntries } from './source-entries.ts';

const urls = new Map([...sourceEntries()].map(([specifier, path]) => [specifier, pathToFileURL(path).href]));
registerHooks({
  resolve(specifier, context, next) {
    const url = urls.get(specifier);
    return url ? { url, shortCircuit: true } : next(specifier, context);
  },
});
