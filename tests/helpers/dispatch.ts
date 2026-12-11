// The World's dispatch encoding before 2026-12-11 (STE-3690), when directPrimal became the default without sleep.
// Host-log tests whose pins (fingerprints, module lists) were taken on that encoding request it explicitly, so
// their pins stay as recorded; the default World differs from it only by the direct variants.
export const INDIRECT = { dispatch: { directPrimal: false } } as const;
