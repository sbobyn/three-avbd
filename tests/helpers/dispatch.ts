// The World's dispatch encoding before 2026-12-11 (STE-3690), when directPrimal (with directDual, ignored without it)
// became the default without sleep, and skipRigidPrimal the default. Host-log tests whose pins (fingerprints, module
// lists) were taken on that encoding request it explicitly, so their pins stay as recorded.
export const INDIRECT = { dispatch: { directPrimal: false, skipRigidPrimal: false } } as const;
