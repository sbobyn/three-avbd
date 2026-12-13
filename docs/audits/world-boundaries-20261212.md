# World ownership and extraction order

2026-12-12 · `ste-3003-rc-freeze` · `39fb92feb226970b3064ae8618e11c110dccfefd` · clean at inspection. Source review only. Keep the 0.5 candidate unchanged for this work. Start extraction after the freeze.

## Observed boundaries

[World](../../src/lib/world.ts) owns admission, handle identity, command ordering, readback and destruction. The [public entry](../../src/lib/index.ts) exports its classes and types directly. The [package](../../package.json) exposes six entry points and a separate cooking CLI. The [API map](../API.md) includes older dated snapshots. Line numbers below refer to this review's commit.

```mermaid
flowchart LR
  Client[Three.js app or headless caller] --> W[World]
  Pool[Pool] -->|reserve and acquire| W
  W -->|flush and step| G[GpuSolver3D]
  W -->|after rigid submission| S[Independent strand groups]
  G -->|readback| W
  W -->|stamped state and events| Client
  W <-->|save and restore| Snap[WorldSnapshot]
```

## Ranked risks

These are maintenance risks inferred from source. No runtime failure was reproduced.

| Priority | Evidence and failure scenario | Benefit and cost of isolating it | Confidence |
|---|---|---|---|
| 1 | `beginRead` and `readCovers` (5950–6071) capture slots, write version, step and joint placement. Sharing a pending read by slot alone could publish an earlier occupant's data after reuse. | High benefit from explicit coverage tests. High cost to move asynchronous ownership. | High |
| 2 | `save`, `restore`, `assertSnapshotable` and `fingerprint` (4934–5290) span mutable domains. A new field could be saved without matching compatibility checks. Active independent strands, SDF and an unread retired contact watch block snapshots. | High benefit from colocating each domain's fingerprint fields. Medium cost to preserve exact ordering. | High |
| 3 | `WorldOptions` (73–522), constructor (2012) and `create` (2186) cross validation and allocation. Both the factory and constructor evaluate sleep and adaptive capacity. A new default applied at only one site could admit a configuration with a different storage cost. | Clearer policy ownership at low extraction cost. No measured speed benefit. | Medium |

## Proposed sequence

1. **Extract pure capacity and sleep policy first.** Move `bodySlots`, `storagePerBody` and `worldSleep` (526–556) into one internal module with a type-only options dependency. Retain both call sites, validation order, particle padding, upward rounding and the staged-to-staging mapping. Collapsing calls across asynchronous renderer setup would change when caller-owned options are read. Defer that decision.
2. **Separate snapshot encoding by domain.** Start with the particle fingerprint writer. Pass ordered state and the existing accumulator. Keep the save lock, drain, exclusions and restore transaction in World. Compare pre/post bytes for the same fixture and verify rejection on mismatched topology.
3. **Extract read coverage as a pure predicate.** Test concurrent subsets, queued writes, slot reuse, listener exceptions and destroy during readback first. Keep promise identity, event delivery and GPU error ownership in World. Leave the step sequence (5396–5429) intact, including target writes before solve and fatal strand errors after rigid submission.

## Compatibility checks for each change

Start with `node --experimental-transform-types --test tests/{storage-per-body,storage-budget,world-initialization,world-validation}.test.ts`. For later steps add `tests/world-snapshot.test.ts` and the hardware-backed `world-snapshot`, `world-read`, `world-observations`, `pool` and `world-strands` suites. Run `pnpm check` on verified hardware before delivery.

Preserve public class identity, declarations, defaults and advanced buffer layouts. Compare packed exports and strict consumer type checks, exercise the installed cooking CLI, and rerun Destruction against the exact candidate archive. No downstream checkout, browser, device or package execution was reviewed here. Update the API map with each implemented boundary.
