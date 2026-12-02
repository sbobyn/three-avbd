# Demo brief — skeleton, 2026-12-02, STE-3648

Status: **skeleton awaiting Steven's reading notes and use-case ideas (D0).** No demo is
approved or built from this file. Earlier paired-study proposals are in
[DEMO_REFERENCES](DEMO_REFERENCES.md); they are candidates here, not commitments.

## Purpose of the new set

Show that expensive, high-quality rigid-body simulation runs cheaply on the GPU in a browser,
stays on the GPU through rendering, and works as one system inside a Three.js game or creative
site.

## Track

| Stage | What | Depends on |
|---|---|---|
| D0 | This brief filled in: references, use cases, coverage | Steven's notes |
| D1 | Pick 3 to 5 showcases and what is cut | D0 |
| D2 | First showcase built on the scene spec | Scene spec |
| D3 | One small example game using the library as a system | Contracts |
| D4 | Full set, polished and measured | Performance audit, capability work |

## Coverage each chosen set must reach

| Capability to show | Candidate demo | Status |
|---|---|---|
| Scale: tens of thousands of bodies at interactive rates | | open |
| Stiff joints and high mass ratios (what AVBD is for) | | open |
| Breakable and plastic constraints | | open |
| Arbitrary mesh shapes through SDF contact | | open |
| Mixed SDF and analytic shapes in one scene | | blocked on per-pair dispatch |
| Player interaction: pick, drag, raycast, impulses | | partly blocked (no public pick/drag) |
| GPU-resident rendering with no readback | | open |
| Use as a game system beside another system (destruction, particles) | | open |
| Creative web piece (not a game) | | open |

## Steven's inputs

### Reading notes

_To fill in: per paper, talk or engine, what it suggests for a demo._

### Game-dev use cases

_To fill in._

### Creative-web use cases

_To fill in._

## Candidates

_Each candidate, once proposed: one-line pitch, capability rows it covers, what it reuses,
what it needs that does not exist yet, and how it is measured._

## Cut list

_Existing pages and scenes that the chosen set replaces. Page dispositions already proposed are
in [ARCHITECTURE_INVENTORY](ARCHITECTURE_INVENTORY.md#3-pages-22-html-entries)._
