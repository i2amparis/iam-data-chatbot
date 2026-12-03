# Phase 0D Sprint 3B — Contextual temporal edits

**Baseline:** `0633baf61b18da111c823361ec3516368150009e`, 924 passing tests (reported by local operator). No change to TypeScript or deployment.

## Problem and approach

The existing year parser represents `and` as a range and earlier context rendering can replace a previously selected year. Sprint 3B handles a bounded grammar of temporal-only follow-ups before the legacy extractor. Temporal requests share the strict Sprint 3A selection and renderer, operating on the last successful single-variable scope, retaining study, raw region selection and explicit model/scenario filters. Old result coverage, candidate lists and units are not filters. Source records are copied by the existing selector. The previous successful scope survives unsuccessful attempts.

- Explicit additive requests with `too`, `as well`, `also include`, `add`, `include` form an exact list, preserving prior point/discrete selections; deduplicated and sorted, maximum 12 years.
- Point/list replacement clears previous bounds/list. `from ... to ...` and `between ... and ...` remain continuous ranges.
- `latest available year` uses the latest finite reported year per retained region within the selected filters. This need not be a common year across regions or models. The latest sentinel remains separate from observed years.
- A request for an unavailable year exposes the attempted scope and does not change successful state. Partial coverage is labelled by region and missing discrete year.
- Adding a year to a range, an open period, or a latest selection requests an explicit list rather than silently discarding the old period.

## Boundaries

This does not replace the entire legacy year grammar. Bare `Compare with 2050` without additive language, mixed changes of year and geography/variable, unresolved study/region, pending choices, and multi-variable comparisons retain legacy routing. Open-ended edits continue through existing rules. The 12-year limit is deliberate. Year edits require a successful single-variable, study and region scope. No independent certification of data, source units, or model availability is implied. Existing alias and family matching, display truncation, provenance aggregation, and duplicate handling are inherited from Sprint 3A and the existing formatter. The live script tests visible years and metadata, not source-cell numerical equivalence or global latest completeness; missing real-world coverage may produce REVIEW and requires inspection rather than lowering the acceptance criteria.

## Validation

Added 20 tests: 12 standalone parser/scope/selection tests and 8 manager integration tests. Standalone tests passed in the preparation environment using the prior Sprint 3A.1 selection code and fixtures. Installer transformation checked on extracted baseline method, Python 3.10 syntax checked. Full manager integration and full local Quality Gate remain to be run (target 944 tests). The included live runner checks 13 turns, including temporal mutations, unavailable year recovery, latest-to-variable mutation, and baseline retention. No commit/push performed by installer. Do not merge/deploy until local tests and live results are reviewed.
