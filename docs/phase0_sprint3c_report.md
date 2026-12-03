# Phase 0D Sprint 3C — Contextual model and scenario mutations

Baseline: `51bd0045b8679f8bb6088a6dfd20b69fc69c5973` on `feature/phase0-benchmark-improvements`.

## Objective
Keep an existing successful numeric variable/study/region/year scope while explicitly replacing, adding or clearing model and scenario selections. Separate models available within a retained slice from models actually included in the last successful numeric answer. Do not silently interpret an observed-only singleton or observed coverage as an explicit filter.

## Changes
- `contextual_dimensions.py`: full-match, bounded English grammar. Exact runtime model and scenario labels; canonical scenario families Baseline, Current Policies, NDC, Net Zero. Explicitly named unknown filters are attempted as requested, not fuzzy-matched. Unrecognized bare labels and compound requests remain outside the bounded path. A model addition from an unrestricted model set (or scenario addition from an unrestricted scenario set) requests an explicit starting selection rather than guessing.
- `manager.py`: reuse Sprint 3A/3B's strict cached-row selector and numeric renderer, before the discrete-year guard. Separate `result_scenarios` from requested scenario filters and recompute result coverage. Show a missing-member notice for a partial dimension edit; it is not a complete comparison. Preserve the last successful scope on no data. Model availability projects finite observations with the model restriction lifted, retaining other requested filters. The read-only availability and used-model replies never persist a new numeric scope. The used-model answer takes `result_models` from the last successful scope rather than the global model catalogue.
- `test_phase0_sprint3c.py`: 10 pure resolver/scope tests and 8 manager tests. Include round-trip selection, 3A/3B interoperability, read-only scoped availability, no-data recovery, and partial model coverage.
- `quality_gate.py`: register the new test module. Expected full suite: 944 + 18 = 962 tests.

## Verification before installation
Pinned GitHub commit verified; all eight manager transformation anchors matched exactly once in the fetched source; prior method template transformed and parsed using Python 3.10 syntax. The 10 standalone tests passed using the 3A resolver with its committed singleton-filter hotfix. The 8 manager tests and the full repository gate have not been run in the packaging environment. Run both locally before using the live runner.

## Live test
`live_sprint3c.py` runs 14 turns in one explicit session, with the baseline Wind EU world-headed slice from the previous live run. Scope, tables, result model/scenario sets, discovery, failure and recovery are checked. The expected model/scenario coverage is tied to the previous cache snapshot; changes in source coverage must be examined, not silently counted as passes. This tests live chatbot behavior, not independent source-data correctness or production performance.

## Limits and safety
The new route applies to existing successful scopes with one variable, a resolved study and region(s), and recorded result models. It is not a general model-family resolver, an exhaustive English parser or a solution for common-scenario/year/unit paired comparison. Explicit model/scenario filters are preserved under the strict existing selector; result coverage is recomputed. Availability is for observations within the requested slice, not guarantees of complete coverage across every requested year/region. Existing formatter truncation, unit exclusion, model display aliases, per-region latest-year semantics and provenance counting remain. Scenario-family matching uses the project's existing canonical patterns. No production deployment or merge to main.
