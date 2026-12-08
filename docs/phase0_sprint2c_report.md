# Phase 0D Sprint 2C — Bounded model and scenario comparisons

## Baseline and intent
Commit `66cd249fc6058e24587df65d2be7e06f29d0ba6c`. The pilot showed model variants collapsing into a single model, scenario comparisons losing requested geography/families, and a single-model ranking using multiple models. This patch targets fresh, full CO2 requests with one region and a single projection year. It does not replace the general resolver.

## Implementation
- Parse complete grammar for family variants, two model labels, two scenario families, and one-model lowest-scenario queries (optional explicit model after a colon). Extra unrecognized constraints do not enter this handler.
- Filter actual non-null finite observations; restrict to one exact raw region, workspace, and unit. Require an exact common published scenario code for model comparisons; require both families within each model for scenario comparisons. Retain raw model/scenario distinctions; do not merge GCAM and GCAM-PR. Reject conflicting duplicates and display-name collisions.
- Choose the eligible study/unit slice by distinct pair count and stable alphabetical tie-break unless an explicit study code is provided. If a single-model request does not name a model, ask for a full restated query, not an arbitrary default. Existing table formatter and resolved scope channel are reused.
- No unit conversion or cross-study joins. Identical scenario codes are necessary, not sufficient, for scientifically identical assumptions. No pooled rankings across scenario families. The legacy provenance filter/count and table truncation do not encode a full row-level pair contract; a typed row/provenance interface remains future work. Related model-family discovery and arbitrary natural-language comparisons remain open. No conversational follow-up or discrete-year support is added.

## Verification
Nine standalone selection/parser tests passed in the authoring environment, using synthetic data and injected predicates. Two manager integration tests and the full Quality Gate must run locally against the repository. Target: 886 tests. Live verification is still required. Installer checks exact HEAD, branch, clean tree, unique source anchors and Python 3.10 syntax before writing. No remote changes or deployment performed.
