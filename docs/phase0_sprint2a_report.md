# Phase 0D — Sprint 2A: geographic boundaries and bounded discovery

Base: `a61542d472379afa19cb820856c3adbdc9977699`. Review candidate only.

## Evidence from the initial local comparative pilot

- complex_data-03, complex_data-04, complex_data-05, model_comparison-05 and scenario_comparison-04: imperative or model-qualifier clauses after a geographic comma were misclassified as unknown places.
- discovery-01, discovery-02 and scenario_comparison-02: the global availability matrix was queried without the explicitly requested workspace. The study code could also be treated as a geographic mention.

## Changes

- Stop the unknown-comparison-region check at a new imperative clause or model-count qualifier after a comma, preserving actual unknown comparison members.
- For explicit workspace-code requests to list regions/models/scenarios reporting a verbatim IAMC variable, resolve a bounded scope and use the existing availability renderer on records from that study. Count only finite observations, including zero. Point years and an optional single region filter are supported. Do not silently drop unsupported filters in the recognized grammar.
- Preserve scope in the API response, avoiding invented region filters derived from workspace codes. Other discovery syntax and legacy availability paths are unchanged.

## Validation and limitations

Seven regression test methods added; they require the local repository and its dependencies. The installer and test source are syntax checked; full application tests and live rerun remain pending. No claim is made that the numerical observations have been independently audited. This is intentionally a small patch, not completion of all Sprint 2 items. Public-title and more complex discovery syntax, hydrogen topic discovery, exact non-contiguous years, model/scenario comparisons, PV specificity, and broader follow-up handling remain open. Region-boundary correction alone does not establish that the remaining numerical request is correctly resolved.

No production deployment, main-branch change, generated feedback commit, or TypeScript change.
