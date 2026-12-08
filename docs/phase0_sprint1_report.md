# Phase 0D — Sprint 1: initial critical-scope patch

Baseline eec30d5, user-reported 855 passing tests. Review candidate, not a release.

S1-01: conservative early validation of explicit name-shaped model clauses, using runtime alias map and curated profiles. No fuzzy substitution; not a universal model-name parser.

S1-02: retain years 1900–2999, including 2600, rather than dropping the year constraint. Reject unavailable point years when absent from the entire loaded catalogue. Scoped formatting reports available years if no observations are selected.

S1-03: match dedicated explicit workspace code clauses, reuse existing named-workspace filtering. Availability/discovery and all early return routes still need end-to-end testing.

S1-04: remove matched workspace code from entity/region extraction so World/EU inside a study identifier does not become an extra region. Prefer explicit plural regions to generic World override. Discrete-year semantics and multi-turn scenarios still need verification.

Five deterministic regression test methods proposed. Full repository quality gate and real pilot rerun have NOT been executed. No production config, API contract or generated feedback changed. Apply only to the clean feature branch, inspect diff, run targeted tests and full gate. Do not merge until verified.
