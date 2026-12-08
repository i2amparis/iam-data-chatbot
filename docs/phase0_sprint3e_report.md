# Phase 0D Sprint 3E — Conversation benchmark and bounded paraphrase repair

Baseline expected by original runner: `f6175ae` (not server-attested).
Full 44-turn result reviewed: 31/31 core, 6/13 exploratory, 37/44 overall. 555/580 assertions; six of eight conversations entirely pass. 109 repeated displayed cells checked, no recorded conflicts. Local cache snapshot 2026-12-02T13:59:24.744728+00:00. Core median 27 ms, exploratory median 341 ms, overall median 32 ms. Same-cache displayed-cell agreement does not independently validate source data.

## Failures

- E06.2 add 2050 to comparison: replaced prior year, not discrete union.
- E06.3 keep only GCAM: model selected but year already lost.
- E06.4 capacity different from generation: numeric result wrongly replaces active variable.
- E06.5 keep only year: wrong variable inherited from E06.4.
- E08.2 polite MER/PPP distinction: unrelated electricity clarification.
- E08.3 PPP replacement blocked by pending clarification.
- E08.4 region change carries MER instead of PPP.

## Repair

Extend existing full-match temporal, dimension and scientific parsers for common natural paraphrases; keep existing strict selectors, ambiguity checks, scope and model/scenario resolution. Allow the dimension prefilter to admit `keep`. No evaluator or case expectation changes. Do not assume a repaired region follow-up until E08.4 passes in a fresh complete replay. No production changes or broad fuzzy matching.

Ten new regression tests (eight parser/guard tests, two manager conversation tests). Re-run full quality gate and the unchanged original 44-turn benchmark, retaining the baseline output. Target 31/31 core and 13/13 exploratory, but results must be reported as observed. The new benchmark is now a regression suite, not a held-out test; separate unseen examples remain necessary. GDP unit ambiguity and numeric model-label verification remain open for subsequent validation.
