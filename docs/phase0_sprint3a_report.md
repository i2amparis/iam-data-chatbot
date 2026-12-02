# Phase 0D — Sprint 3A: Contextual variable replacement

Baseline: `f5c945d40bd8f9bb5247d50ef64a38f237ea7598` (904 tests passed locally by repository owner).

## Observed benchmark failures

In run-local-03, multi-02 turn 2 (`Only solar PV instead.`) retained `Capacity|Electricity|Wind`, EU, world-headed, 2030. Multi-03 turn 3 (`Use PPP instead.`) retained `GDP|MER`, World, world-headed, 2050. Both responses returned numeric data for the previous variable. The prior route re-renders carried scope and re-extracts entities. Sprint 3A introduces a bounded structured replacement route before generic contextual mutation/discrete-year refusal, after existing explicit request handlers.

## Implementation

- Exact PV path substitution for electricity capacity, capacity additions and secondary energy; never substitute total solar for missing PV.
- GDP MER/PPP replacement in either direction; explicit IAMC path replacements with constrained wording.
- Preserve the active study and raw region labels, requested bounds and discrete years, explicitly selected scenario/model filters. Drop stale variable candidates, unit and result_models. Ignore observed-only dimensions and broad all-scenario coverage lists.
- Select finite requested observations from the target variable index, preserve separate source-region labels, refuse conflicting values for a raw series/year, and recompute latest year when the retained bounds explicitly use the latest sentinel. Do not mutate cached records. Reuse the current numeric formatter; keep different units separate per its existing rules.
- No-data records attempted scope and exposes the attempted replacement while preserving the previous successful active scope. No fallback to a broader variable or another study.
- Add 12 standalone selection/parser tests and four manager integration tests to the quality gate. Standalone tests passed in author environment using the Sprint 2D temporal helper. Full repository integration and live data validation are pending locally. Expected full gate: 920 tests.

## Limitations

This is a bounded implementation, not general conversation resolution. It does not interpret additional constraints in the same utterance, consume pending clarification, resolve ambiguous prior multi-variable results, or map arbitrary natural-language targets. The current active study and region are required; raw region labels must match rather than silently switching between aliases. It preserves model/scenario filters as represented in existing conversation state, which may not always distinguish inferred plural selections from explicit selections. Existing formatter truncation, provenance recount/union limitations, and legacy post-replacement follow-ups remain. Latest is recomputed only when the previous scope still carries the latest sentinel. No general temporal addition, meaning-question routing, or model availability follow-ups are implemented in 3A.

## Live acceptance

Use one explicit session per sequence. Start with `Show Capacity|Electricity|Wind for EU in 2030.` then `Only solar PV instead.`; expect exact PV in the same study, region and year, or an explicit no-data response if unavailable. Start a second session with `Give GDP|MER for World in 2050.` then `Use PPP instead.`; expect GDP|PPP with unchanged study, region, year and recomputed units. Reverse via `Use MER instead.`. Replay the original multi-03 intervening meaning question separately; meaning routing remains Sprint 3D. Check numeric tables, scope and provenance; do not score HTTP success as semantic success.


## Sprint 3A.1 — reverse switch and explicit singleton filters

Live run: 16/16 transport successes, 15/16 intended turn checks. S3A-01 turn 3 retained PV when asked for Wind. The resolver only supported the PV alias, not the reverse Wind alias. Add the reverse switch preserving the electricity measure, and regression coverage for repeated switches. Keep an explicitly selected singleton model/scenario as a singular key as well as a list, so persistence does not classify it as merely observed. Do not retain observed-only filters. Four new tests; target full gate 924. Full local gate and live round-trip verification pending. Mixed-unit coverage and numeric model catalogue labels are separate audit concerns.
