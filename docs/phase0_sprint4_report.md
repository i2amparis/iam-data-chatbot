# Phase 0D Sprint 4 — Scientific presentation integrity and reproducibility

Baseline: `616e1df03cf9c9545abf3eb2639c0f134f391d1b` (verified GitHub commit). Sprint 3E reported 44/44 known turns and 580/580 assertions after repair. The expected full gate baseline is 992 tests, not independently re-run here.

## Changes

- Preserve small nonzero percentage changes rather than display `+0%` (for example 192.81 → 193.11 gives +0.156% using those displayed inputs; the real summary uses unrounded source inputs). Ordinary integer percentages retain their formatting.
- Suppress cross-series headline arithmetic when labels are missing, ambiguous (including `OR local currency`) or mixed. Keep reported units and values. Disable global extrema sampling for such tables. Existing dominant-physical-dimension exclusion policy remains; this is not a unit-conversion system. A common label is necessary, not sufficient, for full scientific comparability.
- Analytical change/trend/phase-out computations use one starting-year cohort; largest cohort of existing earliest/end-year pairs, earliest year on ties. Disclose omitted intervals. No interpolation or source data changes. Existing phase-out threshold and treatment of signs remain, and need method-specific validation.
- Add source fingerprint to the existing protected `/status` endpoint. SHA-256 of 17 named source files, captured at import. Missing file means incomplete. Does not attest Git commit, all dependencies, config, or dataset version; not a security attestation. `/health` is unchanged.
- Verify catalogue numeric labels using the existing registry; no renaming of `42` or alias merging. Model identity still needs metadata review for scientific comparisons.

## Validation

11 pure tests executed in packaging environment; 7 repository integration tests added, not run there. Expect 1010 total if prior 992 confirmed. Full installer checks exact baseline, branch, clean tree, unique anchors and Python 3.10 syntax before writing. Run local dry run and quality gate first.

`live_sprint4.py`: two concurrent fresh sessions, eight turns each, verify source fingerprint, protected status authentication, scope preservation, baseline filtering, discrete years, explanatory turn, failed-year recovery, result memory and sub-percent change. The raw-cache spot check separately reads the file whose modification timestamp matches API provenance and checks four displayed GCAM/PR_Baseline EU wind/PV observations against raw values; ambiguous identity, absent/conflicting records or mismatches must not count as a pass. The same cache is not independent upstream data. No network refresh or destructive cache operation. Performance is descriptive local latency, not a load test or SLA.

## Next

Rerun the frozen 3E suite, then paired Python/TypeScript pilot with version and dataset provenance. Construct held-out evaluation outside the repair suite and report correctness by category before choosing hybrid routes. Avoid indefinite grammar patching; start API contract design once baseline smoke and regression pass. No merge/deploy or changes to TypeScript repository in this patch.
