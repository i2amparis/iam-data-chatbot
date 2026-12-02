# Phase 0D — Sprint 2D: bounded temporal scope and discovery

Base: `8e63a39856bb8799d32b4024d37a4bc0fea8bc41`.

## Prior validation

Sprint 2C: 886 unit tests passed; the live GCAM–E3ME positive check returned two models, five shared scenario codes, 10 matched records, `world-headed`, EU, 2050 and Mt CO2/yr. Prior no-data/clarification provenance issues remain open (in particular GCAM variants' generic incompatible-units reason, empty structured clarification and attempted scope). No numerical ground-truth audit is claimed.

## Changes

- A conservative full-request parser recognizes discrete year lists (two to twelve distinct years, up to four explicitly named regions), exact IAMC paths or the explicit aliases CO2 emissions and solar capacity. It does not intercept `from ... to ...` or `between ... and ...` ranges. It supports study codes in the recognized leading/trailing clauses. The original source records are immutable; the new path renders copies restricted to finite requested observations only, including zero. No interpolation or nearest-year substitution.
- Select one study/raw-unit slice by maximum requested region-year coverage, then number of distinct series-year cells and deterministic alphabetical tie-break. Respect explicitly named study. Report missing years/regions and do not mix study/unit slices. Reject candidate slices with contradictory duplicate observations; distinct equivalent raw region labels are rendered separately. This route does not require common model/scenario pairs or compute pooled differences. Explicit requested years and actual observed years are recorded separately.
- Scoped year discovery projects actual finite observations for the exact variable and region, optionally within a named study, and lists study-specific coverage. Hydrogen production discovery is intentionally restricted to `Secondary Energy|Hydrogen` and `Production|Hydrogen` trees in a named study; distinguish their units. Study discovery lists studies with finite observations for an exact variable and region. No aggregate solar/PV substitution.
- Provenance counts for these new paths use explicit discrete year membership rather than min/max interval; `reported_only` counts finite observations in named source studies. This is a count of matching source records, not an exact row-level identity audit or a count of displayed table rows. Existing count behavior for other paths remains unchanged.
- Generic contextual follow-ups recognized by the existing follow-up planner after a discrete comparison ask the user to restate the complete scope rather than implicitly turn it into a continuous range. Other contextual forms, multiple model/scenario constraints, general natural-language variable/topic resolution, full temporal grammar and row-level provenance are not solved by this patch. Existing range/latest routes are unchanged. Some unsupported grammars still fall back to the legacy resolver; broader safeguards are deferred. No production deployment or TypeScript change.

## Validation

11 standalone parser/selection tests passed in the patch authoring environment. Five Manager/FastAPI integration tests are included; not executed here. Python 3.10 syntax checked; installer anchors verified against the exact base SHA. Full Quality Gate target: 902 tests (886 + 16). Live verification pending.


## Sprint 2D live verification and presentation hotfix

Initial local Quality Gate: 902/902. Initial live benchmark: 14/14 API requests, no transport errors; mean 88.8 ms, median 39 ms. Manual scope/behavior review: 13 pass, 1 partial (S2D-01). In a response mixing compact Model tables with detailed Year tables, the legacy API sanitizer relabelled 2030/2050 as "Unlabelled source model". Sprint 2D.1 confines numeric model sanitization to the current Model table and preserves years. Two regression tests are added, bringing the expected gate to 904. Full gate and live recheck pending. India/IND and China/CHN are distinct raw source labels for equivalent requested geographies; retain separate sections until source series identities are audited. No raw-data numerical certification is claimed. Prior Sprint 2C limitations remain open.
