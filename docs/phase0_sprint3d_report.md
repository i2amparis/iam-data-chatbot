# Phase 0D Sprint 3D — Bounded scientific routing

Baseline: `2da4a019ff35a12d495ada5c14d0d9be41e98ff2` (Sprint 3C; 962 tests passed locally by repository owner).

## Objective
Prevent a targeted set of concept-only and missing-value follow-ups from being reinterpreted as numeric requests, unknown model names, or discrete-year clarification requests. Preserve successful, attempted and pending scope. Keep the existing general-QA, glossary, metadata and data routes for requests outside the new full-match grammar.

## Implementation
- `scientific_routing.py`: deterministic classification and source-linked explanations of MER, PPP, MER versus PPP, capacity versus generation, primary versus final energy, conditional projections versus forecasts, contextual model disagreement, and missing observations.
- `manager.py`: invoke the bounded resolver before bare-model handling and query-plan construction; return general_qa with reason `bounded scientific explanation`, suppress the response scope, and do not call the numeric engine or persist a new successful scope. The original follow-up routes remain available.
- Missing observations: distinguish requested and recorded observed years when explicitly available; do not infer missing cells from aggregate coverage; distinguish unsuccessful attempted scope from successful scope. No imputation, zero substitution, or unsupported diagnosis of source/model reporting choices. This is a read-only explanation, not a row-level source audit.
- `test_phase0_sprint3d.py`: 12 pure tests, 8 Manager integration tests. `quality_gate.py` includes the new test file.

## Scientific sources
- World Bank ICP, [Concepts and definitions](https://www.worldbank.org/en/brief/2021/04/30/icp2021-concepts-definitions), and [FAQ](https://www.worldbank.org/en/programs/icp/faq): GDP conversion basis and appropriate uses.
- IPCC, [Glossary of terms](https://www.ipcc.ch/site/assets/uploads/2018/04/4.9a.html): distinction between conditional projections and predictions.
- U.S. EIA, [Capacity and generation](https://www.eia.gov/tools/FAQs/faq.php?id=101&t=3): power vs energy.
- IEA, [Glossary](https://www.iea.org/glossary): primary supply and final consumption accounting terminology.
- Model disagreement explanation is a general methodological caution, not an attribution of specific differences to model structure or inputs without metadata.

## Acceptance
- Existing 962-test suite plus 20 new tests, expected 982 tests. Preserve old assertions.
- `live_sprint3d.py`: 22 turns across three independent sessions; concept routing, no numeric table/scope/provenance, substantive answer fragments, and numeric recovery with retained exact year/model/scenario/variable scope. Review actual answers independently; runner checks are not a scientific validation of all claims.
- Run all unit tests and live benchmark before committing. Local full-repository execution and live API validation are pending at package creation. Standalone concept tests executed successfully (12/12) and syntax checked with Python 3.10 grammar.

## Boundaries
English, narrowly matched requests; no broad semantic classifier changes, no model-specific causal inference, no row-level missing-cell audit, no general solution to all mixed intent questions. Existing generic `Why do models disagree?` remains on legacy conceptual QA. Concept-only comparisons without data constraints use the new path. Other phrasings remain legacy. No deployment or integration with TypeScript in this sprint.
