# Phase 4G.6f.2b — Python exact model availability

Baseline Python commit `7354020e172f68f60e0a3b6344514151c4811869`.
Same narrow English grammar as the TS native model-availability path:
`In workspace <code>, Which <variables|regions|scenarios|years> are available across all source units for model <name>?` and `And which <target> are available for the same model?`.

This path precedes translation, intent splitting and classifier routing. It uses exact case-sensitive workspace/model labels in the loaded Python runtime records, never the global catalogue, fuzzy aliases, or scenario families. It scans the loaded records (not a paginated remote query). No source widening, no LLM inference or source unit conversion. Finite values include zero and negative; null, NaN and infinity are excluded; malformed numeric values and conflicting year representations fail closed. Max 500 options, no truncation. No source completeness or snapshot equivalence claims.

The manager's existing per-turn route metadata contains the exact projection, source/counts, status, explicit-turn indicator, turn number and answer SHA-256. A follow-up must have the immediately previous explicit successful result in the same manager and match its server-owned history. No following a failed turn, chaining, stale history search, or cross-session reuse. No change to active numeric selections; the availability turn supersedes pending clarification. The existing HTTP worker snapshots route metadata and turn counters for rollback. The route and data provenance expose exact scope separately from legacy alias-matching statistics. CLI follows the same narrow path.

Expected affected frozen prompts: SCENARIO-02, VARIABLE-02, REGION-02, YEAR-02 and both turns of CTX-05/09/13/17. The source labels/options are not hardcoded. Tests use synthetic records; candidate agreement must be checked on the actual loaded records. No deployment, no Python Discovery v1 changes, no Ollama/model/threshold changes. The other context forms, strict no-data and entity preservation for general queries, and final semantic review remain separate tasks.
