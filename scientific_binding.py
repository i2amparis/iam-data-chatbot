"""Exact identity binding within supplied records; no computation or completeness claim."""
from dataclasses import dataclass
import math
import re
from canonical_identity import SourceIdentityIndex, resolve_model, resolve_series
from scientific_intent import ScientificIntent, scientific_intent

FIELDS = ('workspace_code', 'modelName', 'scenario', 'variable', 'region', 'unit')
_SCOPE = re.compile(
    r'\s*(?:in\s+workspace\s+|workspace(?:_code)?\s*[:=]\s*)([^,\r\n]+),\s*'
    r'for\s+model\s+([^,\r\n]+),\s*scenario\s+([^,\r\n]+),\s*variable\s+([^,\r\n]+),\s*'
    r'region\s+([^,\r\n]+),\s*in\s+source\s+unit\s+([^:\r\n]+):[^\r\n]+', re.I | re.ASCII)

@dataclass(frozen=True)
class ScientificRequest:
    intent: ScientificIntent
    scope: dict[str, str]

@dataclass(frozen=True)
class Binding:
    status: str
    row: dict | None = None
    # Raw source identity of ``row`` and how each requested label resolved to it.
    identity: dict | None = None
    # Why binding failed: model resolution, first unmatched dimension, candidates.
    detail: dict | None = None


def scientific_request(text: str) -> ScientificRequest | None:
    intent = scientific_intent(text)
    match = _SCOPE.fullmatch(text.strip()) if intent else None
    if not match:
        return None
    labels = [x.strip() for x in match.groups()]
    if re.fullmatch(r'''(?:"[^"]+"|'[^']+')''', labels[0]):
        labels[0] = labels[0][1:-1]
    if not all(labels):
        return None
    return ScientificRequest(intent, dict(zip(FIELDS, labels)))


def finite(value):
    if type(value) not in (int, float):
        return False
    try:
        return math.isfinite(value)
    except OverflowError:
        return False


def bind_scientific(request: ScientificRequest, rows, *, scoped_response=False) -> Binding:
    if request.intent.start_year > request.intent.end_year:
        return Binding('invalid_range')
    if not isinstance(rows, list) or any(not isinstance(r, dict) for r in rows):
        return Binding('source_unavailable')
    # The scoped API may return other units, but must never return other identities.
    if scoped_response and len(rows) >= 1000:
        return Binding('source_limit')
    matches = []
    for row in rows:
        if not all(row.get(k) == request.scope[k] for k in FIELDS[:-1]):
            if scoped_response:
                return Binding('source_scope_mismatch')
            continue
        if not isinstance(row.get('unit'), str):
            return Binding('source_scope_mismatch')
        if row['unit'] == request.scope['unit']:
            matches.append(row)
    if not matches:
        return Binding('no_match')
    if len(matches) != 1:
        return Binding('ambiguous')
    row = matches[0]
    years = row.get('years')
    if not isinstance(years, dict):
        return Binding('invalid_year_map')
    a, b = request.intent.start_year, request.intent.end_year
    if request.intent.operation == 'maximum':
        available = any(isinstance(k, str) and re.fullmatch(r'[0-9]{4}', k) and a <= int(k) <= b and finite(v) for k, v in years.items())
    else:
        available = all(finite(years.get(str(y))) for y in {a, b})
    if not available:
        return Binding('missing_year')
    return Binding('bound', row)


_MODEL_FAILURE = {
    'unknown_workspace': 'no_match', 'unknown_model': 'no_match',
    'ambiguous_model': 'ambiguous', 'model_id_conflict': 'ambiguous',
    'unverified_mapping': 'unverified_mapping',
}


def bind_scientific_resolved(request: ScientificRequest, index: SourceIdentityIndex | None) -> Binding:
    """Bind through the raw source identity index.

    The model label may resolve only by the explicit rules of
    ``canonical_identity.resolve_model``; the other dimensions must equal the
    source label or the runtime label of the same record. Nothing is widened.
    """
    if request.intent.start_year > request.intent.end_year:
        return Binding('invalid_range')
    if not isinstance(index, SourceIdentityIndex):
        return Binding('source_unavailable')
    scope = request.scope
    model = resolve_model(index, scope['workspace_code'], scope['modelName'])
    detail = {'model_resolution': model.as_dict()}
    if model.status != 'resolved':
        return Binding(_MODEL_FAILURE[model.status], detail=detail)
    series = resolve_series(index.rows(scope['workspace_code'], model.model_name), scope)
    if series.status != 'matched':
        detail.update(first_unmatched_dimension=series.first_unmatched,
                      matched_series_count=len(series.series) or None,
                      available_source_values=list(series.available))
        return Binding(series.status, detail=detail)
    source = series.series[0]
    row = source.record
    runtime_scope = {k: row.get(k) for k in FIELDS}
    if not all(isinstance(v, str) for v in runtime_scope.values()):
        return Binding('source_scope_mismatch', detail=detail)
    identity = {
        'workspace_code': source.workspace_code, 'modelName': source.model_name,
        'modelId': source.model_id, 'resultId': source.result_id, 'study': source.study,
        'scenario': source.scenario, 'variable': source.variable, 'region': source.region,
        'unit': source.unit,
        'resolution': {'workspace_code': 'exact_source_label', 'modelName': model.method, **series.methods},
        'source_model': index.model_identity(source.workspace_code, source.model_name).as_dict(),
        'runtime_scope': runtime_scope,
        'raw_labels_captured_before_normalization': index.captured_before_normalization,
    }
    checked = bind_scientific(ScientificRequest(request.intent, runtime_scope), [row], scoped_response=True)
    return Binding(checked.status, row if checked.status == 'bound' else None, identity, detail)


def _failure_detail(binding: Binding) -> str:
    detail = binding.detail or {}
    model = detail.get('model_resolution') or {}
    status = model.get('status')
    if status == 'unknown_workspace':
        return f" Workspace {model['workspace_code']} is not present in the loaded records."
    if status == 'unknown_model':
        return f" No source model labelled {model['requested']} exists in workspace {model['workspace_code']}."
    if status in ('unverified_mapping', 'ambiguous_model', 'model_id_conflict'):
        names = '; '.join(
            f"{c['source_model_name']} (modelId {', '.join(c['source_model_ids']) or 'unknown'}; {c['reason']})"
            for c in model.get('candidates') or []
        ) or f"{model.get('source_model_name')} (modelIds {', '.join(model.get('source_model_ids') or [])})"
        verdict = ('is not a verified identity' if status == 'unverified_mapping'
                   else 'does not resolve to exactly one source model')
        return (f" The model label {model['requested']} {verdict} in workspace {model['workspace_code']}."
                f" Source model(s) not used: {names}. To use one, name its exact source label.")
    if detail.get('first_unmatched_dimension'):
        source = model.get('source_model_name')
        text = f" Source model {source} resolved, but no series matched the requested {detail['first_unmatched_dimension']}."
        if detail.get('available_source_values'):
            text += ' Source values at that step: ' + ', '.join(detail['available_source_values']) + '.'
        return text
    if binding.status == 'ambiguous' and detail.get('matched_series_count'):
        return f" {detail['matched_series_count']} source series match every requested label."
    return ''


def binding_message(intent: ScientificIntent, binding: Binding) -> str:
    detail = ('One exact series in the loaded Python records has the required finite observations. '
              'Raw source identity, completeness and snapshot equivalence are not independently verified.'
              if binding.status == 'bound' else f'Exact series binding did not succeed ({binding.status}) in the loaded Python records.'
              f'{_failure_detail(binding)} No wider scope was tried.')
    return (f'Recognized scientific operation: {intent.operation}. {detail} '
            'No calculation was performed. Previous query and pending choices are unchanged.')
