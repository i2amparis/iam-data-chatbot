"""Exact model-only availability over the Python runtime's loaded records.

Options are projections, not selections. Only an immediately preceding,
completed explicit availability turn in the same manager can authorize a
'same model' follow-up. No fuzzy matching or widening of the requested scope.
"""
from dataclasses import dataclass
import hashlib
import math
import re
import unicodedata

TARGETS = {p: p[:-1] for p in ('variables', 'regions', 'scenarios', 'years')}
SOURCE = 'Python runtime loaded timeseries records'
AGENT = 'model_availability'
_EXPLICIT = re.compile(r'in workspace ([A-Za-z0-9][A-Za-z0-9_-]*),\s*which (variables|regions|scenarios|years) are available across all source units for model ([^,?;]+)\?', re.I | re.ASCII)
_FOLLOW = re.compile(r'(?:and )?which (variables|regions|scenarios|years) are available for the same model\?', re.I | re.ASCII)
_YEAR = re.compile(r'(?:19[0-9]{2}|2[0-9]{3})', re.ASCII)


def _safe(value, limit):
    return isinstance(value, str) and 0 < len(value) <= limit and not any(unicodedata.category(c) in ('Cc', 'Cf') for c in value)


def _label(value):
    return _safe(value, 300) and value == value.strip()


@dataclass(frozen=True)
class Scope:
    workspace: str
    model: str
    target: str

    def filters(self):
        return {'workspace_code': self.workspace, 'model': self.model}


@dataclass(frozen=True)
class Projection:
    status: str
    values: tuple = ()
    matched_rows: int = 0
    finite_rows: int = 0


def explicit_scope(text):
    match = _EXPLICIT.fullmatch(text.strip()) if _safe(text, 2000) else None
    if not match:
        return None
    workspace, plural, model = match.groups()
    model = model.strip()
    if not _label(workspace) or not _label(model) or re.search(r'\b(?:and|then)\s+(?:model|show|list|compare|calculate|plot|explain|give|report|include)\b', model, re.I):
        return None
    return Scope(workspace, model, TARGETS[plural.lower()])


def followup_target(text):
    match = _FOLLOW.fullmatch(text.strip()) if _safe(text, 2000) else None
    return TARGETS[match[1].lower()] if match else None


def _year_map(row):
    # Runtime scientific binding uses a nested years map. Legacy flat maps
    # are accepted too, but conflicting representations fail closed.
    nested = row.get('years')
    if 'years' in row and not isinstance(nested, dict):
        return None
    values = {}
    for mapping, flat in ((row, True), (nested or {}, False)):
        seen = set()
        for key, value in mapping.items():
            if not isinstance(key, (str, int)) or isinstance(key, bool) or not _YEAR.fullmatch(str(key)):
                if flat:
                    continue
                return None
            year = str(key)
            if year in seen:
                return None
            seen.add(year)
            if value is not None and type(value) not in (int, float):
                return None
            try:
                finite = value is not None and math.isfinite(value)
            except OverflowError:
                return None
            normalized = value if finite else None
            if year in values and values[year] != normalized:
                return None
            values[year] = normalized
    return values


def project(scope, rows):
    if not isinstance(rows, list) or not rows:
        return Projection('source_unavailable')
    workspace_seen = False
    matched = finite_rows = 0
    values = set()
    for row in rows:
        if not isinstance(row, dict):
            return Projection('invalid_row')
        if row.get('workspace_code') != scope.workspace:
            continue
        workspace_seen = True
        if row.get('modelName') != scope.model:
            continue
        matched += 1
        if not all(_label(row.get(k)) for k in ('variable', 'region', 'scenario', 'unit')):
            return Projection('invalid_row')
        years = _year_map(row)
        if years is None:
            return Projection('invalid_row')
        finite = [year for year, value in years.items() if value is not None]
        if not finite:
            continue
        finite_rows += 1
        values.update(finite if scope.target == 'year' else [row[scope.target]])
        if len(values) > 500:
            return Projection('option_limit')
    if not workspace_seen:
        return Projection('unknown_workspace')
    return Projection('ok' if values else 'no_data', tuple(sorted(values)), matched, finite_rows)


def _digest(text):
    return hashlib.sha256(text.encode('utf-8')).hexdigest()


def prior_scope(route, history, turn, target):
    if not isinstance(route, dict) or route.get('agent') != AGENT:
        return None
    prior = route.get('availability')
    if not isinstance(prior, dict) or prior.get('status') != 'ok' or prior.get('explicit') is not True or prior.get('turn') != turn - 1:
        return None
    if not isinstance(history, (list, tuple)) or not history:
        return None
    last = history[-1]
    if not isinstance(last, (tuple, list)) or len(last) != 2 or not all(isinstance(s, str) for s in last):
        return None
    question, answer = last
    scope = explicit_scope(question)
    if not scope or scope.filters() != prior.get('filters') or scope.target != prior.get('target') or _digest(answer) != prior.get('answer_sha256'):
        return None
    return Scope(scope.workspace, scope.model, target)


def route_availability(manager, query, history, *, model_allowed):
    explicit = explicit_scope(query)
    target = followup_target(query)
    if explicit is None and target is None:
        return None
    scope = explicit or prior_scope(getattr(manager, 'last_route_decision', {}), history, manager.current_turn, target)
    if scope is None:
        result = Projection('unresolved_scope')
        answer = 'I cannot verify the exact workspace and model from the immediately preceding availability answer. Please name both explicitly.'
    elif not model_allowed(scope.model):
        result = Projection('unpresentable_model')
        answer = 'I cannot verify a presentable exact model label. No wider scope was tried.'
        scope = None
    else:
        result = project(scope, manager.shared_resources.get('ts'))
        where = f'workspace {scope.workspace}, model {scope.model}'
        if result.status == 'ok':
            answer = f'Available {scope.target}s ({len(result.values)}) for {where}:\n' + '\n'.join('- ' + v for v in result.values)
        elif result.status == 'no_data':
            answer = f'No finite {scope.target} availability was found in the loaded rows for {where}. No wider scope was tried.'
        else:
            answer = f'Exact availability could not be established ({result.status}) for {where}. No wider scope was tried.'
        answer += '\n\nSource: ' + SOURCE + '; across source units. Source completeness and snapshot equivalence are not independently verified.'
    # Do not mutate active numeric selections or turn projected options into filters.
    # An explicit availability turn supersedes a pending clarification.
    manager.clarification_context = None
    manager.last_links = []
    manager._conversation().response_scope_override = scope.filters() if scope else {}
    manager._record_route_decision(AGENT, 1.0, 'deterministic', 'exact model-scoped availability: ' + result.status)
    manager.last_route_decision['availability'] = {
        'status': result.status, 'target': scope.target if scope else target,
        'filters': scope.filters() if scope else {}, 'options': list(result.values),
        'matched_rows': result.matched_rows if result.status in ('ok', 'no_data') else None,
        'finite_rows': result.finite_rows if result.status in ('ok', 'no_data') else None,
        'source': SOURCE, 'turn': manager.current_turn, 'explicit': explicit is not None,
        'answer_sha256': _digest(answer), 'source_completeness_verified': False,
        'snapshot_equivalence_verified': False,
    }
    return answer
