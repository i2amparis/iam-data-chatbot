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

from canonical_identity import identity_index, resolve_model

TARGETS = {p: p[:-1] for p in ('variables', 'regions', 'scenarios', 'years')}
SOURCE = 'Python runtime loaded timeseries records'
AGENT = 'model_availability'
_EXPLICIT = re.compile(r'in workspace ([A-Za-z0-9][A-Za-z0-9_-]*),\s*which (variables|regions|scenarios|years) are available across all source units for model ([^,?;]+)\?', re.I | re.ASCII)
_RESTRICTED = re.compile(r'in workspace ([A-Za-z0-9][A-Za-z0-9_-]*),\s*which (models|variables|regions|scenarios|years) are available across all source units for (model|scenario|variable|region|year) ([^,?;]+),\s*restricted to (model|scenario|variable|region|year) ([^,?;]+)\?', re.I | re.ASCII)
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
    restriction: tuple[str, str] | None = None

    def filters(self):
        filters = {'workspace_code': self.workspace, 'model': self.model}
        if self.restriction is not None:
            dimension, value = self.restriction
            filters['years' if dimension == 'year' else dimension] = value
        return filters

    def describe(self):
        where = f'workspace {self.workspace}, model {self.model}'
        if self.restriction is not None:
            dimension, value = self.restriction
            where += f', {dimension} {value}'
        return where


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


def restricted_scope(text):
    """Two literal constraints, one model anchor, in either order.

    This is deliberately separate from the old follow-up-authorizing grammar.
    """
    match = _RESTRICTED.fullmatch(text.strip()) if _safe(text, 2000) else None
    if not match:
        return None
    workspace, plural, first, a, second, b = match.groups()
    first, second = first.lower(), second.lower()
    if (first == 'model') == (second == 'model'):
        return None
    a, b = a.strip(), b.strip()
    unsafe = r'\b(?:and|then)\s+(?:model|scenario|region|variable|year|show|list|compare|calculate|plot|explain|give|report|include)\b'
    if not all(_label(v) and not re.search(unsafe, v, re.I) for v in (a, b)):
        return None
    model, dimension, value = (a, second, b) if first == 'model' else (b, first, a)
    if dimension == 'year' and not re.fullmatch(r'[0-9]{4}', value):
        return None
    return Scope(workspace, model, plural.lower()[:-1], (dimension, value))


@dataclass(frozen=True)
class EntityScope:
    workspace: str
    dimension: str
    value: str

    @property
    def target(self):
        return self.dimension

    def filters(self):
        return {'workspace_code': self.workspace, 'years' if self.dimension == 'year' else self.dimension: self.value}

    def describe(self):
        return f'workspace {self.workspace}, {self.dimension} {self.value}'


def entity_scope(text):
    match = re.fullmatch(r'in workspace ([A-Za-z0-9][A-Za-z0-9_-]*),\s*what data (?:are|is) available for (model|scenario|variable|region|year) ([^,?;]+)\?', text.strip(), re.I | re.ASCII) if _safe(text, 2000) else None
    if not match:
        return None
    workspace, dimension, value = match.groups()
    dimension, value = dimension.lower(), value.strip()
    if not _label(workspace) or not _label(value) or re.search(r'\b(?:and|then|restricted to|in workspace)\b', value, re.I):
        return None
    if dimension == 'year' and not re.fullmatch(r'[0-9]{4}', value):
        return None
    return EntityScope(workspace, dimension, value)


def project_entity(scope, rows, *, model_resolved=False):
    """``model_resolved``: rows are exactly the resolved source model's rows."""
    if scope.dimension == 'year' and not _YEAR.fullmatch(scope.value):
        return Projection('invalid_filter')
    if not isinstance(rows, list) or not rows:
        return Projection('source_unavailable')
    workspace_seen = False
    matched = finite_rows = 0
    column = 'modelName' if scope.dimension == 'model' else scope.dimension
    for row in rows:
        if not isinstance(row, dict):
            return Projection('invalid_row')
        if row.get('workspace_code') != scope.workspace:
            continue
        workspace_seen = True
        if scope.dimension != 'year':
            if not _label(row.get(column)):
                return Projection('invalid_row')
            if row[column] != scope.value and not (model_resolved and column == 'modelName'):
                continue
        if not all(_label(row.get(k)) for k in ('modelName', 'variable', 'region', 'scenario', 'unit')):
            return Projection('invalid_row')
        years = _year_map(row)
        if years is None:
            return Projection('invalid_row')
        if scope.dimension == 'year':
            if scope.value not in years:
                continue
            finite = years[scope.value] is not None
        else:
            finite = any(v is not None for v in years.values())
        matched += 1
        finite_rows += int(finite)
    if not workspace_seen:
        return Projection('unknown_workspace')
    return Projection('ok' if finite_rows else 'no_data', (scope.value,) if finite_rows else (), matched, finite_rows)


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


def project(scope, rows, *, model_resolved=False):
    """``model_resolved``: rows are exactly the resolved source model's rows."""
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
        if row.get('modelName') != scope.model and not model_resolved:
            continue
        if not all(_label(row.get(k)) for k in ('variable', 'region', 'scenario', 'unit')):
            return Projection('invalid_row')
        years = _year_map(row)
        if years is None:
            return Projection('invalid_row')
        finite = [year for year, value in years.items() if value is not None]
        if scope.restriction is not None:
            dimension, value = scope.restriction
            if dimension == 'year':
                if value not in years:
                    continue
                finite = [year for year in finite if year == value]
            elif row.get(dimension) != value:
                continue
        # Structural matches may include null-only rows. Finite rows are the
        # availability criterion, including a real zero or negative number.
        matched += 1
        if not finite:
            continue
        finite_rows += 1
        values.update(finite if scope.target == 'year' else [
            (scope.model if model_resolved else row['modelName']) if scope.target == 'model' else row[scope.target]])
        if len(values) > 500:
            return Projection('option_limit')
    if not workspace_seen:
        return Projection('unknown_workspace')
    return Projection('ok' if values else 'no_data', tuple(sorted(values)), matched, finite_rows)


def _resolution_note(resolution):
    if resolution.status == 'resolved':
        if resolution.method == 'exact_source_label':
            return ''
        ids = ', '.join(resolution.model_ids) or 'unknown'
        return (f'\n\nModel label {resolution.requested} was matched to source model {resolution.model_name} '
                f'(modelId {ids}) by {resolution.method}; no other model or version was included.')
    if resolution.status in ('unverified_mapping', 'ambiguous_model', 'model_id_conflict'):
        names = ', '.join(c['source_model_name'] for c in resolution.candidates) or str(resolution.model_name)
        return (f'\n\nModel label {resolution.requested} does not resolve to one verified source model in workspace '
                f'{resolution.workspace_code} (source models not used: {names}).')
    if resolution.status == 'unknown_model':
        return f'\n\nNo source model labelled {resolution.requested} exists in workspace {resolution.workspace_code}.'
    return ''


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


_FAIL_CLOSED = frozenset({'ambiguous_model', 'model_id_conflict'})


def route_availability(manager, query, history, *, model_allowed):
    explicit = entity_scope(query) or restricted_scope(query) or explicit_scope(query)
    target = followup_target(query)
    if explicit is None and target is None:
        return None
    resolution = index = None
    scope = explicit or prior_scope(getattr(manager, 'last_route_decision', {}), history, manager.current_turn, target)
    if scope is None:
        result = Projection('unresolved_scope')
        answer = 'I cannot verify the exact workspace and model from the immediately preceding availability answer. Please name both explicitly.'
    elif isinstance(scope, EntityScope) and scope.dimension == 'model' and not model_allowed(scope.value):
        result = Projection('invalid_filter')
        answer = f'Cannot verify a presentable exact model label (invalid_filter) for {scope.describe()}. No wider scope was tried.'
    elif not isinstance(scope, EntityScope) and not model_allowed(scope.model):
        result = Projection('unpresentable_model')
        answer = 'I cannot verify a presentable exact model label. No wider scope was tried.'
        scope = None
    else:
        rows = manager.shared_resources.get('ts')
        resolved = False
        model_label = scope.value if isinstance(scope, EntityScope) and scope.dimension == 'model' else (
            None if isinstance(scope, EntityScope) else scope.model)
        index = identity_index(manager.shared_resources) if model_label is not None and isinstance(rows, list) and rows else None
        if index is not None:
            # The same raw-identity resolution as scientific binding: exact,
            # case-only or curated/explicit mappings within this workspace only.
            resolution = resolve_model(index, scope.workspace, model_label)
            if resolution.status == 'resolved':
                # Exactly the resolved source model's rows; never the full set.
                rows = [series.record for series in index.rows(scope.workspace, resolution.model_name)]
                resolved = True
        if resolution is not None and resolution.status in _FAIL_CLOSED:
            # One raw label covering several source models (several modelIds, or
            # several case variants) is never projected from the unresolved rows.
            # unknown_model / unverified_mapping still project: the exact raw-name
            # filter in project() cannot match any row, so they answer no_data.
            result = Projection(resolution.status)
        else:
            result = (project_entity if isinstance(scope, EntityScope) else project)(scope, rows, model_resolved=resolved)
        where = scope.describe()
        if result.status == 'ok' and isinstance(scope, EntityScope):
            answer = f'Found {result.finite_rows} series rows with finite observations for {where}.'
        elif result.status == 'ok':
            answer = f'Available {scope.target}s ({len(result.values)}) for {where}:\n' + '\n'.join('- ' + v for v in result.values)
        elif result.status == 'no_data':
            answer = f'No finite {scope.target} availability was found in the loaded rows for {where}. No wider scope was tried.'
        else:
            answer = f'Exact availability could not be established ({result.status}) for {where}. No wider scope was tried.'
        if resolution is not None:
            answer += _resolution_note(resolution)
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
        'model_resolution': resolution.as_dict() if resolution is not None else None,
        'source_model': (index.model_identity(scope.workspace, resolution.model_name).as_dict()
                         if resolution is not None and resolution.status == 'resolved' else None),
    }
    return answer
