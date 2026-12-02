"""Bounded explicit variable replacement; never re-extract the carried scope."""
import re
from temporal_discovery import reported_values

_PV = {'solar pv', 'solar photovoltaic', 'solar photovoltaics', 'photovoltaics', 'pv'}
_PATH = re.compile(r'[A-Za-z0-9][A-Za-z0-9 _()./+%\-]*(?:\|[A-Za-z0-9][A-Za-z0-9 _()./+%\-]*)+')


def replacement_target(query, carried):
    """Return intended canonical path or None for requests outside this grammar."""
    text = str(query or '').strip().rstrip('?.!').strip()
    text = re.sub(r'^(?:now\s+|please\s+)+', '', text, flags=re.I)
    m = re.fullmatch(r'(?:use|show|give|switch to|change to)\s+(?:only\s+|just\s+)?(.+?)\s+instead', text, re.I)
    if not m:
        m = re.fullmatch(r'(?:only|just)\s+(.+?)(?:\s+instead)?', text, re.I)
    if not m:
        return None
    target = m[1].strip().strip('`').strip()
    low = target.casefold()
    base = str(carried or '').strip()
    if low in {'ppp', 'mer'} and base.casefold() in {'gdp|mer', 'gdp|ppp'}:
        return 'GDP|' + low.upper()
    if low in _PV or low == 'wind':
        parts = base.split('|')
        if len(parts) >= 2 and parts[0].casefold() in {'capacity', 'capacity additions', 'secondary energy'} and parts[1].casefold() == 'electricity':
            leaf = ['Wind'] if low == 'wind' else ['Solar', 'PV']
            return '|'.join(parts[:2] + leaf)
    if _PATH.fullmatch(target) and not re.search(r'\b(?:in|for|under|from|with|and|against|excluding|except|without)\b', target, re.I):
        return target
    return None


def replacement_scope(previous, target):
    """Retain filters, not old candidate lists, units or observed model coverage."""
    scope = {'action': 'query', 'variable': target}
    for key in ('workspace_code', 'region', 'regions', 'start_year', 'end_year', 'requested_years', 'requested_regions'):
        value = previous.get(key)
        if value not in (None, '', [], {}):
            scope[key] = list(value) if isinstance(value, (list, tuple)) else value
    observed = set(previous.get('observed_dimensions') or [])
    for singular, plural in [('model', 'models'), ('scenario', 'scenarios')]:
        if singular in observed:
            continue
        if singular == 'scenario' and previous.get('all_scenarios') and previous.get('comparison') != 'scenario':
            # A broad request's scenario list records coverage, not a hard filter.
            continue
        if previous.get(plural):
            scope[plural] = list(previous[plural])
            if len(scope[plural]) == 1:
                scope[singular] = scope[plural][0]
        elif previous.get(singular):
            scope[singular] = previous[singular]
    scope['all_scenarios'] = not bool(scope.get('scenario') or scope.get('scenarios'))
    if len(scope.get('regions', [])) > 1:
        scope['comparison'] = 'region'
    elif len(scope.get('models', [])) > 1:
        scope['comparison'] = 'model'
    elif len(scope.get('scenarios', [])) > 1:
        scope['comparison'] = 'scenario'
    elif scope.get('requested_years'):
        scope['comparison'] = 'year'
    return scope


def selected_rows(rows, scope, *, finite, model_matches, scenario_matches):
    """Exact variable/study/raw-region scope; only finite selected observations.

    Return copies, with per-region latest-year selection if requested. Reject
    conflicting observations rather than choosing an arbitrary source value.
    """
    regions = scope.get('regions') or [scope.get('region')]
    regions = {str(r).casefold() for r in regions if r}
    models = scope.get('models') or ([scope['model']] if scope.get('model') else [])
    scenarios = scope.get('scenarios') or ([scope['scenario']] if scope.get('scenario') else [])
    exact = {str(y) for y in scope.get('requested_years', [])}
    start, end = scope.get('start_year'), scope.get('end_year')
    latest = start == end == -1 and not exact
    selected, cells = [], {}
    for row in rows:
        if row.get('variable') != scope['variable'] or row.get('workspace_code') != scope.get('workspace_code'):
            continue
        region = str(row.get('region') or '')
        model = str(row.get('modelName') or '')
        scenario = str(row.get('scenario') or '')
        unit = str(row.get('unit') or '')
        if region.casefold() not in regions or not (model and scenario and unit):
            continue
        if models and not any(model_matches(model, m) for m in models):
            continue
        if scenarios and not any(scenario_matches(scenario, s) for s in scenarios):
            continue
        values = {y: v for y, v in reported_values(row, finite).items() if
                  (y in exact if exact else latest or ((start is None or int(y) >= start) and (end is None or int(y) <= end)))}
        if not values:
            continue
        for year, value in values.items():
            key = (region, model, scenario, unit, year)
            if key in cells and float(cells[key]) != float(value):
                raise ValueError('Conflicting selected source observations')
            cells[key] = value
        copy = {k: v for k, v in row.items() if k != 'years' and not re.fullmatch(r'\d{4}', str(k))}
        copy['years'] = values
        selected.append(copy)
    if latest:
        max_by_region = {}
        for row in selected:
            region = row['region']
            max_by_region[region] = max(max_by_region.get(region, ''), max(row['years']))
        for row in selected:
            row['years'] = {y: v for y, v in row['years'].items() if y == max_by_region[row['region']]}
        selected = [row for row in selected if row['years']]
    return selected
