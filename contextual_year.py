"""Conservative, typed temporal edits of a successful numeric scope."""
from dataclasses import dataclass
import re
from contextual_variable import replacement_scope

_YEAR = r'(?:19|2\d)\d{2}'
_LIST = rf'{_YEAR}(?:\s*(?:,\s*(?:and\s+)?|\band\b\s*|&\s*){_YEAR})*'
MAX_DISCRETE_YEARS = 12


@dataclass(frozen=True)
class TemporalEdit:
    kind: str
    years: tuple[int, ...] = ()


def parse_temporal_edit(query):
    """Full-match short temporal-only follow-ups; never swallow other filters."""
    text = re.sub(r'\s+', ' ', str(query or '').strip()).rstrip('?.!').strip()
    text = re.sub(r'^(?:(?:now|please|and)\s+)+', '', text, flags=re.I)
    # Polite, complete temporal-only requests. Do not remove other filters.
    m = re.fullmatch(rf'(?:(?:can|could|would) you\s+)?(?:add|include)\s+(?:(?:the\s+)?years?\s+)?({_LIST})\s+to\s+(?:this|that|the)\s+(?:comparison|selection)(?:,?\s+please)?', text, re.I)
    if m:
        return TemporalEdit('add', _years(m[1]))
    m = re.fullmatch(rf'(?:(?:can|could|would) you\s+)?keep\s+only\s+(?:(?:the\s+)?years?\s+)?({_LIST})(?:\s+now)?(?:,?\s+please)?', text, re.I)
    if m:
        return TemporalEdit('replace', _years(m[1]))
    if re.fullmatch(r'(?:(?:show|use|give)(?: me)?\s+)?(?:the\s+)?latest(?: available)? year(?: instead)?', text, re.I):
        return TemporalEdit('latest')
    m = re.fullmatch(rf'(?:from\s+({_YEAR})\s+(?:to|through)\s+({_YEAR})|between\s+({_YEAR})\s+and\s+({_YEAR}))', text, re.I)
    if m:
        return TemporalEdit('range', tuple(sorted(int(v) for v in m.groups() if v)))
    m = re.fullmatch(rf'(?:compare\s+(?:(?:it|that|this)\s+)?(?:with|to|against)\s+({_LIST})\s+(?:too|as well)|(?:also\s+(?:include|add|show)|add|include)\s+({_LIST})(?:\s+(?:too|as well))?|({_LIST})\s+(?:too|as well))', text, re.I)
    if m:
        return TemporalEdit('add', _years(next(v for v in m.groups() if v)))
    m = re.fullmatch(rf'(?:only|just)\s+({_LIST})(?:\s+instead)?', text, re.I)
    if m:
        return TemporalEdit('replace', _years(m[1]))
    m = re.fullmatch(rf'(?:(?:what|how)\s+about\s+({_YEAR})|(?:use|show)\s+({_YEAR})\s+instead|({_YEAR})\s+instead|(?:set|change)\s+(?:the\s+)?year\s+to\s+({_YEAR}))', text, re.I)
    if m:
        return TemporalEdit('replace', _years(next(v for v in m.groups() if v)))
    return None


def _years(text):
    return tuple(sorted(set(map(int, re.findall(_YEAR, text)))))


def temporal_scope(previous, edit):
    """Retain non-temporal filters, reset stale coverage, return a new request.

    Adding discrete years to a range/open period/latest is intentionally
    ambiguous: require an explicit list rather than silently dropping years.
    """
    variable = previous.get('variable') or (previous.get('variables') or [''])[0]
    scope = replacement_scope(previous, variable)
    for key in ('start_year', 'end_year', 'requested_years'):
        scope.pop(key, None)
    if scope.get('comparison') == 'year':
        scope.pop('comparison')
    if edit.kind == 'latest':
        scope.update(start_year=-1, end_year=-1)
    elif edit.kind == 'range':
        scope.update(start_year=min(edit.years), end_year=max(edit.years))
    else:
        years = set(edit.years)
        if edit.kind == 'add':
            existing = previous.get('requested_years') or []
            if not existing:
                start, end = previous.get('start_year'), previous.get('end_year')
                if start is None or start != end or not 1900 <= int(start) <= 2999:
                    raise ValueError('Please specify the complete list of years to compare. Adding a year to a range, open period or latest-year request is ambiguous.')
                existing = [start]
            years.update(int(y) for y in existing)
        if not years or len(years) > MAX_DISCRETE_YEARS:
            raise ValueError('Please specify between 1 and 12 distinct years for a discrete comparison.')
        scope.update(start_year=min(years), end_year=max(years))
        if len(years) > 1:
            scope['requested_years'] = sorted(years)
            scope.setdefault('comparison', 'year')
    return scope


def temporal_description(scope):
    if scope.get('requested_years'):
        return 'discrete years ' + ', '.join(map(str, scope['requested_years']))
    start, end = scope.get('start_year'), scope.get('end_year')
    if start == end == -1:
        return 'latest reported year within each retained region and filter set (not necessarily a common year across regions or models)'
    if start == end:
        return f'year {start}'
    return f'continuous range {start} to {end}'
