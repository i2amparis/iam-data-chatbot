"""Exact identity binding within supplied records; no computation or completeness claim."""
from dataclasses import dataclass
import math
import re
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


def binding_message(intent: ScientificIntent, binding: Binding) -> str:
    detail = ('One exact series in the loaded Python records has the required finite observations. '
              'Raw source identity, completeness and snapshot equivalence are not independently verified.'
              if binding.status == 'bound' else f'Exact series binding did not succeed ({binding.status}) in the loaded Python records. No wider scope was tried.')
    return (f'Recognized scientific operation: {intent.operation}. {detail} '
            'No calculation was performed. Previous query and pending choices are unchanged.')
