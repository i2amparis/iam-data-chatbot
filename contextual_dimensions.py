"""Bounded model/scenario edits. Explicit filters are not observed coverage."""
from dataclasses import dataclass
import re
from contextual_variable import replacement_scope

FAMILIES = {
    'baseline': 'Baseline', 'current policy': 'Current Policies',
    'current policies': 'Current Policies', 'ndc': 'NDC',
    'net zero': 'Net Zero', 'net-zero': 'Net Zero',
}

@dataclass(frozen=True)
class DimensionEdit:
    dimension: str
    operation: str
    target: str = ''


def normalize(query):
    return re.sub(r'\s+', ' ', str(query or '').strip()).rstrip('?.!').strip()


def readout_kind(query):
    text = normalize(query).casefold()
    if re.fullmatch(r'which models (?:provide|report|publish|have data for) (?:this|it|this data|this variable)', text):
        return 'availability'
    if re.fullmatch(r'which models? did you use', text):
        return 'used'
    return None


def parse_dimension_edit(query, models, scenarios):
    """Resolve short full-match edits against exact runtime labels or families.

    Unknown bare labels fall through; explicit `model`/`scenario` labels are
    intercepted so that an absent target cannot silently broaden the request.
    No fuzzy matching, compound dimensions, or implicit family substitution.
    """
    text = re.sub(r'^(?:(?:now|please|and)\s+)+', '', normalize(query), flags=re.I)
    m = re.fullmatch(r'(?:(?:show |use )?all (models|scenarios) again|use all (models|scenarios))', text, re.I)
    if m:
        return DimensionEdit(next(v for v in m.groups() if v).casefold()[:-1], 'clear')
    # Recognize a polite retain-only request without broadening the label.
    keep = re.fullmatch(r'keep\s+only\s+(.+?)(?:,?\s+please)?', text, re.I)
    if keep:
        text = 'only ' + keep[1].strip()
    patterns = [
        ('replace', r'(?:(?:use|show)\s+)?(?:only|just)\s+(.+?)(?:\s+instead)?'),
        ('replace', r'(?:use|switch to|change to)\s+(.+?)\s+instead'),
        ('add', r'(?:also\s+(?:include|add)|include|add)\s+(.+?)(?:\s+(?:too|as well))?'),
        ('add', r'compare\s+(?:with|against)\s+(.+?)\s+(?:too|as well)'),
    ]
    for op, pattern in patterns:
        m = re.fullmatch(pattern, text, re.I)
        if m:
            break
    else:
        return None
    label = m[1].strip().strip('`').strip()
    label = re.sub(r'^the\s+', '', label, flags=re.I)
    hint = None
    explicit = re.fullmatch(r'(model|scenario)\s+(.+)', label, re.I)
    suffix = re.fullmatch(r'(.+?)\s+(model|scenario)', label, re.I)
    if explicit:
        hint, label = explicit[1].casefold(), explicit[2].strip('` ')
    elif suffix:
        hint, label = suffix[2].casefold(), suffix[1].strip('` ')
    # Never silently ignore a second filter or an analytical clause.
    if re.search(r'\b(?:and|or|in|for|under|with|without|excluding|except|from|between|versus)\b', label, re.I):
        return None
    if not label or len(label) > 100 or '|' in label:
        return None
    if re.fullmatch(r'\d{4}', label):
        return None
    model_hits = sorted({str(v) for v in models if str(v).casefold() == label.casefold()}) if hint != 'scenario' else []
    # Case-only model spellings are equivalent in the existing row selector.
    if model_hits:
        model_hits = [label if label in model_hits else model_hits[0]]
    scenario_hits = sorted({str(v) for v in scenarios if str(v).casefold() == label.casefold()}) if hint != 'model' else []
    if hint != 'model' and label.casefold() in FAMILIES:
        scenario_hits = [FAMILIES[label.casefold()]]
    if len(model_hits) + len(scenario_hits) > 1:
        raise ValueError('Please specify the exact model or scenario label; the name is ambiguous.')
    if model_hits:
        return DimensionEdit('model', op, model_hits[0])
    if scenario_hits:
        return DimensionEdit('scenario', op, scenario_hits[0])
    if hint:
        # Explicit unknown label is a real attempted filter (not a fallback).
        return DimensionEdit(hint, op, label)
    return None


def dimension_scope(previous, edit):
    scope = replacement_scope(previous, previous['variable'])
    singular, plural = edit.dimension, edit.dimension + 's'
    current = list(scope.get(plural) or ([scope[singular]] if scope.get(singular) else []))
    if edit.operation == 'clear':
        targets = []
    elif edit.operation == 'replace':
        targets = [edit.target]
    else:
        if not current:
            raise ValueError(f'The current scope has no explicit {singular} restriction. Select one first or keep all {plural}; observed coverage is not a filter.')
        targets = current + [edit.target]
    # Do not freeze observed labels from previous results into a new filter.
    targets = list({v.casefold(): v for v in reversed(targets)}.values())[::-1]
    scope.pop(singular, None)
    scope.pop(plural, None)
    if targets:
        scope[plural] = targets
        if len(targets) == 1:
            scope[singular] = targets[0]
    scope['all_scenarios'] = not bool(scope.get('scenario') or scope.get('scenarios'))
    scope.pop('comparison', None)
    for dim, key in [('region','regions'), ('model','models'), ('scenario','scenarios'), ('year','requested_years')]:
        if len(scope.get(key) or []) > 1:
            scope['comparison'] = dim
            break
    return scope


def filter_description(scope, dimension):
    values = scope.get(dimension + 's') or ([scope[dimension]] if scope.get(dimension) else [])
    return ', '.join(f'`{v}`' for v in values) if values else 'all ' + dimension + 's'
