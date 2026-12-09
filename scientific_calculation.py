"""Deterministic binary64 calculations over a uniquely bound series; no source fetch."""
from dataclasses import dataclass
import math
import re
from scientific_binding import Binding, ScientificRequest, bind_scientific, binding_message, finite


@dataclass(frozen=True)
class Calculation:
    status: str
    value: float | str | None = None
    years: tuple[int, ...] = ()
    observations: tuple[tuple[int, float], ...] = ()


def calculate_scientific(request: ScientificRequest, binding: Binding) -> Calculation:
    if binding.status != 'bound':
        return Calculation(binding.status)
    if binding.row is None:
        return Calculation('invalid_binding')
    # A resolved binding is re-checked against the labels of its own record.
    checked_request = (request if binding.identity is None
                       else ScientificRequest(request.intent, binding.identity['runtime_scope']))
    checked = bind_scientific(checked_request, [binding.row], scoped_response=True)
    if checked.status != 'bound':
        return Calculation(checked.status)
    a, b = request.intent.start_year, request.intent.end_year
    op = request.intent.operation
    years = binding.row['years']
    if op == 'maximum':
        obs = tuple(sorted((int(k), float(v)) for k, v in years.items()
                           if isinstance(k, str) and re.fullmatch(r'[0-9]{4}', k)
                           and a <= int(k) <= b and finite(v)))
        maximum = max(v for _, v in obs)
        return Calculation('ok', maximum, tuple(y for y, v in obs if v == maximum), obs)
    x, y = float(years[str(a)]), float(years[str(b)])
    obs = ((a, x),) if a == b else ((a, x), (b, y))
    if op == 'value':
        if a != b:
            return Calculation('invalid_range')
        return Calculation('ok', x, (a,), obs)
    if op == 'direction':
        return Calculation('ok', 'increase' if y > x else 'decrease' if y < x else 'unchanged', (a, b), obs)
    if op == 'percentage_change' and x == 0:
        return Calculation('zero_baseline', observations=obs)
    if op not in ('absolute_change', 'percentage_change'):
        return Calculation('unsupported_operation')
    delta = y - x
    if not math.isfinite(delta):
        return Calculation('numeric_overflow', observations=obs)
    value = delta
    if op == 'percentage_change':
        value = (delta / x) * 100.0
        if delta != 0 and value == 0:
            return Calculation('numeric_underflow', observations=obs)
    if not math.isfinite(value):
        return Calculation('numeric_overflow', observations=obs)
    return Calculation('ok', value, (a, b), obs)


def _fmt(value):
    text = repr(0.0 if value == 0 else value)
    return text[:-2] if text.endswith('.0') else text


def calculation_message(request: ScientificRequest, binding: Binding, result: Calculation) -> str:
    if binding.status != 'bound':
        return binding_message(request.intent, binding)
    if result.status != 'ok':
        return (f'Recognized scientific operation: {request.intent.operation}. '
                f'Calculation unavailable ({result.status}). No calculation was performed. '
                'No wider scope was tried. Previous query and pending choices are unchanged.')
    op = request.intent.operation
    # Report the exact source unit of the bound series.
    unit = binding.identity['unit'] if binding.identity else request.scope['unit']
    a, b = request.intent.start_year, request.intent.end_year
    if op == 'value':
        answer = f'Value in {a}: {_fmt(result.value)} {unit}.'
    elif op == 'maximum':
        answer = (f'Maximum reported value in {a}–{b} (inclusive): {_fmt(result.value)} {unit}; '
                  f'year(s): {", ".join(map(str, result.years))}. '
                  f'Compared {len(result.observations)} finite reported observations; no interpolation.')
    else:
        x, y = result.observations[0][1], result.observations[-1][1]
        if op == 'direction':
            answer = f'Direction between {a} and {b}: {result.value} (endpoint comparison, not a monotonic trend).'
        elif op == 'absolute_change':
            answer = f'Absolute change (end minus start), {a}–{b}: {_fmt(result.value)} {unit}.'
        else:
            answer = f'Percentage change ((end minus start) / start × 100), {a}–{b}: {_fmt(result.value)}%.'
            if x < 0:
                answer += ' The baseline is negative; this is the signed formula, not a growth-rate interpretation.'
        answer += f' Endpoints: {a} = {_fmt(x)} {unit}; {b} = {_fmt(y)} {unit}.'
    scope = '; '.join(f'{key}={value}' for key, value in request.scope.items())
    resolved = ''
    if binding.identity:
        identity = binding.identity
        resolved = ('\nResolved source series: ' + '; '.join(
            f'{key}={identity[key]}' for key in ('workspace_code', 'modelName', 'scenario', 'variable', 'region', 'unit'))
            + f"; modelId={identity['modelId'] or 'unknown'}; resultId={identity['resultId'] or 'unknown'}.")
        relabelled = {k: v for k, v in identity['resolution'].items() if v != 'exact_source_label'}
        if relabelled:
            resolved += ' Label resolution: ' + '; '.join(f'{k} by {v}' for k, v in relabelled.items()) + '.'
    return (f'{answer}\nScope: {scope}.{resolved}\nSource: loaded Python records; '
            'values, completeness and snapshot equivalence are not independently verified against the source. '
            'Previous query and pending choices are unchanged.')


_METHODS = {
    'value': 'Reported observation for the requested year; no interpolation.',
    'absolute_change': 'end minus start, binary64 arithmetic; no interpolation.',
    'percentage_change': '(end minus start) / start × 100, binary64 arithmetic; undefined for a zero start.',
    'direction': 'Sign of end minus start (endpoint comparison, not a monotonic trend).',
    'maximum': 'Maximum of finite reported observations in the inclusive year window; no interpolation.',
}


def scientific_metadata(request: ScientificRequest | None, binding: Binding, result: Calculation | None,
                        *, operation: str, cache: dict | None = None) -> dict:
    """Structured description of one scientific turn; asserts no verification it did not do."""
    identity = dict(binding.identity) if binding.identity else None
    if identity:
        identity.pop('runtime_scope', None)
    ok = result is not None and result.status == 'ok'
    observations = [{'year': y, 'value': v} for y, v in (result.observations if result else ())]
    limitations = [
        'Values come from the loaded Python records; they were not independently verified against the source.',
        'Completeness of the loaded records and equivalence with the published snapshot are not verified.',
    ]
    if identity and not identity.get('raw_labels_captured_before_normalization'):
        limitations.append('Source labels were read after runtime label normalization, not as originally received.')
    if identity and identity['resolution'].get('modelName') != 'exact_source_label':
        limitations.append('The requested model label differs from the source label; it was resolved by '
                           f"{identity['resolution']['modelName']} only.")
    source_model = (identity or {}).get('source_model') or {}
    if source_model and source_model.get('verification_status') != 'catalogue_model_id_match':
        limitations.append(f"Source model is not linked to a model catalogue entry ({source_model.get('mapping_evidence')}).")
    if not ok:
        limitations.append('No calculation was performed; no wider scope was tried.')
    scope = dict(request.scope) if request else {}
    return {
        'operation': operation,
        'requested_scope': {**scope, **({'start_year': request.intent.start_year,
                                         'end_year': request.intent.end_year} if request else {})},
        'resolved_source_identity': identity,
        'binding_status': binding.status,
        'binding_detail': binding.detail,
        'calculation_status': result.status if result else binding.status,
        'input_observations': observations,
        'source_unit': identity['unit'] if identity else None,
        'calculation_method': _METHODS.get(operation),
        'result': ({'value': result.value, 'unit': '%' if operation == 'percentage_change' else
                    None if operation == 'direction' else identity['unit'] if identity else None,
                    'years': list(result.years)} if ok else None),
        'cache_identity': cache,
        'provenance': {
            'source': 'Python runtime loaded timeseries records',
            'independent_source_verification': False,
            'source_completeness_verified': False,
            'snapshot_equivalence_verified': False,
        },
        'limitations': limitations,
    }
