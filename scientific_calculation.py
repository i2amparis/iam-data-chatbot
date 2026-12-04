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
    checked = bind_scientific(request, [binding.row], scoped_response=True)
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
    unit = request.scope['unit']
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
    return (f'{answer}\nScope: {scope}.\nSource: loaded Python records; '
            'raw source identity, completeness and snapshot equivalence are not independently verified. '
            'Previous query and pending choices are unchanged.')
