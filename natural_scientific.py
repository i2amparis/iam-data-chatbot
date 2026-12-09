"""Natural-language front end for the scientific calculation engine.

Reads the operation (scientific_intent.natural_operation) and the six scope
fields of ``scientific_binding.FIELDS`` from an ordinary sentence, using only
exact labels of the loaded records. The result is either one or more
``ScientificRequest`` objects for the unchanged binding and calculation engine,
or a clarification that names what is missing or ambiguous. Nothing is
guessed, widened or substituted: a field that the sentence does not settle
is asked for, except a unit when the series has exactly one recorded unit,
which is then disclosed.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import re

from canonical_aliases import (
    REGION_ALIASES,
    exact_catalogue_variables_in_query,
    preferred_variable_from_query,
)
from canonical_identity import SourceIdentityIndex, SourceSeries, resolve_model
from scientific_binding import ScientificRequest
from scientific_intent import NaturalOperation, ScientificIntent, natural_operation

_LIST_LIMIT = 12
_OPERATION_TEXT = {
    "value": "the reported value",
    "absolute_change": "the absolute change",
    "percentage_change": "the percentage change",
    "change_unspecified": "the change",
    "scenario_percentage_difference": "a percentage difference between scenarios",
    "comparison": "the reported values of the compared scenarios",
}


@dataclass(frozen=True)
class NaturalScientific:
    kind: str  # requests | clarify | unsupported
    operation: NaturalOperation
    requests: tuple[ScientificRequest, ...] = ()
    message: str = ""
    read_as: dict = field(default_factory=dict)
    notes: tuple[str, ...] = ()


def _listing(values) -> str:
    values = sorted({str(v) for v in values if v is not None}, key=str.casefold)
    shown = ", ".join(f"`{v}`" for v in values[:_LIST_LIMIT])
    more = len(values) - _LIST_LIMIT
    return shown + (f" and {more} more" if more > 0 else "")


def _overlaps(span, taken) -> bool:
    return any(span[0] < end and start < span[1] for start, end in taken)


def _workspaces(text: str, index) -> list[tuple[str, tuple[int, int]]]:
    found = []
    codes = index.models if isinstance(index, SourceIdentityIndex) else index
    for code in sorted(codes, key=len, reverse=True):
        c = re.escape(code)
        patterns = (
            rf"\b(?:workspace|study)(?:_code)?\s*[:=]?\s*[\"'`]?({c})[\"'`]?(?![\w-])",
            rf"(?<![\w-])[\"'`]?({c})[\"'`]?\s+(?:study|workspace)\b",
        )
        for pattern in patterns:
            for match in re.finditer(pattern, text, re.IGNORECASE):
                span = match.span(1)
                if not _overlaps(span, [s for _, s in found]):
                    found.append((code, span))
    return found


def _named_models(text: str, names, taken) -> list[tuple[str, tuple[int, int]]]:
    """Typed model labels: exact case anywhere, other case only next to "model"."""
    found = []
    for name in sorted(set(names), key=len, reverse=True):
        pattern = r"(?<![\w.\-|])" + re.escape(name) + r"(?![\w\-|]|\.\d)"
        for match in re.finditer(pattern, text, re.IGNORECASE):
            span = match.span()
            if _overlaps(span, taken) or _overlaps(span, [s for _, s in found]):
                continue
            typed = match.group(0)
            beside_model = bool(
                re.search(r"\bmodels?\s*[:=]?\s*$", text[:span[0]], re.IGNORECASE)
                or re.match(r"\s+models?\b", text[span[1]:], re.IGNORECASE)
            )
            if typed == name or beside_model:
                found.append((typed, span))
    return found


def _codes(text: str, values, taken, *, label: str) -> list[tuple[str, tuple[int, int]]]:
    """Whole catalogue codes typed in the text (``Baseline`` is not in ``PR_Baseline``).

    Exact case anywhere; another case only next to the dimension word. A
    verbatim code wins over a code that differs only in case (``Baseline``
    typed is ``Baseline``, never ``baseline``), and the order does not depend
    on set iteration.
    """
    found = []
    ordered = sorted({v for v in values if isinstance(v, str) and v.strip()}, key=lambda v: (-len(v), v))
    for exact_case in (True, False):
        for value in ordered:
            pattern = r"(?<![A-Za-z0-9_\-|])" + re.escape(value) + r"(?![A-Za-z0-9_\-|])"
            for match in re.finditer(pattern, text, re.IGNORECASE):
                if (match.group(0) == value) != exact_case:
                    continue
                span = match.span()
                if _overlaps(span, taken) or _overlaps(span, [s for _, s in found]):
                    continue
                beside = bool(
                    re.search(rf"\b{label}s?\s*[:=]?\s*$", text[:span[0]], re.IGNORECASE)
                    or re.match(rf"\s+{label}s?\b", text[span[1]:], re.IGNORECASE)
                )
                if exact_case or beside:
                    found.append((value, span))
    found.sort(key=lambda item: (-len(item[0]), item[0], item[1]))
    return found


def _units(text: str, units, taken) -> list[tuple[str, tuple[int, int]]]:
    found = []
    for unit in sorted({u for u in units if isinstance(u, str) and u.strip()}, key=len, reverse=True):
        pattern = r"(?<![\w/])" + re.escape(unit) + r"(?![\w/])"
        for match in re.finditer(pattern, text):
            span = match.span()
            if not _overlaps(span, taken) and not _overlaps(span, [s for _, s in found]):
                found.append((unit, span))
    return found


# Public readers of typed scope, shared with turn_intent (one scope reader).
def typed_workspaces(text: str, codes) -> list[tuple[str, tuple[int, int]]]:
    """Study codes typed next to "study"/"workspace"."""
    return _workspaces(text, codes)


def typed_models(text: str, names, taken=()) -> list[tuple[str, tuple[int, int]]]:
    return _named_models(text, names, list(taken))


def typed_codes(text: str, values, taken=(), *, label: str) -> list[tuple[str, tuple[int, int]]]:
    return _codes(text, values, list(taken), label=label)


def typed_units(text: str, units, taken=()) -> list[tuple[str, tuple[int, int]]]:
    return _units(text, units, list(taken))


def _scope_signal(operation: NaturalOperation, workspaces, models, variables) -> bool:
    """Engage only for an explicit scientific scope; other questions keep their routes."""
    if operation.operation in ("value", "comparison"):
        return bool(workspaces and models)
    return bool(workspaces or models or any("|" in v for v in variables))


def natural_scientific(text: str, index: SourceIdentityIndex | None) -> NaturalScientific | None:
    found = _natural_scientific(text, index)
    # A value question that does not name one complete series (for example no
    # scenario) is a data request: the existing data path shows every matching
    # series. Calculations and comparisons still ask.
    if found is not None and found.operation.operation == "value" and found.kind == "clarify":
        return None
    return found


def _natural_scientific(text: str, index: SourceIdentityIndex | None) -> NaturalScientific | None:
    operation = natural_operation(text)
    if operation is None or not isinstance(index, SourceIdentityIndex):
        return None
    text = " ".join(str(text or "").split())
    workspaces = _workspaces(text, index)
    taken = [span for _, span in workspaces]
    ws_codes = list(dict.fromkeys(code for code, _ in workspaces))
    model_pool = (
        set().union(*(index.models[c] for c in ws_codes)) if ws_codes
        else set().union(*index.models.values()) if index.models else set()
    )
    models = _named_models(text, model_pool, taken)
    typed_models = list(dict.fromkeys(typed for typed, _ in models))
    # Variables typed verbatim are only known once rows are chosen; a cheap
    # signal is any catalogue-shaped path in the text.
    path_like = re.findall(r"[A-Za-z][\w .+\-/()]*(?:\|[\w .+\-/()]+)+", text)
    if not _scope_signal(operation, ws_codes, typed_models, path_like):
        return None
    taken += [span for _, span in models]
    read_as: dict = {}
    op_text = _OPERATION_TEXT[operation.operation]

    def clarify(need: str) -> NaturalScientific:
        known = "; ".join(f"{k}={v}" for k, v in read_as.items())
        lead = (_scenario_gap_text() + " To show the reported value of each scenario instead, I need"
                if operation.operation == "scenario_percentage_difference"
                else f"To calculate {op_text} I need")
        message = (
            f"{lead} {need}"
            + (f" Read so far: {known}." if known else "")
            + " Nothing was calculated and no scope was assumed."
        )
        return NaturalScientific("clarify", operation, message=message, read_as=dict(read_as))

    if operation.operation == "change_unspecified":
        a, b = operation.years
        return NaturalScientific("clarify", operation, message=(
            f"Should the change from {a} to {b} be the absolute change (end minus start, in the source unit) "
            "or the percentage change? Ask again with \"absolute change\" or \"percentage change\". "
            "Nothing was calculated."))

    # Study.
    if len(ws_codes) > 1:
        return clarify(f"one study; the question names several: {_listing(ws_codes)}.")
    if not ws_codes:
        if len(typed_models) == 1:
            holders = {}
            for code in sorted(index.models):
                found = resolve_model(index, code, typed_models[0])
                if found.status == "resolved":
                    ids = ", ".join(found.model_ids) or "unknown"
                    holders[code] = f"`{code}` (source model {found.model_name}, modelId {ids})"
            if holders:
                read_as["model"] = typed_models[0]
                return clarify(f"the study (workspace). `{typed_models[0]}` resolves to a source model in: "
                               + "; ".join(holders.values()) + ". These are different source models.")
        return clarify("the study (workspace), for example \"in workspace world-headed\".")
    workspace = ws_codes[0]
    read_as["workspace_code"] = workspace

    # Model.
    if not typed_models:
        return clarify(f"the model. Models in `{workspace}`: {_listing(index.models[workspace])}.")
    if len(typed_models) > 1 and operation.operation == "comparison":
        return None  # a model comparison keeps its own route
    if len(typed_models) > 1:
        return clarify(f"one model; the question names several: {_listing(typed_models)}.")
    typed_model = typed_models[0]
    resolution = resolve_model(index, workspace, typed_model)
    read_as["model"] = typed_model
    if resolution.status != "resolved":
        # The binding step reports the exact identity failure; pass it on.
        scope = {"workspace_code": workspace, "modelName": typed_model,
                 "scenario": "-", "variable": "-", "region": "-", "unit": "-"}
        return _requests(operation, [scope], read_as, ())
    rows: list[SourceSeries] = index.rows(workspace, resolution.model_name)

    # Variable: exact catalogue path first; an alias only when it names one
    # variable of this model, and the reading is disclosed.
    notes: list[str] = []
    variables = {s.variable for s in rows if isinstance(s.variable, str)}
    verbatim = exact_catalogue_variables_in_query(text, variables)
    if verbatim:
        variable = verbatim[0]
    else:
        variable = preferred_variable_from_query(text, variables)
        if variable is None:
            return clarify(f"the exact variable. `{resolution.model_name}` in `{workspace}` reports "
                           f"{len(variables)} variables, for example {_listing(sorted(variables)[:_LIST_LIMIT])}.")
        notes.append(f"Variable read as `{variable}` from the wording of the question.")
    read_as["variable"] = variable
    taken += [m.span() for m in re.finditer(re.escape(variable), text)]
    rows = [s for s in rows if s.variable == variable]

    # Units are masked before scenario and region so "Mt CO2/yr" is not read as a code.
    unit_mentions = _units(text, {s.unit for s in rows}, taken)
    taken += [span for _, span in unit_mentions]

    # Scenario(s).
    scenarios = _codes(text, {s.scenario for s in rows}, taken, label="scenario")
    named_scenarios = list(dict.fromkeys(v for v, _ in scenarios))
    taken += [span for _, span in scenarios]
    if operation.operation == "comparison" and len(named_scenarios) < 2:
        return None  # not a scenario comparison of one model
    if not named_scenarios:
        typed = re.search(r"\bscenario\s*[:=]?\s*([^\s,;?!]+)", text, re.IGNORECASE)
        unknown = (f"a scenario of this series; `{typed.group(1)}` is not one. It has: "
                   if typed else f"the scenario. `{variable}` from `{resolution.model_name}` has: ")
        return clarify(unknown + f"{_listing({s.scenario for s in rows})}.")
    if len(named_scenarios) > 1 and operation.operation not in ("scenario_percentage_difference", "comparison"):
        return clarify(f"one scenario; the question names several: {_listing(named_scenarios)}.")
    read_as["scenario"] = ", ".join(named_scenarios)
    rows = [s for s in rows if s.scenario in named_scenarios]

    # Region: an exact code, or a region alias whose region this series has.
    regions = {s.region for s in rows if isinstance(s.region, str)}
    named_regions = list(dict.fromkeys(v for v, _ in _codes(text, regions, taken, label="region")))
    if not named_regions:
        low = text.casefold()
        for phrases, canonical in REGION_ALIASES:
            # Short aliases ("us", "eu") are ordinary words in a sentence; only
            # longer ones are read as places here.
            if canonical in regions and any(
                len(p) >= 4 and re.search(r"\b" + re.escape(p) + r"\b", low) for p in phrases
            ):
                named_regions.append(canonical)
    if not named_regions:
        return clarify(f"the region; none was named, and no default region is assumed. "
                       f"Regions for this series: {_listing(regions)}.")
    if len(named_regions) > 1:
        return clarify(f"one region; the question names several: {_listing(named_regions)}.")
    region = named_regions[0]
    read_as["region"] = region
    rows = [s for s in rows if s.region == region]

    # Unit: typed, else the one recorded unit of these series.
    units = {s.unit for s in rows if isinstance(s.unit, str)}
    typed_units = list(dict.fromkeys(u for u, _ in unit_mentions if u in units))
    if typed_units:
        unit = typed_units[0]
    elif re.search(r"\bunits?\b", text, re.IGNORECASE):
        return clarify(f"a recorded unit; the unit named is not one of this series: {_listing(units)}.")
    elif len(units) == 1:
        unit = next(iter(units))
        notes.append(f"Unit not stated; `{unit}` is the only recorded unit of this series.")
    else:
        return clarify(f"the unit. This series is recorded in: {_listing(units)}.")
    read_as["unit"] = unit

    scopes = [{"workspace_code": workspace, "modelName": typed_model, "scenario": scenario,
               "variable": variable, "region": region, "unit": unit} for scenario in named_scenarios]
    return _requests(operation, scopes, read_as, tuple(notes))


def _scenario_gap_text() -> str:
    return ("A percentage difference between two scenarios is not a supported scientific operation, "
            "so no percentage was calculated.")


def _requests(operation: NaturalOperation, scopes, read_as, notes) -> NaturalScientific:
    if operation.operation == "scenario_percentage_difference":
        years = operation.years
        if len(scopes) < 2 or len(years) != 1:
            need = ("two scenarios and one year" if len(years) != 1 else "two scenarios")
            return NaturalScientific("unsupported", operation, message=(
                _scenario_gap_text() + f" To show the inputs I need {need}. Nothing was calculated."),
                read_as=dict(read_as), notes=notes)
        # Only the reported value of each scenario is shown (supported operation).
        requests = tuple(ScientificRequest(ScientificIntent("value", years[0], years[0]), scope) for scope in scopes)
        return NaturalScientific("unsupported", operation, requests, _scenario_gap_text(), dict(read_as), notes)
    if operation.operation == "comparison":
        year = operation.years[0]
        requests = tuple(ScientificRequest(ScientificIntent("value", year, year), scope) for scope in scopes)
        return NaturalScientific("requests", operation, requests, (
            "Reported value of each scenario, side by side; no difference between them was calculated."),
            dict(read_as), notes)
    if operation.operation == "value":
        requests = tuple(
            ScientificRequest(ScientificIntent("value", year, year), scope)
            for scope in scopes for year in operation.years
        )
    else:
        a, b = operation.years
        requests = tuple(ScientificRequest(ScientificIntent(operation.operation, a, b), scope) for scope in scopes)
    return NaturalScientific("requests", operation, requests, "", dict(read_as), notes)
