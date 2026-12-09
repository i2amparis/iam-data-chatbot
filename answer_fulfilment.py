"""Answer fulfilment diagnostics: did the answer deliver what the turn asked for?

Diagnostic only. The assessment compares the operation the typed turn intent
(``turn_intent.TurnIntent``) requested with the kind of response that was
delivered, and records mismatches. It never reroutes, rewrites or clarifies.

The classification is pure: it reads only the answer text, the route decision,
the response entities and the clarification payload, exactly the fields a
``/query`` response carries. The same function therefore assesses a live turn
(``ConversationManager.last_fulfilment``) and a stored benchmark response.

What it does not establish: whether delivered values are scientifically
correct. A ``fulfilled`` status means the response type matches the request,
not that the numbers were verified against the source records.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Iterable, Mapping

from canonical_aliases import regions_equivalent
from turn_intent import (CALCULATE, COMPARE, ENUMERATE, EXISTENCE, EXPLAIN, RETRIEVE,
                         UNKNOWN, TurnIntent)

# --- delivered response kinds ------------------------------------------------
VALUES = "values"                # reported or calculated numbers for a scope
EXISTENCE_ANSWER = "existence"   # a yes/no availability answer
CATALOGUE = "catalogue"          # a list of models, scenarios, variables, studies...
EXPLANATION = "explanation"      # prose without data values
CLARIFICATION = "clarification"  # a question back to the user
NO_DATA = "no_data"              # nothing matched / unsupported request
NAVIGATION = "navigation"        # links to the site or the data explorer
OTHER = "other"                  # greeting, small talk, unrecognised input
EMPTY = "empty"

# --- statuses ----------------------------------------------------------------
FULFILLED = "fulfilled"
VALID_CLARIFICATION = "valid_clarification"
CLARIFICATION_UNVERIFIED = "clarification_unverified"
NO_DATA_STATUS = "no_data"
MISMATCH = "mismatch"
NOT_ASSESSED = "not_assessed"

# --- mismatch codes ------------------------------------------------------------
VALUES_AS_AVAILABILITY = "values_requested_availability_returned"
VALUES_NOT_DELIVERED = "values_requested_no_values_returned"
EXPLANATION_AS_DATA = "explanation_requested_data_returned"
ABSOLUTE_AS_PERCENTAGE = "absolute_change_requested_percentage_returned"
PERCENTAGE_AS_ABSOLUTE = "percentage_change_requested_absolute_returned"
CALCULATION_NOT_PERFORMED = "calculation_requested_values_only"
EXACT_SCENARIO_EXPANDED = "exact_scenario_requested_family_returned"
EXCLUSION_VIOLATED = "explicit_exclusion_violated"
CLARIFICATION_OF_TYPED = "clarification_for_typed_dimension"

MISMATCH_CODES = (VALUES_AS_AVAILABILITY, VALUES_NOT_DELIVERED, EXPLANATION_AS_DATA,
                  ABSOLUTE_AS_PERCENTAGE, PERCENTAGE_AS_ABSOLUTE, CALCULATION_NOT_PERFORMED,
                  EXACT_SCENARIO_EXPANDED, EXCLUSION_VIOLATED, CLARIFICATION_OF_TYPED)

_VALUE_OPERATIONS = (RETRIEVE, CALCULATE, COMPARE)

# Route reasons (manager._record_route_decision) whose answers are lists from
# the catalogue rather than values.
_CATALOGUE_REASON = re.compile(
    r"availability|catalogue|listing for active study|models with results for region|"
    r"models of previous successful result|plot variable discovery|study suggestion|"
    r"bounded temporal/discovery|study summary",
    re.IGNORECASE,
)
_NAVIGATION_REASON = re.compile(
    r"navigation|data explorer link|charts delegated|data download|data source question",
    re.IGNORECASE,
)
_OTHER_REASON = re.compile(r"greeting|small talk|unrecognized input|yes/no without active", re.IGNORECASE)
_CLARIFICATION_REASON = re.compile(
    r"clarification|needs variable|needs a named|needs explicit scope|named without a variable|ambiguous|"
    r"unresolved|request: clarify|exact binding: (?:ambiguous|missing)|without active clarification",
    re.IGNORECASE,
)
_CLARIFICATION_TEXT = re.compile(
    r"please (?:name|specify|choose|pick|check the exact|tell me)|ask again with|which (?:one|of these)|"
    r"did you mean|could you (?:name|specify|clarify)",
    re.IGNORECASE,
)
# The engine declined: no exact series (no_match, unverified_mapping,
# invalid_range...) or an unsupported natural request. A refusal, not a gap.
_ENGINE_REFUSAL = re.compile(r"exact binding: (?!bound\b)(?!ambiguous\b)(?!missing\b)\w+|"
                             r"natural scientific request: unsupported", re.IGNORECASE)
# Kept in step with fastapi_app._NO_DATA_ANSWER_MARKERS (read there for /query).
_NO_DATA_TEXT = re.compile(
    r"i could not find data|i couldn't find data|no data found|no data matched|no time ?series data|"
    r"i can(?:'t|not) combine|incompatible units|i can(?:'t|not) plot|could not identify (?:enough|variable|a variable)|"
    r"not found in loaded data|could not match model|no loaded record|is not supported|not supported yet|"
    r"cannot be calculated|can't be calculated",
    re.IGNORECASE,
)
_NUMBER_CELL = r"\s*[-+−]?\d[\d,]*(?:\.\d+)?\s*"
_VALUE_ROW = re.compile(rf"^\|(?:[^|\n]*\|)*{_NUMBER_CELL}\|", re.MULTILINE)
_SERIES_HEADING = re.compile(r"^\*\*([^*\n]+?) - ([^*\n]+)\*\*$", re.MULTILINE)
_ABSOLUTE = re.compile(r"absolute change \(end minus start\)", re.IGNORECASE)
_PERCENT = re.compile(r"percentage change \(\(end minus start\)|change[^.\n|]{0,40}?[-+−]?\d+(?:\.\d+)?\s?%",
                      re.IGNORECASE)
_YES_NO = re.compile(r"^\s*(?:yes|no)[.,:;]", re.IGNORECASE)


@dataclass(frozen=True)
class Fulfilment:
    requested: str                  # the TurnIntent operation, or "unknown"
    delivered: str                  # one of the delivered kinds above
    status: str
    mismatches: tuple[str, ...] = ()
    detail: Mapping[str, Any] = field(default_factory=dict)  # codes and dimension names only

    def as_dict(self) -> dict:
        return {"requested": self.requested, "delivered": self.delivered, "status": self.status,
                "mismatches": list(self.mismatches), "detail": dict(self.detail)}

    def log_fields(self) -> dict:
        """Types and codes only: no user text, values or entity labels."""
        return {"requested": self.requested, "delivered": self.delivered, "status": self.status,
                "mismatches": list(self.mismatches)}


# --- delivered classification -------------------------------------------------

def has_values(answer: str) -> bool:
    """A table row holding a number, a model/scenario series block or a calculation line."""
    return bool(_VALUE_ROW.search(answer) or _SERIES_HEADING.search(answer)
                or _ABSOLUTE.search(answer) or re.search(r"percentage change \(\(end minus start\)", answer, re.I))


def classify_delivered(answer: str, route: Mapping | None = None,
                       clarification: Mapping | None = None) -> str:
    text = str(answer or "").strip()
    if not text:
        return EMPTY
    route = route or {}
    reason = str(route.get("reason") or "")
    agent = str(route.get("agent") or "")
    if _CLARIFICATION_REASON.search(reason):
        return CLARIFICATION
    # The scientific engine states its own outcome in the route reason.
    if re.search(r"calculation: ok\b", reason):
        return VALUES
    if _ENGINE_REFUSAL.search(reason):
        return NO_DATA
    if _YES_NO.match(text) and agent == "data_query":
        return EXISTENCE_ANSWER
    if _CATALOGUE_REASON.search(reason):
        return CATALOGUE
    if _NAVIGATION_REASON.search(reason):
        return NAVIGATION
    if _OTHER_REASON.search(reason):
        return OTHER
    if has_values(text):
        return VALUES
    # A pending clarification can outlive the turn that asked it (a bounded
    # explanation keeps it open), so the payload alone marks a clarification
    # only on a data route.
    if clarification and agent == "data_query":
        return CLARIFICATION
    if _NO_DATA_TEXT.search(text):
        return NO_DATA
    last_line = text.splitlines()[-1].strip()
    if _CLARIFICATION_TEXT.search(text) or (last_line.endswith("?") and agent == "data_query"):
        return CLARIFICATION
    if agent in ("general_qa", "model_explanation", "modelling_suggestions"):
        return EXPLANATION
    if agent == "data_query":
        # A data route without values, a question or a no-data marker: prose
        # about the catalogue (e.g. "X is reported by 3 models").
        return CATALOGUE
    return EXPLANATION


# --- delivered scope ------------------------------------------------------------

def _table_column(answer: str, header: str) -> set[str]:
    found: set[str] = set()
    column = None
    for line in answer.splitlines():
        if not line.startswith("|"):
            column = None
            continue
        cells = [c.strip() for c in line.strip().strip("|").split("|")]
        if column is None:
            lowered = [c.casefold() for c in cells]
            column = lowered.index(header) if header in lowered else -1
            continue
        if column >= 0 and column < len(cells) and not set(cells[column]) <= set("-: "):
            found.add(cells[column])
    return found


_SCENARIO_LISTS = (
    re.compile(r"\*\*Scenarios \(\d+\):\*\*\s*([^\n]+)"),
    re.compile(r"scenarios matching your request like ([^\n]+?)\.(?:\s|$)"),
)


def _listed_scenarios(answer: str) -> set[str]:
    """Scenario names of a catalogue list ("**Scenarios (4):** A, B, C")."""
    found: set[str] = set()
    for pattern in _SCENARIO_LISTS:
        for match in pattern.finditer(answer):
            listed = re.sub(r"\s+and \d+ more$", "", match.group(1).strip())
            for item in re.split(r",\s+|\s+and\s+(?=[^,]*$)", listed):
                item = item.strip().strip("`")
                if item:
                    found.add(item)
    return found


def delivered_values(answer: str, entities: Mapping | None, dimension: str) -> set[str]:
    """Values of one dimension the response actually shows (entities and tables)."""
    entities = entities or {}
    plural = {"model": "result_models", "scenario": "scenarios", "region": "regions",
              "variable": "variables"}.get(dimension)
    values: set[str] = set()
    single = entities.get(dimension)
    if isinstance(single, str) and single:
        values.add(single)
    for key in filter(None, (plural, dimension + "s")):
        many = entities.get(key)
        if isinstance(many, (list, tuple)):
            values.update(str(v) for v in many if v)
    text = str(answer or "")
    if dimension in ("model", "scenario"):
        values.update(_table_column(text, dimension))
        for model, scenario in _SERIES_HEADING.findall(text):
            values.add((model if dimension == "model" else scenario).strip())
    if dimension == "scenario":
        values.update(_listed_scenarios(text))
    return values


def _same(dimension: str, left: str, right: str) -> bool:
    if dimension == "region":
        return regions_equivalent(left, right)
    if dimension == "scenario":
        return left == right  # scenario codes are case-sensitive (Baseline vs baseline)
    return left.casefold() == right.casefold()


_ASKED = (
    ("workspace_code", re.compile(r"choose a study|name (?:a|the|another) study|which study", re.I)),
    ("variable", re.compile(r"provide the variable|which variable|name (?:a|the) variable|asks? for a variable", re.I)),
    ("region", re.compile(r"which region|name (?:a|the) region|choose a (?:loaded )?region", re.I)),
    ("model", re.compile(r"which model|name (?:a|the) model", re.I)),
    ("scenario", re.compile(r"which scenario|name (?:a|the) scenario", re.I)),
)


def _asked_dimension(answer: str) -> str:
    """The dimension a clarification asks for when no structured payload names it."""
    for dimension, pattern in _ASKED:
        if pattern.search(answer):
            return dimension
    return ""


# --- assessment -----------------------------------------------------------------

def assess(intent: TurnIntent | None, answer: str, route: Mapping | None = None,
           entities: Mapping | None = None, clarification: Mapping | None = None) -> Fulfilment:
    """Compare the requested operation with the delivered response."""
    text = str(answer or "")
    delivered = classify_delivered(text, route, clarification)
    if intent is None:
        return Fulfilment(UNKNOWN, delivered, NOT_ASSESSED)
    requested = intent.operation
    mismatches: list[str] = []
    detail: dict[str, Any] = {}
    shows_data = delivered in (VALUES, CATALOGUE, EXISTENCE_ANSWER)

    if requested in _VALUE_OPERATIONS:
        if delivered in (EXISTENCE_ANSWER, CATALOGUE):
            mismatches.append(VALUES_AS_AVAILABILITY)
        elif delivered in (EXPLANATION, NAVIGATION, OTHER, EMPTY):
            mismatches.append(VALUES_NOT_DELIVERED)
    elif requested == EXPLAIN and delivered in (VALUES, CATALOGUE):
        mismatches.append(EXPLANATION_AS_DATA)

    if delivered == VALUES and intent.calculation in ("absolute_change", "percentage_change"):
        absolute, percent = bool(_ABSOLUTE.search(text)), bool(_PERCENT.search(text))
        if intent.calculation == "absolute_change" and not absolute:
            mismatches.append(ABSOLUTE_AS_PERCENTAGE if percent else CALCULATION_NOT_PERFORMED)
        elif intent.calculation == "percentage_change" and not percent:
            mismatches.append(PERCENTAGE_AS_ABSOLUTE if absolute else CALCULATION_NOT_PERFORMED)

    scenario = intent.scope.get("scenario")
    if (shows_data and scenario is not None and scenario.exact and scenario.source == "typed"
            and requested not in (COMPARE, EXISTENCE, ENUMERATE)):
        shown = delivered_values(text, entities, "scenario")
        extra = sorted(s for s in shown if not _same("scenario", s, scenario.value))
        if extra:
            mismatches.append(EXACT_SCENARIO_EXPANDED)
            detail["extra_scenarios"] = len(extra)

    if shows_data and intent.excluded:
        violated = sorted(
            dimension for dimension in intent.excluded
            if any(intent.is_excluded(dimension, shown) for shown in delivered_values(text, entities, dimension))
        )
        if violated:
            mismatches.append(EXCLUSION_VIOLATED)
            detail["excluded_dimensions"] = violated

    if delivered == CLARIFICATION:
        missing = str((clarification or {}).get("missing_dimension") or "") or _asked_dimension(text)
        if intent.unresolved or intent.ambiguities:
            status = VALID_CLARIFICATION
        elif missing and intent.typed(missing) is not None:
            mismatches.append(CLARIFICATION_OF_TYPED)
            detail["missing_dimension"] = missing
            status = MISMATCH
        elif missing:
            status = VALID_CLARIFICATION
        else:
            status = CLARIFICATION_UNVERIFIED
        if mismatches and status != MISMATCH:
            status = MISMATCH
        return Fulfilment(requested, delivered, status, tuple(mismatches), detail)

    if mismatches:
        status = MISMATCH
    elif requested == UNKNOWN:
        status = NOT_ASSESSED
    elif delivered == NO_DATA:
        status = NO_DATA_STATUS
    else:
        status = FULFILLED
    return Fulfilment(requested, delivered, status, tuple(mismatches), detail)


def safe_assess(*args, **kwargs) -> Fulfilment | None:
    """``assess`` that never raises: diagnostics must not break a turn."""
    try:
        return assess(*args, **kwargs)
    except Exception:  # pragma: no cover - defensive
        return None


def summarize(results: Iterable[Fulfilment]) -> dict:
    """Counts of statuses and mismatch codes, for reports."""
    statuses: dict[str, int] = {}
    codes: dict[str, int] = {}
    for result in results:
        statuses[result.status] = statuses.get(result.status, 0) + 1
        for code in result.mismatches:
            codes[code] = codes.get(code, 0) + 1
    return {"statuses": statuses, "mismatches": codes}
