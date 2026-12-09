"""Bounded scientific operation recognition, not scope verification or computation."""
from dataclasses import dataclass
import re


@dataclass(frozen=True)
class ScientificIntent:
    operation: str
    start_year: int
    end_year: int


_SCOPE = re.compile(
    r"\s*(?:in\s+workspace\s+|workspace(?:_code)?\s*[:=]\s*)[^,\r\n]+,\s*"
    r"for\s+model\s+[^,\r\n]+,\s*scenario\s+[^,\r\n]+,\s*variable\s+[^,\r\n]+,\s*"
    r"region\s+[^,\r\n]+,\s*in\s+source\s+unit\s+[^:\r\n]+:\s*([^\r\n]+?)\s*",
    re.IGNORECASE | re.ASCII,
)
_YEAR = r"((?:19|20|21|22)\d{2})"
_PATTERNS = (
    ("value", rf"what\s+is\s+the\s+value\s+in\s+{_YEAR}"),
    ("absolute_change", rf"what\s+is\s+the\s+absolute\s+change\s+from\s+{_YEAR}\s+to\s+{_YEAR}"),
    ("percentage_change", rf"what\s+is\s+the\s+percentage\s+change\s+from\s+{_YEAR}\s+to\s+{_YEAR}"),
    ("direction", rf"does\s+the\s+value\s+increase,\s*decrease\s+or\s+stay\s+unchanged\s+between\s+{_YEAR}\s+and\s+{_YEAR}"),
    ("maximum", rf"what\s+is\s+the\s+maximum\s+reported\s+value\s+between\s+{_YEAR}\s+and\s+{_YEAR},\s*inclusive"),
)


def scientific_intent(text: str) -> ScientificIntent | None:
    scoped = _SCOPE.fullmatch(str(text or ""))
    if scoped is None:
        return None
    question = re.sub(r"[?.!]$", "", scoped.group(1).strip()).strip()
    for operation, pattern in _PATTERNS:
        match = re.fullmatch(pattern, question, re.IGNORECASE | re.ASCII)
        if match:
            start = int(match.group(1))
            end = int(match.group(2)) if len(match.groups()) == 2 else start
            return ScientificIntent(operation, start, end)
    return None


def scientific_intent_unavailable(intent: ScientificIntent) -> str:
    years = str(intent.start_year) if intent.start_year == intent.end_year else f"{intent.start_year}–{intent.end_year}"
    return (
        f"Recognized scientific operation: {intent.operation} ({years}). "
        "No calculation was performed: exact series binding and verified computation are not enabled for this request yet. "
        "The data service was not queried. Previous query and pending choices are unchanged."
    )


# --- Natural wording -------------------------------------------------------
# The fixed template above stays the strict form. These patterns recognize the
# same operations in ordinary sentences; they say nothing about the scope,
# which natural_scientific.py reads from the loaded catalogue.

@dataclass(frozen=True)
class NaturalOperation:
    # value | absolute_change | percentage_change | change_unspecified |
    # comparison (reported values side by side) |
    # scenario_percentage_difference (not a supported calculation)
    operation: str
    years: tuple[int, ...]
    note: str = ""


_NY = r"(?:19|20|21)\d{2}"
_SPAN = (
    re.compile(rf"\bfrom\s+({_NY})\s+(?:to|until|through|and)\s+({_NY})\b"),
    re.compile(rf"\bbetween\s+({_NY})\s+and\s+({_NY})\b"),
    re.compile(rf"\b({_NY})\s*(?:-|–|to)\s*({_NY})\b"),
)
_PERCENT_CHANGE = re.compile(
    r"\b(?:percent(?:age)?|%)\s*change\b|\bby\s+what\s+percent(?:age)?\b|\bpercent(?:age)?\s+(?:growth)\b")
_PERCENT_DIRECTIONAL = re.compile(r"\b(?:percent(?:age)?|%)\s*(?:reduction|decrease|increase|drop|decline)\b")
_ABSOLUTE = re.compile(r"\babsolute\s+(?:change|difference|increase|decrease)\b")
_HOW_MUCH = re.compile(
    r"\bhow\s+much\s+(?:did|does|do|will|would|has|have|is|are|was|were)\b[^.?!]*?"
    r"\b(?:change|changed|changes|increase|increased|decrease|decreased|grow|grew|grown|fall|fell|drop|dropped|rise|rose)\b")
_PLAIN_CHANGE = re.compile(
    r"\b(?:calculate|compute|what\s+is|what's|give\s+me|find|show\s+me)\s+(?:the\s+)?change\b")
_COMPARE = re.compile(r"\b(?:compar(?:e|ed|es|ing|ison)|versus|vs\.?)\b")
_VALUE = re.compile(r"\bvalues?\b|\bwhat\s+(?:is|was|are|were)\s+the\b")
_SCENARIO_GAP = re.compile(
    r"\b(?:percent(?:age)?|%)\s*(?:reduction|decrease|difference|lower|higher|gap)\b|\breduction\s+in\s+percent")


def natural_operation(text: str) -> NaturalOperation | None:
    """Recognize a supported calculation in natural wording, or None.

    Absolute and percentage change are never interchanged: "change" without
    either word is reported as ``change_unspecified`` so the caller asks.
    """
    low = " ".join(str(text or "").split()).casefold()
    if not low:
        return None
    span = next((m for m in (p.search(low) for p in _SPAN) if m), None)
    if span is None and _SCENARIO_GAP.search(low):
        years = tuple(int(y) for y in re.findall(rf"\b{_NY}\b", low))
        return NaturalOperation("scenario_percentage_difference", years)
    if span is not None:
        years = (int(span.group(1)), int(span.group(2)))
        if _PERCENT_CHANGE.search(low):
            return NaturalOperation("percentage_change", years)
        if _PERCENT_DIRECTIONAL.search(low):
            return NaturalOperation("percentage_change", years,
                                    "Reported as the signed percentage change; a reduction is negative.")
        if _ABSOLUTE.search(low):
            return NaturalOperation("absolute_change", years)
        if _HOW_MUCH.search(low) and "percent" not in low and "%" not in low:
            return NaturalOperation("absolute_change", years)
        if _PLAIN_CHANGE.search(low):
            return NaturalOperation("change_unspecified", years)
        return None
    if _COMPARE.search(low):
        years = tuple(dict.fromkeys(int(y) for y in re.findall(rf"\b{_NY}\b", low)))
        if len(years) == 1:
            # Reported values side by side; the caller decides whether the
            # compared members are scenarios of one model.
            return NaturalOperation("comparison", years)
    if _VALUE.search(low):
        years = tuple(dict.fromkeys(int(y) for y in re.findall(rf"\b{_NY}\b", low)))
        if years:
            return NaturalOperation("value", years)
    return None
