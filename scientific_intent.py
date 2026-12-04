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
