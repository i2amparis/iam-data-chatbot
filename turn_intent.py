"""One typed interpretation of a user turn.

Built once per user turn (``MultiAgentManager.route_query``) from the parsers
that already exist: ``scientific_intent`` (operations), ``query_plan``
(availability projection, follow-up markers, years), ``canonical_aliases``
(variables, scenario exactness), ``natural_scientific`` (typed study, model,
code and unit labels) and ``utils_query`` (region names).

The intent states what the user asked for: the operation, the scope typed in
this turn (or carried from the conversation), explicit exclusions, grouping
and "no values" constraints, and whether the turn continues or resets the
conversation. Routing consults it only where it is authoritative (see
``manager``); every other turn keeps the existing gates. It is internal: it is
never serialized into the /query or Discovery responses, and its log summary
carries no user text.
"""
from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
import re
from typing import Any, Iterable, Mapping

from canonical_aliases import (
    canonical_scenario_from_query,
    exact_catalogue_variables_in_query,
    exact_scenario_request,
    preferred_variable_from_query,
    SCENARIO_FAMILY_PATTERNS,
    regions_equivalent,
)
from natural_scientific import typed_codes, typed_models, typed_units, typed_workspaces
from query_plan import build_query_plan, numeric_request
from record_cache import distinct_values
from scientific_intent import natural_operation, scientific_intent
from year_filters import extract_year_filter

EXPLAIN = "explain"
EXISTENCE = "existence"
ENUMERATE = "enumerate"
RETRIEVE = "retrieve"
CALCULATE = "calculate"
COMPARE = "compare"
UNKNOWN = "unknown"
OPERATIONS = (EXPLAIN, EXISTENCE, ENUMERATE, RETRIEVE, CALCULATE, COMPARE, UNKNOWN)

DIMENSIONS = ("workspace_code", "model", "variable", "scenario", "region", "unit")


@dataclass(frozen=True)
class ScopeValue:
    value: str
    source: str  # "typed" (this turn) | "inherited" (conversation state)
    exact: bool = True  # False: an alias or a scenario family


@dataclass(frozen=True)
class TurnCatalogue:
    """Labels of the loaded records plus the region definitions."""
    variables: frozenset = frozenset()
    scenarios: frozenset = frozenset()
    models: frozenset = frozenset()
    workspaces: frozenset = frozenset()
    regions: frozenset = frozenset()
    units: frozenset = frozenset()
    region_dict: Mapping = field(default_factory=dict)

    @classmethod
    def from_resources(cls, resources: Mapping | None, extractor: Any = None) -> "TurnCatalogue":
        records = (resources or {}).get("ts")
        records = records if isinstance(records, list) else []
        regions = set(distinct_values(records, "region")) if records else set()
        regions |= {str(r) for r in (getattr(extractor, "available_regions", None) or []) if r}
        return cls(
            variables=distinct_values(records, "variable") if records else frozenset(),
            scenarios=distinct_values(records, "scenario") if records else frozenset(),
            models=distinct_values(records, "modelName") if records else frozenset(),
            workspaces=distinct_values(records, "workspace_code") if records else frozenset(),
            regions=frozenset(regions),
            units=distinct_values(records, "unit") if records else frozenset(),
            region_dict=getattr(extractor, "region_dict", None) or {},
        )


@dataclass(frozen=True)
class TurnIntent:
    operation: str
    text: str  # the user's words
    routed_text: str  # the words handed to the existing parsers
    enumerate: str | None = None  # dimension listed by ENUMERATE
    calculation: str | None = None  # NaturalOperation / ScientificIntent operation
    scope: Mapping[str, ScopeValue] = field(default_factory=dict)
    years: tuple[int, ...] = ()
    excluded: Mapping[str, tuple[str, ...]] = field(default_factory=dict)
    grouping: tuple[str, ...] = ()
    no_values: bool = False
    concept: str | None = None  # subject of an explanation
    carry: str = "none"  # continue | reset | none
    unresolved: tuple[str, ...] = ()
    ambiguities: tuple[str, ...] = ()
    evidence: tuple[str, ...] = ()
    # Exclusion phrases that could not be matched to exactly one label.
    unresolved_exclusions: tuple[str, ...] = ()

    def typed(self, dimension: str) -> ScopeValue | None:
        value = self.scope.get(dimension)
        return value if value is not None and value.source == "typed" else None

    def is_excluded(self, dimension: str, value: object) -> bool:
        for excluded in self.excluded.get(dimension, ()):
            if dimension == "region":
                if regions_equivalent(excluded, value):
                    return True
            elif str(excluded).casefold() == str(value or "").strip().casefold():
                return True
        return False

    def summary(self) -> dict:
        """Types and rule ids only: safe to log (no user text, no values)."""
        return {
            "operation": self.operation,
            "enumerate": self.enumerate,
            "calculation": self.calculation,
            "typed": sorted(k for k, v in self.scope.items() if v.source == "typed"),
            "inherited": sorted(k for k, v in self.scope.items() if v.source == "inherited"),
            "excluded": sorted(self.excluded),
            "grouping": list(self.grouping),
            "no_values": self.no_values,
            "carry": self.carry,
            "unresolved": list(self.unresolved),
            "ambiguities": list(self.ambiguities),
            "evidence": list(self.evidence),
        }


# --- turn-level context -----------------------------------------------------

_CURRENT: ContextVar[TurnIntent | None] = ContextVar("turn_intent", default=None)


def current_turn_intent() -> TurnIntent | None:
    """The authoritative intent of the user turn being routed, if any."""
    return _CURRENT.get()


@contextmanager
def turn_intent_scope(intent: TurnIntent | None):
    token = _CURRENT.set(intent)
    try:
        yield intent
    finally:
        _CURRENT.reset(token)


# --- clauses ------------------------------------------------------------------

_SEP = r"\s*[:.,;\-–—]?\s*"
_RESET = (
    re.compile(r"^\s*(?:ok(?:ay)?[,.!]?\s+)?(?:now\s+|next\s+)?(?:(?:here\s+is|here's|i\s+have)\s+)?"
               r"(?:a|an|another)\s+(?:separate|new|different|unrelated)\s+(?:question|topic|request)\b" + _SEP,
               re.IGNORECASE),
    re.compile(r"^\s*(?:now\s+)?(?:separate|new|different|unrelated)\s+(?:question|topic)\b" + _SEP, re.IGNORECASE),
    re.compile(r"\b(?:forget|disregard|ignore)\s+(?:about\s+)?(?:the|my|our)\s+(?:previous|earlier|last|prior)\s+"
               r"(?:question|questions|context|topic|results?|answer)\b" + _SEP, re.IGNORECASE),
    re.compile(r"^\s*(?:let'?s\s+)?start\s+(?:over|again|afresh)\b" + _SEP, re.IGNORECASE),
)

_GROUPING_CLAUSE = re.compile(
    r"(?:[,;]?\s*\b(?:and|but)\s+)?\b(?:please\s+)?keep(?:ing)?\s+(?:the\s+|each\s+|all\s+)?"
    r"(models?|scenarios?|regions?|studies|study)\s+(?:separate(?:d|ly)?|apart|distinct)\b" + r"\s*[.;,]?",
    re.IGNORECASE,
)
_GROUPING_OTHER = re.compile(
    r"\b(?:separately\s+(?:for|by)\s+(?:each\s+)?|for\s+each\s+|per\s+|model\s+by\s+)"
    r"(model|scenario|region|study)\b",
    re.IGNORECASE,
)

# Explicit exclusions. Each trigger is followed by the excluded label, read
# from the START of the following words only (never a label found further on).
_SET_ASIDE = re.compile(
    r"\b(?:leave|leaving|set|setting|put|putting)\s+(?P<x>(?:[^.,;:?!]|(?<=\d)\.(?=\d)){1,60}?)\s+(?:aside|to\s+(?:one|the)\s+side)\b"
    r"(?:\s*(?:,|and|then)\s*)?", re.IGNORECASE)
_EXCLUSION_TRIGGER = re.compile(
    r"\b(?P<trigger>(?:do\s+not|don'?t|please\s+do\s+not)\s+(?:include|use|count|consider)"
    r"(?:\s+(?:any\s+)?(?:data|results|values|numbers|records)\s+(?:for|from|of))?"
    r"|(?:leave|leaving)\s+out|(?:set|setting|put|putting|leave|leaving|lay|laying)\s+aside"
    r"|excluding|exclude|excludes|except(?:\s+for)?|other\s+than|apart\s+from"
    r"|not\s+including|ignoring|ignore|disregarding|disregard|omitting|omit|without"
    r"|(?:but|and)\s+not(?:\s+(?:for|from|in))?)\s+(?P<x>(?:[^.,;:?!]|(?<=\d)\.(?=\d)){1,90})",
    re.IGNORECASE)
# Weak triggers: their phrase is often not a label ("without retrieving data",
# "but not as a percentage"); an unmatched phrase is simply not an exclusion.
_WEAK_TRIGGER = re.compile(r"^(?:without|(?:but|and)\s+not\b)", re.IGNORECASE)
_EXCLUSION_LEAD = re.compile(
    r"^(?:(?:the|any|all|my|our|those|these|data|results?|values?|numbers?|records?|figures?)\s+"
    r"|(?:for|from|of|in)\s+(?=the\b|[A-Z0-9]))+", re.IGNORECASE)
_DIMENSION_WORDS = {
    "model": "model", "models": "model", "region": "region", "regions": "region", "country": "region",
    "countries": "region", "scenario": "scenario", "scenarios": "scenario", "study": "workspace_code",
    "studies": "workspace_code", "workspace": "workspace_code", "variable": "variable", "variables": "variable",
}
_TRAILING_NOISE = re.compile(
    r"^\s+(?:data|results?|values?|numbers?|series|figures?|models?|regions?|scenarios?|study|studies|"
    r"variables?|famil(?:y|ies)|versions?|runs?)\b", re.IGNORECASE)
_EXCLUSION_NOISE = re.compile(
    r"^(?:the|any|all|my|our)\s+|\s+(?:data|results?|numbers?|values?|series|topic|question|figures?|scenario|"
    r"model|region|study)$", re.IGNORECASE)
_PRONOUN = re.compile(r"^(?:it|that|this|those|these|them|everything\s+else|the\s+previous\s+\w+|"
                      r"previous\s+\w+|earlier\s+\w+|"
                      r"(?:that|this|the\s+last|my\s+last)\s+(?:question|topic|one|request|answer))$", re.IGNORECASE)

# Explanation wording. Position in the sentence and named years, models or
# regions do not matter: these phrases say what kind of answer is wanted.
_NO_VALUES = re.compile(
    r"\bnot\s+(?:a|an|any)\s+(?:numerical\s+|numeric\s+|specific\s+|single\s+)?(?:values?|numbers?|figures?)\b"
    r"|\bnot\s+(?:the\s+)?(?:numerical|numeric)\s+(?:values?|data|numbers?|figures?)\b"
    r"|\bnot\s+(?:values|numbers|figures)\b"
    r"|\brather\s+than\s+(?:retriev\w*|return\w*|show\w*|giv\w*|list\w*|report\w*)\s+(?:the\s+|any\s+)?"
    r"(?:data|values?|numbers?|figures?|results?)\b"
    r"|\bwithout\s+(?:retriev\w+|show\w+|giv\w+|return\w+|list\w+)\s+(?:the\s+|any\s+)?(?:data|values?|numbers?|figures?)\b"
    r"|\b(?:don'?t|do\s+not|no\s+need\s+to)\s+(?:retrieve|show|give|return|list|fetch)\s+(?:me\s+)?(?:the\s+|any\s+)?"
    r"(?:data|values?|numbers?|figures?)\b",
    re.IGNORECASE,
)
_CONCEPT = re.compile(
    r"\bexplain\s+(?:the\s+|this\s+|that\s+)?(?:concept|meaning|idea|definition|notion|interpretation)\b"
    r"|\bconceptual(?:ly)?\b|\b(?:in|as\s+a)\s+concept\b"
    r"|\bexplain\s+what\s+.{1,120}?\s+(?:means?|represents?|stands?\s+for|signif(?:y|ies)|indicates?)\b"
    r"|\bwhat\s+is\s+(?:meant\s+by|the\s+meaning\s+of)\b",
    re.IGNORECASE,
)
_DEFINITIONAL = re.compile(
    r"\bwhat\s+(?:does|do|did)\s+(?:an?\s+|the\s+)?(?P<subject>[^?.!]{1,120}?)\s+"
    r"(?:mean|represent|stand\s+for|signify|indicate|measure|refer\s+to)\b",
    re.IGNORECASE,
)
_NUMBERS_WANTED = re.compile(
    r"\b(?:show|give|list|plot|chart|retrieve|fetch|values?|numbers?|figures?|how\s+much|how\s+many)\b"
    r"|\bwhat\s+(?:is|are|was|were)\s+the\b",
    re.IGNORECASE,
)
_EXISTENCE = re.compile(
    r"^\s*(?!(?:can|could|would|will)\s+you\b)(?:does|do|did|is|are|was|were|has|have|had|can|could)\b[^?.!]*?"
    r"\b(?:report|reports|reported|reporting|include|includes|included|provide|provides|provided|"
    r"contain|contains|cover|covers|covered|available|availability|data|results|exist|exists)\b",
    re.IGNORECASE,
)
# A request verb for the values of a named variable ("For World, report X in 2025").
_RETRIEVE_VERB = re.compile(
    r"\b(?:report|show|give|display|get|retrieve|fetch|find|provide|tell\s+me)\b", re.IGNORECASE)
_EXACT_CALLED = re.compile(
    r"\b(?:only\s+)?(?:the\s+)?(?:exact\s+)?scenario\s+(?:called|named|labelled|labeled|code)\s+[\"'`]?"
    r"(?P<code>[A-Za-z0-9](?:[\w\-+.]*[\w+])?)", re.IGNORECASE)
_SENTENCES = re.compile(r"(?<=[.?!])\s+")


def _strip_spans(text: str, spans: list[tuple[int, int]]) -> str:
    out, last = [], 0
    for start, end in sorted(spans):
        if start < last:
            last = max(last, end)
            continue
        out.append(text[last:start])
        last = end
    out.append(text[last:])
    cleaned = re.sub(r"\s{2,}", " ", " ".join(part.strip() for part in out if part.strip()))
    cleaned = re.sub(r"\s+([,.;:?!])", r"\1", cleaned)
    cleaned = re.sub(r"^[\s,.;:\-–—]+", "", cleaned)
    cleaned = re.sub(r"^(?:and|then)\s+", "", cleaned, flags=re.IGNORECASE)
    if cleaned:
        cleaned = cleaned[0].upper() + cleaned[1:]
    return cleaned.strip()


def _resolve_entity(phrase: str, catalogue: TurnCatalogue) -> tuple[str, str] | None:
    """(dimension, label) of an excluded phrase, from the loaded catalogue only."""
    from utils_query import extract_region_from_query

    value = phrase.strip(" \"'`")
    for _ in range(3):
        value = _EXCLUSION_NOISE.sub("", value).strip()
    if not value:
        return None
    low = value.casefold()

    def same(labels) -> str | None:
        # The typed case first, then a fixed order: never set iteration order.
        matches = sorted((label for label in labels if label.casefold() == low), key=lambda l: (l != value, l))
        return matches[0] if matches else None

    for dimension, labels in (("workspace_code", catalogue.workspaces), ("model", catalogue.models)):
        found = same(labels)
        if found:
            return (dimension, found)
    if value in catalogue.scenarios:
        return ("scenario", value)
    found = same(catalogue.variables)
    if found:
        return ("variable", found)
    region = ""
    try:
        region = extract_region_from_query(value, catalogue.region_dict, list(catalogue.regions))
    except Exception:  # region definitions unavailable in a light test context
        region = ""
    if region:
        return ("region", region)
    found = same(catalogue.regions)
    return ("region", found) if found else None


_PREFIX_LIMIT = 6
_REGION_NAME_LIMIT = 4


def _exact_label_matches(candidate: str, catalogue: TurnCatalogue, hint: str | None) -> list[tuple[str, str]]:
    """(dimension, label) whose catalogue label equals ``candidate`` (case-insensitive)."""
    low = candidate.casefold()

    def same(labels) -> str | None:
        matches = sorted((label for label in labels if label.casefold() == low), key=lambda l: (l != candidate, l))
        return matches[0] if matches else None

    found = []
    for dimension, labels in (("workspace_code", catalogue.workspaces), ("model", catalogue.models),
                              ("variable", catalogue.variables), ("region", catalogue.regions)):
        label = same(labels)
        if label:
            found.append((dimension, label))
    # A scenario code typed verbatim, or a scenario family label in any case.
    family = _FAMILY_KEYS.get(low)
    if family is not None and family in catalogue.scenarios:
        found.append(("scenario", family))
    elif candidate in catalogue.scenarios:
        found.append(("scenario", candidate))
    if hint:
        hinted = [item for item in found if item[0] == hint]
        return hinted or ([] if found else [])
    return found


def resolve_excluded_label(words: str, catalogue: TurnCatalogue, hint: str | None = None):
    """The label an exclusion names at the START of ``words``.

    Returns ``(dimension, label, end)`` where ``end`` is the character offset
    in ``words`` up to which the label (and a trailing "data"/"model" word)
    extends, ``("ambiguous", text, end)`` when the label names several
    dimensions, or None. Labels further on in ``words`` are never used: in
    "other than GCAM report X for World", World is not what was excluded.
    """
    from model_aliases import model_family_key, resolve_model_family_members
    from utils_query import extract_region_from_query

    lead = _EXCLUSION_LEAD.match(words)
    offset = lead.end() if lead else 0
    rest = words[offset:]
    dim_word = re.match(r"(\w+)\s+", rest)
    if dim_word and dim_word.group(1).casefold() in _DIMENSION_WORDS:
        hint = hint or _DIMENSION_WORDS[dim_word.group(1).casefold()]
        offset += dim_word.end()
        rest = words[offset:]
    tokens = list(re.finditer(r"\S+", rest))
    if not tokens:
        return None

    def candidate(n: int) -> tuple[str, int]:
        end = tokens[n - 1].end()
        raw = rest[:end]
        trimmed = raw.rstrip(".,;:?!\"'`")
        return trimmed.strip(" \"'`"), end - (len(raw) - len(trimmed))

    def finish(dimension: str, label: str, end: int):
        tail = _TRAILING_NOISE.match(rest[end:])
        if tail:
            word = tail.group(0).strip().casefold()
            if word in _DIMENSION_WORDS and hint and _DIMENSION_WORDS[word] != dimension:
                return None
            end += tail.end()
        return (dimension, label, offset + end)

    # 1. The longest exact catalogue label ("GCAM 7.0" before "GCAM").
    best = None
    for n in range(1, min(_PREFIX_LIMIT, len(tokens)) + 1):
        text, end = candidate(n)
        found = _exact_label_matches(text, catalogue, hint)
        if found:
            best = (found, end, text)
    if best is not None:
        found, end, text = best
        dimensions = {dimension for dimension, _ in found}
        if len(dimensions) > 1:
            return ("ambiguous", text, offset + end)
        return finish(found[0][0], found[0][1], end)

    # 2. A model family named by its base ("REMIND" for REMIND-MFA versions).
    if hint in (None, "model"):
        for n in (2, 1):
            if n > len(tokens):
                continue
            text, end = candidate(n)
            members = resolve_model_family_members(text, sorted(catalogue.models)) or []
            key = model_family_key(text)
            if key and members and all(model_family_key(m) == key for m in members):
                return finish("model", text, end)

    # 3. A region name, the shortest that starts at the first word ("United States").
    if hint in (None, "region"):
        regions = list(catalogue.regions)
        for n in range(1, min(_REGION_NAME_LIMIT, len(tokens)) + 1):
            text, end = candidate(n)
            try:
                region = extract_region_from_query(text, catalogue.region_dict, regions)
                without_first = extract_region_from_query(
                    rest[tokens[1].start():end] if n > 1 else "", catalogue.region_dict, regions)
            except Exception:  # region definitions unavailable in a light test context
                region, without_first = "", ""
            if region and without_first != region:
                return finish("region", region, end)
    return None


def _looks_like_a_name(words: str) -> bool:
    """A phrase that probably names something (capitalised or coded), not prose."""
    first = re.sub(_EXCLUSION_LEAD, "", words.strip()).split()
    if not first:
        return False
    token = first[0].strip("\"'`")
    if token.casefold() in {"it", "that", "this", "those", "these", "them", "everything", "anything", "i", "a", "an"}:
        return False
    return bool(re.search(r"[A-Z0-9|_]", token))


def _definitional_subject(text: str) -> str | None:
    match = _DEFINITIONAL.search(text)
    return match.group("subject").strip() if match else None


# --- the interpretation -------------------------------------------------------

_FAMILY_KEYS = {label.casefold(): label for label in SCENARIO_FAMILY_PATTERNS}


def _exact_scenario_code(text: str, code: str, scenarios) -> bool:
    """Whether a typed scenario code is meant exactly, as routing decides it
    (``canonical_aliases.exact_family_labels``): a code that only differs in
    case from a family label (``baseline``) is read as the family."""
    label = _FAMILY_KEYS.get(code.casefold())
    if label is not None and label != code:
        return False
    return exact_scenario_request(text, code, scenarios)


def interpret_turn(
    text: str,
    catalogue: TurnCatalogue,
    *,
    previous: Mapping | None = None,
) -> TurnIntent:
    """The typed interpretation of one user turn. Pure: no state is changed."""
    original = " ".join(str(text or "").split())
    evidence: list[str] = []
    remove: list[tuple[int, int]] = []

    # Context reset ("Now a separate question: ...").
    carry = "none"
    for pattern in _RESET:
        match = pattern.search(original)
        if match:
            carry = "reset"
            remove.append(match.span())
            evidence.append("reset")
            break

    # Explicit exclusions ("Leave the Japan data aside", "models other than
    # GCAM", "ignore France"): the excluded label is read from the words right
    # after the trigger, never from elsewhere in the question.
    excluded: dict[str, list[str]] = {}
    ambiguous_exclusions: list[str] = []

    def overlaps(start: int, end: int) -> bool:
        return any(start < e and s < end for s, e in remove)

    def exclude(dimension: str, label: str, span: tuple[int, int]) -> None:
        excluded.setdefault(dimension, [])
        if label not in excluded[dimension]:
            excluded[dimension].append(label)
        remove.append(span)
        evidence.append(f"exclusion:{dimension}")

    def hint_before(start: int) -> str | None:
        # "every region except X", "models other than X": the dimension is
        # named right before the trigger. A lone noun ("study excluding X")
        # names the scope of the question, not the excluded dimension.
        before = original[:start]
        word = (re.search(r"\b(?:every|each|any|all|other)\s+(\w+)\s*$", before, re.IGNORECASE)
                or re.search(r"\b(models|regions|scenarios|studies|variables|countries)\s*$", before, re.IGNORECASE))
        return _DIMENSION_WORDS.get(word.group(1).casefold()) if word else None

    _LIST_JOIN = re.compile(r"^\s*(?:,\s*(?:and\s+|or\s+)?|(?:and|or|nor)\s+)", re.IGNORECASE)

    def continue_list(phrase: str, resolved, base: int, trigger_start: int) -> None:
        """Further labels joined by "and"/"or"/"," after the first one."""
        phrase = original[base:]
        end = resolved[2]
        while True:
            join = _LIST_JOIN.match(phrase[end:])
            if not join:
                return
            nxt = resolve_excluded_label(phrase[end + join.end():], catalogue, resolved[0])
            if nxt is None or nxt[0] == "ambiguous":
                other = resolve_excluded_label(phrase[end + join.end():], catalogue)
                if other is not None and other[0] != "ambiguous" and re.match(r"\s*(?:[.,;:?!]|$)", phrase[end + join.end() + other[2]:]):
                    # "excluding GCAM and World": a second dimension closing the
                    # clause may or may not be excluded too.
                    ambiguous_exclusions.append(other[1])
                    remove.append((trigger_start, base + end + join.end() + other[2]))
                return
            new_end = end + join.end() + nxt[2]
            exclude(nxt[0], nxt[1], (trigger_start, base + new_end))
            end = new_end

    for match in _SET_ASIDE.finditer(original):
        if overlaps(*match.span()):
            continue
        phrase = match.group("x")
        if _PRONOUN.match(phrase.strip()):
            carry = "reset"
            remove.append(match.span())
            evidence.append("exclusion:previous")
            continue
        resolved = resolve_excluded_label(phrase, catalogue)
        if resolved is None:
            if _looks_like_a_name(phrase):
                ambiguous_exclusions.append(phrase.strip())
                remove.append(match.span())
            continue
        if resolved[0] == "ambiguous":
            ambiguous_exclusions.append(resolved[1])
            remove.append(match.span())
            continue
        exclude(resolved[0], resolved[1], match.span())
        continue_list(phrase, resolved, match.start("x"), match.start())

    for match in _EXCLUSION_TRIGGER.finditer(original):
        if overlaps(*match.span()):
            continue
        trigger, phrase = match.group("trigger"), match.group("x")
        weak = bool(_WEAK_TRIGGER.match(trigger))
        head = re.split(r"\s+(?:and|but|then|so|while|to)\b", phrase, maxsplit=1)[0].strip()
        if _PRONOUN.match(head):
            if re.match(r"(?:ignor|disregard|exclud|leav|set|put|lay)", trigger, re.IGNORECASE):
                carry = "reset"
                remove.append((match.start(), match.start("x") + len(head)))
                evidence.append("exclusion:previous")
            continue
        resolved = resolve_excluded_label(phrase, catalogue, hint_before(match.start()))
        if resolved is None:
            # "greenhouse gases other than CO2" defines a quantity: an
            # unidentified phrase after a plain noun is not an exclusion.
            noun = re.search(r"([A-Za-z]+)\s*$", original[:match.start()])
            defines = bool(re.match(r"(?:other\s+than|apart\s+from|except)", trigger, re.IGNORECASE)
                           and noun and noun.group(1).casefold() not in _DIMENSION_WORDS
                           and noun.group(1).casefold() not in {"all", "every", "any", "each", "and", "but", "or"})
            if not weak and not defines and _looks_like_a_name(phrase):
                ambiguous_exclusions.append(head)
                remove.append((match.start(), match.start("x") + len(head)))
            continue
        span = (match.start(), match.start("x") + resolved[2])
        if resolved[0] == "ambiguous":
            ambiguous_exclusions.append(resolved[1])
            remove.append(span)
            continue
        exclude(resolved[0], resolved[1], span)
        continue_list(phrase, resolved, match.start("x"), match.start())

    # Grouping ("keep the models separate") is an output instruction.
    grouping: list[str] = []
    for match in _GROUPING_CLAUSE.finditer(original):
        dim = match.group(1).casefold().rstrip("s").replace("studie", "study")
        dim = {"study": "workspace_code"}.get(dim, dim)
        if dim not in grouping:
            grouping.append(dim)
        remove.append(match.span())
        evidence.append(f"grouping:{dim}")
    for match in _GROUPING_OTHER.finditer(original):
        dim = {"study": "workspace_code"}.get(match.group(1).casefold(), match.group(1).casefold())
        if dim not in grouping:
            grouping.append(dim)
            evidence.append(f"grouping:{dim}")

    routed = _strip_spans(original, remove) if remove else original

    # Operation, from the existing operation parsers.
    operation, calculation, enumerate_dim, concept = UNKNOWN, None, None, None
    no_values = bool(_NO_VALUES.search(routed))
    concept_marker = bool(_CONCEPT.search(routed))
    subject = _definitional_subject(routed)
    strict = scientific_intent(routed)
    natural = natural_operation(routed)
    plan = build_query_plan(routed, available_models=sorted(catalogue.models))
    projected = tuple(plan.diagnostics.get("projected_dimensions") or ())
    called = _EXACT_CALLED.search(routed)
    if called:
        # "the exact scenario called X" names a filter value, not a list to show.
        projected = tuple(d for d in projected if d != "scenario")
    # Numbers asked for anywhere outside the explanation wording make a mixed
    # request, which keeps its existing route (unless values are refused).
    residue = _DEFINITIONAL.sub(" ", _CONCEPT.sub(" ", routed))
    numbers_wanted = bool(_NUMBERS_WANTED.search(residue))
    if no_values or ((concept_marker or subject) and not numbers_wanted and strict is None):
        operation = EXPLAIN
        concept = subject
        evidence.append("explain:" + ("no_values" if no_values else "concept" if concept_marker else "definitional"))
    elif strict is not None:
        operation, calculation = CALCULATE, strict.operation
        evidence.append("calculate:template")
    elif natural is not None and natural.operation in ("absolute_change", "percentage_change", "change_unspecified"):
        operation, calculation = CALCULATE, natural.operation
        evidence.append("calculate:natural")
    elif natural is not None and natural.operation in ("comparison", "scenario_percentage_difference"):
        operation, calculation = COMPARE, natural.operation
        evidence.append("compare:natural")
    elif plan.intent == "model_comparison":
        operation = COMPARE
        evidence.append("compare:models")
    elif _EXISTENCE.search(routed) and not numeric_request(routed):
        operation = EXISTENCE
        evidence.append("existence")
    elif numeric_request(routed) or (natural is not None and natural.operation == "value"):
        operation = RETRIEVE
        evidence.append("retrieve:numbers")
    elif plan.intent == "availability" and (projected or plan.diagnostics.get("explicit_discovery")):
        operation, enumerate_dim = ENUMERATE, (projected or plan.availability_targets or (None,))[0]
        evidence.append(f"enumerate:{enumerate_dim}")
    elif called and _RETRIEVE_VERB.search(routed):
        operation = RETRIEVE
        evidence.append("retrieve:scenario-called")
    elif _RETRIEVE_VERB.search(routed) and extract_year_filter(routed).explicit:
        # Checked below against a variable read from the catalogue.
        operation = RETRIEVE
        evidence.append("retrieve:request")
    elif plan.intent == "availability" and plan.availability_targets and not called:
        operation, enumerate_dim = ENUMERATE, plan.availability_targets[0]
        evidence.append(f"enumerate:{enumerate_dim}")

    # Scope typed in this turn (exact labels first; an alias is not exact).
    scope: dict[str, ScopeValue] = {}
    taken: list[tuple[int, int]] = []
    ambiguities: list[str] = ["exclusion"] if ambiguous_exclusions else []

    workspaces = typed_workspaces(routed, catalogue.workspaces)
    taken += [span for _, span in workspaces]
    codes = list(dict.fromkeys(code for code, _ in workspaces))
    if codes:
        scope["workspace_code"] = ScopeValue(codes[0], "typed")
        if len(codes) > 1:
            ambiguities.append("workspace_code")

    models = typed_models(routed, catalogue.models, taken)
    taken += [span for _, span in models]
    names = list(dict.fromkeys(name for name, _ in models))
    if names:
        scope["model"] = ScopeValue(names[0], "typed")
        if len(names) > 1:
            ambiguities.append("model")

    verbatim = (exact_catalogue_variables_in_query(routed, catalogue.variables, structured_only=True)
                if catalogue.variables else [])
    if verbatim:
        scope["variable"] = ScopeValue(verbatim[0], "typed")
        taken += [m.span() for m in re.finditer(re.escape(verbatim[0]), routed)]
    elif catalogue.variables and operation != EXPLAIN:
        alias = preferred_variable_from_query(routed, catalogue.variables)
        if alias:
            scope["variable"] = ScopeValue(alias, "typed", exact=False)

    units = [
        (unit, span) for unit, span in typed_units(routed, catalogue.units, taken)
        if re.search(r"[^A-Za-z]", unit) or re.search(r"\bunits?\s*[:=]?\s*$", routed[:span[0]], re.IGNORECASE)
    ]
    taken += [span for _, span in units]
    if units:
        scope["unit"] = ScopeValue(units[0][0], "typed")

    scenario_codes = typed_codes(routed, catalogue.scenarios, taken, label="scenario")
    exact_codes = list(dict.fromkeys(
        code for code, _ in scenario_codes
        if _exact_scenario_code(routed, code, catalogue.scenarios)
    ))
    if called and called.group("code") in catalogue.scenarios:
        exact_codes = [called.group("code")] + [c for c in exact_codes if c != called.group("code")]
        evidence.append("scenario:called")
    elif called:
        # An exact code that no loaded record has: kept as typed, never replaced
        # by a similar code or by its family.
        exact_codes = [called.group("code")]
        ambiguities.append("scenario:unknown")
        evidence.append("scenario:called-unknown")
    if exact_codes:
        scope["scenario"] = ScopeValue(exact_codes[0], "typed")
        if len(exact_codes) > 1:
            ambiguities.append("scenario")
    else:
        family = canonical_scenario_from_query(routed, catalogue.scenarios) if catalogue.scenarios else None
        if family:
            scope["scenario"] = ScopeValue(family, "typed", exact=False)
    taken += [span for _, span in scenario_codes]

    region_codes = list(dict.fromkeys(code for code, _ in typed_codes(routed, catalogue.regions, taken, label="region")
                                      if len(code) > 2 or code.isupper()))
    if region_codes:
        scope["region"] = ScopeValue(region_codes[0], "typed")
        if len(region_codes) > 1:
            ambiguities.append("region")
    else:
        from utils_query import extract_region_from_query
        # Labels already read (a study code such as "world-headed", a model
        # such as "OSeMOSYS-GR") are not places.
        masked = list(routed)
        for start, end in taken:
            masked[start:end] = " " * (end - start)
        try:
            region = extract_region_from_query("".join(masked), catalogue.region_dict, list(catalogue.regions))
        except Exception:
            region = ""
        if region:
            scope["region"] = ScopeValue(region, "typed", exact=False)

    # An excluded label is never the selected one.
    for dimension, labels in excluded.items():
        chosen = scope.get(dimension)
        if chosen is not None and any(
            (regions_equivalent(label, chosen.value) if dimension == "region"
             else label.casefold() == chosen.value.casefold())
            for label in labels
        ):
            scope.pop(dimension)
            evidence.append(f"exclusion-drops:{dimension}")

    years = tuple(sorted({y for y in (extract_year_filter(routed).start_year, extract_year_filter(routed).end_year)
                          if isinstance(y, int)}))
    if natural is not None and natural.years:
        years = tuple(natural.years)

    # Continuation: the existing follow-up markers, unless the user reset.
    if carry != "reset" and plan.followup:
        carry = "continue"
    if carry != "reset":
        for key in DIMENSIONS:
            value = (previous or {}).get(key)
            if key not in scope and isinstance(value, str) and value.strip() and not (
                excluded.get(key) and any(
                    (regions_equivalent(v, value) if key == "region" else v.casefold() == value.casefold())
                    for v in excluded[key])
            ):
                scope[key] = ScopeValue(value.strip(), "inherited")

    if "retrieve:request" in evidence and (scope.get("variable") is None or scope["variable"].source != "typed"):
        operation = UNKNOWN
        evidence.remove("retrieve:request")

    required = {
        RETRIEVE: ("variable",),
        CALCULATE: ("workspace_code", "model", "variable", "scenario", "region"),
        COMPARE: ("variable",),
    }.get(operation, ())
    unresolved = tuple(d for d in required if d not in scope)

    return TurnIntent(
        operation=operation,
        text=original,
        routed_text=routed,
        enumerate=enumerate_dim,
        calculation=calculation,
        scope=scope,
        years=years,
        excluded={k: tuple(v) for k, v in excluded.items()},
        grouping=tuple(grouping),
        no_values=no_values,
        concept=concept,
        carry=carry,
        unresolved=unresolved,
        ambiguities=tuple(ambiguities),
        evidence=tuple(evidence),
        unresolved_exclusions=tuple(dict.fromkeys(ambiguous_exclusions)),
    )


def safe_interpret(text: str, catalogue: TurnCatalogue, *, previous: Mapping | None = None) -> TurnIntent | None:
    """``interpret_turn`` that never breaks routing: None on any failure."""
    try:
        return interpret_turn(text, catalogue, previous=previous)
    except Exception:  # pragma: no cover - defensive; routing falls back to legacy gates
        return None


def iter_operations() -> Iterable[str]:
    return iter(OPERATIONS)
