"""Mandatory enforcement of explicit exclusions ("excluding GCAM", "leave
World aside").

An exclusion resolved by ``turn_intent`` names labels; this module turns them
into the concrete runtime labels they cover and builds a per-turn view of the
loaded resources from which every excluded record is removed *before* any
scope resolution, retrieval or calculation. A record that is not in the view
cannot contribute to a table, an aggregate, a comparison, an availability list
or a calculation.

``ExclusionGuard.violations`` then checks what the turn actually selected (the
response scope, the scientific run identities and the answer text) against
the same labels: the final answer is never a data answer that contains or
used an excluded record.
"""
from __future__ import annotations

import dataclasses
import re
import threading
from collections import OrderedDict
from typing import Any, Iterable, Mapping

from canonical_aliases import SCENARIO_FAMILY_PATTERNS, regions_equivalent, scenario_family_members
from model_aliases import display_model_label, resolve_model_family_members

FIELDS = {
    "model": "modelName",
    "region": "region",
    "scenario": "scenario",
    "variable": "variable",
    "workspace_code": "workspace_code",
}
_FAMILY_LABELS = {label.casefold(): label for label in SCENARIO_FAMILY_PATTERNS}


def _version_key(label: object) -> str:
    """"GCAM 7_0" and "GCAM 7.0" are the same version written two ways."""
    text = " ".join(str(label or "").split()).casefold()
    return re.sub(r"(?<=\d)_(?=\d)", ".", text)


def _distinct(records: Iterable[dict], field: str) -> list[str]:
    seen: dict[str, None] = {}
    for record in records:
        value = record.get(field) if isinstance(record, dict) else None
        if isinstance(value, str) and value:
            seen.setdefault(value, None)
    return list(seen)


class ExclusionGuard:
    """The runtime labels an exclusion covers, per dimension."""

    def __init__(self, excluded: Mapping[str, Iterable[str]], records: list[dict],
                 exact_scenarios: Iterable[str] = ()):
        """``exact_scenarios``: family labels the user typed as one exact code
        ("excluding the Baseline scenario"), as ``exact_family_labels`` reads
        the turn; other family labels cover their whole family."""
        self.requested: dict[str, tuple[str, ...]] = {
            dim: tuple(values) for dim, values in (excluded or {}).items() if dim in FIELDS and values
        }
        self.exact_scenarios = frozenset(exact_scenarios or ())
        self.labels: dict[str, frozenset[str]] = {}
        for dimension, values in self.requested.items():
            available = _distinct(records, FIELDS[dimension])
            self.labels[dimension] = frozenset(self._expand(dimension, values, available))

    def _expand(self, dimension: str, values: tuple[str, ...], available: list[str]) -> set[str]:
        covered: set[str] = set()
        for value in values:
            low = str(value).casefold()
            if dimension == "model":
                # A bare family ("GCAM") covers its versions and spellings; a
                # versioned label ("GCAM 7.0") only that version. GCAM-PR is
                # never part of GCAM.
                members = resolve_model_family_members(str(value), available) or []
                covered.update(members)
                key = _version_key(value)
                covered.update(m for m in available if _version_key(m) == key)
                covered.update(m for m in available if display_model_label(m).casefold() == low)
            elif dimension == "region":
                covered.update(r for r in available if regions_equivalent(value, r))
            elif dimension == "scenario":
                family = _FAMILY_LABELS.get(low)
                if family is not None and str(value) in self.exact_scenarios:
                    covered.update(s for s in available if s == str(value))
                elif family is not None:
                    covered.update(scenario_family_members(family, available))
                    covered.update(s for s in available if s.casefold() == low)
                else:
                    covered.update(s for s in available if s.casefold() == low)
            else:
                covered.update(v for v in available if v.casefold() == low)
            covered.add(str(value))
        return covered

    def __bool__(self) -> bool:
        return bool(self.labels)

    def key(self) -> tuple:
        return tuple(sorted((dim, tuple(sorted(labels))) for dim, labels in self.labels.items()))

    def label_excluded(self, dimension: str, value: object) -> bool:
        labels = self.labels.get(dimension)
        if not labels or value is None:
            return False
        text = str(value).strip()
        if text in labels:
            return True
        if dimension in ("scenario", "variable", "workspace_code"):
            # Codes are compared exactly: MUSE's "baseline" is not "Baseline".
            return False
        low = text.casefold()
        if any(low == label.casefold() for label in labels):
            return True
        if dimension == "model":
            key = _version_key(text)
            return any(key == _version_key(label) for label in labels)
        if dimension == "region":
            return any(regions_equivalent(label, text) for label in labels)
        return False

    def excludes(self, record: Mapping[str, Any]) -> bool:
        for dimension, labels in self.labels.items():
            if record.get(FIELDS[dimension]) in labels:
                return True
        return False

    def filter_records(self, records: list[dict]) -> list[dict]:
        return [record for record in records if isinstance(record, dict) and not self.excludes(record)]

    def filter_index(self, index):
        """A copy of a SourceIdentityIndex without excluded records."""
        if index is None or not hasattr(index, "series"):
            return index
        copy = type(index)(captured_before_normalization=index.captured_before_normalization)
        copy.catalogue = dict(index.catalogue)
        for key, series in index.series.items():
            kept = [item for item in series if not self.excludes(item.record)]
            if not kept:
                continue
            copy.series[key] = kept
            copy.models.setdefault(key[0], set()).add(key[1])
            if key in index.model_ids:
                copy.model_ids[key] = set(index.model_ids[key])
            copy.record_count += len(kept)
        return copy

    # --- verification of what the turn selected --------------------------------

    def scope_violations(self, scope: Mapping[str, Any]) -> list[tuple[str, str]]:
        """Excluded labels in a response scope (entities or a run identity)."""
        keys = {
            "model": ("model", "models", "result_models", "modelName"),
            "region": ("region", "regions"),
            "scenario": ("scenario", "scenarios"),
            "variable": ("variable", "variables"),
            "workspace_code": ("workspace_code", "workspace_codes", "study"),
        }
        found: list[tuple[str, str]] = []
        for dimension, names in keys.items():
            if dimension not in self.labels:
                continue
            for name in names:
                value = scope.get(name) if isinstance(scope, Mapping) else None
                values = value if isinstance(value, (list, tuple, set)) else [value]
                for item in values:
                    if isinstance(item, str) and item and self.label_excluded(dimension, item):
                        found.append((dimension, item))
        return found

    def text_violations(self, answer: str, allowed: Iterable[str] = ()) -> list[tuple[str, str]]:
        """Excluded model or scenario labels presented as results in the text.

        Only result positions are read (table cells, "**Model - Scenario**"
        headings, "(Model, Scenario)" pairs, "Models (n):" lists), never the
        prose that repeats what was left aside.
        """
        if not answer:
            return []
        allowed_low = {str(a).casefold() for a in allowed}
        found: list[tuple[str, str]] = []
        cells: list[str] = []
        for line in answer.splitlines():
            stripped = line.strip()
            if "Left aside as requested" in stripped or stripped.startswith("You asked to leave out"):
                continue  # the statement of the exclusion itself
            if stripped.startswith("|") and not re.match(r"^\|[\s:|-]+\|?$", stripped):
                cells.extend(cell.strip(" `*") for cell in stripped.strip("|").split("|"))
            for heading in re.findall(r"\*\*([^*]{1,120})\*\*", stripped):
                cells.extend(part.strip(" `") for part in re.split(r"\s+[-–—]\s+|\s*/\s*", heading))
            for pair in re.findall(r"\(([^()]{1,120}),\s*([^()]{1,120})\)", stripped):
                cells.extend(part.strip(" `") for part in pair)
            listed = re.match(r"^(?:[-*]\s+|\d+\.\s+)`?([^`(:]{1,80}?)`?(?:\s*\(|\s*:|$)", stripped)
            if listed:
                cells.append(listed.group(1).strip())
            in_list = re.match(r"^\**(?:models?|scenarios?|regions?)\**\s*(?:\(\d+\))?\s*:\s*(.+)$", stripped, re.IGNORECASE)
            if in_list:
                cells.extend(part.strip(" `*.") for part in in_list.group(1).split(","))
        for cell in cells:
            if not cell or cell.casefold() in allowed_low:
                continue
            for dimension in ("model", "scenario", "region"):
                if dimension in self.labels and self.label_excluded(dimension, cell):
                    found.append((dimension, cell))
                    break
        return found


def _replace(resources: Any, **changes: Any) -> Any:
    if dataclasses.is_dataclass(resources) and not isinstance(resources, type):
        return dataclasses.replace(resources, **changes)
    view = dict(resources or {})
    view.update(changes)
    return view


_VIEWS: "OrderedDict[tuple, Any]" = OrderedDict()
_VIEWS_LOCK = threading.Lock()
_VIEW_LIMIT = 4


def excluded_view(resources: Any, guard: ExclusionGuard) -> Any:
    """The resources of this turn without the excluded records.

    Built once per (loaded records, exclusion) and reused: the filtered lists
    keep their identity, so the record caches keyed on them stay valid.
    """
    getter = getattr(resources, "get", None)
    records = getter("ts") if getter else None
    if not guard or not isinstance(records, list):
        return resources
    key = (id(resources), id(records), guard.key())
    with _VIEWS_LOCK:
        cached = _VIEWS.get(key)
        if cached is not None:
            _VIEWS.move_to_end(key)
            return cached
    kept = guard.filter_records(records)
    changes: dict[str, Any] = {"ts": kept}
    index = getter("source_identity")
    if index is not None:
        changes["source_identity"] = guard.filter_index(index)
    if getter("workspace_lookup") is not None:
        lookup: dict[str, list[dict]] = {}
        for record in kept:
            lookup.setdefault(str(record.get("workspace_code", "unknown") or "unknown"), []).append(record)
        changes["workspace_lookup"] = lookup
    if getter("metadata") is not None:
        from data_metadata import DataMetadata
        changes["metadata"] = DataMetadata(kept, getter("models") or [])
    view = _replace(resources, **changes)
    with _VIEWS_LOCK:
        _VIEWS[key] = view
        while len(_VIEWS) > _VIEW_LIMIT:
            _VIEWS.popitem(last=False)
    return view
