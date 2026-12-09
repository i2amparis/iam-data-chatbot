"""Normalize label fields of loaded timeseries records once, at load time.

The source data spells the same label in several ways: trailing spaces
(``"Emissions|CO2|Energy|Supply|Electricity "``), and case-only variants
(``World``/``WORLD``, ``e3me``/``E3ME``, ``EJ/yr``/``EJ/Yr``). Each spelling
became a separate variable, region, model or unit, so lists showed duplicates
("MUSE, muse") and exact filters silently missed records.

Whitespace is collapsed in every label field. Case-only variants are merged
into the most common spelling for variables, regions, models and units
(for regions "_" and spaces, and for variables "&" and "and", also count
as the same spelling).
Scenario names are left as published (only whitespace is fixed): they are
study identifiers shown on the IAM PARIS website.

A merge must never join distinct source series. Two rules enforce it:

* Model names are merged only between spellings with the same source
  ``modelId``. In the live cache every case-only model variant is a different
  model (``GCAM``/96558 in net-zero vs ``gcam``/42088 in world-headed), so
  none is merged; display names come from ``model_aliases.display_model_label``.
* A group of spellings is left unmerged when merging it would give two
  records with different original spellings the same series identity
  (workspace, model, scenario, variable, region, unit). In decipher,
  "Interest rate" (0.2 %) and "Interest Rate" (0.002 %) are such series.

``canonical_identity.SourceIdentityIndex`` keeps the labels as received.
"""

from __future__ import annotations

import re
from collections import Counter, defaultdict
from typing import Iterable

WHITESPACE_FIELDS = ("variable", "region", "scenario", "modelName", "model", "unit", "workspace_code")
CASE_MERGED_FIELDS = ("variable", "region", "modelName", "unit")


def _clean(value: str) -> str:
    return re.sub(r"\s+", " ", value).strip()


IDENTITY_FIELDS = ("workspace_code", "modelName", "scenario", "variable", "region", "unit")


def _source_model_id(record: dict):
    value = record.get("modelId")
    if value is None or (isinstance(value, float) and value != value):
        return None
    return str(value).strip() or None


def _spelling_key(field: str, record: dict, spelling: str):
    key = spelling.casefold()
    if field == "region":
        # "South_Korea" and "South Korea" name the same region.
        key = re.sub(r"[_\s]+", " ", key)
    elif field == "variable":
        # "Residential & Commercial", "Residential&Commercial" and
        # "Residential and Commercial" are one variable.
        key = re.sub(r"\s+", " ", key.replace("&", " and ")).strip()
    elif field == "modelName":
        # A spelling of one source model, never of another model's.
        return key, _source_model_id(record)
    return key


def _canonical_spellings(records: list, field: str) -> dict[str, str]:
    """Map each spelling to the most common spelling of its group.

    For ``modelName`` the mapping is per source modelId, so it is returned as
    ``{(spelling, modelId): canonical}``; other fields map ``spelling``.
    """
    counts: Counter = Counter()
    for record in records:
        if isinstance(record, dict) and isinstance(record.get(field), str) and record[field]:
            counts[(record[field], _source_model_id(record) if field == "modelName" else None)] += 1
    groups: dict = defaultdict(set)
    for spelling, model_id in counts:
        groups[_spelling_key(field, {"modelId": model_id}, spelling)].add(spelling)
    spelling_counts: Counter = Counter()
    for (spelling, model_id), count in counts.items():
        spelling_counts[(_spelling_key(field, {"modelId": model_id}, spelling), spelling)] += count
    mapping: dict = {}
    for key, spellings in groups.items():
        if len(spellings) < 2:
            continue
        # Most records wins; ties prefer the spelling with more capitals
        # ("GEMINI-E3" over "Gemini-E3"), then a stable order.
        canonical = max(spellings, key=lambda value: (spelling_counts[(key, value)], sum(ch.isupper() for ch in value), value))
        for spelling in spellings:
            if spelling != canonical:
                mapping[(spelling, key[1]) if field == "modelName" else spelling] = canonical
    return mapping


def _lookup(mapping: dict, field: str, record: dict):
    value = record.get(field)
    if not isinstance(value, str):
        return None
    return mapping.get((value, _source_model_id(record)) if field == "modelName" else value)


def _blocked_targets(records: list, field: str, mapping: dict, *, plain: bool = False) -> set[str]:
    """Canonical spellings whose merge would make distinct series identical.

    ``plain``: ``mapping`` is keyed by spelling alone, for every field.
    """
    targets = set(mapping.values())
    seen: dict = {}
    blocked: set[str] = set()
    for record in records:
        value = record.get(field)
        if not isinstance(value, str):
            continue
        merged = (mapping.get(value) if plain else _lookup(mapping, field, record)) or value
        if merged not in targets:
            continue
        if not all(isinstance(record.get(name), str) for name in IDENTITY_FIELDS):
            continue  # not a complete series identity: nothing to tell apart
        identity = tuple(merged if name == field else record.get(name) for name in IDENTITY_FIELDS)
        first = seen.setdefault(identity, value)
        if first != value:
            blocked.add(merged)
    return blocked


def normalize_record_labels(records: Iterable[dict], skipped: list | None = None) -> dict[str, int]:
    """Normalize label fields in place; return the number of changed values per field.

    ``skipped`` (optional) receives one entry per spelling group left unmerged
    because the merge would have joined distinct source series.
    """
    records = [record for record in records if isinstance(record, dict)]
    changed: Counter = Counter()
    for field in WHITESPACE_FIELDS:
        cleaned_values: dict[str, str] = {}
        for record in records:
            value = record.get(field)
            if isinstance(value, str) and value not in cleaned_values:
                cleaned = _clean(value)
                if field == "variable":
                    # "Biodiversity| Conservation Costs" -> "Biodiversity|Conservation Costs"
                    cleaned = re.sub(r"\s*\|\s*", "|", cleaned)
                cleaned_values[value] = cleaned
        mapping = {value: cleaned for value, cleaned in cleaned_values.items() if cleaned != value}
        if not mapping:
            continue
        # "Final Energy |Other Sector|Gases" and "Final Energy|Other Sector|Gases"
        # are distinct uploads in eu-headed (their 2050 values differ).
        blocked = _blocked_targets(records, field, mapping, plain=True)
        if blocked:
            if skipped is not None:
                for target in sorted(blocked):
                    skipped.append({"field": field, "kept_separate": [target, *sorted(k for k, v in mapping.items() if v == target)]})
            mapping = {k: v for k, v in mapping.items() if v not in blocked}
        for record in records:
            target = mapping.get(record.get(field)) if isinstance(record.get(field), str) else None
            if target is not None:
                record[field] = target
                changed[field] += 1
    for field in CASE_MERGED_FIELDS:
        mapping = _canonical_spellings(records, field)
        if not mapping:
            continue
        blocked = _blocked_targets(records, field, mapping)
        if blocked:
            if skipped is not None:
                for target in sorted(blocked):
                    variants = sorted({(k[0] if isinstance(k, tuple) else k) for k, v in mapping.items() if v == target})
                    skipped.append({"field": field, "kept_separate": [target, *variants]})
            mapping = {k: v for k, v in mapping.items() if v not in blocked}
        for record in records:
            target = _lookup(mapping, field, record)
            if target is not None:
                record[field] = target
                changed[field] += 1
    return dict(changed)
