"""Raw source identity of loaded series, kept apart from presentation labels.

``record_labels.normalize_record_labels`` rewrites label fields of the loaded
records in place so lists show one spelling per label. For ``modelName`` that
merge crosses model identities: in the current dataset every case-only merge
joins two different source ``modelId`` values (``GCAM``/96558 in net-zero is
rewritten to ``gcam``/42088 from world-headed; ``e3me``/63136 to
``E3ME``/67280). After it, the records no longer carry their source labels.

This index is captured *before* that normalization. It keeps, per series, the
labels exactly as received, the source ``modelId``/``resultId`` and a reference
to the runtime record (whose year map normalization never touches).

Model resolution is deliberately narrow. A requested model label resolves to a
raw source model within the requested workspace only when it is:

* the exact source label;
* the same label apart from letter case, and the only such label there;
* a member of a curated alias family (``CURATED_MODEL_ALIASES``); or
* listed in ``config/model_identity_map.json`` (explicit, verified mappings).

Prefix or fuzzy presentation matches (``ices`` shown as ``ICES-XPS``), other
versions of the same family and other workspaces are reported as candidates,
never bound. Scenario, variable, region and unit must equal either the source
label or the label the runtime itself presents for that same record.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import threading
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable

from model_aliases import CURATED_MODEL_ALIASES, display_model_label, model_family_key

IDENTITY_MAP_PATH = Path("config/model_identity_map.json")
SERIES_FIELDS = ("scenario", "variable", "region", "unit")
_VERSION_RE = re.compile(r"(?:\s+v?|[._-]+v?)(\d+(?:[._-]\d+)*)(?:[a-z])?\s*$", re.IGNORECASE)


def _text(value: Any) -> str | None:
    return value if isinstance(value, str) else None


def _id(value: Any) -> str | None:
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, float):
        if value != value:  # NaN from a column-oriented JSON cache
            return None
        if value.is_integer():
            value = int(value)
    text = str(value).strip()
    return text or None


def model_version(label: str) -> str:
    """Trailing version of a model label with separators unified ("7_0" -> "7.0")."""
    match = _VERSION_RE.search(str(label or "").strip())
    return re.sub(r"[._-]", ".", match.group(1)) if match else ""


def versions_compatible(requested: str, candidate: str) -> bool:
    """A versioned request never resolves to a different (or unstated) version."""
    wanted = model_version(requested)
    return not wanted or (
        model_version(candidate) == wanted
        and model_family_key(requested) == model_family_key(candidate)
    )


@dataclass(frozen=True)
class SourceSeries:
    workspace_code: str
    model_name: str
    model_id: str | None
    result_id: str | None
    study: str | None
    scenario: str | None
    variable: str | None
    region: str | None
    unit: Any
    record: dict

    def raw(self, name: str) -> Any:
        return getattr(self, name)

    def runtime(self, name: str) -> Any:
        return self.record.get("modelName" if name == "model_name" else name)


class SourceIdentityIndex:
    """Raw identities by workspace and source model label."""

    def __init__(self, *, captured_before_normalization: bool):
        self.captured_before_normalization = captured_before_normalization
        self.series: dict[tuple[str, str], list[SourceSeries]] = {}
        self.model_ids: dict[tuple[str, str], set[str]] = {}
        self.models: dict[str, set[str]] = {}
        self.record_count = 0

    @classmethod
    def capture(cls, records: Iterable[dict], *, captured_before_normalization: bool = True) -> "SourceIdentityIndex":
        index = cls(captured_before_normalization=captured_before_normalization)
        for record in records or []:
            if not isinstance(record, dict):
                continue
            workspace, model = _text(record.get("workspace_code")), _text(record.get("modelName"))
            if workspace is None or model is None:
                continue
            index.record_count += 1
            key = (workspace, model)
            model_id = _id(record.get("modelId"))
            index.series.setdefault(key, []).append(SourceSeries(
                workspace, model, model_id, _id(record.get("resultId")), _text(record.get("study")),
                _text(record.get("scenario")), _text(record.get("variable")),
                _text(record.get("region")), record.get("unit"), record,
            ))
            index.models.setdefault(workspace, set()).add(model)
            if model_id:
                index.model_ids.setdefault(key, set()).add(model_id)
        return index

    def workspace_known(self, workspace: str) -> bool:
        return workspace in self.models

    def rows(self, workspace: str, model: str) -> list[SourceSeries]:
        return self.series.get((workspace, model), [])


_LAZY_LOCK = threading.Lock()


def identity_index(resources: Any) -> SourceIdentityIndex | None:
    """The index captured at startup, else one built from the loaded rows.

    A lazily built index sees labels as currently loaded; responses say so.
    """
    getter = getattr(resources, "get", None)
    if getter is None:
        return None
    index = getter("source_identity")
    if isinstance(index, SourceIdentityIndex):
        return index
    rows = getter("ts")
    if not isinstance(rows, list):
        return None
    from record_cache import cached_on_records
    with _LAZY_LOCK:
        return cached_on_records(
            rows, "source_identity",
            lambda items: SourceIdentityIndex.capture(items, captured_before_normalization=False),
        )


def _load_identity_map(path: Path = IDENTITY_MAP_PATH) -> list[dict]:
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return []
    entries = payload.get("mappings") if isinstance(payload, dict) else None
    keys = ("workspace_code", "label", "source_model_name", "source_model_id", "evidence")
    return [
        entry for entry in entries or []
        if isinstance(entry, dict) and all(isinstance(entry.get(k), str) and entry[k].strip() for k in keys)
    ]


@dataclass(frozen=True)
class ModelResolution:
    status: str  # resolved | unknown_workspace | unknown_model | ambiguous_model | unverified_mapping | model_id_conflict
    requested: str
    workspace_code: str
    model_name: str | None = None
    model_ids: tuple[str, ...] = ()
    method: str | None = None
    candidates: tuple[dict, ...] = ()

    def as_dict(self) -> dict:
        return {
            "status": self.status, "requested": self.requested, "workspace_code": self.workspace_code,
            "source_model_name": self.model_name, "source_model_ids": list(self.model_ids),
            "method": self.method, "candidates": list(self.candidates),
        }


def _curated_members(requested: str) -> set[str] | None:
    """The curated spellings of the family whose spelling list names ``requested``.

    Only listed spellings count (case-insensitively); punctuation is not
    stripped, so "GCAM*" or "GEMINI-E3 7.0" name no curated family.
    """
    wanted = requested.casefold()
    for aliases in CURATED_MODEL_ALIASES.values():
        spellings = {alias.casefold() for alias in aliases}
        if wanted in spellings:
            return spellings
    return None


def resolve_model(index: SourceIdentityIndex, workspace: str, requested: str, *,
                  identity_map: list[dict] | None = None) -> ModelResolution:
    if not index.workspace_known(workspace):
        return ModelResolution("unknown_workspace", requested, workspace)
    models = index.models[workspace]

    def chosen(name: str, method: str) -> ModelResolution:
        ids = tuple(sorted(index.model_ids.get((workspace, name), ())))
        if len(ids) > 1:
            return ModelResolution("model_id_conflict", requested, workspace, name, ids, method)
        return ModelResolution("resolved", requested, workspace, name, ids, method)

    if requested in models:
        return chosen(requested, "exact_source_label")
    mapped = [
        entry for entry in (identity_map if identity_map is not None else _load_identity_map())
        if entry["workspace_code"] == workspace and entry["label"] == requested
        and entry["source_model_name"] in models
        and entry["source_model_id"] in index.model_ids.get((workspace, entry["source_model_name"]), set())
    ]
    by_rule: dict[str, set[str]] = {}
    for name in models:
        if name.casefold() == requested.casefold():
            by_rule.setdefault(name, set()).add("case_variant_of_source_label")
    members = _curated_members(requested)
    if members:
        for name in models:
            if name.casefold() in members:
                by_rule.setdefault(name, set()).add("curated_alias")
    for entry in mapped:
        by_rule.setdefault(entry["source_model_name"], set()).add("explicit_mapping")
    if len(by_rule) == 1:
        name, methods = next(iter(by_rule.items()))
        return chosen(name, "+".join(sorted(methods)))
    if len(by_rule) > 1:
        return ModelResolution("ambiguous_model", requested, workspace, candidates=tuple(
            {"source_model_name": name, "source_model_ids": sorted(index.model_ids.get((workspace, name), ())),
             "reason": "+".join(sorted(methods))}
            for name, methods in sorted(by_rule.items())
        ))
    # Report, never bind, what presentation heuristics or a family would offer.
    family = model_family_key(requested)
    candidates = []
    for name in sorted(models):
        reasons = []
        if display_model_label(name) == requested:
            reasons.append("presentation_label_only")
        if family and model_family_key(name) == family:
            reasons.append("same_family_different_or_unstated_version")
        if reasons:
            candidates.append({
                "source_model_name": name,
                "source_model_ids": sorted(index.model_ids.get((workspace, name), ())),
                "reason": "+".join(reasons),
            })
    if candidates:
        return ModelResolution("unverified_mapping", requested, workspace, candidates=tuple(candidates))
    return ModelResolution("unknown_model", requested, workspace)


@dataclass(frozen=True)
class SeriesResolution:
    status: str  # bound-candidate | no_match | ambiguous | source_scope_mismatch
    series: tuple[SourceSeries, ...] = ()
    methods: dict = field(default_factory=dict)
    first_unmatched: str | None = None
    available: tuple[str, ...] = ()


def _field_method(series: SourceSeries, name: str, requested: str) -> str | None:
    raw = series.raw(name)
    if isinstance(raw, str) and raw == requested:
        return "exact_source_label"
    runtime = series.runtime(name)
    if isinstance(runtime, str) and runtime == requested:
        # The label the runtime presents for this very record, e.g. a
        # whitespace or case variant merged by normalize_record_labels.
        return "runtime_presentation_label"
    return None


def resolve_series(rows: list[SourceSeries], scope: dict[str, str]) -> SeriesResolution:
    """Match scenario/variable/region/unit of one resolved source model."""
    remaining = list(rows)
    for name in SERIES_FIELDS:
        if name == "unit" and any(not isinstance(s.unit, str) for s in remaining):
            return SeriesResolution("source_scope_mismatch", first_unmatched="unit")
        kept = [s for s in remaining if _field_method(s, name, scope[name])]
        if not kept:
            available = sorted({str(s.raw(name)) for s in remaining})[:20]
            return SeriesResolution("no_match", first_unmatched=name, available=tuple(available))
        remaining = kept
    if len(remaining) != 1:
        return SeriesResolution("ambiguous", tuple(remaining))
    only = remaining[0]
    return SeriesResolution("matched", (only,), {name: _field_method(only, name, scope[name]) for name in SERIES_FIELDS})


_DIGESTS: dict[tuple[str, float, int], str] = {}
_DIGEST_LOCK = threading.Lock()


def cache_identity(resources: Any) -> dict:
    """The loaded results file and its SHA-256 (computed once per file version)."""
    getter = getattr(resources, "get", None) or (lambda *_: None)
    path = str(getter("results_source_path") or "")
    identity = {
        "results_source_path": path or None,
        "results_timestamp": getter("results_timestamp") or None,
        "results_sha256": None,
        "records_loaded": len(getter("ts") or []),
    }
    try:
        stat = os.stat(path) if path else None
    except OSError:
        stat = None
    if stat is not None:
        key = (path, stat.st_mtime, stat.st_size)
        with _DIGEST_LOCK:
            if key not in _DIGESTS:
                digest = hashlib.sha256()
                with open(path, "rb") as handle:
                    for block in iter(lambda: handle.read(1 << 20), b""):
                        digest.update(block)
                _DIGESTS[key] = digest.hexdigest()
            identity["results_sha256"] = _DIGESTS[key]
        modified = datetime.fromtimestamp(stat.st_mtime, tz=timezone.utc).isoformat()
        # The digest describes the loaded snapshot only if the file is unchanged.
        identity["file_unchanged_since_load"] = modified == identity["results_timestamp"]
    return identity
