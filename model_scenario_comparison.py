"""Bounded fresh CO2 comparisons; all numeric rows must share a study and unit.

No fuzzy model matching, cross-study joins, unit conversion or imputation.
Unrecognized grammar is left to the existing conversational router.
"""
from dataclasses import dataclass
import re

_METRIC = r"(?:Emissions\|CO2|CO2\s+emissions|carbon dioxide emissions)"
_REGION = r"(?P<region>[A-Za-z][A-Za-z0-9 .+'’_-]{0,60}?)"
_YEAR = r"(?P<year>(?:19|2\d)\d{2})"
_MODEL = r"[A-Za-z][A-Za-z0-9 ._+()-]{0,65}?"
_STUDY = r"(?:\s+in\s+(?P<workspace>[A-Za-z0-9_-]+))?"
_FAMILY = r"(?:baseline|current polic(?:y|ies)|net[ -]zero|NDC)"
_SPLIT = r"\s+(?:and|versus|vs\.?|against)\s+"
_PATTERNS = [(kind, re.compile(pattern + r"[?.!]?$", re.I)) for kind, pattern in (
    ("variants", rf"for\s+{_REGION}\s*,\s*compare\s+(?P<first>{_MODEL})\s+model variants\s+on\s+{_YEAR}\s+{_METRIC}{_STUDY}"),
    ("scenario", rf"compare\s+(?P<first>{_FAMILY}){_SPLIT}(?P<second>{_FAMILY})\s+for\s+{_REGION}\s+{_METRIC}\s+in\s+{_YEAR}{_STUDY}"),
    ("model", rf"compare\s+(?P<first>{_MODEL}){_SPLIT}(?P<second>{_MODEL})\s+for\s+{_METRIC}\s+in\s+{_REGION}\s+in\s+{_YEAR}{_STUDY}"),
    ("lowest", rf"which scenario has the lowest\s+{_YEAR}\s+{_METRIC}\s+for\s+{_REGION}\s*,\s*for one model only(?::\s*(?P<first>{_MODEL}))?{_STUDY}"),
)]
_CONSTRAINT = re.compile(r"\b(?:and|or|versus|vs|against|under|scenario|model|workspace|study|using|excluding|except|only|between|after|before|until)\b", re.I)

@dataclass(frozen=True)
class ComparisonRequest:
    kind: str
    region: str
    year: int
    first: str = ""
    second: str = ""
    workspace: str = ""

@dataclass
class Selection:
    message: str
    rows: list
    workspace: str = ""
    region: str = ""
    unit: str = ""


def _scenario_family(value):
    return {"baseline": "Baseline", "current policy": "Current Policies",
            "current policies": "Current Policies", "net zero": "Net Zero",
            "ndc": "NDC"}.get(value.casefold().replace("-", " "), "")


def parse_model_scenario_comparison(query):
    text = re.sub(r"\s+", " ", str(query or "").strip())
    for kind, pattern in _PATTERNS:
        m = pattern.fullmatch(text)
        if not m:
            continue
        d = m.groupdict()
        first, second = (d.get("first") or "").strip(), (d.get("second") or "").strip()
        region = d["region"].strip()
        if _CONSTRAINT.search(region):
            return None
        if kind == "scenario":
            first, second = _scenario_family(first), _scenario_family(second)
        elif any(_CONSTRAINT.search(s) for s in (first, second)):
            return None
        if second and first.casefold() == second.casefold():
            return None
        return ComparisonRequest(kind, region, int(d["year"]), first, second, d.get("workspace") or "")
    return None


def select_comparable_records(request, records, *, region_matches, family_key,
                              scenario_member, finite, presentable):
    """Return exact raw rows, with all members present within one study/region/unit.

    Callbacks reuse the application's established canonical catalogues. Model
    comparisons require a common exact scenario code, not just a family label.
    Scenario comparisons require each retained model to report both families.
    """
    year = str(request.year)
    groups = {}
    def failure(message):
        return Selection(message, [])
    def value_at(row):
        nested = row.get("years")
        values = [row.get(year)]
        if isinstance(nested, dict):
            values.append(nested.get(year))
        values = {float(v) for v in values if finite(v)}
        # Contradictory duplicate flat/nested observations are not comparable.
        return next(iter(values)) if len(values) == 1 else None
    variable_rows = [r for r in records if r.get("variable") == "Emissions|CO2"]
    for row in variable_rows:
        workspace = str(row.get("workspace_code") or "").strip()
        region = str(row.get("region") or "").strip()
        unit = str(row.get("unit") or "").strip()
        model = str(row.get("modelName") or "").strip()
        scenario = str(row.get("scenario") or "").strip()
        if (not workspace or not region or not unit or not scenario or not presentable(model)
                or (request.workspace and workspace.casefold() != request.workspace.casefold())
                or not region_matches(region, request.region) or value_at(row) is None):
            continue
        groups.setdefault((workspace, region, unit), []).append(row)
    names = sorted({str(r["modelName"]) for rows in groups.values() for r in rows}, key=str.casefold)
    if not groups:
        return failure(f"No data found for Emissions|CO2 in `{request.region}` in {request.year}"
                       + (f" in study `{request.workspace}`" if request.workspace else "")
                       + ". No other scope was substituted.")
    if request.kind == "lowest" and not request.first:
        return failure("Please choose one model before ranking scenarios. Available model labels for the requested region and year: "
                       + ", ".join(f"`{name}`" for name in names)
                       + f". Repeat the question with `for one model only: MODEL` (for example `{names[0]}`). No models were mixed.")
    def resolve(label):
        exact = [n for n in names if n.casefold() == label.casefold()]
        if exact:
            return exact
        # A versioned label that is absent must never fall back to its family.
        if re.search(r"(?:\s+v?|[._-]+v)\d+(?:[._-]\d+)*(?:[a-z])?\s*$|\d+(?:\.\d+)+\s*$", label, re.I):
            return []
        target = family_key(label)
        return [n for n in names if target and family_key(n) == target]
    desired = []
    if request.kind in ("model", "lowest"):
        for label in ([request.first, request.second] if request.kind == "model" else [request.first]):
            resolved = resolve(label)
            if len(resolved) != 1:
                if resolved:
                    return failure(f"Please choose an exact model label for `{label}`: " + ", ".join(f"`{n}`" for n in resolved) + ". No other model was substituted.")
                return failure(f"No data found for requested model `{label}` in the specified region/year. No other model was substituted.")
            desired.append(resolved[0])
        if len(set(desired)) != len(desired):
            return failure("Please choose two distinct model labels; both names resolved to the same model.")
    elif request.kind == "variants":
        key = family_key(request.first)
        desired = [n for n in names if key and family_key(n) == key]
        if len(desired) < 2:
            return failure(f"No comparable model variants found for `{request.first}` in the requested region and year. "
                           + ("Matching labels: " + ", ".join(f"`{n}`" for n in desired) + ". " if desired else "")
                           + "At least two distinct labels from the same model family are required. Related model families are not merged; no other model was substituted.")
    candidates = []
    for (workspace, region, unit), rows in groups.items():
        # Exclude an entire ambiguous model/scenario key if duplicate source
        # records disagree; do not select an arbitrary observation.
        values = {}
        for r in rows:
            key = (r["modelName"], r["scenario"])
            values.setdefault(key, set()).add(value_at(r))
        if any(len(v) != 1 for v in values.values()):
            # A conflicting group cannot yield a verified comparable slice.
            continue
        by_model = {}
        for r in rows:
            by_model.setdefault(r["modelName"], set()).add(r["scenario"])
        if request.kind in ("model", "variants"):
            # Require all selected labels in a single workspace, and keep only
            # exact scenario codes that all models share.
            if not all(m in by_model for m in desired):
                continue
            common = set.intersection(*(by_model[m] for m in desired))
            selected = [r for r in rows if r["modelName"] in desired and r["scenario"] in common]
        elif request.kind == "scenario":
            def side(code):
                a = scenario_member(code, request.first)
                b = scenario_member(code, request.second)
                return 1 if a and not b else 2 if b and not a else 0
            common_models = {m for m, codes in by_model.items() if {1, 2} <= {side(c) for c in codes}}
            selected = [r for r in rows if r["modelName"] in common_models and side(r["scenario"])]
        else:
            selected = [r for r in rows if r["modelName"] == desired[0]]
        if selected:
            candidates.append((workspace, region, unit, selected))
    if not candidates:
        return failure("No comparable data found: the requested members do not share a verified study, region, year and unit"
                       + (" and exact scenario code" if request.kind in ("model", "variants") else " and model" if request.kind == "scenario" else "")
                       + ". No results from different studies or incompatible units were combined.")
    # Transparent default: greatest number of distinct usable model/scenario
    # pairs; stable alphabetical tie break, never merge studies or units.
    workspace, region, unit, selected = min(candidates, key=lambda x: (
        -len({(r["modelName"], r["scenario"]) for r in x[3]}), x[0], x[1], x[2]))
    note = f"Study: `{workspace}`; region: `{region}`; year: {request.year}; reported unit: `{unit}`. "
    if not request.workspace:
        note += "Selected the comparable study/unit slice with the most distinct model-scenario pairs (alphabetical tie-break). "
    if request.kind in ("model", "variants"):
        note += "Only exact scenario codes shared by all requested model labels are shown. Distinct model labels are retained; equal codes do not establish identical model assumptions."
    elif request.kind == "scenario":
        note += f"Comparing `{request.first}` and `{request.second}` only for models reporting both families. Published scenario codes remain distinct; no pooled cross-model ranking is implied."
    else:
        minimum = min(value_at(r) for r in selected)
        lowest = sorted({str(r["scenario"]) for r in selected if value_at(r) == minimum})
        note += f"Within model `{desired[0]}`, the lowest reported value is {minimum:.8g} {unit}, scenario(s): " + ", ".join(f"`{c}`" for c in lowest) + "."
    return Selection(note, selected, workspace, region, unit)
