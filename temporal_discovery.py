"""Bounded temporal and catalogue projections for complete English requests.

This path never rewrites an explicit list of years into a range. Legacy
range and conversational parsing remain in the existing resolver.
"""
from dataclasses import dataclass
import re

_YEAR = r'(?:19|2\d)\d{2}'
_YEAR_LIST = rf'{_YEAR}(?:\s*(?:,\s*(?:and\s+)?|\band\b\s*|&\s*){_YEAR})+'
_PATH = r'[A-Za-z0-9][A-Za-z0-9 ._+/()%-]*(?:\|[A-Za-z0-9][A-Za-z0-9 ._+/()%-]*)+'
_VARIABLE = rf'(?:`?{_PATH}`?|CO2 emissions|solar capacity)'
_REGION = r'[A-Za-z][A-Za-z0-9 .+\'’_-]{0,60}?'
_CODE = r'[A-Za-z0-9_]+(?:-[A-Za-z0-9_]+)+'
_BAD_REGION = re.compile(r'\b(?:and|or|versus|vs|against|under|scenario|model|workspace|study|using|excluding|except|only|between|from|until|through|in|for|with)\b', re.I)

@dataclass(frozen=True)
class TemporalRequest:
    kind: str
    variable: str = ''
    regions: tuple[str, ...] = ()
    years: tuple[int, ...] = ()
    workspace: str = ''
    topic: str = ''


def parse_temporal_request(query: str) -> TemporalRequest | None:
    text = re.sub(r'\s+', ' ', str(query or '').strip()).rstrip('?.!').strip()
    workspace = ''
    leading = re.match(rf'(?:in|within)\s+({_CODE})\s*,\s*', text, re.I)
    if leading:
        workspace = leading.group(1).casefold()
        text = text[leading.end():]
    trailing = re.search(rf'\s+(?:in|within)\s+({_CODE})$', text, re.I)
    if trailing:
        if workspace:
            return None
        workspace = trailing.group(1).casefold()
        text = text[:trailing.start()]
    keep = bool(re.search(r';\s*keep both regions$', text, re.I))
    if keep:
        text = re.sub(r';\s*keep both regions$', '', text, flags=re.I)
    match = re.fullmatch(rf'(?:show|give|display|compare)\s+(?P<var>{_VARIABLE})\s+(?:for|in)\s+(?P<regions>{_REGION}(?:\s+and\s+{_REGION})*)\s+(?:in|for)\s+(?P<years>{_YEAR_LIST})', text, re.I)
    if match:
        regions = tuple(x.strip() for x in re.split(r'\s+and\s+', match['regions'], flags=re.I))
        years = tuple(sorted(set(map(int, re.findall(_YEAR, match['years'])))))
        if len(years) < 2 or len(regions) > 4 or len(years) > 12 or (keep and len(regions) != 2) or any(_BAD_REGION.search(x) for x in regions):
            return None
        return TemporalRequest('discrete', match['var'].strip('` '), regions, years, workspace)
    if keep:
        return None
    match = re.fullmatch(rf'(?:which|what)\s+years\s+(?:have published|have data for|report)\s+(?P<var>{_VARIABLE})\s+(?:for|in)\s+(?P<region>{_REGION})', text, re.I)
    if match and not _BAD_REGION.search(match['region']):
        return TemporalRequest('years', match['var'].strip('` '), (match['region'],), workspace=workspace)
    match = re.fullmatch(r'(?:list|show)\s+(?:available\s+)?variables\s+related\s+to\s+hydrogen production', text, re.I)
    if match and workspace:
        return TemporalRequest('topic', workspace=workspace, topic='hydrogen production')
    match = re.fullmatch(rf'(?:which|what)\s+studies\s+(?:have projections of|report|have data for)\s+(?P<var>{_VARIABLE})\s+(?:for|in)\s+(?P<region>{_REGION})', text, re.I)
    if match and not workspace and not _BAD_REGION.search(match['region']):
        return TemporalRequest('studies', match['var'].strip('` '), (match['region'],))
    return None


def catalogue_variable(label, catalogue):
    canonical = {'co2 emissions': 'Emissions|CO2', 'solar capacity': 'Capacity|Electricity|Solar'}.get(label.casefold(), label)
    return next((str(v) for v in catalogue if str(v).casefold() == canonical.casefold()), '')


def hydrogen_production_variable(variable):
    # Path semantics, not an unrestricted substring search. Keep economic
    # Production indicators distinct from physical Secondary Energy output.
    parts = str(variable).casefold().split('|')
    return len(parts) >= 2 and parts[0] in {'secondary energy', 'production'} and parts[1] == 'hydrogen'


def reported_values(record, finite):
    """Return finite four-digit observations. Conflicting duplicate fields fail closed."""
    values = {}
    for mapping in (record, record.get('years')):
        if not isinstance(mapping, dict):
            continue
        for key, value in mapping.items():
            year = str(key)
            if not re.fullmatch(_YEAR, year) or not finite(value):
                continue
            if year in values and float(values[year]) != float(value):
                raise ValueError(f'Conflicting observations for {year}')
            values[year] = value
    return values


def trim_to_years(record, years, finite):
    """Copy a row; never mutate source lists cached by identity."""
    wanted = {str(year) for year in years}
    values = {k: v for k, v in reported_values(record, finite).items() if k in wanted}
    if not values:
        return None
    copy = {k: v for k, v in record.items() if not re.fullmatch(_YEAR, str(k)) and k != 'years'}
    copy['years'] = values
    return copy


def choose_discrete_slice(rows, regions, years, finite, region_matches):
    """Pick one study/unit maximizing actual region-year coverage, then row count.

    Return only finite requested observations; never combine studies or units.
    A conflicting source cell rejects its entire candidate study/unit slice.
    """
    groups = {}
    invalid = set()
    for row in rows:
        study, unit = str(row.get('workspace_code') or '').strip(), str(row.get('unit') or '').strip()
        label = str(row.get('region') or '').strip()
        if not study or not unit or not any(region_matches(label, r) for r in regions):
            continue
        key = (study, unit)
        try:
            trimmed = trim_to_years(row, years, finite)
        except ValueError:
            invalid.add(key)
            continue
        if trimmed:
            groups.setdefault(key, []).append(trimmed)
    candidates = []
    for key, members in groups.items():
        if key in invalid:
            continue
        # A given raw series/year may not contain two different observations.
        cells = {}
        conflict = False
        for row in members:
            for year, value in row['years'].items():
                cell = (row.get('region'), row.get('modelName'), row.get('scenario'), year)
                if cell in cells and float(cells[cell]) != float(value):
                    conflict = True
                    break
                cells[cell] = value
            if conflict:
                break
        if conflict:
            continue
        coverage = {(region, year) for region in regions for row in members
                    if region_matches(str(row.get('region') or ''), region)
                    for year in row['years']}
        candidates.append((len(coverage), len(cells), key, members, coverage))
    if not candidates:
        return None
    _, _, (study, unit), members, coverage = min(candidates, key=lambda x: (-x[0], -x[1], x[2]))
    return study, unit, members, coverage
