"""Conservative parser for complete, single-region electricity comparisons.

Recognize the full request, not isolated keywords. Other grammatical shapes,
additional constraints, and follow-ups belong to the existing resolver.
"""
from dataclasses import dataclass
import re

_TECHNOLOGIES = {
    "wind": "Wind", "solar": "Solar", "solar pv": "Solar|PV",
    "solar photovoltaic": "Solar|PV", "photovoltaic": "Solar|PV",
    "photovoltaics": "Solar|PV", "pv": "Solar|PV",
    "onshore wind": "Wind|Onshore", "offshore wind": "Wind|Offshore",
    "hydro": "Hydro", "hydropower": "Hydro", "nuclear": "Nuclear",
    "coal": "Coal", "gas": "Gas", "biomass": "Biomass",
    "geothermal": "Geothermal",
}
_TECH = "(?:" + "|".join(re.escape(x) for x in sorted(_TECHNOLOGIES, key=len, reverse=True)) + ")"
_METRIC = r"(?P<metric>electricity generation|power generation|electricity capacity|installed electricity capacity|installed power capacity)"
_PAIR = rf"{_METRIC}\s+(?:from|of|for)\s+(?P<first>{_TECH})\s+(?:and|versus|vs\.?|against)\s+(?P<second>{_TECH})"
_REGION = r"(?P<region>[A-Za-z][A-Za-z0-9 .+'’_-]{0,60}?)"
_YEAR = r"(?:in|for)\s+(?P<year>(?:19|2\d)\d{2})"
_UNITS = r"(?P<same_units>\s+(?:using|in|with)\s+(?:the\s+)?same units)?"
_PATTERNS = tuple(re.compile(pattern, re.I) for pattern in (
    rf"(?:for|in)\s+{_REGION}\s*,\s*compare\s+{_PAIR}\s+{_YEAR}{_UNITS}[?.!]?$",
    rf"compare\s+{_PAIR}\s+(?:for|in)\s+{_REGION}\s+{_YEAR}{_UNITS}[?.!]?$",
))

@dataclass(frozen=True)
class ElectricityComparison:
    variables: tuple[str, str]
    region: str
    year: int
    same_units: bool


def parse_electricity_comparison(query: str) -> ElectricityComparison | None:
    text = re.sub(r"\s+", " ", str(query or "").strip())
    for pattern in _PATTERNS:
        match = pattern.fullmatch(text)
        if not match:
            continue
        values = match.groupdict()
        first = _TECHNOLOGIES[values["first"].casefold()]
        second = _TECHNOLOGIES[values["second"].casefold()]
        if first == second or re.search(r"\b(?:and|or|versus|vs|against|under|scenario|model|workspace|study|using|excluding|except|only)\b", values["region"], re.I):
            return None
        family = "Capacity" if "capacity" in values["metric"].casefold() else "Secondary Energy"
        return ElectricityComparison(
            (f"{family}|Electricity|{first}", f"{family}|Electricity|{second}"),
            values["region"].strip(), int(values["year"]), bool(values["same_units"]),
        )
    return None
