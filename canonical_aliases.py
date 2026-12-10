from collections import Counter
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from difflib import SequenceMatcher
from functools import lru_cache
import math
import re
from typing import Iterable


VARIABLE_ALIASES: tuple[tuple[tuple[str, ...], tuple[str, ...]], ...] = (
    # "GDP per capita" must be matched before the bare "gdp" alias below, which
    # would otherwise swallow the "per capita" qualifier and answer with total GDP.
    (("gdp per capita", "gross domestic product per capita", "gdp/capita",
      "income per capita", "gdp per head"),
     ("Benchmarking|Industry|GDP per capita",)),
    (("gross domestic product", "gdp"), ("GDP|MER", "GDP|PPP")),
    # "Kyoto Gases" is the IPCC GHG basket; it is the canonical fallback when a
    # dataset does not report an "Emissions|GHG" aggregate itself.
    (("greenhouse gas", "greenhouse gases", "ghg"), ("Emissions|GHG", "Emissions|Kyoto Gases")),
    (("kyoto gas", "kyoto gases", "kyoto-gas", "kyoto-gases"),
     ("Emissions|Kyoto Gases",)),
    (("methane", "methan", "ch4"),
     ("Emissions|CH4", "Emissions|Kyoto Gases|CH4")),
    (("nitrous oxide", "n2o"), ("Emissions|N2O", "Emissions|Kyoto Gases|N2O")),
    (("solar pv capacity", "photovoltaic capacity", "pv capacity"), ("Capacity|Electricity|Solar|PV", "Capacity|Electricity|Solar")),
    (("solar capacity",), ("Capacity|Electricity|Solar",)),
    (("installed solar power capacity", "installed solar capacity"),
     ("Capacity|Electricity|Solar", "Capacity|Electricity|Solar|PV")),
    (("wind capacity", "wind power capacity", "installed wind"), ("Capacity|Electricity|Wind",)),
    (("solar pv generation", "solar photovoltaic generation", "electricity generation from solar pv",
      "solar pv electricity", "photovoltaic electricity"),
     ("Secondary Energy|Electricity|Solar|PV", "Secondary Energy|Electricity|Solar")),
    # "renewable electricity" carries the "renewable" qualifier, so it must map
    # to the renewables aggregate rather than to all electricity. Placed before
    # the generic "electricity generation" alias so both "renewable electricity"
    # and "renewable electricity generation" resolve consistently.
    (("renewable electricity", "renewables electricity", "renewable electricity generation",
      "renewable power generation", "renewable power", "green electricity"),
     ("Secondary Energy|Electricity|Non-Biomass Renewables",)),
    # "<carrier> electricity" reads as generation, not installed capacity, but
    # `Capacity|Electricity|<carrier>` outranks `Secondary Energy|Electricity|
    # <carrier>` on token coverage (three segments against four). These keep the
    # generation reading; the explicit "<carrier> capacity" aliases above still
    # win for capacity questions.
    (("solar electricity", "solar power generation", "solar generation"),
     ("Secondary Energy|Electricity|Solar",)),
    (("wind electricity", "wind power generation", "wind generation"),
     ("Secondary Energy|Electricity|Wind",)),
    (("onshore wind electricity", "onshore wind generation",
      "electricity generated from onshore wind"),
     ("Secondary Energy|Electricity|Wind|Onshore", "Secondary Energy|Electricity|Wind")),
    (("nuclear electricity", "nuclear power generation", "nuclear generation"),
     ("Secondary Energy|Electricity|Nuclear",)),
    (("hydro electricity", "hydropower electricity", "hydropower generation",
      "hydro generation", "hydroelectricity"),
     ("Secondary Energy|Electricity|Hydro",)),
    (("nuclear capacity", "installed nuclear"), ("Capacity|Electricity|Nuclear",)),
    (("electricity generation", "power generation"), ("Secondary Energy|Electricity",)),
    # Without this the ranker prefers `Price|Electricity|Steel` -- the steel
    # sector's electricity price -- over the economy-wide electricity price.
    (("electricity price", "electricity prices", "price of electricity"),
     ("Price|Secondary Energy|Electricity",)),
    # `Exports|Steel`, `Imports|Steel` and `Production|Steel` score identically
    # on "steel production", so the tie broke alphabetically to Exports.
    (("steel production", "production of steel", "steel output"),
     ("Production|Steel",)),
    (("cement production", "production of cement", "cement output"),
     ("Production|Cement",)),
    # "area" is a common catalogue token and pulled "cropland area" to
    # `Land Cover|Built-up Area`; the distinctive token is "cropland".
    (("cropland area", "cropland", "crop land"), ("Land Cover|Cropland",)),
    (("forest area", "forest land area"), ("Land Cover|Forest",)),
    (("primary energy from coal", "coal primary energy"), ("Primary Energy|Coal",)),
    # "energy mix" asks about the energy supply as a whole; the catalogue's
    # nearest single series is total primary energy (not, e.g., Population).
    (("energy mix", "fuel mix", "primary energy mix", "energy supply mix"), ("Primary Energy",)),
    (("electricity mix", "power mix", "generation mix", "electricity generation mix"),
     ("Secondary Energy|Electricity",)),
    # Physical hydrogen output is `Secondary Energy|Hydrogen` (EJ/yr);
    # `Production|Hydrogen` is the hydrogen industry's economic output in US$.
    (("hydrogen production", "production of hydrogen", "hydrogen output", "hydrogen supply"),
     ("Secondary Energy|Hydrogen",)),
    # Electricity *demand* is consumption by end users (Final Energy), not
    # generation; the generic ranker tied the two and asked the user to pick.
    (("electricity demand", "demand for electricity", "electricity consumption",
      "consumption of electricity", "electricity use", "power demand", "power consumption"),
     ("Final Energy|Electricity",)),
    # Use / phase-out of a fossil fuel concerns the fuel's primary energy, not
    # its price or trade (bare "coal" otherwise ranked `Price|Coal` first).
    (("coal phased out", "coal phase out", "coal phaseout", "phase out coal", "phasing out coal",
      "phase out of coal", "coal use", "use of coal", "coal consumption", "coal demand"),
     ("Primary Energy|Coal",)),
    (("oil phased out", "oil phase out", "phase out oil", "phasing out oil", "oil use", "use of oil",
      "oil consumption"),
     ("Primary Energy|Oil",)),
    (("gas phased out", "gas phase out", "phase out gas", "phasing out gas", "gas use", "use of gas",
      "gas consumption"),
     ("Primary Energy|Gas",)),
    # Coal/gas *power* is electricity generated from the fuel; without these
    # the question asked to pick between generic electricity variables.
    (("coal power", "coal-fired power", "coal fired power", "coal electricity", "electricity from coal",
      "coal generation", "coal-fired generation", "coal power plants"),
     ("Secondary Energy|Electricity|Coal",)),
    (("gas power", "gas-fired power", "gas fired power", "gas electricity", "electricity from gas",
      "gas generation", "gas-fired generation", "gas power plants"),
     ("Secondary Energy|Electricity|Gas",)),
    # A carrier "in transport" is the transport sector's final energy of it
    # (bare "transport" otherwise matched trade variables such as Exports|Air transport).
    (("hydrogen in transport", "hydrogen for transport", "hydrogen use in transport", "transport hydrogen"),
     ("Final Energy|Transportation|Hydrogen",)),
    (("electricity in transport", "electricity for transport", "transport electricity"),
     ("Final Energy|Transportation|Electricity",)),
    # "<carrier> share" asks for that carrier's slice of the energy mix. The
    # catalogue has no share variable for it (the only "* Share" entries are
    # investment shares), so resolve to the carrier quantity the share is taken
    # of. Without these, "share" matched `PV Investment Share` and friends while
    # the carrier token matched nothing at all.
    (("coal share", "share of coal"), ("Primary Energy|Coal",)),
    (("gas share", "share of gas"), ("Primary Energy|Gas",)),
    (("oil share", "share of oil"), ("Primary Energy|Oil",)),
    (("nuclear share", "share of nuclear"), ("Primary Energy|Nuclear",)),
    (("biomass share", "share of biomass"), ("Primary Energy|Biomass",)),
    (("renewables share", "renewable share", "share of renewables"),
     ("Primary Energy|Non-Biomass Renewables",)),
    # A sector-level industry request must prefer the aggregate industry series.
    # Otherwise catalogue token scoring tends to pick an arbitrary descendant
    # such as steel, even when the aggregate is available for the requested scope.
    (("industry emissions", "industrial emissions", "emissions from industry",
      "emissions in industry"),
     ("Emissions|CO2|Energy|Demand|Industry", "Emissions|Kyoto Gases|Industry")),
    # Land-use / AFOLU emissions (predominantly CO2); fall back to the GHG basket
    # for that sector when a dataset does not report the CO2 slice.
    (("land use emissions", "land-use emissions", "land use co2 emissions",
      "land-use co2 emissions", "co2 emissions from land use", "afolu emissions",
      "emissions from land use"),
     ("Emissions|CO2|AFOLU", "Emissions|Kyoto Gases|AFOLU")),
    # "land-use change" names its own variable: see specific_variable_request.
    (("power sector co2 emissions", "power-sector co2 emissions",
      "electricity sector co2 emissions", "co2 emissions from power generation"),
     ("Emissions|CO2|Energy|Supply|Electricity",)),
    # Keep the generic CO2 alias after the sector-specific phrases above.
    # Otherwise its shorter phrase (``CO2 emissions``) wins first and silently
    # erases an explicitly requested AFOLU or power-sector scope.
    (("carbon dioxide emissions", "carbon dioxide release", "carbon dioxide", "co2 emissions",
      "carbon emissions", "co2"),
     ("Emissions|CO2",)),
    (("industrial final energy demand", "industry final energy demand",
      "industrial energy demand", "industry energy demand",
      "industrial final energy", "final energy in industry"),
     ("Final Energy|Industry",)),
    (("residential and commercial final energy", "residential commercial final energy",
      "buildings final energy", "residential and commercial energy demand",
      "residential and commercial energy", "residential & commercial energy",
      "buildings energy demand", "building energy demand", "energy demand in buildings",
      "energy use in buildings", "buildings energy use"),
     ("Final Energy|Residential & Commercial", "Final Energy|Residential and Commercial")),
    # "carbon capture and storage" is asked about: see specific_variable_request.
    (("carbon removal from biomass with ccs", "biomass carbon removal",
      "biomass with ccs", "beccs"),
     ("Carbon Sequestration|CCS|Biomass",)),
    (("carbon price", "carbon prices", "price of carbon"), ("Price|Carbon",)),
    # A fuel price is its primary-energy (wholesale) price; the generic ranker
    # tied it with sector prices and secondary-energy prices and asked to pick.
    (("oil price", "oil prices", "price of oil", "crude oil price"),
     ("Price|Primary Energy|Oil", "Price|Secondary Energy|Liquids|Oil")),
    (("gas price", "gas prices", "price of gas", "natural gas price", "natural gas prices",
      "price of natural gas", "prices of natural gas"),
     ("Price|Primary Energy|Gas", "Price|Secondary Energy|Gases|Natural Gas", "Price|Natural Gas")),
    (("coal price", "coal prices", "price of coal"),
     ("Price|Primary Energy|Coal", "Price|Secondary Energy|Solids|Coal", "Price|Coal")),
    (("biomass price", "biomass prices", "price of biomass"), ("Price|Primary Energy|Biomass",)),
    (("oil demand", "demand for oil"),
     ("Final Energy|Liquids", "Final Energy|Liquids|Fossil")),
    # In ordinary climate-data questions a bare "emissions" request means CO2
    # unless the user names another gas or the GHG basket.  Keep this after all
    # gas/sector-specific aliases so those more precise readings still win.
    (("emissions", "emission", "emisions", "emisson"),
     ("Emissions|CO2", "Emissions|Kyoto Gases")),
    (("population", "population projection", "population projections", "number of people"), ("Population",)),
    # Energy families: a bare "final/primary/secondary energy" request should map to
    # the base variable, not an over-specific sub-carrier (e.g. "Final Energy|Geothermal").
    (("final energy demand", "final energy"), ("Final Energy",)),
    (("primary energy demand", "primary energy", "primary enegy"), ("Primary Energy",)),
    (("secondary energy",), ("Secondary Energy",)),
    (("energy demand", "energy use", "energy consumption"), ("Final Energy",)),
    (("energy production", "energy output"), ("Secondary Energy",)),
)


def renewable_capacity_variables_from_query(query: str, available_variables) -> list[str]:
    """Use a reported aggregate, or separate renewable technology totals.

    Do not sum parent/child technologies or assume their model scopes overlap.
    """
    if not re.search(r"\brenewables?\s+(?:(?:power|electricity)\s+)?capacity\b", str(query), re.I):
        return []
    available = {str(value).casefold(): str(value) for value in available_variables}
    for aggregate in ("Capacity|Electricity|Renewables", "Capacity|Electricity|Non-Biomass Renewables"):
        if aggregate.casefold() in available:
            return [available[aggregate.casefold()]]
    return [
        available[path.casefold()]
        for carrier in ("Solar", "Wind", "Hydro", "Biomass", "Geothermal", "Ocean")
        if (path := f"Capacity|Electricity|{carrier}").casefold() in available
    ]


SCENARIO_ALIASES: tuple[tuple[tuple[str, ...], str], ...] = (
    (("current policy", "current policies", "curpol"), "Current Policies"),
    (("baseline", "business as usual", "bau"), "Baseline"),
    (("policy", "policy scenario"), "Policy"),
    (("net zero", "net-zero", "nze"), "Net Zero"),
    (("nationally determined contribution", "nationally determined contributions", "ndc", "ndcs"), "NDC"),
)


REGION_ALIASES: tuple[tuple[tuple[str, ...], str], ...] = (
    (("world", "global", "globally"), "World"),
    (("europe", "european union", "eu27", "eu"), "EU"),
    (("germany",), "Germany"),
    (("france", "french"), "France"),
    (("greece", "hellas"), "Greece"),
    (("china", "chn"), "China"),
    (("india", "ind", "indian"), "India"),
    (("united states", "usa", "us"), "United States"),
)


# Runtime IAM datasets are not consistent about country labels: the same
# country can be stored as a name, ISO-3 code, ISO-2 code, or (for Greece in
# one source) an upper-case name.  Keep this as an explicit country-only
# allowlist.  In particular, aggregate regions such as EU/Europe and
# World/Global must never become equivalent through this helper.
COUNTRY_REGION_EQUIVALENCE: tuple[tuple[str, ...], ...] = (
    ("Argentina", "ARG", "AR"),
    ("Australia", "AUS", "AU"),
    ("Brazil", "BRA", "BR"),
    ("Canada", "CAN", "CA"),
    ("China", "CHN", "CN"),
    ("Germany", "DEU", "DE"),
    ("Egypt", "EGY", "EG"),
    ("Spain", "ESP", "ES"),
    ("France", "FRA", "FR"),
    ("United Kingdom", "GBR", "GB", "UK"),
    ("Greece", "GREECE", "GRC", "GR", "Hellas"),
    ("Indonesia", "IDN", "ID"),
    ("India", "IND", "IN"),
    ("Iran", "IRN", "IR"),
    ("Iraq", "IRQ", "IQ"),
    ("Italy", "ITA", "IT"),
    ("Japan", "JPN", "JP"),
    ("South Korea", "KOR", "KR", "Korea", "Republic of Korea"),
    ("Mexico", "MEX", "MX"),
    ("Nigeria", "NGA", "NG"),
    ("Netherlands", "NLD", "NL"),
    ("Norway", "NOR", "NO"),
    ("Pakistan", "PAK", "PK"),
    ("Poland", "POL", "PL"),
    ("Russian Federation", "Russia", "RUS", "RU"),
    ("Saudi Arabia", "SAU", "SA"),
    ("Sweden", "SWE", "SE"),
    ("Switzerland", "CHE", "CH"),
    ("Thailand", "THA", "TH"),
    ("Turkey", "TUR", "TR"),
    ("Ukraine", "UKR", "UA"),
    ("United States", "USA", "US"),
    ("Viet Nam", "Vietnam", "VNM", "VN"),
    ("South Africa", "ZAF", "ZA"),
)


def _region_equivalence_key(value: object) -> str:
    """Normalize only case and whitespace for conservative label matching."""
    return " ".join(str(value or "").strip().casefold().split())


_COUNTRY_REGION_FAMILY_BY_KEY: dict[str, frozenset[str]] = {}
for _family in COUNTRY_REGION_EQUIVALENCE:
    _normalized_family = frozenset(_region_equivalence_key(value) for value in _family)
    for _member_key in _normalized_family:
        _COUNTRY_REGION_FAMILY_BY_KEY[_member_key] = _normalized_family


@lru_cache(maxsize=512)
def _iso_country_identity(label_key: str) -> str | None:
    """Resolve an exact ISO code/name when optional ``pycountry`` is present."""
    if not label_key:
        return None
    try:
        import pycountry  # type: ignore

        country = pycountry.countries.lookup(label_key)
    except Exception:
        return None
    identity = str(getattr(country, "alpha_3", "") or "").strip().casefold()
    return identity or None


def regions_equivalent(left: object, right: object) -> bool:
    """Return whether two runtime labels denote the same explicit country.

    Exact labels remain case-insensitive for every kind of region. Cross-label
    matching is limited to :data:`COUNTRY_REGION_EQUIVALENCE`, so an aggregate
    cannot accidentally match one of its member countries.
    """
    left_key = _region_equivalence_key(left)
    right_key = _region_equivalence_key(right)
    if not left_key or not right_key:
        return False
    if left_key == right_key:
        return True
    family = _COUNTRY_REGION_FAMILY_BY_KEY.get(left_key)
    if family and right_key in family:
        return True
    left_country = _iso_country_identity(left_key)
    return bool(left_country and left_country == _iso_country_identity(right_key))


def region_family_members(requested: object, available_regions: Iterable[object]) -> list[str]:
    """Return available runtime labels equivalent to one requested country."""
    matches: list[str] = []
    seen: set[str] = set()
    for value in available_regions or []:
        label = str(value or "").strip()
        key = _region_equivalence_key(label)
        if label and key not in seen and regions_equivalent(label, requested):
            matches.append(label)
            seen.add(key)
    return matches


def dedupe_equivalent_regions(regions: Iterable[object]) -> list[str]:
    """Stable-dedupe region labels, collapsing only explicit country aliases."""
    result: list[str] = []
    for value in regions or []:
        label = str(value or "").strip()
        if label and not any(regions_equivalent(label, prior) for prior in result):
            result.append(label)
    return result


# Individual word tokens that denote a region (from the alias phrases and their
# canonical names). Used to keep a region mention from being mistaken for a
# variable path segment during variable refinement.
_REGION_ALIAS_TOKENS: frozenset[str] = frozenset(
    token
    for phrases, canonical in REGION_ALIASES
    for source in (*phrases, canonical)
    for token in re.findall(r"[a-z0-9]+", source.lower())
)


# Canonical scenario labels (e.g. "Current Policies") rarely exist verbatim in
# the dataset, which uses model-specific codes like ``PR_CurPol_CP``. These
# patterns map a canonical family to the dataset codes that belong to it so a
# request for "current policies" matches every current-policies scenario.
SCENARIO_FAMILY_PATTERNS: dict[str, tuple[str, ...]] = {
    "Current Policies": ("curpol", "current polic"),
    "Baseline": ("baseline",),
    "Net Zero": ("nze", "net zero", "net-zero"),
    "NDC": ("ndc",),
}


# Family labels that the current question names as one exact scenario code
# ("scenario Baseline"). For these, ``scenario_in_family`` is False, so every
# filter and expansion matches the code itself and never ``PR_Baseline``.
_EXACT_SCENARIO_LABELS: ContextVar[frozenset] = ContextVar("exact_scenario_labels", default=frozenset())
# Set while a user turn is routed: the decision is taken from the user's own
# words once, and system rewrites of the question (which can spell a carried
# family as "scenario Baseline") must not take it again.
_EXACT_SCENARIO_DECIDED: ContextVar[bool] = ContextVar("exact_scenario_decided", default=False)


def exact_family_labels(question: str, scenarios: Iterable[str]) -> frozenset:
    available = {str(s).strip() for s in scenarios or [] if str(s).strip()}
    return frozenset(
        label for label in SCENARIO_FAMILY_PATTERNS
        if label in available and exact_scenario_request(question, label, available)
    )


@contextmanager
def exact_scenario_scope(question: str, scenarios: Iterable[str], *, user_turn: bool = False):
    """Apply exact-code scenario matching for one question.

    ``user_turn`` marks the user's own wording; inside such a scope a nested
    call (with a rewritten question) keeps the turn's decision unchanged.
    """
    if _EXACT_SCENARIO_DECIDED.get() and not user_turn:
        yield _EXACT_SCENARIO_LABELS.get()
        return
    labels = exact_family_labels(question, scenarios)
    token = _EXACT_SCENARIO_LABELS.set(labels)
    decided = _EXACT_SCENARIO_DECIDED.set(True) if user_turn else None
    try:
        yield labels
    finally:
        _EXACT_SCENARIO_LABELS.reset(token)
        if decided is not None:
            _EXACT_SCENARIO_DECIDED.reset(decided)


def exact_scenario_labels() -> frozenset:
    return _EXACT_SCENARIO_LABELS.get()


def scenario_in_family(record_scenario: str, requested: str) -> bool:
    """True when a dataset scenario code belongs to the requested canonical family."""
    if str(requested or "").strip() in _EXACT_SCENARIO_LABELS.get():
        return False
    rs = str(record_scenario or "").strip().lower()
    requested_key = _normalized_catalog_key(requested)
    family = next(
        (
            label for label in SCENARIO_FAMILY_PATTERNS
            if _normalized_catalog_key(label) == requested_key
        ),
        None,
    )
    patterns = SCENARIO_FAMILY_PATTERNS.get(family or "")
    if not patterns:
        return False
    return any(p in rs for p in patterns)


def scenario_family_members(requested: str, available_scenarios: Iterable[str]) -> list[str]:
    """Return the dataset scenario codes that belong to the requested family."""
    return sorted(s for s in (available_scenarios or []) if scenario_in_family(s, requested))


_FAMILY_SCOPE_WORDS = r"(?:scenarios|pathways|variants|family|families|runs|cases)"


def scenario_family_phrasing(query: str, family: str) -> bool:
    """Whether the wording asks for a scenario family, not one scenario code.

    "all baseline scenarios", "every baseline variant", "baseline scenarios"
    and the alias phrases ("business as usual", "current policies") are family
    requests. "scenario Baseline" or "the Baseline scenario" is not.
    """
    q = without_study_references(str(query or ""))
    phrases = next((p for p, canonical in SCENARIO_ALIASES if canonical == family), ())
    words = sorted({family.casefold(), *(p.casefold() for p in phrases)}, key=len, reverse=True)
    word = "(?:" + "|".join(re.escape(w).replace(r"\ ", r"[\s\-]+") for w in words) + ")"
    if re.search(r"\b(?:all|any|every|each)\s+(?:the\s+|of\s+the\s+)?" + word + r"\b", q, re.I):
        return True
    if re.search(r"\b" + word + r"[\s\-]+" + _FAMILY_SCOPE_WORDS + r"\b", q, re.I):
        return True
    # A multi-word alias ("business as usual") names the concept, not a code.
    return any(" " in phrase and _contains_phrase(q, phrase) for phrase in phrases)


def exact_scenario_request(query: str, requested: str, available_scenarios: Iterable[str]) -> bool:
    """True when ``requested`` must match one scenario code exactly.

    That is the case when the code exists in the catalogue and the user typed
    it verbatim (case-sensitive, as a whole code: ``Baseline`` is not inside
    ``PR_Baseline``) without family wording. A requested value that is not a
    family label is always exact. "under baseline" keeps the family; "scenario
    Baseline" means the code ``Baseline``.
    """
    requested = str(requested or "").strip()
    if not requested:
        return False
    if requested not in SCENARIO_FAMILY_PATTERNS:
        return True
    if requested not in {str(s).strip() for s in available_scenarios or []}:
        return False
    typed = re.search(r"(?<![A-Za-z0-9_\-|])" + re.escape(requested) + r"(?![A-Za-z0-9_\-|])", str(query or ""))
    return bool(typed) and not scenario_family_phrasing(query, requested)


def scenario_scope_tokens_in_query(query: str) -> set[str]:
    """Tokens of any scenario alias phrase present in the query.

    A scenario is scope, not a variable. When the user writes "under net zero"
    or "current policies", those words must not be counted as evidence for a
    variable — but the resolved scenario *code* (e.g. ``NZE_Bench_H``) shares no
    tokens with the phrase the user typed, so ignoring the code is not enough.
    This returns the literal phrase tokens so the caller can exclude them.

    Single-word aliases are only returned when they cannot also be a variable
    descriptor (``policy`` and ``baseline`` appear in real variable names such
    as ``Policy Cost``), keeping the exclusion data-driven and safe. Multi-word
    phrases and distinctive scenario codes are always safe to exclude.
    """
    safe_single_word = {"curpol", "bau", "nze", "ndc"}
    query = without_study_references(query)
    tokens: set[str] = set()
    for phrases, _canonical in SCENARIO_ALIASES:
        for phrase in phrases:
            phrase_tokens = re.findall(r"[a-z0-9]+", phrase.lower())
            multiword = len(phrase_tokens) > 1
            if not multiword and phrase.lower() not in safe_single_word:
                continue
            if _contains_phrase(query, phrase):
                tokens.update(phrase_tokens)
    return tokens


def _normalized_catalog_key(value: object) -> str:
    """Normalize case and separators without erasing token boundaries."""
    return " ".join(re.findall(r"[a-z0-9]+", str(value or "").casefold()))


def _contains_phrase(query: str, phrase: str) -> bool:
    # Treat whitespace, hyphens and slashes as equivalent separators so aliases
    # generalize across natural typography (e.g. "solar PV" / "solar-PV").
    tokens = [re.escape(token) for token in re.findall(r"[\w]+", phrase)]
    if not tokens:
        return False
    pattern = r"\b" + r"[\s\-_/]+".join(tokens) + r"\b"
    return bool(re.search(pattern, query, flags=re.IGNORECASE))


def explicit_scenarios_from_query(query: str, available_scenarios: Iterable[str]) -> list[str]:
    """Return dataset scenario names that appear verbatim in the query, longest
    first. Word-boundary matching means a family label like ``Baseline`` will not
    match inside a distinct code such as ``PR_Baseline`` (the underscore keeps
    them separate), so a typed scenario (``BAU``, ``PR_NDC_CP``) is trusted over
    an extractor result that collapsed it to a generic family. Used to override
    a mangled scenario before filtering.
    """
    q = str(query or "")
    found: list[str] = []
    found_keys: set[str] = set()
    canonical_families = set(SCENARIO_FAMILY_PATTERNS)
    scenarios = {str(s).strip() for s in (available_scenarios or []) if str(s).strip()}
    for scenario in sorted(
        scenarios,
        key=lambda value: (
            0 if value in canonical_families else 1,
            -len(value),
            value.casefold(),
            value,
        ),
    ):
        tokens = [re.escape(token) for token in re.findall(r"[A-Za-z0-9]+", scenario)]
        if not tokens:
            continue
        # Separators inside a complete scenario code are interchangeable, while
        # the outer boundary still treats an underscore/hyphen as part of a
        # larger code. Thus ``PR-Baseline`` can match ``PR_Baseline`` without a
        # shorter catalogue value ``Baseline`` stealing that mention.
        pattern = (
            r"(?<![A-Za-z0-9_-])"
            + r"[\s_\-/]+".join(tokens)
            + r"(?![A-Za-z0-9_-])"
        )
        if re.search(pattern, q, flags=re.IGNORECASE):
            normalized = _normalized_catalog_key(scenario)
            if normalized in found_keys:
                continue
            # Skip a scenario already covered by a longer match containing it.
            if any(
                normalized in _normalized_catalog_key(longer)
                and normalized != _normalized_catalog_key(longer)
                for longer in found
            ):
                continue
            found.append(scenario)
            found_keys.add(normalized)
    return found


_VARIABLE_QUERY_FILLER = {
    "a", "an", "and", "as", "at", "between", "but", "by", "can", "chart",
    "compare", "comparison", "data", "display", "do", "for", "from", "give",
    "graph", "in", "into", "is", "me", "of", "on", "or", "please", "plot",
    "provide", "retrieve", "series", "show", "the", "time", "to", "trend",
    "under", "value", "values", "versus", "visualise", "visualize", "what",
    "which", "with", "year", "years", "how", "much", "scenario", "scenarios", "pathway",
    "pathways", "global", "globally", "worldwide",
    # Measurement-operation words describe what the user wants done or
    # measured; they are weak evidence for a taxonomy leaf by themselves.
    "amount", "consume", "consumed", "consumption", "demand", "generate",
    "generated", "generation", "level", "output", "produce", "produced",
    "production", "supply", "total",
    # Chart-type and drawing verbs describe the *output*, never a taxonomy leaf.
    "bar", "line", "pie", "scatter", "histogram", "figure", "diagram",
    "draw", "make", "create", "visualisation", "visualization",
    # Comparison/availability grammar is scope, not taxonomy evidence.
    "together", "does", "report", "reports", "reported", "reporting", "model",
    # Time-window prepositions accompany a year, not a variable name. (These
    # carry no variable evidence; the year itself is parsed separately.)
    "after", "before", "until", "around", "during", "since", "over", "till", "get", "find", "against", "instead", "about", "case", "switch", "this", "that", "result", "results",
    "recorded", "record", "figure", "figures", "set", "keep", "use", "now",
    "i", "you", "want", "could", "would",
    # Analytical and question grammar ("will it grow", "is coal phased out",
    # "which scenario has the lowest ...") asks for an operation on the
    # values, not for a variable. Words that are real catalogue tokens
    # (average, mean, increase, max, min) are deliberately not listed.
    "will", "grow", "grows", "growing", "rise", "rises", "rising", "increases",
    "increasing", "decrease", "decreases", "decreasing", "decline", "declines",
    "declining", "fall", "falls", "falling", "drop", "drops", "phase", "phased",
    "phasing", "out", "phaseout", "highest", "lowest", "maximum", "minimum",
    "peak", "peaks", "most", "least", "largest", "smallest", "biggest",
    "change", "changes", "s", "has", "have", "are", "be", "there", "it", "its",
    "happen", "happens",
}
# Explanation grammar ("why is CO2 so high", "what role does solar play")
# matched leaves such as "High value chemicals".
_EXPLANATION_WORDS = frozenset({
    "why", "so", "too", "very", "high", "low", "higher", "lower", "role", "play", "plays",
})
_VARIABLE_QUERY_FILLER |= _EXPLANATION_WORDS

# A spelling-similarity hit is useful recovery evidence, but it must not outrank
# a literal catalogue-token match merely because the similar token happens to
# be rarer.  Keep the factor domain-independent and apply it uniformly.
_FUZZY_VARIABLE_EVIDENCE_FACTOR = 0.65


def rank_catalogue_variable_matches(
    query: str,
    available_variables: Iterable[str],
    *,
    ignored_values: Iterable[object] = (),
) -> list[dict]:
    """Rank runtime variables using token coverage and catalogue distinctiveness.

    The evidence is deliberately derived from the supplied catalogue. A single
    common token cannot become an automatic match, while an exact variable
    phrase, a well-supported multi-token phrase, or an unambiguous typo can.
    """
    variables = sorted({str(value).strip() for value in available_variables if str(value).strip()})
    if not variables:
        return []

    query_tokens = [
        token for token in re.findall(r"[a-z0-9]+", str(query or "").casefold())
        if token not in _VARIABLE_QUERY_FILLER and not token.isdigit()
    ]
    ignored_tokens = {
        token
        for value in ignored_values
        for token in re.findall(r"[a-z0-9]+", str(value or "").casefold())
    }

    def belongs_to_ignored_scope(token: str) -> bool:
        if token in ignored_tokens:
            return True
        # Scope values may themselves be misspelled (for example a region).
        # Remove only a very close, sufficiently long spelling variant so it
        # cannot distort variable confidence.
        return any(
            min(len(token), len(ignored)) >= 4
            and SequenceMatcher(None, token, ignored).ratio() >= 0.9
            for ignored in ignored_tokens
        )

    query_tokens = [token for token in query_tokens if not belongs_to_ignored_scope(token)]
    if not query_tokens:
        return []

    variable_tokens = {
        variable: set(re.findall(r"[a-z0-9]+", variable.casefold()))
        for variable in variables
    }
    document_frequency = Counter(
        token for tokens in variable_tokens.values() for token in tokens
    )
    catalogue_size = len(variables)

    def weight(token: str) -> float:
        return 1.0 + math.log((catalogue_size + 1) / (document_frequency.get(token, 0) + 1))

    query_weight = sum(weight(token) for token in set(query_tokens)) or 1.0
    normalized_query = _normalized_catalog_key(query)
    padded_query = f" {normalized_query} "
    # Similarity of each query token to each catalogue token, computed once:
    # catalogue tokens repeat across thousands of variables.
    pair_ratio: dict[tuple[str, str], float] = {}

    def token_ratio(token: str, candidate_token: str) -> float:
        key = (token, candidate_token)
        ratio = pair_ratio.get(key)
        if ratio is None:
            ratio = SequenceMatcher(None, token, candidate_token).ratio()
            pair_ratio[key] = ratio
        return ratio
    explicit_structured = "|" in str(query or "")
    ranked: list[dict] = []

    for variable in variables:
        candidate_tokens = variable_tokens[variable]
        if not candidate_tokens:
            continue
        exact_terms = {token for token in query_tokens if token in candidate_tokens}
        fuzzy_terms: dict[str, tuple[str, float]] = {}
        for token in set(query_tokens) - exact_terms:
            best_candidate = ""
            best_ratio = 0.0
            for candidate_token in candidate_tokens:
                ratio = token_ratio(token, candidate_token)
                if ratio > best_ratio:
                    best_candidate, best_ratio = candidate_token, ratio
            if best_ratio >= 0.88:
                fuzzy_terms[token] = (best_candidate, best_ratio)

        matched_query_terms = exact_terms | set(fuzzy_terms)
        matched_candidate_terms = exact_terms | {
            candidate for candidate, _ in fuzzy_terms.values()
        }
        # For a fuzzy token (commonly a typo or singular/plural variation), use
        # the catalogue token's document frequency. An unseen query spelling
        # must not receive an artificial rarity boost.
        #
        # The contribution is also capped at what an exact match of the query
        # token itself would be worth. Without the cap a rare catalogue token
        # scored against a common query token (the singular "emission" against
        # the very common "emissions") yields more evidence than a perfect match
        # would, pushing `query_coverage` above 1.0 and floating obscure
        # variables such as `Emission Factor|CO2|Tailpipe|2W` to the top.
        matched_weight = sum(weight(token) for token in exact_terms) + sum(
            min(weight(candidate), weight(query_token))
            * ratio
            * _FUZZY_VARIABLE_EVIDENCE_FACTOR
            for query_token, (candidate, ratio) in fuzzy_terms.items()
        )
        query_coverage = matched_weight / query_weight
        candidate_coverage = len(matched_candidate_terms) / len(candidate_tokens)
        candidate_key = _normalized_catalog_key(variable)
        # Both keys are single-space-joined tokens, so a padded substring test
        # is the whole-phrase match without compiling a regex per variable.
        exact_phrase = bool(candidate_key and f" {candidate_key} " in padded_query)
        structured_exact = bool(explicit_structured and exact_phrase)
        score = (
            matched_weight
            + (4.0 * query_coverage)
            + (2.0 * candidate_coverage)
            + (8.0 if structured_exact else 0.0)
            + (3.0 if exact_phrase else 0.0)
        )
        ranked.append({
            "variable": variable,
            "score": score,
            "query_coverage": query_coverage,
            "candidate_coverage": candidate_coverage,
            "matched_terms": sorted(matched_query_terms),
            "unmatched_terms": sorted(set(query_tokens) - matched_query_terms),
            "exact_terms": sorted(exact_terms),
            "fuzzy_terms": {
                token: {"candidate": candidate, "ratio": ratio}
                for token, (candidate, ratio) in fuzzy_terms.items()
            },
            "exact_phrase": exact_phrase,
            "structured_exact": structured_exact,
            # How many segments of this variable the query never mentioned. A
            # deep, specialised variable can score well on the few tokens it does
            # share while most of its taxonomy went unasked for.
            "unmentioned_segments": len(candidate_tokens) - len(matched_candidate_terms),
        })

    ranked.sort(
        key=lambda item: (
            -item["score"],
            -item["query_coverage"],
            -item["candidate_coverage"],
            len(item["variable"]),
            item["variable"],
        )
    )
    for index, item in enumerate(ranked):
        runner_up = ranked[index + 1]["score"] if index + 1 < len(ranked) else 0.0
        margin = item["score"] - runner_up
        matched_count = len(item["matched_terms"])
        only_fuzzy_typo = bool(
            len(query_tokens) == 1
            and not item["exact_terms"]
            and len(item["fuzzy_terms"]) == 1
            and item["candidate_coverage"] >= 0.5
            and next(iter(item["fuzzy_terms"].values()))["ratio"] >= 0.92
            and margin >= 0.75
        )
        full_phrase = bool(
            item["exact_phrase"]
            and item["query_coverage"] >= 0.9
            and not item["unmatched_terms"]
        )
        # Auto-accepting a deep variable from a handful of tokens is how
        # "emissions intensity of electricity" landed on the IDA decomposition
        # `IDA|Emissions|CO2|Energy|Supply|Electricity|CO2 intensity`: three
        # matched tokens against four segments the user never asked for. A
        # confident answer needs most of the taxonomy to have been named; when it
        # was not, clarifying is the honest outcome.
        shallow_enough = item["unmentioned_segments"] <= 2
        strong_composition = bool(
            matched_count >= 2
            and shallow_enough
            and item["query_coverage"] >= 0.62
            and item["candidate_coverage"] >= 0.4
            and margin >= 1.0
        )
        # Mutual complete match: the query names every token of this variable and
        # this variable accounts for every variable-token in the query (no
        # missing, no extra segment), and it is strictly the best candidate.
        # This resolves a base variable like `Price|Carbon` for "carbon price"
        # against more specific siblings (`Price|Carbon|EUETS`, ...) whose extra
        # segments the query never mentioned, instead of forcing a clarification.
        complete_match = bool(
            matched_count >= 2
            and not item["unmatched_terms"]
            and item["query_coverage"] >= 0.9
            and item["candidate_coverage"] >= 0.999
            and margin > 0
        )
        item["margin"] = margin
        item["auto_accept"] = bool(
            item["structured_exact"] or full_phrase or only_fuzzy_typo
            or strong_composition or complete_match
        )
    return ranked


# Energy-base aliases ("final/primary/secondary energy") must not steal queries
# that ask for a specific carrier or sector under that energy family — those
# should resolve to the more specific variable instead.
_ENERGY_BASE_CANDIDATES = {"Final Energy", "Primary Energy", "Secondary Energy"}
_ENERGY_SPECIFIC_TOKENS = (
    "electricity", "solar", "wind", "hydro", "nuclear", "gas", "oil", "coal",
    "biomass", "bioenergy", "hydrogen", "heat", "geothermal",
    "industry", "industrial", "transport", "transportation", "buildings",
    "residential", "commercial",
)


def _energy_base_blocked(query: str, candidate: str) -> bool:
    """True when an energy-base candidate should yield to a more specific carrier."""
    if candidate not in _ENERGY_BASE_CANDIDATES:
        return False
    ql = query.lower()
    return any(re.search(r"\b" + tok + r"\b", ql) for tok in _ENERGY_SPECIFIC_TOKENS)


@lru_cache(maxsize=65536)
def _token_supports(query_token: str, segment_token: str) -> bool:
    """Whether a query token evidences a variable-path segment token, tolerating
    a common word-form variant so a user word like "transport" still matches the
    catalogue segment "Transportation". Deliberately conservative: only long
    tokens qualify via prefix/spelling similarity, so short unrelated words never
    collide."""
    if query_token == segment_token:
        return True
    if (
        len(query_token) >= 5
        and len(segment_token) >= 5
        and (segment_token.startswith(query_token) or query_token.startswith(segment_token))
    ):
        return True
    return bool(
        min(len(query_token), len(segment_token)) >= 6
        and SequenceMatcher(None, query_token, segment_token).ratio() >= 0.85
    )


# Words that name an operation on a series, never a part of the series itself:
# "absolute change" must not select "...|Land Use and Land-Use Change".
CALCULATION_WORDS = frozenset({
    "change", "changes", "changed", "absolute", "percentage", "percent", "difference",
    "differences", "calculate", "calculated", "calculation", "compute", "computed",
    "reduction", "reductions", "increase", "decrease", "growth",
})


def exact_catalogue_variables_in_query(query: str, available_variables: Iterable[str], *,
                                       structured_only: bool = False) -> list[str]:
    """Catalogue variables typed verbatim (case-sensitive), longest first.

    A path counts only as a whole: ``Emissions|CO2`` does not match inside
    ``Emissions|CO2|Energy``, and a shorter path inside a longer typed path is
    dropped, so the longest exact path the user wrote is the one named.
    ``structured_only`` keeps pipe-delimited paths only: a one-word catalogue
    name such as ``GDP`` is also an ordinary word ("GDP at market exchange rates").
    """
    q = str(query or "")
    found: list[tuple[int, int, str]] = []
    pool = {str(v) for v in available_variables or [] if str(v).strip()}
    if structured_only:
        pool = {v for v in pool if "|" in v}
    for variable in sorted(pool, key=len, reverse=True):
        if variable not in q:
            continue
        pattern = r"(?<![\w|])" + re.escape(variable) + r"(?![\w]|\|\w)"
        for match in re.finditer(pattern, q):
            span = (match.start(), match.end())
            if not any(start <= span[0] and span[1] <= end for start, end, _ in found):
                found.append((span[0], span[1], variable))
    return list(dict.fromkeys(variable for _, _, variable in sorted(found, key=lambda item: -len(item[2]))))


_SCOPE_FIELD_WORDS = frozenset({
    "workspace", "study", "model", "models", "scenario", "scenarios", "region", "regions",
    "variable", "variables", "unit", "units", "source", "only", "just", "and", "of", "the",
    "in", "for", "from", "to", "with", "what", "is", "are", "show", "give", "me", "value", "values",
})


def _explicit_refinement(query: str, chosen: str, available: set[str]) -> str:
    rest = query.replace(chosen, " ")
    tokens = (set(re.findall(r"[a-z0-9]+", rest.lower())) - _SCOPE_FIELD_WORDS - CALCULATION_WORDS
              - _REGION_ALIAS_TOKENS - _EXPLANATION_WORDS)
    base = set(re.findall(r"[a-z0-9]+", chosen.lower()))
    supported = []
    for value in available:
        if not value.startswith(chosen + "|"):
            continue
        extra = set(re.findall(r"[a-z0-9]+", value.lower())) - base - {"and", "of", "the", "in", "for"}
        if extra and all(any(_token_supports(qt, token) for qt in tokens) for token in extra):
            supported.append((len(extra), value))
    if not supported:
        return chosen
    best = max(size for size, _ in supported)
    top = [value for size, value in supported if size == best]
    return top[0] if len(top) == 1 else chosen


_REQUEST_INSTRUCTIONS = re.compile(
    r"\b(?:state|give|show|include|with|in)\s+(?:the\s+)?(?:source|recorded|reported)\s+units?\b"
    r"|\b(?:source|recorded)\s+units?\b"
    r"|\bidentify\s+(?:the\s+)?(?:study|source|workspace)\b"
    r"|\bkeep(?:ing)?\s+(?:the\s+)?(?:models?|scenarios?|regions?)\s+separate(?:d|ly)?\b",
    re.IGNORECASE,
)


# --- Scientifically specific quantities ----------------------------------------
# Some wordings name a quantity that is distinct from its broader parent, or
# that the catalogue reports as several distinct quantities. The alias words
# themselves carry the meaning here ("storage", "land-use change"), so they are
# never dropped in favour of the parent, and a general wording that does not
# settle the quantity is asked about rather than resolved to one of them.

_OTHER_GASES = re.compile(r"\b(?:ch4|methane|n2o|nitrous|kyoto|ghg|greenhouse)\b", re.IGNORECASE)
_CAPTURE_OTHER_ROUTES = re.compile(r"\b(?:beccs|biomass|bioenergy|direct\s+air|dac|daccs)\b", re.IGNORECASE)
_INVESTMENT = re.compile(r"\binvest\w*\b", re.IGNORECASE)
_GEOLOGICAL_STORAGE = re.compile(r"\bgeological(?:ly)?\s+(?:storage|stored)\b", re.IGNORECASE)
_CO2_STORAGE = re.compile(
    r"\b(?:co2|carbon(?:\s+dioxide)?)\s+(?:(?:is|was|being|that\s+is|that\s+was)\s+)?"
    r"(?:storage|stored|sequestration|sequestered)\b"
    r"|\b(?:stored|sequestered)\s+(?:co2|carbon(?:\s+dioxide)?)\b"
    r"|\b(?:storage|sequestration)\s+of\s+(?:co2|carbon(?:\s+dioxide)?)\b",
    re.IGNORECASE,
)
_CCS_GENERAL = re.compile(
    r"\bcarbon\s+capture\s*(?:and|&|\+|,)?\s*storage\b|\bcapture\s+and\s+storage\b"
    r"|\bccs\s+deployment\b|\bdeployment\s+of\s+ccs\b",
    re.IGNORECASE,
)
# "land use change" as a noun; in "emissions from land use change from 2030
# to 2050" the word "change" is the verb of the question.
_LAND_USE_CHANGE = re.compile(
    r"\bland[\s-]+use[\s-]+change\b(?!\s+(?:from|between|over|since|by)\s+(?:the\s+)?(?:year\s+)?(?:19|20|21)\d\d)"
    r"|\blulucf\b", re.IGNORECASE)
_POWER_SECTOR_EMISSIONS = re.compile(
    r"\b(?:emissions?|co2|carbon\s+dioxide)\b[^.?!]{0,40}?\b(?:from|of|in|by)\s+(?:the\s+)?"
    r"(?:power|electricity)\s+(?:generation|sector|production|plants?|supply)\b"
    r"|\b(?:power|electricity)[\s-]+(?:generation|sector|production)\s+"
    r"(?:co2\s+|carbon\s+(?:dioxide\s+)?)?emissions?\b",
    re.IGNORECASE,
)

# A wording right after these words is set aside, not asked for.
_SET_ASIDE_BEFORE = re.compile(
    r"\b(?:not(?:\s+(?:just|only|including|the))?|rather\s+than|instead\s+of|other\s+than|excluding|except"
    r"(?:\s+for)?|without|apart\s+from)\s+(?:the\s+|any\s+)?$", re.IGNORECASE)
_SET_ASIDE_PHRASE = re.compile(
    r"\b(?:not\s+(?:just|only)|rather\s+than|instead\s+of)\s+[^,.;:?!]{1,60}", re.IGNORECASE)
STORAGE_VARIABLES = ("Carbon Capture|Geological Storage", "Carbon Sequestration|CCS")
CCS_VARIABLES = ("Carbon Capture", "Carbon Capture|Geological Storage", "Carbon Sequestration|CCS")
LAND_USE_CHANGE_VARIABLES = ("Emissions|CO2|AFOLU|Land|Land Use and Land-Use Change", "Emissions|CO2|LULUCF")
POWER_SECTOR_CO2 = "Emissions|CO2|Energy|Supply|Electricity"

# Short descriptions shown when a general wording is asked about.
SPECIFIC_VARIABLE_NOTES = {
    "Carbon Capture": "total CO2 captured, including CO2 that is used rather than stored",
    "Carbon Capture|Geological Storage": "CO2 placed in geological storage",
    "Carbon Sequestration|CCS": "CO2 captured and stored through CCS",
    "Emissions|CO2|AFOLU|Land|Land Use and Land-Use Change": "CO2 from land use and land-use change",
    "Emissions|CO2|LULUCF": "CO2 from land use, land-use change and forestry",
}


@dataclass(frozen=True)
class SpecificVariable:
    """A wording that names a specific quantity.

    ``choices`` are the catalogue variables it allows, in order. One choice is
    resolved directly; several are asked about; none means the requested
    quantity is not reported, and nothing broader is substituted.
    """
    wording: str
    choices: tuple[str, ...]


def specific_variable_request(query: str, available_variables: Iterable[str]) -> SpecificVariable | None:
    """The specific quantity a wording names, or None when it names none."""
    q = str(query or "")
    available = {str(v) for v in available_variables or []}

    def present(names) -> tuple[str, ...]:
        return tuple(name for name in names if name in available)

    def named(pattern) -> str | None:
        """The first wording the user asks for, not one set aside ("not just
        land-use change", "rather than geological storage")."""
        for match in pattern.finditer(q):
            if not _SET_ASIDE_BEFORE.search(q[:match.start()]):
                return match.group(0)
        return None

    power = named(_POWER_SECTOR_EMISSIONS)
    if power and not _OTHER_GASES.search(q):
        # CO2 from power generation is an emissions quantity: never the
        # electricity generated (Secondary Energy|Electricity, EJ/yr).
        return SpecificVariable(power, present((POWER_SECTOR_CO2,)))
    land_use_change = named(_LAND_USE_CHANGE)
    if land_use_change and not _OTHER_GASES.search(q):
        return SpecificVariable(land_use_change, present(LAND_USE_CHANGE_VARIABLES))
    if _INVESTMENT.search(q):
        return None  # "CO2 transport and storage" investment is a cost variable
    geological = named(_GEOLOGICAL_STORAGE)
    if geological:
        # Refined by the remaining words ("from biomass" -> ...|Biomass).
        return SpecificVariable(geological, present(STORAGE_VARIABLES[:1]))
    storage = named(_CO2_STORAGE)
    if storage:
        return SpecificVariable(storage, present(STORAGE_VARIABLES))
    if _CAPTURE_OTHER_ROUTES.search(q):
        return None  # BECCS and direct air capture keep their own aliases
    general = named(_CCS_GENERAL)
    if general:
        return SpecificVariable(general, present(CCS_VARIABLES))
    return None


def preferred_variable_from_query(query: str, available_variables: Iterable[str]) -> str | None:
    q = str(query or "")
    available = set(available_variables or [])
    # A catalogue variable typed verbatim is the user's choice. It is narrowed
    # only to a descendant whose every extra segment the user's other words
    # name ("only electricity" after Final Energy|Industry); calculation, scope
    # and place words never count, so "absolute change" keeps Emissions|CO2.
    verbatim = exact_catalogue_variables_in_query(q, available, structured_only=True)
    if verbatim:
        return _explicit_refinement(q, verbatim[0], available)
    # Words the user sets aside ("not just land-use change", "rather than
    # storage") name no part of the requested variable.
    q = _SET_ASIDE_PHRASE.sub(" ", q)
    # A specific quantity ("geological storage", "land-use change", "CO2 from
    # power generation") keeps its qualifier: one allowed variable is used,
    # otherwise nothing is chosen here (the caller asks or says it is missing).
    specific = specific_variable_request(q, available)
    if specific is not None:
        if len(specific.choices) == 1:
            return _explicit_refinement(q.replace(specific.wording, " "), specific.choices[0], available)
        return None
    if re.search(r"\bper\s+capita\b", q, re.IGNORECASE):
        # A normalization qualifier cannot be satisfied by a total series.
        # Restrict aliases/refinement to catalogue variables carrying it.
        available = {v for v in available if re.search(r"\bper\s+capita\b", v, re.IGNORECASE)}
    renewable_variables = renewable_capacity_variables_from_query(q, available)
    if renewable_variables:
        return renewable_variables[0]
    # Instructions about the answer ("state the source unit", "identify the
    # study", "keep the models separate") are not words of a variable path.
    q_evidence = _REQUEST_INSTRUCTIONS.sub(" ", q)
    structural_words = {
        "a", "an", "and", "as", "at", "between", "but", "by", "for", "from",
        "in", "into", "of", "on", "or", "the", "to", "under", "with",
        "show", "display", "plot", "give", "me", "data", "value", "values", "year", "years",
        "keep", "use", "set", "recorded",
    }
    query_tokens = {
        token for token in re.findall(r"[a-z0-9]+", q_evidence.lower())
        if token not in structural_words
    }
    # A region mention ("for the EU") must never be read as evidence for a
    # variable path segment that happens to share that word (e.g. the
    # "Intra-EU" leaf of a transport-aviation emissions variable). Region words
    # are scope, not variable qualifiers, so strip them from the tokens used to
    # justify narrowing to a more specific descendant.
    variable_tokens = query_tokens - _REGION_ALIAS_TOKENS - _EXPLANATION_WORDS - CALCULATION_WORDS

    def _refine(candidate: str, evidence: set | None = None) -> str:
        """Prefer a descendant only when its extra path segments are explicitly
        supported by user tokens. This is catalogue-driven, not technology-specific."""
        evidence = variable_tokens if evidence is None else evidence
        descendants = [value for value in available if value == candidate or value.startswith(candidate + "|")]
        if len(descendants) <= 1:
            return candidate
        base_tokens = set(re.findall(r"[a-z0-9]+", candidate.lower()))

        def _supported(segment_token: str) -> bool:
            return any(_token_supports(qt, segment_token) for qt in evidence)

        def score(value: str):
            value_tokens = set(re.findall(r"[a-z0-9]+", value.lower()))
            extra = value_tokens - base_tokens
            supported_extra = sum(1 for token in extra if _supported(token))
            total_overlap = sum(1 for token in value_tokens if _supported(token))
            return (supported_extra, total_overlap, -len(value_tokens), -len(value), value)

        best = max(descendants, key=score)
        return best if score(best)[0] > 0 else candidate

    for phrases, candidates in VARIABLE_ALIASES:
        matched_phrases = [phrase for phrase in phrases if _contains_phrase(q, phrase)]
        if matched_phrases:
            # Words that already identified the parent ("carbon" in "carbon
            # dioxide emissions") are not evidence for a descendant ("low carbon 50").
            consumed = {t for phrase in matched_phrases for t in re.findall(r"[a-z0-9]+", phrase.lower())}
            alias_evidence = variable_tokens - consumed
            if any(_energy_base_blocked(q, candidate) for candidate in candidates):
                # The base is too generic given a named carrier/sector. Prefer the
                # specific descendant the user's words support (e.g. "final energy
                # in transport" -> Final Energy|Transportation), but only when
                # *every* extra path segment is supported — otherwise the level the
                # user named does not exist as its own variable (e.g. only
                # Buildings|Residential / |Commercial exist), and a clarification
                # is more honest than silently picking one sub-scope.
                for candidate in candidates:
                    if candidate in available:
                        refined = _refine(candidate, alias_evidence)
                        if refined == candidate:
                            continue
                        base_seg = set(re.findall(r"[a-z0-9]+", candidate.lower()))
                        extra_seg = set(re.findall(r"[a-z0-9]+", refined.lower())) - base_seg
                        if all(
                            any(_token_supports(qt, token) for qt in alias_evidence)
                            for token in extra_seg
                        ):
                            return refined
                continue
            for candidate in candidates:
                if candidate in available:
                    return _refine(candidate, alias_evidence)
            # Fallback: accept a variable that starts with the canonical
            # candidate (e.g. "Population" -> "Population|Total"), but never
            # guess between sibling sub-scopes the user did not name. A
            # descendant is eligible only when its extra path segments are
            # supported by the user's own tokens, or when it is the single
            # descendant (so nothing is being silently narrowed).
            for candidate in candidates:
                prefix = candidate + "|"
                prefixed = sorted(v for v in available if v.startswith(prefix))
                if not prefixed:
                    continue
                base_tokens = set(re.findall(r"[a-z0-9]+", candidate.lower()))

                def _extra_supported(value: str) -> bool:
                    extra = set(re.findall(r"[a-z0-9]+", value.lower())) - base_tokens
                    return any(
                        _token_supports(qt, token) for token in extra
                        for qt in query_tokens - CALCULATION_WORDS - consumed
                    )

                supported = [v for v in prefixed if _extra_supported(v)]
                pool = supported or (prefixed if len(prefixed) == 1 else [])
                if pool:
                    return _refine(min(pool, key=lambda value: (value.count("|"), len(value), value)),
                                   alias_evidence)
    return None


_STUDY_REFERENCE = re.compile(
    r"\b(?:study|workspace)(?:_code)?\s*[:=]?\s*[\"'`]?[a-z0-9]+(?:[-_][a-z0-9]+)+[\"'`]?(?![\w-])"
    r"|(?<![\w-])[a-z0-9]+(?:[-_][a-z0-9]+)+\s+(?:study|workspace)\b",
    re.IGNORECASE,
)


def without_study_references(query: str) -> str:
    """Remove explicit study/workspace code references before scenario matching.

    "the net-zero study" and "study net-zero" name a workspace code, not the
    Net Zero scenario family. Only code-shaped tokens (with a hyphen or
    underscore) next to the words study/workspace are removed, so ordinary
    scenario wording ("under net zero", "net-zero scenarios") is unchanged.
    """
    return _STUDY_REFERENCE.sub(" ", str(query or ""))


def canonical_scenario_from_query(query: str, available_scenarios: Iterable[str] | None = None) -> str | None:
    q = without_study_references(query)
    available = set(available_scenarios or [])
    for phrases, canonical in SCENARIO_ALIASES:
        if any(_contains_phrase(q, phrase) for phrase in phrases):
            # Canonical families are filters over every compatible runtime
            # scenario, not a request to pick one arbitrary member.  Iterating
            # the ``available`` set previously made ``net zero`` resolve to a
            # different NZE code across processes.  Keep the stable family
            # label whenever at least one member exists; downstream filters
            # expand it with ``scenario_in_family``.
            if canonical in SCENARIO_FAMILY_PATTERNS and (
                not available
                or canonical in available
                or scenario_family_members(canonical, available)
            ):
                return canonical
            if canonical in available or not available:
                return canonical
            for scenario in available:
                low = scenario.lower()
                if canonical.lower() in low or any(phrase in low for phrase in phrases):
                    return scenario
            return canonical
    return None


def canonical_scenario_family_from_query(query: str, available_scenarios: Iterable[str] | None = None) -> str | None:
    """Return the canonical scenario *family* label a query names (e.g. "Net
    Zero", "Current Policies"), rather than one member code. Useful when both
    sides of a comparison should expand to their full family via
    :func:`scenario_family_members`. Only returns a family that has at least one
    member in the loaded data."""
    available = set(available_scenarios or [])
    query = without_study_references(query)
    for phrases, canonical in SCENARIO_ALIASES:
        if any(_contains_phrase(query, phrase) for phrase in phrases):
            if not available or canonical in available or scenario_family_members(canonical, available):
                return canonical
    return None


def canonical_region_from_query(query: str, available_regions: Iterable[str] | None = None) -> str | None:
    q = str(query or "")
    available = set(available_regions or [])
    for phrases, canonical in REGION_ALIASES:
        if any(_contains_phrase(q, phrase) for phrase in phrases):
            if canonical in available or not available:
                return canonical
            equivalent = region_family_members(canonical, available)
            if equivalent:
                return equivalent[0]
            return canonical
    return None
