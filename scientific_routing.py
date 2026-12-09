"""Bounded, source-linked conceptual questions and read-only coverage explanations.

No network/LLM calls. Never interpret a missing observation as zero or infer
why a particular source did not report it. Data queries remain on existing routes.
"""
import re


_ECON = r'(?:GDP\|)?(?:MER|PPP|market exchange rates?|purchasing power parit(?:y|ies))'
_CAP = r'(?:(?:installed|electric(?:ity|al)|generating|power|generation)\s+)*(?:capacity)'
_GEN = r'(?:(?:electric(?:ity|al)|power)\s+)?generation'
_PRIMARY = r'primary energy(?: supply| consumption)?'
_FINAL = r'final energy(?: consumption| demand)?'
_PROJECTION = r'(?:(?:an?|the)\s+)?(?:(?:IAM|integrated assessment model|climate)\s+)?projections?'
_FORECAST = r'(?:(?:an?|the)\s+)?forecasts?'


def _pair(text, a, b):
    prefix = r'(?:(?:what (?:is|are) the (?:differences?|distinction) between|difference between|(?:(?:can|could|would) you )?explain the (?:difference|distinction) between|compare)\s+)?'
    join = r'\s+(?:and|vs\.?|versus)\s+'
    direct = prefix + '(?:' + a + join + b + '|' + b + join + a + ')'
    relative = r'how (?:is|are) (?:' + a + r' different from ' + b + '|' + b + r' different from ' + a + ')'
    return bool(re.fullmatch(direct, text, re.I) or re.fullmatch(relative, text, re.I))


def scientific_question_kind(query):
    """Recognize only complete concept-only turns, not mixed data requests."""
    text = re.sub(r'\s+', ' ', str(query or '').strip()).rstrip('?.! ').strip()
    text = re.sub(r'^(?:(?:now|please|and)\s+)+', '', text, flags=re.I)
    if re.fullmatch(r'why (?:is|are) (?:any |some |the |these |those )?(?:values?|data|observations?|numbers?) missing', text, re.I) or re.fullmatch(r'why (?:is|are) (?:there |some )?(?:missing values|gaps|blank cells)(?: in (?:this|the) (?:table|result|data))?', text, re.I):
        return 'missing'
    if re.fullmatch(r'what (?:does|do) (?:GDP\|)?MER (?:mean|stand for)|(?:define|explain|what is) (?:GDP\|)?MER', text, re.I):
        return 'mer'
    if re.fullmatch(r'what (?:does|do) (?:GDP\|)?PPP (?:mean|stand for)|(?:define|explain|what is) (?:GDP\|)?PPP', text, re.I):
        return 'ppp'
    if _pair(text, _ECON, _ECON):
        # Do not interpret a comparison of the same conversion basis as MER vs PPP.
        if re.search(r'\b(?:MER|market exchange rates?)\b', text, re.I) and re.search(r'\b(?:PPP|purchasing power parit(?:y|ies))\b', text, re.I):
            return 'mer_ppp'
    if _pair(text, _CAP, _GEN):
        return 'capacity_generation'
    if _pair(text, _PRIMARY, _FINAL) or re.fullmatch(r'primary\s+(?:vs\.?|versus|and)\s+final energy', text, re.I):
        return 'primary_final'
    if _pair(text, _PROJECTION, _FORECAST) or re.fullmatch(r'why (?:is|are) ' + _PROJECTION + r' not ' + _FORECAST, text, re.I):
        return 'projection_forecast'
    if re.fullmatch(r'why do (?:these|those|the|different) models disagree', text, re.I):
        return 'model_disagreement'
    return None


_ECON_SOURCE = '\n\nSource: [World Bank — International Comparison Program: Concepts and definitions](https://www.worldbank.org/en/brief/2021/04/30/icp2021-concepts-definitions).'
_IPCC_SOURCE = '\n\nSource: [IPCC — Glossary of terms](https://www.ipcc.ch/site/assets/uploads/2018/04/4.9a.html).'
_ANSWERS = {
    'mer': '### Market exchange rates (MER)\n\nMER means market exchange rates. GDP|MER expresses economic output in a common currency using exchange-rate conversion, rather than adjusting for differences in domestic price levels. A MER-based GDP series and a PPP-based GDP series are different reporting bases, not interchangeable units. Check the currency, reference price year and model documentation before comparing amounts.' + _ECON_SOURCE,
    'ppp': '### Purchasing power parity (PPP)\n\nPPP means purchasing power parity. It adjusts currency conversion for differences in price levels across economies, allowing comparisons of the volume of economic output. GDP|PPP is not GDP|MER. Check the price base and reporting conventions before using the values together.' + _ECON_SOURCE,
    'mer_ppp': '### GDP at MER versus PPP\n\nMER (market exchange rates) converts national-currency GDP using exchange rates. PPP (purchasing power parity) uses conversion factors that account for differences in domestic price levels. PPP is suited to comparing real economic output across economies; MER is relevant to currency-denominated international transactions. Neither basis is universally preferable. For IAM projections, keep the GDP basis, currency, price year, model and scenario consistent. Do not combine or convert GDP|MER and GDP|PPP without an appropriate documented conversion.' + _ECON_SOURCE,
    'projection_forecast': '### IAM projection versus forecast\n\nAn integrated assessment model (IAM) projection describes outcomes conditional on specified assumptions about policies, population, economic activity, technology and other model inputs. A forecast aims to estimate what is expected to occur, potentially with quantified uncertainty. A scenario projection does not, by itself, assign a probability that its assumptions will occur. It is useful for exploring plausible pathways and consequences of alternative assumptions, not as a guaranteed prediction. Compare assumptions, model structure and study design before interpreting a pathway.' + _IPCC_SOURCE,
    'capacity_generation': '### Installed capacity versus electricity generation\n\nInstalled electricity capacity is a power rating, commonly expressed in MW or GW. Electricity generation is energy produced over a period, commonly reported in MWh, TWh or EJ/yr. A 1 MW generator operating at that output for one hour produces 1 MWh. Actual annual generation depends on operating hours, availability and utilization. The IAMC paths Capacity|Electricity and Secondary Energy|Electricity refer to different quantities; check the technology path, unit and time basis. Do not directly compare their magnitudes.\n\nSource: [U.S. Energy Information Administration — capacity and generation](https://www.eia.gov/tools/FAQs/faq.php?id=101&t=3).',
    'primary_final': '### Primary energy versus final energy\n\nPrimary energy is energy in resources before transformation into delivered energy carriers, under the reporting convention used. Final energy is energy delivered to end-use sectors, such as electricity or fuels consumed by households, transport and industry. Transformation and distribution losses help explain why these quantities differ. Electricity production, final electricity use and primary energy inputs are not interchangeable. Accounting methods for non-combustible sources and treatment of non-energy use can differ; check the study and IAMC variable definitions.\n\nSource: [International Energy Agency — Glossary](https://www.iea.org/glossary).',
    'model_disagreement': '### Why model projections can differ\n\nModels can give different conditional outcomes because of their structure, technology representation, costs, input assumptions, regional aggregation, constraints and scenario implementation. A difference alone does not establish that one model is wrong. First check whether the results use the same study, variable definition, unit, region, reporting year and comparable scenarios. Then consult the model and study documentation; the numerical difference does not identify its cause by itself.' + _IPCC_SOURCE,
}


def _year_list(values):
    return sorted({int(v) for v in (values or []) if re.fullmatch(r'(?:19|2\d)\d{2}', str(v))})


def _scope_text(scope):
    parts = []
    for key in ('variable', 'workspace_code', 'region'):
        value = scope.get(key)
        if value:
            parts.append(f'{key}: `{value}`')
    if scope.get('regions'):
        parts.append('regions: ' + ', '.join(f'`{v}`' for v in scope['regions']))
    exact = _year_list(scope.get('requested_years'))
    if exact:
        parts.append('requested years: ' + ', '.join(map(str, exact)))
    elif scope.get('start_year') == scope.get('end_year') == -1:
        parts.append('latest available year')
    elif scope.get('start_year') is not None or scope.get('end_year') is not None:
        parts.append(f"year bounds: {scope.get('start_year', 'open')} to {scope.get('end_year', 'open')}")
    return '; '.join(parts)


def missing_value_answer(active=None, attempted=None):
    active, attempted = active or {}, attempted or {}
    sections = ['### Missing observations', 'A blank or dash means that a usable observation is not shown for that selection. It is not evidence of zero. Missing values may reflect reporting coverage, an absent model/scenario combination, different reporting years, or unavailable or invalid source values. The actual reason requires source or study documentation.']
    if active.get('variable') and active.get('workspace_code'):
        sections.append('Latest successful numeric scope: ' + _scope_text(active) + '.')
        requested = _year_list(active.get('requested_years'))
        if not requested and active.get('start_year') == active.get('end_year'):
            requested = _year_list([active.get('start_year')])
        observed = _year_list(active.get('observed_years'))
        if observed:
            sections.append('Recorded observed years: ' + ', '.join(map(str, observed)) + '.')
            missing = sorted(set(requested) - set(observed))
            if missing:
                sections.append('Requested years with no recorded observation in that result: ' + ', '.join(map(str, missing)) + '.')
            elif requested:
                sections.append('Every requested year occurs somewhere in the recorded result; individual model/scenario series may still have missing cells.')
        else:
            sections.append('The saved scope does not contain explicit observed-year coverage; I cannot identify a missing year from it alone.')
    else:
        sections.append('No suitable successful numeric scope is available for a specific diagnosis.')
    if attempted.get('variable'):
        sections.append('A separate attempted selection was recorded: ' + _scope_text(attempted) + '. It is not the latest successful numeric result; this alone does not establish why the attempt did not produce data.')
    sections.append('To diagnose a particular cell, identify its model, scenario, region, variable, study and year, then inspect the source record. No missing value is imputed or substituted by this explanation.')
    return '\n\n'.join(sections)


def concept_kind(subject):
    """Bounded explanation for the subject of "what does <subject> mean", or None."""
    subject = re.sub(r'\s+', ' ', str(subject or '')).strip()
    if not subject:
        return None
    if re.search(r'\b(?:missing|absent|blank|empty)\s+(?:observations?|values?|data|cells?|entr(?:y|ies)|points?)\b'
                 r'|\b(?:gaps?|blank\s+cells?)\b', subject, re.I):
        return 'missing'
    return scientific_question_kind(f'what does {subject} mean')


def scientific_answer(kind, active=None, attempted=None):
    if kind == 'missing':
        return missing_value_answer(active, attempted)
    return _ANSWERS.get(kind)
