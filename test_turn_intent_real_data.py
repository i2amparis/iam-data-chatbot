"""Turn intent against the real results cache: full conversation replays.

Each benchmark-shaped session is asked through the /query manager (LLM
disabled) and the answers are checked against the raw records. A check
against the local cache, not an upstream verification. Skipped without a
cache or with IAM_SKIP_REAL_DATA_TESTS=1; run by quality_gate.py --real-data.
"""
import os
import re
import unittest

from test_natural_scientific_real_data import RealCacheManager

CONCEPT = ('Leave the {excluded} data aside. What does a missing observation mean in the {variable} series '
           'for {region} in {year}? Explain the concept, not a value.')
SESSIONS = {
    # session: (turns before the concept, concept fields)
    'C03': (['Report Emissions|CO2 for China in 2035 under baseline scenarios, with source units.',
             'Now a separate question: wind capacity for Japan in 2040.',
             'Keep the wind capacity topic for Japan from my previous question but change the requested year to 2035.'],
            dict(excluded='Japan', variable='Emissions|CO2', region='China', year=2035), 'JPN'),
    'C08': (['Report Emissions|CO2 for India in 2035 under baseline scenarios, with source units.',
             'Now a separate question: nitrous oxide emissions for France in 2040.',
             'Keep the nitrous oxide emissions topic for France from my previous question but change the requested '
             'year to 2060.'],
            dict(excluded='France', variable='Emissions|CO2', region='India', year=2035), 'FRA'),
    'C12': (['Report GDP|MER for China in 2030 under baseline scenarios, with source units.',
             'Now a separate question: carbon dioxide emissions for Brazil in 2035.',
             'Keep the carbon dioxide emissions topic for Brazil from my previous question but change the requested '
             'year to 2080.'],
            dict(excluded='Brazil', variable='GDP|MER', region='China', year=2030), 'BRA'),
    'C20': (['Report Emissions|CO2 for EU in 2045 under baseline scenarios, with source units.',
             'Now a separate question: GDP at market exchange rates for Japan in 2050.',
             'For the same GDP|MER topic and year 2050, switch the region from Japan to Brazil.'],
            dict(excluded='Japan', variable='Emissions|CO2', region='EU', year=2045), 'JPN'),
    'C24': (['Report Emissions|CO2 for Japan in 2040 under baseline scenarios, with source units.',
             'Now a separate question: wind capacity for EU in 2045.',
             'Keep the wind capacity topic for EU from my previous question but change the requested year to 2055.'],
            dict(excluded='EU', variable='Emissions|CO2', region='Japan', year=2040), 'EU'),
}


@unittest.skipIf(os.getenv('IAM_SKIP_REAL_DATA_TESTS', '').strip() == '1', 'real data disabled')
class RealCacheTurnIntent(RealCacheManager):
    """Benchmark-shaped sessions, replayed whole and as fresh questions."""

    def assert_explanation(self, manager, answer, excluded_code):
        self.assertEqual(manager.last_route_decision['agent'], 'general_qa')
        self.assertIn('### Missing observations', answer)
        self.assertIn(f'`{excluded_code}`', answer.split('Left aside as requested:', 1)[1])
        self.assertNotIn('| Year | Value', answer)
        self.assertNotIn('Average across', answer)
        self.assertNotIn('Latest successful numeric scope', answer)

    def test_concept_turns_in_full_sessions_and_fresh(self):
        for session, (turns, fields, code) in SESSIONS.items():
            concept = CONCEPT.format(**fields)
            with self.subTest(session=session, mode='session'):
                manager, answers = self.ask(*turns, concept)
                self.assert_explanation(manager, answers[-1], code)
            with self.subTest(session=session, mode='fresh'):
                manager, (answer,) = self.ask(concept)
                self.assert_explanation(manager, answer, code)

    def test_reset_turn_equals_fresh_and_follow_up_inherits(self):
        turns = SESSIONS['C08'][0]
        manager, answers = self.ask(*turns)
        _, (fresh,) = self.ask('Nitrous oxide emissions for France in 2040.')
        self.assertEqual(answers[1], fresh)
        scope = manager.response_entities()
        self.assertEqual((scope.get('variable'), scope.get('region'), scope.get('start_year')),
                         ('Emissions|N2O', 'FRA', 2060))

    def test_exclusions_in_a_session(self):
        manager, answers = self.ask('Show Emissions|CO2 for Japan in 2035.',
                                    'Leave Japan aside and show it for the EU.',
                                    'Ignore France and show Emissions|CO2 for India in 2035.')
        self.assertTrue(answers[1].startswith('### Emissions|CO2 in EU'))
        self.assertTrue(answers[2].startswith('### Emissions|CO2 in IND'))
        self.assertNotIn('FRA', answers[2].partition('Left aside as requested')[0])
        manager, answers = self.ask('Show Emissions|CO2 for Japan in 2035.', 'Leave Japan aside. What about 2040?')
        self.assertNotEqual(manager.response_entities().get('region'), 'JPN')


    NUMERIC = {  # case id: (topic wording, catalogue variable, region wording, record region, year)
        'B011': ('methane emissions', 'Emissions|CH4', 'World', 'World', 2025),
        'B014': ('methane emissions', 'Emissions|CH4', 'India', 'IND', 2050),
        'B041': ('GDP at market exchange rates', 'GDP|MER', 'World', 'World', 2025),
        'B053': ('installed wind power capacity', 'Capacity|Electricity|Wind', 'China', 'CHN', 2035),
        'B071': ('electricity generation', 'Secondary Energy|Electricity', 'World', 'World', 2025),
        'B083': ('final energy from liquid fuels', 'Final Energy|Liquids', 'China', 'CHN', 2035),
        'B092': ('total final energy consumption', 'Final Energy', 'EU', 'EU', 2040),
        'B002': ('total carbon dioxide emissions', 'Emissions|CO2', 'EU', 'EU', 2040),
        'B005': ('total carbon dioxide emissions', 'Emissions|CO2', 'United States', 'USA', 2030),
        'B008': ('total carbon dioxide emissions', 'Emissions|CO2', 'Japan', 'JPN', 2060),
    }

    def test_carbon_dioxide_topic_follow_ups(self):
        for session, region in (('C12', 'BRA'),):
            turns = SESSIONS[session][0]
            manager, answers = self.ask(*turns)
            scope = manager.response_entities()
            self.assertEqual((scope.get('variable'), scope.get('region')), ('Emissions|CO2', region))
            self.assertNotIn('low carbon 50', answers[1] + answers[2])
        manager, answers = self.ask('Report GDP|MER for China in 2045 under baseline scenarios, with source units.',
                                    'Now a separate question: carbon dioxide emissions for China in 2040.',
                                    'Keep the carbon dioxide emissions topic for China from my previous question '
                                    'but change the requested year to 2050.')
        scope = manager.response_entities()
        self.assertEqual((scope.get('variable'), scope.get('region'), scope.get('start_year')),
                         ('Emissions|CO2', 'CHN', 2050))
        self.assertNotIn('Upstream', answers[2])

    def test_numeric_requests_return_values_checked_against_raw_records(self):
        for case, (topic, variable, region_text, region, year) in self.NUMERIC.items():
            question = f'What is the reported {topic} for {region_text} during {year}? Keep the models separate.'
            with self.subTest(case=case):
                manager, (answer,) = self.ask(question)
                self.assertFalse(answer.lstrip().startswith(('Yes.', 'No.')), answer[:120])
                scope = manager.response_entities()
                self.assertEqual(scope.get('variable'), variable)
                rows = [row for row in re.findall(r'^\| ([^|]+?) \| ([^|]+?) \| ([-\d.,]+) \| ([^|]+?) \|$',
                                                  answer, re.M) if row[0] != 'Model']
                self.assertTrue(rows, answer[:400])
                workspace = scope.get('workspace_code')
                for model, scenario, shown, unit in rows:
                    shown_value = float(shown.replace(',', ''))
                    raw = [r for r in self.raw if r.get('workspace_code') == workspace and r.get('variable') == variable
                           and r.get('scenario') == scenario
                           and str(r.get('unit')).replace('/yr', '/y') == unit.replace('/yr', '/y')
                           and str(r.get('region')).casefold() in {region.casefold(), region_text.casefold()}
                           and (r.get('years') or {}).get(str(year)) is not None]
                    self.assertTrue(any(abs(float(r['years'][str(year)]) - shown_value)
                                        <= max(0.01, abs(shown_value) * 5e-4) for r in raw),
                                    f'{case}: {model} {scenario} {shown} not in raw records')


    def test_exact_scenario_names_stay_exact(self):
        manager, (answer,) = self.ask('Show baseline results, but only the exact scenario called Baseline.')
        self.assertIn('exact scenario `Baseline` only', answer)
        self.assertIn('`net-zero`', answer)
        self.assertEqual(manager.last_route_decision['reason'], 'exact scenario named without a variable')
        _, (answer,) = self.ask('Show results only for the exact scenario called Baseline_Z.')
        self.assertIn('No loaded record has the scenario code `Baseline_Z`', answer)
        _, (answer,) = self.ask('Show Emissions|CO2 for World in 2050, scenario Baseline.')
        series = re.findall(r'^\*\*[^*]+? - ([^*]+)\*\*$', answer, re.M)
        self.assertTrue(series, answer[:400])
        self.assertEqual(set(series), {'Baseline'})
        self.assertIn('45,595', answer)

    def test_excluded_model_family_is_never_selected(self):
        manager, (_, answer) = self.ask('Show Emissions|CO2 for World in 2050 in the world-headed study.',
                                        'Ignore GCAM and show the same for the other models.')
        self.assertIn('Left aside as requested: model `GCAM`', answer)
        self.assertNotIn('|Other', answer)
        self.assertNotRegex(answer, r'\|\s*-?[\d,]+(?:\.\d+)?\s*\|')
        remaining = answer.split('other models of the previous result are', 1)[-1].split('Name one')[0]
        self.assertEqual(re.findall(r'`([^`]+)`', remaining), ['E3ME', 'GEMINI-E3', 'MUSE'])

if __name__ == '__main__':
    unittest.main()
