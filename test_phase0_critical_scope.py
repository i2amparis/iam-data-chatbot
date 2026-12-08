"""Initial Phase 0D scope regression tests, no network or real LLM calls."""
import unittest
import test_manager_fallback
from test_query_extractor_confidence import build_extractor_stub
from data_utils import _matched_workspace, _without_explicit_workspace_code, format_time_series_data
from query_plan import build_query_plan
from year_filters import extract_year_filter, select_years

class CriticalScopeTests(unittest.TestCase):
    def test_explicit_future_year_is_not_dropped(self):
        for year in (2300, 2600, 2999):
            with self.subTest(year=year):
                parsed = extract_year_filter(f'Show Emissions|CO2 for World in {year}.')
                self.assertTrue(parsed.explicit)
                self.assertEqual((parsed.start_year, parsed.end_year), (year, year))
                self.assertEqual(select_years(['2030', '2050'], year, year), [])
        self.assertTrue(build_query_plan('in 2600').year_filter.explicit)
        self.assertEqual(extract_year_filter('from 2030 to 2600').end_year, 2600)

    def test_unavailable_year_does_not_render_other_year(self):
        records = [{'variable': 'Emissions|CO2', 'region': 'World', 'scenario': 'Baseline',
                    'modelName': 'GCAM', 'unit': 'Mt CO2/yr', 'years': {'2050': 123}}]
        result = format_time_series_data(records, 'Emissions|CO2', 'World', 2600, 2600)
        self.assertIn('No data found', result)
        self.assertIn('2600', result)
        self.assertNotIn('| 2050 |', result)

    def test_explicit_workspace_code_and_region_mentions(self):
        entries = [{'code': 'world-headed', 'title': 'Global pathways'},
                   {'code': 'eu-headed', 'title': 'European pathways'}]
        query = 'In world-headed, compare CO2 emissions for India and China in 2030 and 2050; keep both regions.'
        entry = _matched_workspace(query, entries)
        self.assertEqual(entry['code'], 'world-headed')
        clean = _without_explicit_workspace_code(query, entry)
        self.assertNotIn('world-headed', clean)
        extractor = build_extractor_stub()
        extractor.available_regions = ['World', 'EU', 'IND', 'CHN']
        entities = extractor._fallback_extraction(clean)
        self.assertEqual(set(entities['regions']), {'IND', 'CHN'})
        self.assertNotIn('World', entities['regions'])
        self.assertEqual(_matched_workspace('For the EU-headed study, give CO2', entries)['code'], 'eu-headed')
        self.assertIsNone(_matched_workspace('show emissions under net-zero in 2050',
                                             [{'code': 'net-zero', 'title': 'Long term targets'}]))

    def test_one_word_study_title_is_not_taken_from_a_scenario_name(self):
        entries = [{'code': 'eu_china_baseline', 'title': 'Baseline'}]
        for query in ('CO2 emissions in the baseline scenario', 'Baseline results for China',
                      'which models have a baseline?', 'compare baseline and net zero in this study'):
            with self.subTest(query=query):
                self.assertIsNone(_matched_workspace(query, entries))
        for query in ('what is in the Baseline study?', 'the study called Baseline',
                      'show data from eu_china_baseline'):
            with self.subTest(query=query):
                self.assertEqual(_matched_workspace(query, entries)['code'], 'eu_china_baseline')

    def test_unknown_model_guard_and_known_alias(self):
        mgr = test_manager_fallback.ManagerFallbackTests()._build_manager({})
        mgr.entity_extractor.available_models = ['GCAM', 'GCAM-PR 5.3']
        self.assertEqual(mgr._explicit_unknown_data_model(
            'Give CO2 emissions for the imaginary model ZZXQ-Nonexistent-Model in EU in 2050.'),
            'ZZXQ-Nonexistent-Model')
        for model in ('GCAM', 'GCAM-PR 5.3'):
            self.assertEqual(mgr._explicit_unknown_data_model(
                f'Give CO2 emissions for model {model} in EU in 2050.'), '')

    def test_invalid_point_and_model_do_not_overwrite_successful_scope(self):
        mgr = test_manager_fallback.ManagerFallbackTests()._build_manager({})
        mgr.entity_extractor.available_models = ['GCAM']
        mgr.entity_extractor.available_years = ['2030', '2050']
        prior = {'variable': 'Emissions|CO2', 'region': 'EU', 'start_year': 2050, 'end_year': 2050}
        mgr.last_entities = prior
        for query, expected in [
            ('Show Emissions|CO2 for World in 2600.', '2600'),
            ('Give CO2 emissions for the imaginary model ZZXQ-Nonexistent-Model in EU in 2050.', 'ZZXQ-Nonexistent-Model'),
        ]:
            response = mgr.route_query(query)
            self.assertIn(expected, response)
            self.assertIn('substituted', response)
            self.assertEqual(mgr.last_entities, prior)
