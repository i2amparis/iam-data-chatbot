"""Deterministic regressions for geographic command boundaries and study discovery."""
import unittest
import test_manager_fallback
from data_utils import unknown_comparison_region
from query_plan import build_query_plan


class Sprint2ATests(unittest.TestCase):
    def test_command_after_region_comma_is_not_a_place(self):
        for query in (
            'For EU, show energy demand in industry excluding transport, with all available years.',
            'For India, show the latest published value of Emissions|CO2 and name the year.',
            'For World, compare electricity generation from wind and solar in 2040 using the same units.',
            'For World, compare GCAM model variants on 2050 CO2 emissions.',
            'Which scenario has the lowest 2050 CO2 emissions for World, for one model only?',
        ):
            with self.subTest(query=query):
                self.assertIsNone(unknown_comparison_region(query, ['EU', 'IND', 'World', 'CHN']))

    def test_unknown_comparison_member_still_rejected(self):
        self.assertEqual(unknown_comparison_region('Compare CO2 for India and Atlantis in 2050', ['IND', 'CHN']), 'Atlantis')
        self.assertEqual(unknown_comparison_region('Compare CO2 for India, Atlantis in 2050', ['IND', 'CHN']), 'Atlantis')

    @staticmethod
    def manager():
        mgr = test_manager_fallback.ManagerFallbackTests()._build_manager({})
        mgr.entity_extractor.available_variables = ['Emissions|CO2', 'Capacity|Electricity|Wind']
        mgr.entity_extractor.available_regions = ['World', 'EU', 'IND', 'CHN']
        mgr.entity_extractor.available_models = ['TestAlpha', 'TestBeta', 'TestGamma']
        def row(workspace, variable, region, model, scenario, years):
            return dict(workspace_code=workspace, variable=variable, region=region, modelName=model,
                        scenario=scenario, unit='GW' if 'Capacity' in variable else 'Mt CO2/yr', years=years)
        mgr.shared_resources['ts'] = [
            row('eu-headed', 'Emissions|CO2', 'EU', 'TestAlpha', 'AlphaPolicy', {'2050': 0}),
            row('eu-headed', 'Emissions|CO2', 'World', 'TestBeta', 'BetaPolicy', {'2050': 1}),
            row('eu-headed', 'Emissions|CO2', 'EU', 'TestGamma', 'NullPolicy', {'2050': None, '2040': 2}),
            row('world-headed', 'Emissions|CO2', 'EU', 'OutsideModel', 'OutsidePolicy', {'2050': 5}),
            row('world-headed', 'Capacity|Electricity|Wind', 'IND', 'TestAlpha', 'AlphaPolicy', {'2050': 3}),
            row('eu-headed', 'Capacity|Electricity|Wind', 'CHN', 'OutsideModel', 'OutsidePolicy', {'2050': 4}),
        ]
        return mgr

    def test_regions_are_limited_to_the_named_study(self):
        mgr = self.manager()
        query = 'List regions with data for Capacity|Electricity|Wind in world-headed.'
        response = mgr.route_query(query)
        self.assertIn('**Regions (1):** IND', response)
        self.assertNotIn('CHN', response)
        self.assertEqual(mgr.last_entities['workspace_code'], 'world-headed')
        self.assertNotIn('region', mgr.last_entities)

    def test_models_are_limited_to_study_region_and_non_null_point(self):
        mgr = self.manager()
        query = 'Which models publish Emissions|CO2 for EU in 2050 in eu-headed?'
        response = mgr.route_query(query)
        self.assertIn('**Models (1):** TestAlpha', response)
        for value in ('TestBeta', 'TestGamma', 'OutsideModel'):
            self.assertNotIn(value, response)
        self.assertEqual(mgr.last_entities['workspace_code'], 'eu-headed')
        self.assertEqual(mgr.last_entities['region'], 'EU')
        self.assertEqual(mgr.last_entities['start_year'], 2050)

    def test_workspace_code_does_not_inject_a_region_into_scenario_projection(self):
        mgr = self.manager()
        response = mgr.route_query('For eu-headed, which scenarios report Emissions|CO2 in 2050?')
        self.assertIn('**Scenarios (2):** AlphaPolicy, BetaPolicy', response)
        self.assertNotIn('OutsidePolicy', response)
        self.assertNotIn('NullPolicy', response)
        self.assertNotIn('region', mgr.last_entities)

    def test_unknown_region_does_not_widen_projection(self):
        mgr = self.manager()
        prior = {'variable': 'Emissions|CO2', 'region': 'EU'}
        mgr.last_entities = prior
        response = mgr.route_query('Which models publish Emissions|CO2 for Atlantis in 2050 in eu-headed?')
        self.assertIn('clarify', response.lower())
        self.assertIn('Atlantis', response)
        self.assertEqual(mgr.last_entities, prior)
        self.assertNotIn('**Models (', response)

    def test_compound_range_is_not_silently_discarded(self):
        mgr = self.manager()
        response = mgr.route_query('Which models publish Emissions|CO2 for EU in 2030 to 2050 in eu-headed?')
        self.assertIn('clarify', response.lower())
        self.assertNotIn('**Models (', response)


if __name__ == '__main__':
    unittest.main()
