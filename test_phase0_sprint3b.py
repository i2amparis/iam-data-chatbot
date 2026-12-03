import unittest
from contextual_year import parse_temporal_edit, temporal_scope, temporal_description
from test_phase0_sprint3a import WIND, PV, row, prior, select


def edit(scope, query):
    parsed = parse_temporal_edit(query)
    assert parsed is not None, query
    return temporal_scope(scope, parsed)


class Sprint3BSelectionTests(unittest.TestCase):
    def test_compare_adds_instead_of_replacing(self):
        scope = edit(prior(), 'Compare with 2050 too.')
        self.assertEqual(scope['requested_years'], [2030, 2050])
        self.assertEqual((scope['start_year'], scope['end_year']), (2030, 2050))
        self.assertEqual(scope['comparison'], 'year')

    def test_also_include_adds_and_deduplicates(self):
        first = edit(prior(), 'Compare with 2050 too.')
        second = edit(first, 'Also include 2040.')
        self.assertEqual(second['requested_years'], [2030, 2040, 2050])
        self.assertEqual(edit(second, 'Also include 2040.')['requested_years'], second['requested_years'])
        self.assertEqual(first['requested_years'], [2030, 2050])

    def test_replace_point_removes_discrete_list(self):
        scope = edit(edit(prior(), 'Compare with 2050 too.'), 'Only 2050 instead.')
        self.assertEqual((scope['start_year'], scope['end_year']), (2050, 2050))
        self.assertNotIn('requested_years', scope)
        self.assertNotIn('comparison', scope)

    def test_replace_discrete_list(self):
        scope = edit(prior(), 'Only 2050, 2030 and 2050.')
        self.assertEqual(scope['requested_years'], [2030, 2050])
        self.assertEqual(temporal_description(scope), 'discrete years 2030, 2050')

    def test_range_clears_discrete_selection(self):
        scope = edit(edit(prior(), 'Compare with 2050 too.'), 'From 2030 to 2050.')
        self.assertNotIn('requested_years', scope)
        self.assertEqual((scope['start_year'], scope['end_year']), (2030, 2050))
        self.assertEqual(temporal_description(scope), 'continuous range 2030 to 2050')
        self.assertEqual(edit(prior(), 'Between 2050 and 2030.'), scope)

    def test_latest_clears_requested_years(self):
        scope = edit(edit(prior(), 'Compare with 2050 too.'), 'Latest available year.')
        self.assertEqual((scope['start_year'], scope['end_year']), (-1, -1))
        self.assertNotIn('requested_years', scope)
        self.assertIn('latest reported year', temporal_description(scope))

    def test_unsupported_year_remains_explicit(self):
        scope = edit(prior(), 'What about 2600?')
        self.assertEqual((scope['start_year'], scope['end_year']), (2600, 2600))

    def test_non_temporal_and_mixed_requests_not_intercepted(self):
        for query in ('What does 2050 mean?', 'Compare with 2050 too for India.',
                      'Only solar PV instead.', 'Show GDP|PPP in 2050.',
                      'Which years are available?', 'Latest available model',
                      'Compare with 2050.', 'Only 2050 under Baseline.'):
            self.assertIsNone(parse_temporal_edit(query), query)

    def test_ambiguous_add_to_range_or_latest_fails_closed(self):
        for previous in (prior(start_year=2030, end_year=2050),
                         prior(start_year=-1, end_year=-1),
                         prior(start_year=None, end_year=2050)):
            with self.assertRaises(ValueError):
                edit(previous, 'Also include 2060.')

    def test_discrete_limit(self):
        with self.assertRaises(ValueError):
            edit(prior(), 'Only ' + ', '.join(map(str, range(2030, 2043))))

    def test_retains_explicit_filters_not_observed_coverage(self):
        previous = prior(model='GCAM', scenario='Baseline', scenarios=['Baseline'], all_scenarios=False)
        scope = edit(previous, 'Compare with 2050 too.')
        for key in ('variable', 'region', 'workspace_code', 'model', 'scenario'):
            self.assertEqual(scope[key], previous[key])
        self.assertNotIn('unit', scope)
        self.assertNotIn('result_models', scope)
        observed = edit(prior(model='GCAM', observed_dimensions=['model']), 'Only 2050.')
        self.assertNotIn('model', observed)
        self.assertNotIn('scenarios', observed)

    def test_selector_uses_exact_years_and_strict_study(self):
        data = [row(WIND), row(WIND, study='other-study'), row(WIND, region='World'), row(PV)]
        selected = select(data, edit(prior(), 'Compare with 2050 too.'))
        self.assertEqual(len(selected), 1)
        self.assertEqual(selected[0]['years'], {'2030': 10, '2050': 20})
        self.assertIn('2040', data[0]['years'])
        ranged = select(data, edit(prior(), 'From 2030 to 2050.'))
        self.assertEqual(ranged[0]['years']['2040'], 999)


class Sprint3BManagerTests(unittest.TestCase):
    def manager(self, records, scope):
        from test_phase0_sprint3a import Sprint3AManagerTests
        return Sprint3AManagerTests().manager(records, scope)

    def test_add_discrete_then_replace_point(self):
        from resolved_scope import has_numeric_result_table
        mgr = self.manager([row(WIND)], prior())
        answer = mgr.route_query('Compare with 2050 too.')
        self.assertTrue(has_numeric_result_table(answer), answer)
        self.assertEqual(mgr.last_entities['requested_years'], [2030, 2050])
        self.assertNotIn('2040', answer)
        self.assertNotIn('999', answer)
        self.assertEqual(mgr.last_route_decision['reason'], 'explicit contextual temporal edit')
        answer = mgr.route_query('Only 2050 instead.')
        self.assertTrue(has_numeric_result_table(answer), answer)
        self.assertEqual(mgr.last_entities['start_year'], 2050)
        self.assertEqual(mgr.last_entities['end_year'], 2050)
        self.assertNotIn('requested_years', mgr.last_entities)
        self.assertNotIn('2030', answer)

    def test_add_third_year_then_range(self):
        mgr = self.manager([row(WIND)], prior())
        mgr.route_query('Compare with 2050 too.')
        answer = mgr.route_query('Also include 2040.')
        self.assertEqual(mgr.last_entities['requested_years'], [2030, 2040, 2050])
        self.assertIn('2040', answer)
        answer = mgr.route_query('From 2030 to 2050.')
        self.assertNotIn('requested_years', mgr.last_entities)
        self.assertEqual(mgr.last_entities['observed_years'], [2030, 2040, 2050])
        self.assertEqual(mgr.last_route_decision["reason"], "year change for previous question")
        self.assertIn('2040', answer)

    def test_latest_within_explicit_filters(self):
        records = [row(WIND, years={'2030': 1, '2040': 2}),
                   row(WIND, scenario='Other', years={'2050': 999}),
                   row(WIND, model='E3ME', years={'2050': 999}),
                   row(WIND, study='other-study', years={'2050': 999})]
        mgr = self.manager(records, prior(model='GCAM', scenario='Baseline', all_scenarios=False))
        answer = mgr.route_query('Latest available year.')
        self.assertEqual(mgr.last_entities['observed_years'], [2040])
        self.assertEqual(mgr.last_entities['result_models'], ['GCAM'])
        self.assertEqual(mgr.last_entities['scenarios'], ['Baseline'])
        self.assertNotIn('2050', answer)
        self.assertNotIn('999', answer)

    def test_missing_year_does_not_replace_active_scope(self):
        mgr = self.manager([row(WIND)], prior())
        answer = mgr.route_query('What about 2600?')
        self.assertIn('No data found', answer)
        self.assertIn('2600', answer)
        self.assertEqual(mgr.last_entities['start_year'], 2030)
        self.assertEqual(mgr.response_entities()['start_year'], 2600)
        answer = mgr.route_query('Compare with 2050 too.')
        self.assertIn('2050', answer)
        self.assertEqual(mgr.last_entities['requested_years'], [2030, 2050])

    def test_partial_discrete_coverage_reported(self):
        mgr = self.manager([row(WIND)], prior())
        answer = mgr.route_query('Only 2030 and 2600.')
        self.assertIn('no reported observation for: 2600', answer)
        self.assertEqual(mgr.last_entities['requested_years'], [2030, 2600])
        self.assertEqual(mgr.last_entities['observed_years'], [2030])
        self.assertNotIn('2040', answer)

    def test_observed_single_model_reopens_coverage(self):
        mgr = self.manager([row(WIND, years={'2030': 1, '2050': 2}), row(WIND, model='E3ME', years={'2050': 3})],
                           prior(model='GCAM', observed_dimensions=['model']))
        mgr.route_query('Only 2050 instead.')
        self.assertEqual(set(mgr.last_entities['result_models']), {'GCAM','E3ME'})
        self.assertEqual(mgr.last_entities['region'], 'EU')
        self.assertEqual(mgr.last_entities['workspace_code'], 'world-headed')

    def test_temporal_and_variable_edits_interoperate(self):
        mgr = self.manager([row(WIND), row(PV)], prior())
        mgr.route_query('Compare with 2050 too.')
        answer = mgr.route_query('Only solar PV instead.')
        self.assertEqual(mgr.last_entities['variable'], PV)
        self.assertEqual(mgr.last_entities['requested_years'], [2030, 2050])
        self.assertNotIn('2040', answer)
        mgr.route_query('Only 2050 instead.')
        self.assertEqual(mgr.last_entities['variable'], PV)
        self.assertEqual(mgr.last_entities['start_year'], 2050)
        self.assertNotIn('requested_years', mgr.last_entities)

    def test_ambiguous_add_keeps_range_unchanged(self):
        mgr = self.manager([row(WIND)], prior(start_year=2030, end_year=2050))
        answer = mgr.route_query('Also include 2060.')
        self.assertIn('ambiguous', answer)
        self.assertEqual(mgr.last_entities['start_year'], 2030)
        self.assertEqual(mgr.last_entities['end_year'], 2050)
        self.assertEqual(mgr.response_entities(), {})
