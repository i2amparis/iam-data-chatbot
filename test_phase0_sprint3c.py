import unittest
from contextual_dimensions import DimensionEdit, parse_dimension_edit, dimension_scope, readout_kind
from test_phase0_sprint3a import WIND, PV, row, prior, select

MODELS = ['GCAM', 'E3ME', 'TIAM_Grantham']
SCENARIOS = ['PR_Baseline', 'PR_CurPol_CP', 'PR_CurPol_EI', 'PR_NDC_CP']


def parsed(query):
    return parse_dimension_edit(query, MODELS, SCENARIOS)


class Sprint3CSelectionTests(unittest.TestCase):
    def test_exact_model_edits(self):
        self.assertEqual(parsed('Only GCAM.'), DimensionEdit('model', 'replace', 'GCAM'))
        self.assertEqual(parsed('Compare with E3ME too.'), DimensionEdit('model', 'add', 'E3ME'))
        self.assertEqual(parsed('All models again.'), DimensionEdit('model', 'clear'))
        self.assertEqual(parse_dimension_edit('Only GCAM.', ['GCAM','gcam'], []), DimensionEdit('model','replace','GCAM'))

    def test_scenario_family_edits(self):
        self.assertEqual(parsed('Only current policies.'), DimensionEdit('scenario', 'replace', 'Current Policies'))
        self.assertEqual(parsed('Use only the current policy scenario.'), DimensionEdit('scenario', 'replace', 'Current Policies'))
        self.assertEqual(parsed('Include Baseline too.'), DimensionEdit('scenario', 'add', 'Baseline'))
        self.assertEqual(parsed('Only PR_NDC_CP instead.'), DimensionEdit('scenario', 'replace', 'PR_NDC_CP'))
        self.assertEqual(parsed('All scenarios again.'), DimensionEdit('scenario', 'clear'))

    def test_reject_mixed_and_temporal_requests(self):
        for query in ('Only 2050 instead.', 'Only solar PV instead.', 'Only GCAM in India.', 'Only current policies under GCAM.', 'Compare with 2050 too.', 'Only GDP|PPP instead.', 'Which models provide this?', 'What about GCAM?', 'Only Atlantis.', 'Show all models.'):
            self.assertIsNone(parsed(query), query)

    def test_explicit_unknown_never_fuzzy(self):
        self.assertEqual(parsed('Only model GCAM 99.0.'), DimensionEdit('model', 'replace', 'GCAM 99.0'))
        self.assertEqual(parsed('Only scenario Unavailable.'), DimensionEdit('scenario', 'replace', 'Unavailable'))

    def test_ambiguous_label(self):
        with self.assertRaises(ValueError):
            parse_dimension_edit('Only Shared.', ['Shared'], ['Shared'])
        self.assertEqual(parse_dimension_edit('Only model Shared.', ['Shared'], ['Shared']), DimensionEdit('model', 'replace', 'Shared'))

    def test_add_from_unrestricted_is_ambiguous(self):
        with self.assertRaises(ValueError):
            dimension_scope(prior(), parsed('Compare with E3ME too.'))
        with self.assertRaises(ValueError):
            dimension_scope(prior(), parsed('Include Baseline too.'))

    def test_model_edits_keep_discrete_years_and_scenario(self):
        previous = prior(start_year=2030, end_year=2050, requested_years=[2030,2050], scenario='PR_Baseline', all_scenarios=False, scenarios=['PR_Baseline'])
        one = dimension_scope(previous, parsed('Only GCAM.'))
        two = dimension_scope(one, parsed('Compare with E3ME too.'))
        self.assertEqual(two['models'], ['GCAM','E3ME'])
        self.assertNotIn('model', two)
        self.assertEqual(two['requested_years'], [2030,2050])
        self.assertEqual(two['scenario'], 'PR_Baseline')
        self.assertEqual(two['workspace_code'], 'world-headed')
        self.assertNotIn('unit', two)
        self.assertEqual(one['models'], ['GCAM'])
        cleared = dimension_scope(two, parsed('All models again.'))
        self.assertNotIn('models', cleared)
        self.assertNotIn('model', cleared)
        self.assertEqual(cleared['comparison'], 'year')
        self.assertEqual(cleared['scenario'], 'PR_Baseline')

    def test_scenario_edits_keep_model_and_latest(self):
        previous = prior(model='GCAM', start_year=-1, end_year=-1)
        one = dimension_scope(previous, parsed('Only current policies.'))
        two = dimension_scope(one, parsed('Include Baseline too.'))
        self.assertEqual(two['scenarios'], ['Current Policies','Baseline'])
        self.assertFalse(two['all_scenarios'])
        self.assertEqual(two['model'], 'GCAM')
        self.assertEqual(two['start_year'], -1)
        cleared = dimension_scope(two, parsed('All scenarios again.'))
        self.assertTrue(cleared['all_scenarios'])
        self.assertNotIn('scenarios', cleared)
        self.assertEqual(cleared['model'], 'GCAM')

    def test_observed_single_model_not_hard_filter(self):
        scope = dimension_scope(prior(model='GCAM', observed_dimensions=['model']), parsed('Only current policies.'))
        self.assertNotIn('model', scope)
        self.assertNotIn('models', scope)

    def test_readout_intents_are_distinct(self):
        self.assertEqual(readout_kind('Which models provide this?'), 'availability')
        self.assertEqual(readout_kind('Which model did you use?'), 'used')
        self.assertIsNone(readout_kind('Which models provide this for India?'))


class Sprint3CManagerTests(unittest.TestCase):
    def manager(self, records, scope=None):
        from test_phase0_sprint3a import Sprint3AManagerTests
        return Sprint3AManagerTests().manager(records, prior() if scope is None else scope)

    def data(self):
        return [row(v, model=m, scenario=s) for v in (WIND, PV) for m in MODELS for s in SCENARIOS]

    def test_model_roundtrip_with_temporal_edit(self):
        mgr = self.manager(self.data())
        mgr.route_query('Only GCAM.')
        self.assertEqual(mgr.last_entities['result_models'], ['GCAM'])
        self.assertEqual(mgr.last_route_decision['reason'], 'explicit contextual model edit')
        mgr.route_query('Compare with E3ME too.')
        self.assertEqual(set(mgr.last_entities['result_models']), {'GCAM','E3ME'})
        mgr.route_query('Compare with 2050 too.')
        self.assertEqual(mgr.last_entities['requested_years'], [2030,2050])
        self.assertEqual(set(mgr.last_entities['result_models']), {'GCAM','E3ME'})
        answer = mgr.route_query('All models again.')
        self.assertEqual(set(mgr.last_entities['result_models']), set(MODELS))
        self.assertEqual(mgr.last_entities['requested_years'], [2030,2050])
        self.assertNotIn('2040', answer)

    def test_scenario_family_roundtrip_preserves_model_and_variable(self):
        mgr = self.manager(self.data(), prior(model='GCAM'))
        mgr.route_query('Only current policies.')
        self.assertEqual(mgr.last_entities['result_scenarios'], ['PR_CurPol_CP','PR_CurPol_EI'])
        mgr.route_query('Include Baseline too.')
        expected = ['PR_Baseline','PR_CurPol_CP','PR_CurPol_EI']
        self.assertEqual(mgr.last_entities['result_scenarios'], expected)
        mgr.route_query('Only solar PV instead.')
        self.assertEqual(mgr.last_entities['variable'], PV)
        self.assertEqual(mgr.last_entities['result_scenarios'], expected)
        self.assertEqual(mgr.last_entities['result_models'], ['GCAM'])
        mgr.route_query('All scenarios again.')
        self.assertEqual(set(mgr.last_entities['result_scenarios']), set(SCENARIOS))
        self.assertEqual(mgr.last_entities['result_models'], ['GCAM'])

    def test_explicit_scenario_code_not_family(self):
        mgr = self.manager(self.data())
        mgr.route_query('Only PR_CurPol_CP.')
        self.assertEqual(mgr.last_entities['result_scenarios'], ['PR_CurPol_CP'])

    def test_availability_is_read_only_and_respects_years(self):
        data = [row(WIND, model='GCAM', scenario='PR_Baseline'),
                row(WIND, model='E3ME', scenario='PR_Baseline', years={'2040': 999}),
                row(WIND, model='TIAM_Grantham', scenario='PR_Baseline', years={'2050': 2}),
                row(WIND, model='Other', scenario='PR_NDC_CP'),
                row(WIND, model='OtherStudy', scenario='PR_Baseline', study='other-study')]
        mgr = self.manager(data, prior(model='GCAM', scenario='PR_Baseline', scenarios=['PR_Baseline'], all_scenarios=False, result_models=['GCAM'], start_year=2030, end_year=2050, requested_years=[2030,2050]))
        before = dict(mgr.last_entities)
        answer = mgr.route_query('Which models provide this?')
        self.assertEqual(mgr.response_entities()['available_models'], ['GCAM','TIAM_Grantham'])
        self.assertEqual(mgr.last_entities, before)
        self.assertNotIn('E3ME', answer)
        self.assertNotIn('OtherStudy', answer)
        self.assertEqual(mgr.last_route_decision['reason'], 'contextual model availability')
        answer = mgr.route_query('Which model did you use?')
        self.assertIn('GCAM', answer)
        self.assertNotIn('TIAM_Grantham', answer)
        self.assertEqual(mgr.last_entities, before)

    def test_missing_scope_keeps_previous_success(self):
        mgr = self.manager([row(WIND, model='GCAM', scenario='PR_Baseline'), row(WIND, model='E3ME', scenario='PR_Baseline', study='other-study')])
        mgr.route_query('Only GCAM.')
        before = dict(mgr.last_entities)
        answer = mgr.route_query('Only E3ME instead.')
        self.assertIn('No data found', answer)
        self.assertEqual(mgr.last_entities, before)
        self.assertEqual(mgr.response_entities()['model'], 'E3ME')

    def test_partial_model_comparison_explicitly_reported(self):
        mgr = self.manager([row(WIND, model='GCAM'), row(WIND, model='E3ME', years={'2050': 3})])
        mgr.route_query('Only GCAM.')
        answer = mgr.route_query('Compare with E3ME too.')
        self.assertIn('Remaining series are not a complete comparison', answer)
        self.assertEqual(mgr.last_entities['result_models'], ['GCAM'])
        self.assertEqual(set(mgr.last_entities['models']), {'GCAM','E3ME'})
        mgr.route_query('Compare with 2050 too.')
        self.assertEqual(set(mgr.last_entities['result_models']), {'GCAM','E3ME'})

    def test_unknown_explicit_scenario_never_substituted(self):
        mgr = self.manager(self.data())
        before = dict(mgr.last_entities)
        answer = mgr.route_query('Only scenario Unavailable.')
        self.assertIn('No data found', answer)
        self.assertEqual(mgr.last_entities, before)

    def test_all_models_does_not_clear_scenario(self):
        mgr = self.manager(self.data(), prior(model='GCAM', scenario='PR_Baseline', scenarios=['PR_Baseline'], all_scenarios=False))
        mgr.route_query('All models again.')
        self.assertEqual(set(mgr.last_entities['result_models']), set(MODELS))
        self.assertEqual(mgr.last_entities['result_scenarios'], ['PR_Baseline'])
