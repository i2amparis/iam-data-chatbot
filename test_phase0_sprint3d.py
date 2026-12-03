import copy
import unittest
from scientific_routing import scientific_question_kind as kind, scientific_answer, missing_value_answer


class Sprint3DConceptTests(unittest.TestCase):
    def test_mer_definition(self):
        self.assertEqual(kind('What does MER mean?'), 'mer')
        self.assertIn('market exchange rates', scientific_answer('mer'))
        self.assertIn('worldbank.org', scientific_answer('mer'))

    def test_ppp_definition(self):
        self.assertEqual(kind('What does GDP|PPP stand for?'), 'ppp')
        self.assertIn('purchasing power parity', scientific_answer('ppp'))

    def test_conversion_basis_comparison(self):
        for query in ('What is the difference between PPP and MER?', 'MER vs. PPP?', 'Compare GDP|MER and GDP|PPP.'):
            self.assertEqual(kind(query), 'mer_ppp')
        self.assertIsNone(kind('Compare MER and GDP|MER.'))

    def test_projection_forecast(self):
        for q in ('Why is an integrated assessment model projection not a forecast?', 'Why is an IAM projection not a forecast?', 'Projection vs forecast?'):
            self.assertEqual(kind(q), 'projection_forecast')
        self.assertIn('conditional', scientific_answer('projection_forecast'))
        self.assertIn('ipcc.ch', scientific_answer('projection_forecast'))

    def test_capacity_vs_generation(self):
        self.assertEqual(kind('Installed capacity vs generation?'), 'capacity_generation')
        self.assertEqual(kind('Difference between electricity generation and installed electricity capacity?'), 'capacity_generation')
        self.assertIn('MW', scientific_answer('capacity_generation'))
        self.assertIn('MWh', scientific_answer('capacity_generation'))

    def test_primary_vs_final(self):
        self.assertEqual(kind('Primary vs final energy?'), 'primary_final')
        self.assertEqual(kind('What is the difference between primary energy and final energy?'), 'primary_final')
        self.assertIn('end-use sectors', scientific_answer('primary_final'))

    def test_missing_question(self):
        self.assertEqual(kind('Why is any value missing?'), 'missing')
        self.assertEqual(kind('Why are there blank cells in this table?'), 'missing')
        self.assertIn('not evidence of zero', scientific_answer('missing'))

    def test_contextual_model_disagreement(self):
        self.assertEqual(kind('Why do these models disagree?'), 'model_disagreement')
        self.assertIn('does not identify its cause', scientific_answer('model_disagreement'))
        self.assertIsNone(kind('Why do models disagree?'))  # preserve legacy general QA

    def test_no_interception_of_numeric_or_mixed_requests(self):
        for q in ('Compare GDP|MER and GDP|PPP for India in 2050.', 'Show MER for India.', 'Use PPP instead.', 'Compare with 2050 too.', 'Only GCAM.', 'Which models provide this?', 'What is the difference between PPP and MER in 2050?', 'Why does GCAM have missing values in 2050?', 'Primary Energy|Coal for World in 2030', 'Compare installed capacity and generation for EU.', 'What about 2600?', 'What does MER mean and show GDP|MER for India?'):
            self.assertIsNone(kind(q), q)

    def test_missing_scope_with_partial_years(self):
        active = {'variable':'V', 'region':'EU', 'workspace_code':'study', 'requested_years':[2030,2600], 'observed_years':[2030]}
        before = copy.deepcopy(active)
        answer = missing_value_answer(active)
        self.assertIn('Requested years with no recorded observation in that result: 2600', answer)
        self.assertIn('actual reason requires', answer)
        self.assertEqual(active, before)

    def test_missing_scope_without_coverage_is_not_inferred(self):
        active = {'variable':'V', 'workspace_code':'study', 'start_year':2030, 'end_year':2030}
        answer = missing_value_answer(active)
        self.assertIn('cannot identify a missing year', answer)
        self.assertNotIn('no recorded observation in that result: 2030', answer)

    def test_missing_scope_and_failed_attempt_are_separate(self):
        active = {'variable':'V', 'workspace_code':'study', 'requested_years':[2030,2050], 'observed_years':[2030,2050]}
        attempted = {'variable':'V', 'workspace_code':'study', 'start_year':2600, 'end_year':2600}
        answer = missing_value_answer(active, attempted)
        self.assertIn('individual model/scenario series may still have missing cells', answer)
        self.assertIn('separate attempted selection', answer)
        self.assertIn('2600', answer)
        self.assertIn('not the latest successful numeric result', answer)


class Sprint3DManagerTests(unittest.TestCase):
    def manager(self, records, scope):
        from test_phase0_sprint3a import Sprint3AManagerTests
        return Sprint3AManagerTests().manager(records, scope)

    def check_concept(self, mgr, query, expected):
        from resolved_scope import has_numeric_result_table
        before = copy.deepcopy(mgr.last_entities)
        state = mgr._conversation()
        attempted = copy.deepcopy(state.attempted_scope)
        revision = state.revision
        answer = mgr.route_query(query)
        self.assertIn(expected, answer)
        self.assertFalse(has_numeric_result_table(answer), answer)
        self.assertEqual(mgr.last_route_decision['agent'], 'general_qa')
        self.assertEqual(mgr.last_route_decision['reason'], 'bounded scientific explanation')
        self.assertEqual(mgr.response_entities(), {})
        self.assertEqual(mgr.last_entities, before)
        self.assertEqual(state.attempted_scope, attempted)
        self.assertEqual(state.revision, revision)
        return answer

    def test_mer_definition_then_ppp_edit(self):
        from test_phase0_sprint3a import MER, PPP, row, prior
        mgr = self.manager([row(MER), row(PPP, unit='new currency')], prior(MER))
        self.check_concept(mgr, 'What does MER mean?', 'market exchange rates')
        mgr.route_query('Use PPP instead.')
        self.assertEqual(mgr.last_entities['variable'], PPP)

    def test_concepts_before_discrete_guard(self):
        from test_phase0_sprint3a import WIND, row, prior
        mgr = self.manager([row(WIND)], prior(start_year=2030, end_year=2050, requested_years=[2030,2050]))
        for q, expected in [('Installed capacity vs generation?', 'MWh'), ('Primary vs final energy?', 'end-use sectors'), ('What is the difference between PPP and MER?', 'GDP at MER versus PPP'), ('Why do these models disagree?', 'Why model projections can differ')]:
            self.check_concept(mgr, q, expected)
        mgr.route_query('Only 2050 instead.')
        self.assertEqual(mgr.last_entities['start_year'], 2050)
        self.assertNotIn('requested_years', mgr.last_entities)

    def test_projection_not_unknown_model(self):
        mgr = self.manager([], {})
        self.check_concept(mgr, 'Why is an integrated assessment model projection not a forecast?', 'conditional')

    def test_missing_no_context(self):
        mgr = self.manager([], {})
        self.check_concept(mgr, 'Why is any value missing?', 'No suitable successful numeric scope')

    def test_partial_years_explained_without_mutation(self):
        from test_phase0_sprint3a import WIND, row, prior
        mgr = self.manager([row(WIND)], prior())
        mgr.route_query('Only 2030 and 2600.')
        self.check_concept(mgr, 'Why is any value missing?', 'Requested years with no recorded observation in that result: 2600')
        mgr.route_query('Only 2050 instead.')
        self.assertEqual(mgr.last_entities['observed_years'], [2050])

    def test_failed_attempt_preserved(self):
        from test_phase0_sprint3a import WIND, row, prior
        mgr = self.manager([row(WIND)], prior())
        mgr.route_query('What about 2600?')
        self.check_concept(mgr, 'Why is any value missing?', 'separate attempted selection')
        mgr.route_query('Compare with 2050 too.')
        self.assertEqual(mgr.last_entities['requested_years'], [2030,2050])

    def test_model_and_scenario_memory_after_concept(self):
        from test_phase0_sprint3a import WIND, row, prior
        mgr = self.manager([row(WIND, model='GCAM', scenario='PR_Baseline'), row(WIND, model='E3ME', scenario='PR_NDC_CP')], prior(model='GCAM', scenario='PR_Baseline', scenarios=['PR_Baseline'], all_scenarios=False))
        self.check_concept(mgr, 'Why do these models disagree?', 'study, variable definition')
        mgr.route_query('Compare with 2050 too.')
        self.assertEqual(mgr.last_entities['result_models'], ['GCAM'])
        self.assertEqual(mgr.last_entities['result_scenarios'], ['PR_Baseline'])
        self.assertEqual(mgr.last_entities['requested_years'], [2030,2050])

    def test_readout_does_not_destroy_model_provenance(self):
        from test_phase0_sprint3a import WIND, row, prior
        mgr = self.manager([row(WIND, model='GCAM')], prior())
        mgr.route_query('Only GCAM.')
        self.check_concept(mgr, 'What does PPP mean?', 'purchasing power parity')
        answer = mgr.route_query('Which model did you use?')
        self.assertIn('GCAM', answer)
        self.assertEqual(mgr.last_entities['result_models'], ['GCAM'])
