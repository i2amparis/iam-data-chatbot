import copy
import unittest
from contextual_year import TemporalEdit, parse_temporal_edit, temporal_scope
from contextual_dimensions import DimensionEdit, parse_dimension_edit, dimension_scope
from scientific_routing import scientific_question_kind as kind, scientific_answer


class Sprint3EParaphraseTests(unittest.TestCase):
    def test_add_year_to_comparison(self):
        for q in ('Can you add 2050 to that comparison?', 'Could you include the year 2040 to this selection, please?'):
            self.assertEqual(parse_temporal_edit(q).kind, 'add')
        self.assertEqual(parse_temporal_edit('Can you add 2050 to that comparison?'), TemporalEdit('add', (2050,)))

    def test_keep_only_year(self):
        self.assertEqual(parse_temporal_edit('Keep only the year 2050 now.'), TemporalEdit('replace', (2050,)))
        self.assertEqual(parse_temporal_edit('Keep only 2030 and 2050, please.'), TemporalEdit('replace', (2030,2050)))

    def test_keep_only_model(self):
        self.assertEqual(parse_dimension_edit('Keep only GCAM, please.', ['GCAM'], []), DimensionEdit('model','replace','GCAM'))

    def test_keep_only_scenario(self):
        self.assertEqual(parse_dimension_edit('Keep only current policies, please.', ['GCAM'], []), DimensionEdit('scenario','replace','Current Policies'))

    def test_relative_scientific_comparison(self):
        self.assertEqual(kind('How is installed power capacity different from electricity generation?'), 'capacity_generation')
        self.assertEqual(kind('How is final energy different from primary energy?'), 'primary_final')
        self.assertIn('MWh', scientific_answer('capacity_generation'))

    def test_polite_scientific_comparison(self):
        self.assertEqual(kind('Could you explain the distinction between market exchange rates and purchasing power parity?'), 'mer_ppp')
        self.assertEqual(kind('Can you explain the difference between PPP and MER?'), 'mer_ppp')
        self.assertIsNone(kind('Could you explain the distinction between MER and GDP|MER?'))

    def test_no_capture_of_extra_filters(self):
        for q in ('Can you add 2050 to that comparison for India?', 'Keep only the year 2050 under Baseline.', 'Keep only 2050 and GCAM.'):
            self.assertIsNone(parse_temporal_edit(q), q)
        for q in ('Keep only GCAM in India, please.', 'Keep only GCAM and E3ME.', 'Keep only the year 2050 now.'):
            self.assertIsNone(parse_dimension_edit(q,['GCAM','E3ME'],[]), q)
        for q in ('How is installed power capacity different from electricity generation in EU in 2050?', 'Could you explain the distinction between PPP and MER and show GDP|PPP?', 'Compare GDP|MER and GDP|PPP for India in 2050.'):
            self.assertIsNone(kind(q), q)

    def test_add_to_range_remains_ambiguous(self):
        with self.assertRaises(ValueError):
            temporal_scope({'variable':'V','start_year':2030,'end_year':2050},parse_temporal_edit('Can you add 2060 to that comparison?'))


class Sprint3EConversationTests(unittest.TestCase):
    def manager(self, records, scope):
        from test_phase0_sprint3a import Sprint3AManagerTests
        return Sprint3AManagerTests().manager(records, scope)

    def test_e06_full_sequence(self):
        from test_phase0_sprint3a import WIND, prior, row
        from resolved_scope import has_numeric_result_table
        mgr = self.manager([row(WIND),row(WIND,model='TIAM_Grantham')],prior())
        answer = mgr.route_query('Can you add 2050 to that comparison?')
        self.assertTrue(has_numeric_result_table(answer),answer)
        self.assertEqual(mgr.last_entities['requested_years'],[2030,2050])
        mgr.route_query('Keep only GCAM, please.')
        self.assertEqual(mgr.last_entities['requested_years'],[2030,2050])
        self.assertEqual(mgr.last_entities['result_models'],['GCAM'])
        before = copy.deepcopy(mgr.last_entities)
        answer = mgr.route_query('How is installed power capacity different from electricity generation?')
        self.assertIn('MWh',answer)
        self.assertEqual(mgr.last_route_decision['agent'],'general_qa')
        self.assertEqual(mgr.response_entities(),{})
        self.assertEqual(mgr.last_entities,before)
        answer = mgr.route_query('Keep only the year 2050 now.')
        self.assertTrue(has_numeric_result_table(answer),answer)
        self.assertEqual(mgr.last_entities['variable'],WIND)
        self.assertEqual(mgr.last_entities['result_models'],['GCAM'])
        self.assertEqual(mgr.last_entities['start_year'],2050)
        self.assertEqual(mgr.last_entities['end_year'],2050)
        self.assertNotIn('requested_years',mgr.last_entities)

    def test_e08_concept_then_variable_edit(self):
        from test_phase0_sprint3a import MER, PPP, prior, row
        from resolved_scope import has_numeric_result_table
        mgr = self.manager([row(MER,region='IND'),row(PPP,region='IND')],prior(MER,region='IND',start_year=2050,end_year=2050))
        before = copy.deepcopy(mgr.last_entities)
        answer = mgr.route_query('Could you explain the distinction between market exchange rates and purchasing power parity?')
        self.assertIn('purchasing power parity',answer)
        self.assertEqual(mgr.last_route_decision['agent'],'general_qa')
        self.assertFalse(mgr.clarification_context)
        self.assertEqual(mgr.last_entities,before)
        answer = mgr.route_query('Use PPP instead.')
        self.assertTrue(has_numeric_result_table(answer),answer)
        self.assertEqual(mgr.last_entities['variable'],PPP)
        self.assertEqual(mgr.last_entities['region'],'IND')
        self.assertEqual(mgr.last_entities['start_year'],2050)
        self.assertEqual(mgr.last_entities['workspace_code'],'world-headed')
