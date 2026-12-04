import unittest
from unittest.mock import patch
import test_manager_fallback
from test_scientific_binding import Q, ROW

class ScientificBindingRoutingTests(unittest.TestCase):
    def test_bound_and_no_mutation(self):
        mgr=test_manager_fallback.ManagerFallbackTests()._build_manager({})
        mgr.shared_resources['ts']=[ROW]
        mgr.last_entities={'variable':'prior'}
        mgr.agents={}
        with patch.object(mgr,'_split_multi_intent',side_effect=AssertionError('splitter')), patch.object(mgr.entity_extractor,'extract',side_effect=AssertionError('extractor')):
            text=mgr.route_query(Q)
        self.assertIn('Absolute change (end minus start), 2005–2050: -2 EJ/y.',text)
        self.assertIn('Source: loaded Python records',text)
        self.assertIn('calculation: ok',mgr.last_route_decision['reason'])
        self.assertEqual(mgr.last_route_decision['agent'],'scientific_calculation')
        self.assertIn('exact binding: bound',mgr.last_route_decision['reason'])
        self.assertEqual(mgr.response_entities(),{})
        self.assertEqual(mgr.last_entities,{'variable':'prior'})
    def test_ambiguity_no_fallback(self):
        mgr=test_manager_fallback.ManagerFallbackTests()._build_manager({})
        mgr.shared_resources['ts']=[ROW,ROW]
        mgr.agents={}
        text=mgr.route_query(Q)
        self.assertIn('(ambiguous)',text)
        self.assertEqual(mgr.response_entities(),{})
    def test_literal_greek_label_is_not_translated(self):
        mgr=test_manager_fallback.ManagerFallbackTests()._build_manager({})
        mgr.shared_resources['ts']=[{**ROW,'region':'Ελλάδα'}]
        mgr.agents={}
        with patch.object(mgr,'_translate_to_english',side_effect=AssertionError('translator')):
            text=mgr.route_query(Q.replace('Africa_Eastern','Ελλάδα'))
        self.assertIn('Absolute change (end minus start), 2005–2050: -2 EJ/y.',text)

    def test_zero_baseline_no_fallback(self):
        mgr=test_manager_fallback.ManagerFallbackTests()._build_manager({})
        mgr.shared_resources['ts']=[ROW]
        mgr.agents={}
        text=mgr.route_query(Q.replace('absolute change','percentage change'))
        self.assertIn('(zero_baseline)',text)
        self.assertIn('No calculation was performed',text)
        self.assertEqual(mgr.response_entities(),{})
