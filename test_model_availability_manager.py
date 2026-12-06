"""Integration tests using the real manager and FastAPI response helpers."""
import logging
import unittest
from unittest.mock import patch
from manager import MultiAgentManager
from fastapi_app import (_snapshot_manager_state, _restore_manager_state,
                         _split_answer_payload, _manager_response_entities,
                         _build_query_trace, _build_data_provenance)
from test_model_availability import row, question


class ManagerAvailabilityTests(unittest.TestCase):
    def manager(self):
        m = MultiAgentManager.__new__(MultiAgentManager)
        m.logger = logging.getLogger('ManagerAvailabilityTests')
        m.shared_resources = {'ts': [row(modelName='ATOM'),row(modelName='ATOM',scenario='s2'),row(modelName='OTHER',scenario='leak')]}
        m.last_entities = {'variable':'old','model':'OLD'}
        m.last_links = []
        m.last_route_decision = {}
        m.current_turn = m.turn_counter = 0
        # No agents, extractor or router: the real early path must not use them.
        return m

    def explicit(self, m):
        q = question(model='ATOM')
        a = m.route_query(q, [])
        return q, _split_answer_payload(a)[0]

    def test_api_round_trip_preserves_exact_model(self):
        m = self.manager(); q,a = self.explicit(m)
        b = m.route_query('And which scenarios are available for the same model?', [(q,a)])
        self.assertIn('Available scenarios (2)', b)
        self.assertEqual(m.last_route_decision['availability']['options'], ['s','s2'])
        self.assertEqual(_manager_response_entities(m), {'workspace_code':'w','model':'ATOM'})
        self.assertEqual(m.last_entities, {'variable':'old','model':'OLD'})

    def test_real_state_rollback(self):
        m = self.manager(); q,a = self.explicit(m)
        snap = _snapshot_manager_state(m)
        m.route_query(question(model='OTHER'), [(q,a)])
        _restore_manager_state(m,snap)
        m.route_query('And which scenarios are available for the same model?', [(q,a)])
        self.assertEqual(m.last_route_decision['availability']['options'], ['s','s2'])

    def test_real_manager_isolation(self):
        m = self.manager(); q,a = self.explicit(m)
        other = self.manager(); other.route_query('And which scenarios are available for the same model?', [(q,a)])
        self.assertEqual(other.last_route_decision['availability']['status'],'unresolved_scope')
        self.assertEqual(_manager_response_entities(other),{})

    def test_provenance_exact_not_legacy_alias(self):
        m = self.manager(); q,a = self.explicit(m)
        with patch('fastapi_app.display_model_label', side_effect=AssertionError('unexpected model alias')):
            entities = _manager_response_entities(m)
        p = _build_data_provenance(m.shared_resources,entities,a,m.last_route_decision)
        self.assertEqual(p['matched_record_count'],2)
        self.assertEqual(p['finite_record_count'],2)
        self.assertEqual(p['selected_filters'],{'workspace_code':'w','model':'ATOM'})
        self.assertFalse(p['source_completeness_verified'])
        self.assertFalse(p['snapshot_equivalence_verified'])
        t = _build_query_trace('test',q,m,a)
        self.assertEqual(t['matched_records'],2)

    def test_empty_exact_scope_no_widening(self):
        m = self.manager(); m.shared_resources['ts']=[row(modelName='ATOM',years={'2020':None}),row(modelName='OTHER')]
        q,a = self.explicit(m)
        meta = m.last_route_decision['availability']
        self.assertEqual((meta['status'],meta['options']),('no_data',[]))
        self.assertEqual(_build_query_trace('test',q,m,a)['no_data_reason'],'no finite observations in exact loaded scope')
        p = _build_data_provenance(m.shared_resources,_manager_response_entities(m),a,m.last_route_decision)
        self.assertEqual(p['finite_record_count'],0)
        self.assertEqual(p['selected_filters']['model'],'ATOM')
        m.route_query('And which scenarios are available for the same model?',[(q,a)])
        self.assertEqual(m.last_route_decision['availability']['status'],'unresolved_scope')
