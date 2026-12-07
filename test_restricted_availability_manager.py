"""Use the real manager and FastAPI provenance helpers; no live service."""
import unittest
import test_model_availability_manager as baseline
from test_restricted_availability import ROWS, QUERIES, query
from fastapi_app import _manager_response_entities, _build_query_trace, _build_data_provenance
from model_availability import restricted_scope

class RestrictedManagerTests(unittest.TestCase):
    def test_real_route_and_provenance(self):
        for case,q in QUERIES.items():
            with self.subTest(case=case):
                m=baseline.ManagerAvailabilityTests().manager();m.shared_resources={'ts':ROWS}
                before=dict(m.last_entities);a=m.route_query(q,[])
                expected=restricted_scope(q).filters();meta=m.last_route_decision['availability']
                self.assertEqual((meta['status'],meta['options']),('no_data',[]))
                self.assertEqual(_manager_response_entities(m),expected)
                p=_build_data_provenance(m.shared_resources,expected,a,m.last_route_decision)
                self.assertEqual(p['selected_filters'],expected);self.assertEqual(p['finite_record_count'],0)
                self.assertEqual(_build_query_trace('test',q,m,a)['no_data_reason'],'no finite observations in exact loaded scope')
                self.assertEqual(m.last_entities,before)
    def test_positive_zero_and_structural_null_counts(self):
        m=baseline.ManagerAvailabilityTests().manager();m.shared_resources={'ts':ROWS}
        for year,status,finite in [('2030','ok',2),('2035','no_data',0)]:
            q=query('years','ATOM','year',year);a=m.route_query(q,[]);meta=m.last_route_decision['availability']
            self.assertEqual(meta['status'],status)
            p=_build_data_provenance(m.shared_resources,_manager_response_entities(m),a,m.last_route_decision)
            self.assertEqual((p['matched_record_count'],p['finite_record_count']),(2,finite))
            self.assertEqual(p['selected_filters']['years'],year)

if __name__ == '__main__':
    unittest.main()
