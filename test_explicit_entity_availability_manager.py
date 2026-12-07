import unittest
import test_model_availability_manager as baseline
from model_availability import entity_scope
from test_explicit_entity_availability import ROW,q
from fastapi_app import _manager_response_entities,_build_data_provenance,_build_query_trace
class ExplicitEntityManagerTests(unittest.TestCase):
    def test_real_route_provenance_and_state(self):
        for d,v in [('model','Missing M'),('scenario','Missing S'),('variable','Missing V'),('region','Missing R'),('year','9999'),('year','2030')]:
            with self.subTest(d=d,v=v):
                m=baseline.ManagerAvailabilityTests().manager();m.shared_resources={'ts':[ROW]};before=dict(m.last_entities);text=q(d,v);a=m.route_query(text,[]);expected=entity_scope(text).filters();meta=m.last_route_decision['availability'];self.assertEqual(_manager_response_entities(m),expected);self.assertEqual(m.last_entities,before);p=_build_data_provenance(m.shared_resources,expected,a,m.last_route_decision)
                if v=='9999':self.assertEqual(meta['status'],'invalid_filter');self.assertEqual(p,{})
                else:
                    status='ok' if v=='2030' else 'no_data';self.assertEqual(meta['status'],status);self.assertEqual(p['selected_filters'],expected);self.assertEqual(p['finite_record_count'],int(status=='ok'));self.assertEqual(_build_query_trace('test',text,m,a)['no_data_reason'],'no finite observations in exact loaded scope' if status=='no_data' else '')
                    if d!='model':self.assertNotIn('Model',[r['label'] for r in p['display_rows']])
if __name__=='__main__':unittest.main()
