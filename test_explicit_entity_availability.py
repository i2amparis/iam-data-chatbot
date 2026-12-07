import unittest
from model_availability import entity_scope,project_entity
from test_model_availability import FakeManager,row

WS='w'
ROW=row(workspace_code=WS,modelName='M',scenario='S',variable='V|X',region='R',unit='u',years={'2030':0,'2035':None})
def q(d,v,w=WS):return f'In workspace {w}, What data are available for {d} {v}?'
class ExplicitEntityTests(unittest.TestCase):
    def test_exact_missing_and_preserved_scope(self):
        for d in ('model','scenario','variable','region'):
            with self.subTest(d=d):
                s=entity_scope(q(d,'Missing label'));m=FakeManager([ROW]);a=m.turn(q(d,'Missing label'));meta=m.last_route_decision['availability'];self.assertEqual(meta['status'],'no_data');self.assertEqual(meta['filters'],s.filters());self.assertEqual(meta['options'],[]);self.assertEqual(meta['finite_rows'],0);self.assertIn('Missing label',a);self.assertEqual(m.state.active_scope,{'model':'old'})
    def test_positive_zero_all_dimensions(self):
        for d,v in [('model','M'),('scenario','S'),('variable','V|X'),('region','R'),('year','2030')]:
            with self.subTest(d=d):
                s=entity_scope(q(d,v));p=project_entity(s,[ROW]);self.assertEqual((p.status,p.values,p.finite_rows),('ok',(v,),1));m=FakeManager([ROW]);self.assertIn('Found 1 series',m.turn(q(d,v)))
    def test_null_year_and_invalid_year(self):
        p=project_entity(entity_scope(q('year','2035')),[ROW]);self.assertEqual((p.status,p.matched_rows,p.finite_rows),('no_data',1,0));m=FakeManager(None);a=m.turn(q('year','9999'));meta=m.last_route_decision['availability'];self.assertEqual(meta['status'],'invalid_filter');self.assertEqual(meta['filters'],{'workspace_code':WS,'years':'9999'});self.assertIn('9999',a)
        m=FakeManager([ROW]);m.turn(q('model','123'));meta=m.last_route_decision['availability'];self.assertEqual(meta['status'],'invalid_filter');self.assertEqual(meta['filters'],{'workspace_code':WS,'model':'123'})
    def test_source_error_and_unknown_workspace(self):
        s=entity_scope(q('region','R'))
        for rows,reason in [(None,'source_unavailable'),([],'source_unavailable'),([dict(ROW,workspace_code='other')],'unknown_workspace'),([dict(ROW,region=None)],'invalid_row'),([dict(ROW,years={'2030':'bad'})],'invalid_row')]:
            self.assertEqual(project_entity(s,rows).status,reason)
    def test_no_alias_or_cross_workspace(self):
        s=entity_scope(q('model','m'));self.assertEqual(project_entity(s,[ROW,dict(ROW,workspace_code='other',modelName='m')]).status,'no_data')
    def test_narrow_grammar_and_no_followup_authority(self):
        for text in ['What data are available for model M?',q('model','M and model N'),q('year','2030 and 2040'),q('model','M')+' plot it']:self.assertIsNone(entity_scope(text))
        m=FakeManager([ROW]);text=q('model','M');a=m.turn(text);m.turn('And which scenarios are available for the same model?',[(text,a)]);self.assertEqual(m.last_route_decision['availability']['status'],'unresolved_scope')
if __name__=='__main__':unittest.main()
