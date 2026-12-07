"""Synthetic, dependency-free restricted availability contract tests."""
import copy
import unittest
from model_availability import restricted_scope, explicit_scope, project
from test_model_availability import FakeManager, row

WS = 'decarb-potentials'
ROOFTOP = 'Average Annual Investment|Energy Supply|Electricity|Battery|Rooftop'
ROWS = [
    row(workspace_code=WS,modelName='ATOM',scenario='BAU',variable='V',region='THE_NETHERLANDS',unit='u1',years={'2030':0,'2035':None}),
    row(workspace_code=WS,modelName='ATOM',scenario='BAU',variable='V',region='THE_NETHERLANDS',unit='u2',years={'2030':-2,'2035':None}),
    row(workspace_code=WS,modelName='OSeMOSYS-GR',scenario='BAU_CL1',variable=ROOFTOP,region='GREECE',unit='u3',years={'2035':0}),
    row(workspace_code=WS,modelName='OSeMOSYS-GR',scenario='Null-only',variable='no observations',region='THE_NETHERLANDS',unit='u4',years={'2035':None}),
]

def query(target, model, dimension, value):
    return f'In workspace {WS}, Which {target} are available across all source units for model {model}, restricted to {dimension} {value}?'

QUERIES = {
    'NOD-02': f'In workspace {WS}, Which models are available across all source units for scenario BAU_CL1, restricted to model ATOM?',
    'NOD-04': query('scenarios','ATOM','scenario','BAU_CL1'),
    'NOD-06': query('variables','ATOM','variable',ROOFTOP),
    'NOD-08': query('regions','OSeMOSYS-GR','region','THE_NETHERLANDS'),
    'NOD-10': query('years','ATOM','year','2035'),
}

class RestrictedTests(unittest.TestCase):
    def test_exact_five_no_data_and_preserved_state(self):
        for case,q in QUERIES.items():
            with self.subTest(case=case):
                s=restricted_scope(q);self.assertIsNotNone(s);self.assertIsNone(explicit_scope(q))
                m=FakeManager(copy.deepcopy(ROWS));a=m.turn(q)
                meta=m.last_route_decision['availability']
                self.assertEqual((meta['status'],meta['options']),('no_data',[]))
                self.assertEqual(meta['filters'],s.filters());self.assertEqual(meta['finite_rows'],0)
                self.assertIn(s.model,a);self.assertIn(s.restriction[1],a)
                self.assertEqual(m.state.active_scope,{'model':'old'})
                self.assertEqual(m.state.response_scope_override,s.filters());self.assertEqual(m.shared_resources['ts'],ROWS)
                self.assertFalse(meta['snapshot_equivalence_verified'])
    def test_literal_positive_and_negative_controls(self):
        for target,model,dimension,value,expected in [
            ('years','ATOM','year','2030',('2030',)),
            ('years','ATOM','year','2035',()),
            ('variables','ATOM','year','2030',('V',)),
            ('regions','ATOM','scenario','BAU',('THE_NETHERLANDS',)),
            ('models','OSeMOSYS-GR','scenario','BAU_CL1',('OSeMOSYS-GR',)),
            ('scenarios','ATOM','region','THE_NETHERLANDS',('BAU',)),
            ('regions','ATOM','scenario','bau',()),
            ('years','ATOM','year','9999',()),
            ('variables','OSeMOSYS-GR','region','THE_NETHERLANDS',()),
        ]:
            with self.subTest(target=target,value=value):
                p=project(restricted_scope(query(target,model,dimension,value)),ROWS)
                self.assertEqual((p.status,p.values),('ok' if expected else 'no_data',expected))
    def test_structural_vs_finite_counts(self):
        p=project(restricted_scope(QUERIES['NOD-10']),ROWS)
        self.assertEqual((p.matched_rows,p.finite_rows),(2,0))
        p=project(restricted_scope(query('years','ATOM','year','2030')),ROWS)
        self.assertEqual((p.matched_rows,p.finite_rows,p.values),(2,2,('2030',)))
    def test_unseen_labels_and_reverse_order(self):
        q=f'In workspace {WS}, Which models are available across all source units for scenario Synthetic X, restricted to model New-Model 9?'
        self.assertEqual(project(restricted_scope(q),[dict(ROWS[0],modelName='New-Model 9',scenario='Synthetic X')]).values,('New-Model 9',))
    def test_legacy_flat_and_nested_maps(self):
        s=restricted_scope(query('years','ATOM','year','2030'));r=dict(ROWS[0]);del r['years'];r['2030']=0
        self.assertEqual(project(s,[r]).values,('2030',))
        r['years']={'2030':None};self.assertEqual(project(s,[r]).status,'invalid_row')
    def test_late_malformed_anchor_row_fails_closed_even_outside_restriction(self):
        s=restricted_scope(QUERIES['NOD-10']);bad=dict(ROWS[0],scenario='other',years={'2035':'bad'})
        self.assertEqual(project(s,[ROWS[0],bad]).status,'invalid_row')
    def test_source_error_and_unknown_workspace_not_no_data(self):
        s=restricted_scope(QUERIES['NOD-10']);self.assertEqual(project(s,None).status,'source_unavailable')
        self.assertEqual(project(s,[]).status,'source_unavailable');self.assertEqual(project(s,[dict(ROWS[0],workspace_code='other')]).status,'unknown_workspace')
    def test_no_widening_when_restricted_prior_answer_is_positive(self):
        q=query('years','ATOM','year','2030');m=FakeManager(ROWS);a=m.turn(q)
        m.turn('And which scenarios are available for the same model?',[(q,a)])
        self.assertEqual(m.last_route_decision['availability']['status'],'unresolved_scope')
    def test_unrelated_or_ambiguous_constraints_not_newly_claimed(self):
        for q in [query('years','ATOM','year','2030 and 2035'),query('years','ATOM','model','B'),query('years','ATOM','year','2030').replace('?','? and plot'),query('years','ATOM','scenario','S and model B')]:
            self.assertIsNone(restricted_scope(q))

if __name__ == '__main__':
    unittest.main()
