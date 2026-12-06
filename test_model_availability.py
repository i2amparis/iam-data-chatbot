"""Dependency-free tests of the exact model availability contract."""
import copy
import unittest
from types import SimpleNamespace
from model_availability import Scope, explicit_scope, followup_target, project, route_availability, prior_scope


def question(target='variables', workspace='w', model='M'):
    return f'In workspace {workspace}, Which {target} are available across all source units for model {model}?'


def row(**kwargs):
    return dict({'workspace_code':'w','modelName':'M','variable':'v','region':'r','scenario':'s','unit':'u','years':{'2020':0,'2021':-2,'2022':None}}, **kwargs)


class FakeManager:
    def __init__(self, rows):
        self.shared_resources = {'ts':rows}
        self.last_route_decision = {}
        self.current_turn = 0
        self.clarification_context = {'pending':True}
        self.last_links = ['stale']
        self.state = SimpleNamespace(response_scope_override=None, active_scope={'model':'old'})

    def _conversation(self):
        return self.state

    def _record_route_decision(self, agent, confidence, source, reason):
        self.last_route_decision = dict(agent=agent, confidence=confidence, source=source, reason=reason)

    def turn(self, q, history=()):
        self.current_turn += 1
        return route_availability(self, q, history, model_allowed=lambda m: m != '123')


class ProjectionTests(unittest.TestCase):
    def test_exact_grammar_all_targets(self):
        for plural, singular in [('variables','variable'),('regions','region'),('scenarios','scenario'),('years','year')]:
            with self.subTest(plural=plural):
                self.assertEqual(explicit_scope(question(plural)), Scope('w','M',singular))
                self.assertEqual(followup_target(f'And which {plural} are available for the same model?'), singular)

    def test_other_grammar_unchanged(self):
        for q in ['What is the value?',question()+' and plot it',question(model='M and model N'),question().replace('all source units','unit u'),question().replace('workspace w','workspace w, scenario S'),question().replace('model M','model M\n'), 'And which scenarios are available for the same model in 2030?']:
            with self.subTest(q=q):
                self.assertIsNone(explicit_scope(q)); self.assertIsNone(followup_target(q))

    def test_scope_and_finite_values(self):
        rows = [row(),row(scenario='s2',years={'2023':4}),row(scenario='null_only',years={'2050':None}),row(scenario='nan_only',years={'2050':float('nan')}),row(workspace_code='other',scenario='leak'),row(modelName='m',scenario='alias')]
        got = project(Scope('w','M','scenario'),rows)
        self.assertEqual((got.status,got.values,got.matched_rows,got.finite_rows),('ok',('s','s2'),4,2))
        self.assertEqual(project(Scope('w','M','year'),rows).values,('2020','2021','2023'))

    def test_all_units_deduplicate_options(self):
        self.assertEqual(project(Scope('w','M','variable'),[row(),row(unit='other')]).values,('v',))

    def test_exact_case_no_alias(self):
        self.assertEqual(project(Scope('w','m','scenario'),[row()]).status,'no_data')
        self.assertEqual(project(Scope('W','M','scenario'),[row()]).status,'unknown_workspace')

    def test_flat_legacy_map(self):
        r=row();del r['years'];r.update({'2020':0,'2021':None,2022:-3})
        self.assertEqual(project(Scope('w','M','year'),[r]).values,('2020','2022'))

    def test_matching_mixed_year_maps(self):
        self.assertEqual(project(Scope('w','M','year'),[row(**{'2020':0})]).values,('2020','2021'))

    def test_invalid_records_fail_closed(self):
        for bad in [None, row(years=[]),row(years={'2020':True}),row(years={'2020':'1'}),row(years={'2020':10**500}),row(years={'20':1}),row(years={2020:1,'2020':1}),row(**{'2020':1}),row(unit=None),row(variable=''),row(scenario='bad\nlabel')]:
            with self.subTest(bad=str(bad)[:100]):
                self.assertEqual(project(Scope('w','M','variable'),[row(),bad]).status,'invalid_row')

    def test_nonfinite_values_excluded(self):
        for v in [None,float('nan'),float('inf'),float('-inf')]:
            with self.subTest(v=v):
                self.assertEqual(project(Scope('w','M','year'),[row(years={'2020':v})]).status,'no_data')

    def test_no_data_is_not_source_unavailable(self):
        self.assertEqual(project(Scope('w','M','variable'),[]).status,'source_unavailable')
        self.assertEqual(project(Scope('w','M','variable'),[row(years={})]).status,'no_data')

    def test_option_limit(self):
        self.assertEqual(project(Scope('w','M','variable'),[row(variable=f'v{i}') for i in range(500)]).status,'ok')
        self.assertEqual(project(Scope('w','M','variable'),[row(variable=f'v{i}') for i in range(501)]).status,'option_limit')


class RoutingTests(unittest.TestCase):
    def setUp(self):
        self.m = FakeManager([row(),row(scenario='s2'),row(modelName='N',scenario='other')])
        self.q = question()
        self.follow = 'And which scenarios are available for the same model?'

    def test_same_model_and_state_preservation(self):
        a=self.m.turn(self.q); b=self.m.turn(self.follow,[(self.q,a)])
        self.assertIn('Available scenarios (2)',b)
        meta=self.m.last_route_decision['availability']
        self.assertEqual(meta['options'],['s','s2']);self.assertEqual(meta['filters'],{'workspace_code':'w','model':'M'})
        self.assertEqual(self.m.state.active_scope,{'model':'old'});self.assertEqual(self.m.state.response_scope_override,meta['filters']);self.assertIsNone(self.m.clarification_context);self.assertEqual(self.m.last_links,[])

    def test_no_cross_manager_history_reuse(self):
        a=self.m.turn(self.q); other=FakeManager([row()]);other.turn(self.follow,[(self.q,a)])
        self.assertEqual(other.last_route_decision['availability']['status'],'unresolved_scope')

    def test_missing_and_tampered_history(self):
        for history in [[], [('different','answer')],[(self.q,'forged')]]:
            m=FakeManager([row()]);m.turn(self.q);m.turn(self.follow,history)
            self.assertEqual(m.last_route_decision['availability']['status'],'unresolved_scope')

    def test_no_followup_chaining(self):
        a=self.m.turn(self.q);b=self.m.turn(self.follow,[(self.q,a)]);self.m.turn(self.follow,[(self.q,a),(self.follow,b)])
        self.assertEqual(self.m.last_route_decision['availability']['status'],'unresolved_scope')

    def test_no_stale_route_after_intervening_turn(self):
        a=self.m.turn(self.q); self.assertIsNone(self.m.turn('unrelated'));self.m.turn(self.follow,[(self.q,a)])
        self.assertEqual(self.m.last_route_decision['availability']['status'],'unresolved_scope')

    def test_no_reuse_of_empty_or_failed_projection(self):
        for rows in [[row(years={})],[],[row(unit=None)]]:
            m=FakeManager(rows);a=m.turn(self.q);m.turn(self.follow,[(self.q,a)])
            self.assertEqual(m.last_route_decision['availability']['status'],'unresolved_scope')

    def test_new_explicit_scope_replaces_only_availability_context(self):
        a=self.m.turn(self.q);q=question(model='N');b=self.m.turn(q,[(self.q,a)]);self.m.turn(self.follow,[(self.q,a),(q,b)])
        self.assertEqual(self.m.last_route_decision['availability']['options'],['other'])
        self.assertEqual(self.m.state.active_scope,{'model':'old'})

    def test_nonpresentable_model(self):
        self.m.turn(question(model='123'))
        self.assertEqual(self.m.last_route_decision['availability']['status'],'unpresentable_model')
        self.assertEqual(self.m.state.response_scope_override,{})

    def test_source_disappears_on_followup(self):
        a=self.m.turn(self.q);self.m.shared_resources['ts']=None;self.m.turn(self.follow,[(self.q,a)])
        self.assertEqual(self.m.last_route_decision['availability']['status'],'source_unavailable')

    def test_snapshot_rollback_marker(self):
        a=self.m.turn(self.q);snap=copy.deepcopy(self.m.last_route_decision);counter=self.m.current_turn
        self.m.turn('unrelated');self.m.last_route_decision=snap;self.m.current_turn=counter
        self.m.turn(self.follow,[(self.q,a)])
        self.assertEqual(self.m.last_route_decision['availability']['status'],'ok')

    def test_prior_scope_rejects_bad_metadata(self):
        a=self.m.turn(self.q);d=copy.deepcopy(self.m.last_route_decision);d['availability']['filters']['model']='N'
        self.assertIsNone(prior_scope(d,[(self.q,a)],2,'scenario'))

if __name__ == '__main__':
    unittest.main()
