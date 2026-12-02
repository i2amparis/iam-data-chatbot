import math
import unittest
from contextual_variable import replacement_target, replacement_scope, selected_rows

WIND = 'Capacity|Electricity|Wind'
PV = 'Capacity|Electricity|Solar|PV'
MER = 'GDP|MER'
PPP = 'GDP|PPP'


def row(variable=PV, *, region='EU', study='world-headed', model='GCAM', scenario='Baseline', unit='GW', years=None):
    return {'variable': variable, 'region': region, 'workspace_code': study, 'modelName': model,
            'scenario': scenario, 'unit': unit, 'years': {'2030': 10, '2040': 999, '2050': 20} if years is None else years}


def prior(variable=WIND, **kwargs):
    scope = {'action': 'query', 'variable': variable, 'region': 'EU', 'workspace_code': 'world-headed',
             'start_year': 2030, 'end_year': 2030, 'unit': 'GW', 'all_scenarios': True,
             'scenarios': ['Baseline'], 'result_models': ['TIAM_Grantham'], 'variable_candidates': [WIND]}
    scope.update(kwargs)
    return scope


def select(rows, scope):
    return selected_rows(rows, scope, finite=lambda x: isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x),
                         model_matches=lambda a,b: a.casefold() == b.casefold(), scenario_matches=lambda a,b: a.casefold() == b.casefold())


class Sprint3ASelectionTests(unittest.TestCase):
    def test_pv_preserves_measure(self):
        for prefix in ('Capacity', 'Capacity Additions', 'Secondary Energy'):
            self.assertEqual(replacement_target('Only solar PV instead.', prefix+'|Electricity|Wind'), prefix+'|Electricity|Solar|PV')

    def test_wind_reverse_preserves_measure(self):
        for prefix in ('Capacity', 'Capacity Additions', 'Secondary Energy'):
            self.assertEqual(replacement_target('Only wind instead.', prefix+'|Electricity|Solar|PV'), prefix+'|Electricity|Wind')
        self.assertIsNone(replacement_target('Only wind instead.', MER))
        self.assertIsNone(replacement_target('Only wind instead for India.', PV))

    def test_singleton_explicit_selection_stays_explicit(self):
        scope = replacement_scope(prior(models=['GCAM'], scenarios=['Baseline'], all_scenarios=False), PV)
        self.assertEqual(scope['model'], 'GCAM')
        self.assertEqual(scope['scenario'], 'Baseline')
        self.assertNotIn('model', replacement_scope(prior(model='GCAM', models=['GCAM'], observed_dimensions=['model']), PV))

    def test_gdp_switch_both_directions(self):
        self.assertEqual(replacement_target('Use PPP instead.', MER), PPP)
        self.assertEqual(replacement_target('Now use MER instead!', PPP), MER)
        self.assertIsNone(replacement_target('Use PPP instead.', WIND))

    def test_explicit_path(self):
        self.assertEqual(replacement_target('Use `GDP|PPP` instead.', MER), PPP)

    def test_other_followups_not_intercepted(self):
        for q in ('What does MER mean?', 'Now 2040 instead.', 'Use only the current policy scenario.', 'Only solar PV instead for India.', 'Compare with 2050 too.', 'Only GDP|PPP in India.'):
            self.assertIsNone(replacement_target(q, MER), q)

    def test_no_stale_result_filters_or_unit(self):
        old = prior(model='TIAM_Grantham', observed_dimensions=['model'], variables=[WIND])
        scope = replacement_scope(old, PV)
        for key in ('model', 'unit', 'variables', 'variable_candidates', 'scenarios', 'result_models'):
            self.assertNotIn(key, scope)
        self.assertEqual(scope['region'], 'EU')
        self.assertEqual(scope['start_year'], 2030)
        self.assertEqual(old['variable'], WIND)

    def test_explicit_filters_preserved(self):
        scope = replacement_scope(prior(models=['GCAM', 'E3ME'], scenarios=['Baseline'], all_scenarios=False), PV)
        self.assertEqual(scope['models'], ['GCAM', 'E3ME'])
        self.assertEqual(scope['scenarios'], ['Baseline'])
        self.assertFalse(scope['all_scenarios'])

    def test_exact_target_workspace_region_and_year(self):
        data = [row(), row(WIND), row('Capacity|Electricity|Solar'), row(study='other-study'), row(region='World'), row(years={'2040': 999})]
        got = select(data, replacement_scope(prior(), PV))
        self.assertEqual(len(got), 1)
        self.assertEqual(got[0]['years'], {'2030': 10})
        self.assertIn('2040', data[0]['years'])

    def test_observed_model_does_not_limit_target(self):
        data = [row(model='E3ME', scenario='Other')]
        self.assertEqual(len(select(data, replacement_scope(prior(), PV))), 1)

    def test_explicit_model_scenario_filter(self):
        data = [row(), row(model='E3ME'), row(scenario='Other')]
        scope = replacement_scope(prior(model='GCAM', scenarios=['Baseline'], all_scenarios=False), PV)
        self.assertEqual(len(select(data, scope)), 1)

    def test_discrete_years_and_regions(self):
        scope = replacement_scope(prior(regions=['EU','World'], start_year=2030, end_year=2050, requested_years=[2030,2050]), PV)
        got = select([row(), row(region='World'), row(region='IND')], scope)
        self.assertEqual({r['region'] for r in got}, {'EU','World'})
        self.assertTrue(all(set(r['years']) == {'2030','2050'} for r in got))

    def test_latest_recomputed(self):
        scope = replacement_scope(prior(start_year=-1, end_year=-1), PV)
        got = select([row(years={'2030': 1, '2050': None}), row(model='E3ME', years={'2040': 2})], scope)
        self.assertEqual(len(got), 1)
        self.assertEqual(got[0]['years'], {'2040': 2})

    def test_conflicting_cells_rejected(self):
        with self.assertRaises(ValueError):
            select([row(), row(years={'2030': 99})], replacement_scope(prior(), PV))


class Sprint3AManagerTests(unittest.TestCase):
    def manager(self, records, scope):
        from test_phase0_sprint2d import Sprint2DManagerTests
        mgr = Sprint2DManagerTests().manager(records)
        mgr.last_entities = scope
        return mgr

    def test_pv_followup_uses_new_variable_and_scope(self):
        from resolved_scope import has_numeric_result_table
        mgr = self.manager([row(WIND), row(), row(model='E3ME', scenario='Other'), row(study='other-study')], prior())
        answer = mgr.route_query('Only solar PV instead.')
        self.assertTrue(has_numeric_result_table(answer), answer)
        self.assertIn(PV, answer)
        self.assertNotIn(WIND, answer)
        self.assertEqual(mgr.last_entities['variable'], PV)
        self.assertEqual(mgr.last_entities['start_year'], 2030)
        self.assertEqual(mgr.last_entities['workspace_code'], 'world-headed')
        self.assertEqual(set(mgr.last_entities['result_models']), {'GCAM','E3ME'})
        self.assertEqual(mgr.last_route_decision['reason'], 'explicit contextual variable replacement')

    def test_wind_pv_wind_round_trip_reopens_observed_model_coverage(self):
        mgr = self.manager([row(WIND), row(WIND, model='TIAM_Grantham'), row(PV)], prior())
        mgr.route_query('Only solar PV instead.')
        self.assertEqual(mgr.last_entities['result_models'], ['GCAM'])
        self.assertIn('model', mgr.last_entities.get('observed_dimensions', []))
        answer = mgr.route_query('Only wind instead.')
        self.assertIn(WIND, answer)
        self.assertNotIn(PV, answer)
        self.assertEqual(mgr.last_entities['variable'], WIND)
        self.assertEqual(set(mgr.last_entities['result_models']), {'GCAM', 'TIAM_Grantham'})
        self.assertEqual(mgr.last_entities['workspace_code'], 'world-headed')
        self.assertEqual(mgr.last_entities['region'], 'EU')
        self.assertEqual(mgr.last_entities['start_year'], 2030)
        self.assertEqual(mgr.last_route_decision['reason'], 'explicit contextual variable replacement')

    def test_round_trip_retains_explicit_model_and_scenario(self):
        records = [row(v, model=m, scenario=s) for v in (WIND, PV) for m in ('GCAM','TIAM_Grantham') for s in ('Baseline','Other')]
        mgr = self.manager(records, prior(model='GCAM', scenario='Baseline', scenarios=['Baseline'], all_scenarios=False))
        for query, target in [('Only solar PV instead.', PV), ('Only wind instead.', WIND)]:
            answer = mgr.route_query(query)
            self.assertIn(target, answer)
            self.assertEqual(mgr.last_entities['result_models'], ['GCAM'])
            self.assertEqual(mgr.last_entities['scenarios'], ['Baseline'])
            self.assertNotIn('model', mgr.last_entities.get('observed_dimensions', []))
            self.assertNotIn('scenario', mgr.last_entities.get('observed_dimensions', []))

    def test_ppp_recalculates_unit(self):
        mgr = self.manager([row(MER, region='World', unit='old currency'), row(PPP, region='World', unit='new currency')], prior(MER, region='World', unit='old currency'))
        answer = mgr.route_query('Use PPP instead.')
        self.assertIn(PPP, answer)
        self.assertNotIn(MER, answer)
        self.assertEqual(mgr.last_entities['variable'], PPP)
        self.assertEqual(mgr.last_entities['unit'], 'new currency')

    def test_no_data_keeps_successful_scope(self):
        mgr = self.manager([row(WIND), row('Capacity|Electricity|Solar'), row(PV, study='other-study')], prior())
        answer = mgr.route_query('Only solar PV instead.')
        self.assertIn('No data found', answer)
        self.assertEqual(mgr.last_entities['variable'], WIND)
        self.assertEqual(mgr.response_entities()['variable'], PV)

    def test_discrete_scope_not_expanded(self):
        mgr = self.manager([row(WIND), row()], prior(start_year=2030, end_year=2050, requested_years=[2030,2050]))
        answer = mgr.route_query('Only solar PV instead.')
        self.assertIn(PV, answer)
        self.assertNotIn('2040', answer)
        self.assertNotIn('999', answer)
        self.assertEqual(mgr.last_entities['requested_years'], [2030,2050])
