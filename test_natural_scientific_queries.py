"""Natural-language scientific query correctness (2026-12-09 production regressions).

Four questions asked on the deployed service (be86ae3) were answered wrongly:
Q1 a scenario comparison became a model-availability list; Q2 a value question
became an availability list; Q4 "calculate the absolute change" missed the
calculation engine, refined Emissions|CO2 to a Land-Use Change variable and,
when the variable was right, widened Baseline to PR_Baseline. Q3 was correct.

Fixture labels and modelIds are copied from the live cache
(cache/_6c67a8088e5e86bc.json); fixture years copy the real endpoint values of
the series used by Q1, Q2 and Q4, other values are fixture values. The real
cache suite (test_natural_scientific_real_data.py) asks the exact production questions and recomputes the
expected numbers from the raw records (skipped without a cache or with
IAM_SKIP_REAL_DATA_TESTS=1).
"""
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

import model_aliases
from canonical_aliases import (
    exact_catalogue_variables_in_query,
    exact_scenario_request,
    exact_scenario_scope,
    preferred_variable_from_query,
    scenario_family_members,
    scenario_family_phrasing,
    scenario_in_family,
)
from canonical_identity import SourceIdentityIndex
from natural_scientific import natural_scientific
from query_plan import build_query_plan
from scientific_intent import natural_operation

Q1 = ('Compare CO2 emissions in 2050 between the Baseline and CP_EI scenarios for the GCAM model in the '
      'net-zero study. What is the percentage reduction?')
Q2 = 'What are the Emissions|CO2 values for World in 2050 for model GCAM, scenario Baseline, in the net-zero study?'
Q3 = 'Which scenarios have Emissions|CO2 data for World from model GCAM in the net-zero study?'
Q4 = ('In workspace world-headed, for model gcam, scenario Baseline, variable Emissions|CO2, region World, '
      'unit Mt CO2/yr, calculate the absolute change from 2030 to 2050.')
# The data-path wording that returned Baseline and PR_Baseline with a median change.
Q4_DATA_VARIANT = ('Show Emissions|CO2 for World from 2030 to 2050 for model gcam, scenario Baseline, '
                   'in workspace world-headed.')
Q4_EXPECTED = 3488.7565757241027  # 45595.4486586954 - 42106.6920829713, gcam (42088) / Baseline

CO2 = 'Emissions|CO2'
LAND_USE = 'Emissions|CO2|AFOLU|Land|Land Use and Land-Use Change'
CATALOGUE = ['GCAM', 'GCAM-PR 5.3', 'MUSE']


def rec(ws, model, model_id, result_id, scenario, variable=CO2, region='World', unit='Mt CO2/yr', years=None):
    return {'workspace_code': ws, 'modelName': model, 'modelId': model_id, 'resultId': result_id,
            'scenario': scenario, 'variable': variable, 'region': region, 'unit': unit,
            'years': years if years is not None else {'2030': 1.0, '2050': 2.0}, 'study': 's'}


def fixture_records():
    return [
        rec('net-zero', 'GCAM', 96558, 1279881, 'Baseline', years={'2030': -100.0, '2050': 45595.44866}),
        rec('net-zero', 'GCAM', 96558, 1280371, 'CP_EI', years={'2030': 37516.0, '2050': 28518.53779}),
        rec('net-zero', 'GCAM', 96558, 9001, 'CP_EI', region='USA', years={'2030': 5000.0, '2050': 4000.0}),
        rec('world-headed', 'gcam', 42088, 430960, 'Baseline',
            years={'2030': 42106.6920829713, '2050': 45595.4486586954}),
        rec('world-headed', 'gcam', 42088, 9002, 'PR_Baseline', years={'2030': 42663.0, '2050': 46979.0}),
        rec('world-headed', 'gcam', 42088, 9003, 'Baseline', variable=LAND_USE, years={'2030': 1.0, '2050': 2.0}),
        rec('world-headed', 'gcam', 42088, 9004, 'Baseline', variable='Emissions|CO2|Energy|Supply',
            years={'2030': 10.0, '2050': 12.0}),
        rec('world-headed', 'MUSE', 1, 9005, 'baseline', years={'2030': 30000.0, '2050': 29678.0}),
    ]


class NaturalOperationRecognition(unittest.TestCase):
    def test_supported_calculation_wording(self):
        cases = {
            Q4: ('absolute_change', (2030, 2050)),
            'what is the absolute change from 2030 to 2050': ('absolute_change', (2030, 2050)),
            'how much did emissions change from 2030 to 2050?': ('absolute_change', (2030, 2050)),
            'what is the percentage change from 2030 to 2050?': ('percentage_change', (2030, 2050)),
            'calculate the change from 2030 to 2050': ('change_unspecified', (2030, 2050)),
            Q2: ('value', (2050,)),
            'what are the values in 2030 and 2050?': ('value', (2030, 2050)),
            Q1: ('scenario_percentage_difference', (2050,)),
        }
        for text, (operation, years) in cases.items():
            with self.subTest(text=text):
                found = natural_operation(text)
                self.assertEqual((found.operation, found.years), (operation, years))

    def test_reversed_years_are_kept_for_the_engine_to_reject(self):
        self.assertEqual(natural_operation('absolute change from 2050 to 2030').years, (2050, 2030))

    def test_how_much_with_percent_is_not_absolute(self):
        found = natural_operation('how much did emissions change in percent from 2030 to 2050')
        self.assertNotEqual(getattr(found, 'operation', None), 'absolute_change')

    def test_availability_and_plain_questions_are_not_calculations(self):
        for text in (Q3, 'Which models report Emissions|CO2?', 'What is a baseline scenario?',
                     'How much electricity does India have?'):
            with self.subTest(text=text):
                self.assertIsNone(natural_operation(text))


class ExactVariableResolution(unittest.TestCase):
    VARIABLES = [CO2, LAND_USE, 'Emissions|CO2|Energy', 'Emissions|CO2|Energy|Supply']

    def test_named_variable_is_not_replaced_by_a_child(self):
        self.assertEqual(preferred_variable_from_query(Q4, self.VARIABLES), CO2)

    def test_longest_exact_path_wins(self):
        self.assertEqual(preferred_variable_from_query('Emissions|CO2|Energy|Supply in World', self.VARIABLES),
                         'Emissions|CO2|Energy|Supply')
        self.assertEqual(exact_catalogue_variables_in_query('Emissions|CO2|Energy for World', self.VARIABLES),
                         ['Emissions|CO2|Energy'])

    def test_calculation_words_do_not_refine(self):
        for text in ('absolute change in CO2 emissions from 2030 to 2050',
                     'percentage difference of CO2 emissions', 'calculate the reduction in CO2 emissions'):
            with self.subTest(text=text):
                self.assertEqual(preferred_variable_from_query(text, self.VARIABLES), CO2)

    def test_requested_refinement_is_kept(self):
        self.assertEqual(preferred_variable_from_query('CO2 emissions from energy supply', self.VARIABLES),
                         'Emissions|CO2|Energy|Supply')

    def test_one_word_catalogue_name_is_an_ordinary_word(self):
        # Benchmark 500 B042-B049: "GDP at market exchange rates" is GDP|MER, not the variable "GDP".
        variables = ['GDP', 'GDP|MER', 'GDP|PPP']
        self.assertEqual(preferred_variable_from_query('report GDP at market exchange rates in 2045', variables),
                         'GDP|MER')

    def test_explicit_follow_up_refinement_is_kept(self):
        # A rewritten follow-up ("only electricity" + the carried variable) may narrow it.
        variables = ['Final Energy|Industry', 'Final Energy|Industry|Electricity', 'Final Energy|Industry|Gases']
        self.assertEqual(preferred_variable_from_query('only electricity variable Final Energy|Industry region World',
                                                       variables), 'Final Energy|Industry|Electricity')

    def test_partial_path_is_not_an_exact_match(self):
        self.assertEqual(exact_catalogue_variables_in_query('Emissions|CO2|Ener', self.VARIABLES), [])


class ExactScenarioResolution(unittest.TestCase):
    AVAILABLE = ['Baseline', 'PR_Baseline', 'CP_EI', 'Unharmonised baseline']

    def test_typed_code_is_exact(self):
        for text in (Q4, 'the Baseline scenario', Q1):
            with self.subTest(text=text):
                self.assertTrue(exact_scenario_request(text, 'Baseline', self.AVAILABLE))

    def test_family_wording_keeps_the_family(self):
        for text in ('all baseline scenarios', 'the Baseline scenarios', 'under baseline', 'business as usual'):
            with self.subTest(text=text):
                self.assertFalse(exact_scenario_request(text, 'Baseline', self.AVAILABLE))
        self.assertTrue(scenario_family_phrasing('every baseline variant', 'Baseline'))

    def test_exact_scope_stops_family_expansion(self):
        with exact_scenario_scope(Q4, self.AVAILABLE):
            self.assertFalse(scenario_in_family('PR_Baseline', 'Baseline'))
            self.assertEqual(scenario_family_members('Baseline', self.AVAILABLE), [])
        # Outside the scope the family is unchanged.
        self.assertTrue(scenario_in_family('PR_Baseline', 'Baseline'))
        with exact_scenario_scope('all baseline scenarios', self.AVAILABLE):
            self.assertEqual(scenario_family_members('Baseline', self.AVAILABLE),
                             ['Baseline', 'PR_Baseline', 'Unharmonised baseline'])

    def test_rewritten_question_does_not_override_the_users_turn(self):
        # Benchmark 500 B422-B495: a carried family is spelled "scenario Baseline" in rewrites.
        with exact_scenario_scope('Now a separate question: solar capacity for Greece in 2030.', self.AVAILABLE,
                                  user_turn=True):
            with exact_scenario_scope('solar capacity scenario Baseline region Greece', self.AVAILABLE):
                self.assertTrue(scenario_in_family('PR_Baseline', 'Baseline'))
        with exact_scenario_scope(Q4, self.AVAILABLE, user_turn=True):
            with exact_scenario_scope('rewritten without the scenario', self.AVAILABLE):
                self.assertFalse(scenario_in_family('PR_Baseline', 'Baseline'))

    def test_missing_code_is_not_exact(self):
        # A family label that is not a code of the data stays a family.
        self.assertFalse(exact_scenario_request('scenario Baseline', 'Baseline', ['PR_Baseline']))


class NumericVersusAvailabilityPlan(unittest.TestCase):
    def test_values_for_explicit_years_are_not_availability(self):
        for text in (Q1, Q2, Q4, 'What are the values in 2030 and 2050?', 'What is the value in 2050?'):
            with self.subTest(text=text):
                self.assertNotEqual(build_query_plan(text).intent, 'availability')

    def test_availability_questions_stay_availability(self):
        cases = {Q3: ('scenario',), 'Which scenarios have data?': ('scenario',),
                 'What models report Emissions|CO2 for World?': ('model',),
                 'What regions are covered?': ('region',)}
        for text, targets in cases.items():
            with self.subTest(text=text):
                plan = build_query_plan(text)
                self.assertEqual((plan.intent, plan.availability_targets), ('availability', targets))

    def test_what_alone_is_not_availability(self):
        self.assertEqual(build_query_plan('What is the reported value for Greece in 2030?').intent, 'answer')


class NaturalScopeReading(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.index = SourceIdentityIndex.capture(fixture_records())

    def read(self, text):
        return natural_scientific(text, self.index)

    def test_q4_binds_the_exact_series(self):
        found = self.read(Q4)
        self.assertEqual(found.kind, 'requests')
        (request,) = found.requests
        self.assertEqual(request.scope, {'workspace_code': 'world-headed', 'modelName': 'gcam', 'scenario': 'Baseline',
                                         'variable': CO2, 'region': 'World', 'unit': 'Mt CO2/yr'})
        self.assertEqual((request.intent.operation, request.intent.start_year, request.intent.end_year),
                         ('absolute_change', 2030, 2050))

    def test_q2_value_with_the_only_recorded_unit_disclosed(self):
        found = self.read(Q2)
        (request,) = found.requests
        self.assertEqual(request.scope['scenario'], 'Baseline')
        self.assertEqual(request.scope['workspace_code'], 'net-zero')
        self.assertTrue(any('only recorded unit' in note for note in found.notes))

    def test_q1_does_not_assume_a_region_or_compute_a_percentage(self):
        found = self.read(Q1)
        self.assertEqual(found.kind, 'clarify')
        self.assertFalse(found.requests)
        self.assertIn('not a supported scientific operation', found.message)
        self.assertIn('region', found.message)
        self.assertIn('`USA`', found.message)

    def test_missing_study_lists_the_distinct_source_models(self):
        found = self.read(Q4.replace('In workspace world-headed, for model', 'For model'))
        self.assertEqual(found.kind, 'clarify')
        self.assertIn('42088', found.message)
        self.assertIn('96558', found.message)

    def test_missing_and_unknown_scenario_ask(self):
        found = self.read(Q4.replace('scenario Baseline, ', ''))
        self.assertEqual(found.kind, 'clarify')
        self.assertIn('scenario', found.message)
        found = self.read(Q4.replace('scenario Baseline', 'scenario Baseline_X'))
        self.assertIn('`Baseline_X` is not one', found.message)

    def test_two_scenarios_for_a_change_ask(self):
        found = self.read(Q4.replace('scenario Baseline', 'scenarios Baseline and PR_Baseline'))
        self.assertEqual(found.kind, 'clarify')
        self.assertIn('one scenario', found.message)

    def test_unknown_unit_asks(self):
        found = self.read(Q4.replace('unit Mt CO2/yr', 'unit Gt CO2/yr'))
        self.assertEqual(found.kind, 'clarify')
        self.assertIn('unit', found.message)

    def test_change_without_absolute_or_percentage_asks(self):
        found = self.read(Q4.replace('calculate the absolute change', 'calculate the change'))
        self.assertEqual(found.kind, 'clarify')
        self.assertIn('absolute change', found.message)
        self.assertFalse(found.requests)

    def test_unscoped_questions_keep_their_routes(self):
        for text in (Q3, 'How much electricity does India have?',
                     'What are the values in 2030 and 2050?'):
            with self.subTest(text=text):
                self.assertIsNone(self.read(text))


class ManagerRegressions(unittest.TestCase):
    """The production questions through the /query manager, LLM disabled."""

    @classmethod
    def setUpClass(cls):
        from runtime_context import build_runtime_context
        cls._saved = (dict(model_aliases._CATALOGUE_FAMILY_DISPLAY), set(model_aliases._CATALOGUE_NUMERIC_NAMES))
        cls._tmp = tempfile.TemporaryDirectory()
        cls.resources = build_runtime_context(
            models=[{'modelName': name} for name in CATALOGUE], ts=fixture_records(), vector_store=None,
            env={'OPENAI_API_KEY': 'test'}, metadata_cache_file=str(Path(cls._tmp.name) / 'metadata.pkl'),
        )
        model_aliases.register_model_display_names(CATALOGUE)

    @classmethod
    def tearDownClass(cls):
        cls._tmp.cleanup()
        model_aliases._CATALOGUE_FAMILY_DISPLAY.clear()
        model_aliases._CATALOGUE_FAMILY_DISPLAY.update(cls._saved[0])
        model_aliases._CATALOGUE_NUMERIC_NAMES.clear()
        model_aliases._CATALOGUE_NUMERIC_NAMES.update(cls._saved[1])

    def ask(self, *queries):
        from manager import MultiAgentManager
        failing = MagicMock(side_effect=RuntimeError('LLM disabled'))
        self.resources['router_llm'] = failing
        with patch('manager.ChatOpenAI', return_value=failing), patch('query_extractor.ChatOpenAI', return_value=failing):
            manager = MultiAgentManager(self.resources, streaming=False)
            answers = []
            for query in queries:
                answers.append(manager.route_query(query))
        return manager, answers

    def assert_q4(self, manager, answer):
        self.assertIn('Absolute change (end minus start), 2030–2050: 3488.7565757241027 Mt CO2/yr', answer)
        scientific = manager.last_route_decision['scientific']
        self.assertEqual(scientific['result']['value'], Q4_EXPECTED)
        identity = scientific['resolved_source_identity']
        self.assertEqual((identity['modelName'], identity['modelId'], identity['scenario'], identity['variable']),
                         ('gcam', '42088', 'Baseline', CO2))
        self.assertNotIn('PR_Baseline', answer)
        self.assertNotIn('Land-Use Change', answer)

    def test_q4_fresh_session(self):
        manager, (answer,) = self.ask(Q4)
        self.assert_q4(manager, answer)

    def test_q2_value_not_availability(self):
        manager, (answer,) = self.ask(Q2)
        self.assertIn('Value in 2050: 45595.44866 Mt CO2/yr', answer)
        self.assertNotIn('Availability', answer)
        self.assertEqual(manager.last_route_decision['scientific']['resolved_source_identity']['modelId'], '96558')

    def test_q3_availability_unchanged(self):
        _, (answer,) = self.ask(Q3)
        self.assertIn('Scenarios (2):** Baseline, CP_EI', answer)

    def test_q1_no_model_list_no_percentage_no_world(self):
        manager, (answer,) = self.ask(Q1)
        self.assertNotIn('Models covering', answer)
        self.assertIn('not a supported scientific operation', answer)
        self.assertNotIn('%', answer)
        self.assertEqual(manager.last_route_decision['agent'], 'scientific_pending')

    def test_q1_with_region_reports_inputs_only(self):
        _, (answer,) = self.ask(Q1.replace('net-zero study.', 'net-zero study for World.'))
        self.assertIn('Value in 2050: 45595.44866 Mt CO2/yr', answer)
        self.assertIn('Value in 2050: 28518.53779 Mt CO2/yr', answer)
        self.assertIn('no difference was calculated', answer)
        self.assertNotIn('%', answer)

    def test_scenario_comparison_of_one_model(self):
        _, (answer,) = self.ask('Compare Emissions|CO2 in 2050 for World between the Baseline and CP_EI scenarios '
                                'for the GCAM model in the net-zero study.')
        self.assertIn('28518.53779', answer)
        self.assertIn('45595.44866', answer)
        self.assertNotIn('Models covering', answer)

    def test_inherited_context_does_not_change_the_answers(self):
        manager, answers = self.ask(
            'In workspace world-headed, which models have Emissions|CO2 data for World?', Q3, Q2, Q4, Q1)
        self.assertIn('Scenarios (2):** Baseline, CP_EI', answers[1])
        self.assertIn('Value in 2050: 45595.44866', answers[2])
        self.assertIn('3488.7565757241027', answers[3])
        self.assertIn('not a supported scientific operation', answers[4])

    def test_data_variant_uses_the_exact_scenario(self):
        manager, (answer,) = self.ask(Q4_DATA_VARIANT)
        self.assertNotIn('PR_Baseline', answer)
        self.assertNotIn('median', answer.lower())
        self.assertIn('45,595', answer)

    def test_family_request_still_expands(self):
        _, (answer,) = self.ask('Show Emissions|CO2 for World from 2030 to 2050 for model gcam in workspace '
                                'world-headed, all baseline scenarios.')
        self.assertIn('PR_Baseline', answer)
        self.assertIn('Baseline', answer)

    def test_percentage_change_is_not_substituted(self):
        manager, (answer,) = self.ask(Q4.replace('absolute change', 'percentage change'))
        self.assertIn('Percentage change', answer)
        self.assertNotIn('Absolute change', answer)
        self.assertEqual(manager.last_route_decision['scientific']['operation'], 'percentage_change')

    def test_strict_template_unchanged(self):
        manager, (answer,) = self.ask(
            'In workspace world-headed, for model gcam, scenario Baseline, variable Emissions|CO2, region World, '
            'in source unit Mt CO2/yr: What is the absolute change from 2030 to 2050?')
        self.assert_q4(manager, answer)
        self.assertNotIn('Read as:', answer)


if __name__ == '__main__':
    unittest.main()
