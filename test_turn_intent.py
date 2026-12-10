"""Typed turn intent: one interpretation of a user turn (unit level)."""
import unittest

from turn_intent import (
    CALCULATE, COMPARE, ENUMERATE, EXISTENCE, EXPLAIN, RETRIEVE, UNKNOWN,
    TurnCatalogue, current_turn_intent, interpret_turn, turn_intent_scope,
)

CO2 = 'Emissions|CO2'
CATALOGUE = TurnCatalogue(
    variables=frozenset({CO2, 'Emissions|CO2|Energy', 'Emissions|CH4', 'Final Energy', 'Final Energy|Liquids',
                         'Capacity|Electricity|Wind', 'GDP|MER', 'Secondary Energy|Electricity'}),
    scenarios=frozenset({'Baseline', 'PR_Baseline', 'Baseline_HP', 'CP_EI', 'EUCHN_Baseline_V3'}),
    models=frozenset({'GCAM', 'gcam', 'OPEN-PROM 2.2', 'OSeMOSYS-GR'}),
    workspaces=frozenset({'net-zero', 'world-headed'}),
    regions=frozenset({'World', 'EU', 'CHN', 'JPN', 'IND', 'FRA', 'BRA', 'USA'}),
    units=frozenset({'Mt CO2/yr', 'EJ/yr', 'year'}),
)

B412 = ('Leave the Japan data aside. What does a missing observation mean in the Emissions|CO2 series '
        'for China in 2035? Explain the concept, not a value.')
B011 = 'What is the reported methane emissions for World during 2025? Keep the models separate.'
Q3 = 'Which scenarios have Emissions|CO2 data for World from model GCAM in the net-zero study?'
Q4 = ('In workspace world-headed, for model gcam, scenario Baseline, variable Emissions|CO2, region World, '
      'unit Mt CO2/yr, calculate the absolute change from 2030 to 2050.')


def read(text, previous=None):
    return interpret_turn(text, CATALOGUE, previous=previous)


class Operations(unittest.TestCase):
    def test_operation_table(self):
        cases = {
            B412: EXPLAIN,
            'What does an emissions trajectory represent?': EXPLAIN,
            'Explain the meaning of CO2 equivalent.': EXPLAIN,
            'For India in 2050, explain the meaning of Emissions|CO2 rather than retrieve data.': EXPLAIN,
            B011: RETRIEVE,
            'For World, report Emissions|CO2 in 2025 and state the source unit.': RETRIEVE,
            'What is the value of Emissions|CO2 for World in 2050?': RETRIEVE,
            'Does GCAM report Emissions|CO2 for World?': EXISTENCE,
            'Is there data for Final Energy in the EU?': EXISTENCE,
            Q3: ENUMERATE,
            'Which models report Emissions|CO2 for World?': ENUMERATE,
            Q4: CALCULATE,
            'How much did Emissions|CO2 change from 2030 to 2050 for gcam in the world-headed study?': CALCULATE,
            'Compare Emissions|CO2 in 2050 between Baseline and CP_EI for GCAM in the net-zero study.': COMPARE,
            'Hello there': UNKNOWN,
        }
        for text, operation in cases.items():
            with self.subTest(text=text):
                self.assertEqual(read(text).operation, operation)

    def test_numbers_requested_are_never_an_explanation(self):
        for text in (
            'Show Emissions|CO2 for World in 2050 and explain what it means.',
            'What is the value of Emissions|CO2 for China in 2035, and what does it represent?',
            'Give me the 2050 values of GDP|MER for India.',
        ):
            with self.subTest(text=text):
                self.assertNotEqual(read(text).operation, EXPLAIN)

    def test_explanation_ignores_position_years_and_scope(self):
        intent = read(B412)
        self.assertTrue(intent.no_values)
        self.assertEqual(intent.concept, 'missing observation')
        self.assertEqual(intent.scope['variable'].value, CO2)
        self.assertEqual(intent.scope['region'].value, 'CHN')

    def test_explicit_years_in_existence_are_values(self):
        self.assertEqual(read('What is the reported Final Energy for EU in 2040?').operation, RETRIEVE)


class Constraints(unittest.TestCase):
    def test_exclusion_is_recorded_and_never_selected(self):
        intent = read(B412)
        self.assertEqual(intent.excluded, {'region': ('JPN',)})
        self.assertNotIn('Japan', intent.routed_text)
        self.assertTrue(intent.is_excluded('region', 'Japan'))
        intent = read('Ignore France and explain what Emissions|CO2 means for India.')
        self.assertEqual(intent.excluded, {'region': ('FRA',)})
        self.assertEqual(intent.scope['region'].value, 'IND')

    def test_excluded_only_region_is_not_selected(self):
        intent = read('Leave Japan aside and focus on Emissions|CO2 in 2050.', previous={'region': 'JPN'})
        self.assertNotIn('region', intent.scope)

    def test_reset(self):
        intent = read('Now a separate question: wind capacity for Japan in 2040.',
                      previous={'variable': CO2, 'scenario': 'Baseline', 'model': 'GCAM'})
        self.assertEqual(intent.carry, 'reset')
        self.assertEqual(intent.routed_text, 'Wind capacity for Japan in 2040.')
        self.assertFalse([k for k, v in intent.scope.items() if v.source == 'inherited'])

    def test_follow_up_inherits_unless_typed(self):
        intent = read('And keep the same region but change the year to 2040.', previous={'region': 'World',
                                                                                         'variable': CO2})
        self.assertEqual(intent.carry, 'continue')
        self.assertEqual(intent.scope['region'].source, 'inherited')

    def test_grouping_is_an_output_instruction(self):
        intent = read(B011)
        self.assertEqual(intent.grouping, ('model',))
        self.assertEqual(intent.routed_text, 'What is the reported methane emissions for World during 2025?')
        self.assertIsNone(intent.enumerate)

    def test_summary_carries_no_user_text(self):
        summary = str(read(B412).summary())
        for word in ('Japan', 'China', 'Emissions', 'observation'):
            self.assertNotIn(word, summary)


class Scope(unittest.TestCase):
    def test_exact_scenario_versus_family(self):
        self.assertTrue(read(Q4).scope['scenario'].exact)
        family = read('Report Emissions|CO2 for China in 2035 under baseline scenarios.').scope['scenario']
        self.assertFalse(family.exact)

    def test_exact_scenario_called(self):
        intent = read('Show baseline results, but only the exact scenario called Baseline.')
        self.assertEqual(intent.operation, RETRIEVE)
        self.assertEqual((intent.scope['scenario'].value, intent.scope['scenario'].exact), ('Baseline', True))
        self.assertEqual(intent.unresolved, ('variable',))

    def test_labels_inside_study_or_model_codes_are_not_regions(self):
        intent = read('Within the world-headed study, list the years reported by OSeMOSYS-GR.')
        self.assertNotIn('region', intent.scope)

    def test_plain_words_are_not_units(self):
        self.assertNotIn('unit', read('Find Emissions|CO2 in Brazil for the year 2055.').scope)
        self.assertEqual(read(Q4).scope['unit'].value, 'Mt CO2/yr')


class ContextVar(unittest.TestCase):
    def test_scope_sets_and_restores(self):
        self.assertIsNone(current_turn_intent())
        intent = read(B011)
        with turn_intent_scope(intent):
            self.assertIs(current_turn_intent(), intent)
        self.assertIsNone(current_turn_intent())


if __name__ == '__main__':
    unittest.main()


class ManagerShadow(unittest.TestCase):
    """The manager records the intent; turns it does not settle are unchanged."""

    from test_natural_scientific_queries import ManagerRegressions as _Fixture
    setUpClass = classmethod(_Fixture.setUpClass.__func__)
    tearDownClass = classmethod(_Fixture.tearDownClass.__func__)
    ask = _Fixture.ask

    def test_intent_recorded_and_answers_unchanged(self):
        from unittest.mock import patch
        from test_natural_scientific_queries import Q2, Q3, Q4
        queries = (Q2, Q3, Q4, 'list models', 'Which scenarios have Emissions|CO2 data?')
        manager, with_intent = self.ask(*queries)
        self.assertIsNotNone(manager.last_turn_intent)
        with patch('manager.safe_interpret', return_value=None):
            manager, without = self.ask(*queries)
        self.assertIsNone(manager.last_turn_intent)
        self.assertEqual(with_intent, without)


class ManagerExplanations(unittest.TestCase):
    """Commit 2: an explanation never returns numbers, wherever its wording sits."""

    from test_natural_scientific_queries import ManagerRegressions as _Fixture
    setUpClass = classmethod(_Fixture.setUpClass.__func__)
    tearDownClass = classmethod(_Fixture.tearDownClass.__func__)
    ask = _Fixture.ask

    CONCEPT = ('Leave the USA data aside. What does a missing observation mean in the Emissions|CO2 series '
               'for World in 2050? Explain the concept, not a value.')

    def assert_no_numbers(self, answer):
        self.assertNotIn('| Year | Value', answer)
        self.assertNotRegex(answer, r'\b45595|\b42106|\b28518')

    def test_concept_in_a_fresh_session(self):
        manager, (answer,) = self.ask(self.CONCEPT)
        self.assertIn('### Missing observations', answer)
        self.assertIn('Left aside as requested: region `USA`', answer)
        self.assertIn('no values were retrieved', answer)
        self.assert_no_numbers(answer)
        self.assertEqual(manager.last_route_decision['agent'], 'general_qa')

    def test_concept_after_data_turns_uses_no_stale_selection(self):
        manager, answers = self.ask(
            'What are the Emissions|CO2 values for World in 2050 for model GCAM, scenario Baseline, in the net-zero study?',
            self.CONCEPT,
        )
        self.assertIn('45595', answers[0])
        self.assert_no_numbers(answers[1])
        self.assertNotIn('Latest successful numeric scope', answers[1])

    def test_open_concept_goes_to_general_qa_never_data(self):
        for text in ('What does an emissions trajectory represent?',
                     'For World in 2050, explain the meaning of Emissions|CO2 rather than retrieve data.'):
            with self.subTest(text=text):
                manager, (answer,) = self.ask(text)
                self.assertEqual(manager.last_route_decision['agent'], 'general_qa')
                self.assert_no_numbers(answer)

    def test_numeric_questions_keep_their_answers(self):
        from test_natural_scientific_queries import Q2
        manager, (answer,) = self.ask(Q2)
        self.assertIn('45595.44866', answer)

    def test_existing_bounded_explanations_unchanged(self):
        from unittest.mock import patch
        queries = ('What are the Emissions|CO2 values for World in 2050 for model GCAM, scenario Baseline, in the '
                   'net-zero study?', 'Why are some values missing?', 'What does GDP|MER mean?',
                   'What does Emissions|CO2 mean?')
        _, with_intent = self.ask(*queries)
        with patch('manager.safe_interpret', return_value=None):
            _, without = self.ask(*queries)
        self.assertEqual(with_intent, without)


class ManagerExclusionsAndReset(unittest.TestCase):
    """Commit 3: an excluded entity is never selected; a reset carries nothing."""

    from test_natural_scientific_queries import ManagerRegressions as _Fixture
    setUpClass = classmethod(_Fixture.setUpClass.__func__)
    tearDownClass = classmethod(_Fixture.tearDownClass.__func__)
    ask = _Fixture.ask

    FIRST = 'Show Emissions|CO2 for USA in 2050 in the net-zero study.'

    def region(self, manager):
        return (manager.response_entities() or {}).get('region')

    def test_reset_turn_equals_a_fresh_question(self):
        question = 'Emissions|CO2 values for World in 2030 for model GCAM in the net-zero study.'
        manager, answers = self.ask(self.FIRST, 'Now a separate question: ' + question)
        self.assertEqual(manager.last_turn_intent.carry, 'reset')
        _, (fresh,) = self.ask(question)
        self.assertEqual(answers[-1], fresh)

    def test_excluded_region_is_not_carried(self):
        manager, answers = self.ask(self.FIRST, 'Leave the USA data aside. What about 2030?')
        self.assertNotEqual(self.region(manager), 'USA')
        self.assertNotIn('in USA', answers[-1])

    def test_excluded_region_is_not_selected_from_the_text(self):
        manager, (answer,) = self.ask('Leave the USA data aside and show Emissions|CO2 for World in 2050 '
                                      'in the net-zero study.')
        self.assertEqual(self.region(manager), 'World')
        data, _, note = answer.partition('Left aside as requested')
        self.assertNotIn('USA', data)
        self.assertIn('region `USA`', note)

    def test_legitimate_follow_up_still_inherits(self):
        manager, answers = self.ask(self.FIRST, 'And in 2030?')
        self.assertEqual(self.region(manager), 'USA')
        self.assertEqual(manager.last_turn_intent.carry, 'none')


class ManagerValuesVersusAvailability(unittest.TestCase):
    """Commit 4: a request for values is answered with values, not yes/no."""

    from test_natural_scientific_queries import ManagerRegressions as _Fixture
    setUpClass = classmethod(_Fixture.setUpClass.__func__)
    tearDownClass = classmethod(_Fixture.tearDownClass.__func__)
    ask = _Fixture.ask

    def test_reported_values_question_returns_values(self):
        manager, (answer,) = self.ask(
            'What is the reported Emissions|CO2 for USA during 2050 in the net-zero study? Keep the models separate.')
        self.assertFalse(answer.lstrip().startswith(('Yes.', 'No.')))
        self.assertIn('4,000', answer)
        self.assertEqual(manager.last_turn_intent.grouping, ('model',))

    def test_existence_questions_keep_yes_no(self):
        _, (answer,) = self.ask('Is Emissions|CO2 reported for USA?')
        self.assertTrue(answer.startswith('Yes.'))

    def test_listing_questions_keep_lists(self):
        _, (answer,) = self.ask('Which scenarios have Emissions|CO2 data for USA?')
        self.assertIn('CP_EI', answer)
        self.assertNotIn('4,000', answer)


class ManagerExactScenario(unittest.TestCase):
    """Commit 6: an exactly named scenario is never widened to its family."""

    from test_natural_scientific_queries import ManagerRegressions as _Fixture
    setUpClass = classmethod(_Fixture.setUpClass.__func__)
    tearDownClass = classmethod(_Fixture.tearDownClass.__func__)
    ask = _Fixture.ask

    def test_exact_scenario_without_variable_asks_and_lists_studies(self):
        manager, (answer,) = self.ask('Show baseline results, but only the exact scenario called Baseline.')
        self.assertIn('exact scenario `Baseline` only', answer)
        self.assertIn('`PR_Baseline`', answer.split('are not included')[0])
        self.assertIn('`net-zero`', answer)
        self.assertIn('`world-headed`', answer)
        self.assertNotIn('45595', answer)
        self.assertEqual(manager.last_route_decision['reason'], 'exact scenario named without a variable')

    def test_unknown_exact_code_substitutes_nothing(self):
        _, (answer,) = self.ask('Show results only for the exact scenario called Baseline_Z.')
        self.assertIn('No loaded record has the scenario code `Baseline_Z`', answer)
        self.assertNotIn('PR_Baseline', answer)

    def test_exact_scenario_with_variable_shows_only_that_code(self):
        _, (answer,) = self.ask('Show Emissions|CO2 for World in 2050, scenario Baseline, in the world-headed study.')
        self.assertNotIn('PR_Baseline', answer)
        self.assertIn('45,595', answer)

    def test_family_wording_keeps_the_family(self):
        _, (answer,) = self.ask('Show Emissions|CO2 for World in 2050 for all baseline scenarios '
                                'in the world-headed study.')
        self.assertIn('PR_Baseline', answer)

    def test_called_code_excludes_sentence_punctuation(self):
        intent = read('Only the exact scenario called Baseline.')
        self.assertEqual(intent.scope['scenario'].value, 'Baseline')


class ScenarioCodeCase(unittest.TestCase):
    """A verbatim code wins over a case variant; a case variant of a family
    label is read as the family, as routing reads it."""

    WITH_LOWER = TurnCatalogue(**{**CATALOGUE.__dict__,
                                  'scenarios': CATALOGUE.scenarios | {'baseline'}})

    def test_typed_codes_prefer_verbatim_case_whatever_the_set_order(self):
        from natural_scientific import typed_codes
        for values in (['baseline', 'Baseline', 'PR_Baseline'], ['Baseline', 'baseline', 'PR_Baseline']):
            with self.subTest(values=values):
                self.assertEqual(typed_codes('scenario Baseline', values, label='scenario')[0][0], 'Baseline')
                self.assertEqual(typed_codes('scenario baseline', values, label='scenario')[0][0], 'baseline')

    def test_exact_and_family_scenario_readings(self):
        cases = {
            'Show Emissions|CO2 for World in 2050, scenario Baseline.': ('Baseline', True),
            'Report Final Energy|Liquids for EU in 2025 under baseline scenarios.': ('Baseline', False),
            'Show Emissions|CO2 for World in 2050 for all baseline scenarios.': ('Baseline', False),
        }
        for text, expected in cases.items():
            with self.subTest(text=text):
                scope = interpret_turn(text, self.WITH_LOWER).scope['scenario']
                self.assertEqual((scope.value, scope.exact), expected)


class ManagerModelExclusion(unittest.TestCase):
    """An excluded model family is never selected; a follow-up that only
    leaves a model aside names the other models and retrieves nothing."""

    from test_natural_scientific_queries import ManagerRegressions as _Fixture
    setUpClass = classmethod(_Fixture.setUpClass.__func__)
    tearDownClass = classmethod(_Fixture.tearDownClass.__func__)
    ask = _Fixture.ask

    FIRST = 'Show Emissions|CO2 for World in 2050 in the world-headed study.'

    def test_excluded_model_without_a_named_model_retrieves_nothing(self):
        manager, (_, answer) = self.ask(self.FIRST, 'Ignore GCAM and show the same for the other models.')
        self.assertIn('Left aside as requested: model `GCAM`', answer)
        self.assertNotRegex(answer, r'\|\s*-?[\d,]+(?:\.\d+)?\s*\|')
        self.assertNotIn('|Other', answer)
        self.assertEqual(manager.last_route_decision['reason'], 'model exclusion needs a named model')
        remaining = answer.split('other models of the previous result are', 1)[-1]
        self.assertNotIn('GCAM', remaining.split('Name one')[0])

    def test_naming_the_model_to_show_still_retrieves(self):
        manager, (_, answer) = self.ask(self.FIRST, 'Ignore GCAM and show Emissions|CO2 for World in 2050 '
                                                    'for model MUSE in the world-headed study.')
        self.assertNotEqual(manager.last_route_decision['reason'], 'model exclusion needs a named model')
        # The enforced exclusion is stated with the values.
        self.assertIn('Left aside as requested: model `GCAM`', answer)
        self.assertIn('29,678', answer)

    def test_remaining_models_exclude_the_whole_family(self):
        _, (_, answer) = self.ask(self.FIRST, 'Ignore GCAM and show the same for the other models.')
        self.assertIn('`MUSE`', answer.split('other models of the previous result are', 1)[-1])

    def test_region_exclusions_are_unaffected(self):
        manager, (_, answer) = self.ask('Show Emissions|CO2 for USA in 2050 in the net-zero study.',
                                        'Leave USA aside and give me World in 2050 instead.')
        self.assertNotEqual(manager.last_route_decision['reason'], 'model exclusion needs a named model')
        self.assertIn('45,595', answer)


class ExclusionLabelCase(unittest.TestCase):
    def test_excluded_label_keeps_the_typed_case_whatever_the_set_order(self):
        for typed, expected in (('GCAM', 'GCAM'), ('gcam', 'gcam'), ('Gcam', 'GCAM')):
            with self.subTest(typed=typed):
                intent = read(f'Ignore {typed} and show the same for the other models.')
                self.assertEqual(dict(intent.excluded), {'model': (expected,)})
