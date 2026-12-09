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
