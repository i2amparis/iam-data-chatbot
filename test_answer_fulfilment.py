"""Answer fulfilment diagnostics: requested operation versus delivered response."""
import unittest
from unittest.mock import patch

import answer_fulfilment as af
from test_turn_intent import B412, CATALOGUE, Q4, read
from turn_intent import TurnCatalogue, interpret_turn

TABLE = ("### Emissions|CO2 in World\n\n**GCAM - Baseline**\n| Year | Value | Unit |\n|------|-------|------|\n"
         "| 2050 | 45,595 | Mt CO2/yr |\n")
DATA = {"agent": "data_query", "reason": "data request"}
YES = ("Yes. The loaded IAM PARIS results reports `Emissions|CH4` for region `FRA (France)` "
       "(runtime model label(s): OPEN-PROM 2.2).")
FAMILY_LIST = ("I found scenarios matching your request like Ambitious transformation baseline, Baseline, "
               "Baseline (Paper), Baseline_HP and 12 more. Ask for a variable under any of these scenarios.")


class Delivered(unittest.TestCase):
    def test_classification_table(self):
        cases = [
            (TABLE, DATA, None, af.VALUES),
            (YES, DATA, None, af.EXISTENCE_ANSWER),
            (FAMILY_LIST, {"agent": "data_query", "reason": "scenario availability request"}, None, af.CATALOGUE),
            ("Absolute change (end minus start), 2030–2050: 3488.7 Mt CO2/yr.",
             {"agent": "scientific_calculation",
              "reason": "scientific intent recognized; exact binding: bound; calculation: ok; operation: absolute_change"},
             None, af.VALUES),
            ("Recognized scientific operation: value. Exact series binding did not succeed (no_match).",
             {"agent": "scientific_pending",
              "reason": "scientific intent recognized; exact binding: no_match; calculation: no_match; operation: value"},
             None, af.NO_DATA),
            ("A missing observation means the model did not report that year.",
             {"agent": "general_qa", "reason": "bounded scientific explanation"}, None, af.EXPLANATION),
            ("Please choose a study before I return numeric results.", DATA, None, af.CLARIFICATION),
            ("You asked for the exact scenario `Baseline` only. Which variable?",
             {"agent": "data_query", "reason": "exact scenario named without a variable"}, None, af.CLARIFICATION),
            ("I could not find data for `Emissions|CO2` in `XYZ`.", DATA, None, af.NO_DATA),
            ("Left aside as requested: model `GCAM`. No values were retrieved.",
             {"agent": "data_query", "reason": "model exclusion needs a named model"}, None, af.CLARIFICATION),
            ("", DATA, None, af.EMPTY),
        ]
        for answer, route, clarification, expected in cases:
            with self.subTest(expected=expected, answer=answer[:40]):
                self.assertEqual(af.classify_delivered(answer, route, clarification), expected)

    def test_a_pending_clarification_does_not_relabel_an_explanation(self):
        # A bounded explanation keeps an earlier clarification open on purpose.
        pending = {"missing_dimension": "variable"}
        self.assertEqual(af.classify_delivered("Primary energy is energy before conversion.",
                                               {"agent": "general_qa", "reason": "glossary definition"}, pending),
                         af.EXPLANATION)
        self.assertEqual(af.classify_delivered("Which variable should I use?", DATA, pending), af.CLARIFICATION)


class Mismatches(unittest.TestCase):
    def test_values_requested_but_availability_returned(self):
        result = af.assess(read('What is the reported methane emissions for France during 2030? '
                                'Keep the models separate.'), YES, DATA)
        self.assertEqual(result.status, af.MISMATCH)
        self.assertEqual(result.mismatches, (af.VALUES_AS_AVAILABILITY,))

    def test_values_delivered_for_a_values_request(self):
        result = af.assess(read('What is the value of Emissions|CO2 for World in 2050?'), TABLE, DATA,
                           {"variable": "Emissions|CO2", "region": "World"})
        self.assertEqual((result.delivered, result.status), (af.VALUES, af.FULFILLED))

    def test_explanation_requested_but_data_returned(self):
        result = af.assess(read(B412), TABLE, DATA, {"region": "CHN"})
        self.assertIn(af.EXPLANATION_AS_DATA, result.mismatches)

    def test_absolute_change_requested_but_percentage_returned(self):
        intent = read(Q4)
        self.assertEqual(intent.calculation, "absolute_change")
        percent = TABLE + "\nMedian change since 2030: +17%."
        self.assertIn(af.ABSOLUTE_AS_PERCENTAGE, af.assess(intent, percent, DATA).mismatches)
        absolute = "Absolute change (end minus start), 2030–2050: 3488.76 Mt CO2/yr."
        engine = {"agent": "scientific_calculation", "reason": "exact binding: bound; calculation: ok"}
        self.assertEqual(af.assess(intent, absolute, engine).status, af.FULFILLED)
        self.assertIn(af.CALCULATION_NOT_PERFORMED, af.assess(intent, TABLE, DATA).mismatches)

    def test_percentage_requested_but_absolute_returned(self):
        intent = read('In workspace world-headed, for model gcam, scenario Baseline, variable Emissions|CO2, '
                      'region World, unit Mt CO2/yr, calculate the percentage change from 2030 to 2050.')
        absolute = "Absolute change (end minus start), 2030–2050: 3488.76 Mt CO2/yr."
        self.assertIn(af.PERCENTAGE_AS_ABSOLUTE, af.assess(intent, absolute, DATA).mismatches)

    def test_exact_scenario_requested_but_family_returned(self):
        intent = read('Show baseline results, but only the exact scenario called Baseline.')
        route = {"agent": "data_query", "reason": "scenario availability request"}
        result = af.assess(intent, FAMILY_LIST, route)
        self.assertIn(af.EXACT_SCENARIO_EXPANDED, result.mismatches)
        self.assertEqual(result.detail["extra_scenarios"], 3)
        family_table = TABLE + "\n**GEMINI-E3 - PR_Baseline**\n| Year | Value | Unit |\n|---|---|---|\n| 2050 | 52,211 | Mt CO2/yr |\n"
        exact = read('Show Emissions|CO2 for World in 2050, scenario Baseline.')
        self.assertIn(af.EXACT_SCENARIO_EXPANDED, af.assess(exact, family_table, DATA).mismatches)
        self.assertEqual(af.assess(exact, TABLE, DATA).status, af.FULFILLED)

    def test_family_wording_may_return_the_family(self):
        family_table = TABLE + "\n**GEMINI-E3 - PR_Baseline**\n| Year | Value | Unit |\n|---|---|---|\n| 2050 | 52,211 | Mt CO2/yr |\n"
        intent = read('Show Emissions|CO2 for World in 2050 for all baseline scenarios.')
        self.assertEqual(af.assess(intent, family_table, DATA).status, af.FULFILLED)

    def test_case_variant_codes_are_distinct_scenarios(self):
        lower = TurnCatalogue(**{**CATALOGUE.__dict__, "scenarios": CATALOGUE.scenarios | {"baseline"}})
        intent = interpret_turn('Show Emissions|CO2 for World in 2050, scenario Baseline.', lower)
        muse = TABLE + "\n**MUSE - baseline**\n| Year | Value | Unit |\n|---|---|---|\n| 2050 | 31,448 | Mt CO2/yr |\n"
        self.assertIn(af.EXACT_SCENARIO_EXPANDED, af.assess(intent, muse, DATA).mismatches)

    def test_explicit_exclusion_violated(self):
        intent = read('Ignore Japan. What is the value of Emissions|CO2 for China in 2035?')
        self.assertEqual(dict(intent.excluded), {"region": ("JPN",)})
        violated = af.assess(intent, TABLE, DATA, {"region": "JPN"})
        self.assertIn(af.EXCLUSION_VIOLATED, violated.mismatches)
        self.assertEqual(violated.detail["excluded_dimensions"], ["region"])
        kept = af.assess(intent, TABLE, DATA, {"region": "CHN"})
        self.assertNotIn(af.EXCLUSION_VIOLATED, kept.mismatches)

    def test_an_excluded_name_in_an_explanation_note_is_not_a_violation(self):
        answer = "A missing observation means no value was reported.\n\nLeft aside as requested: region `JPN`."
        result = af.assess(read(B412), answer, {"agent": "general_qa", "reason": "bounded scientific explanation"})
        self.assertEqual((result.delivered, result.status), (af.EXPLANATION, af.FULFILLED))


class Clarifications(unittest.TestCase):
    ROUTE = {"agent": "data_query", "reason": "data request"}

    def test_a_clarification_for_an_unresolved_scope_is_valid(self):
        intent = read('Show results only for the exact scenario called Baseline_Z.')
        self.assertIn("scenario:unknown", intent.ambiguities)
        result = af.assess(intent, "No loaded record has the scenario code `Baseline_Z`. Please check the exact code.",
                           {"agent": "data_query", "reason": "exact scenario named without a variable"})
        self.assertEqual(result.status, af.VALID_CLARIFICATION)

    def test_a_clarification_for_an_untyped_dimension_is_valid(self):
        result = af.assess(read('What is the value of Emissions|CO2 for World in 2050?'),
                           "Please choose a study before I return numeric results.", self.ROUTE)
        self.assertEqual(result.status, af.VALID_CLARIFICATION)

    def test_a_clarification_for_a_typed_dimension_is_a_mismatch(self):
        result = af.assess(read('What is the value of Emissions|CO2 for World in 2050?'),
                           "Closest valid options: region `EU`.", self.ROUTE,
                           clarification={"missing_dimension": "region"})
        self.assertEqual(result.status, af.MISMATCH)
        self.assertEqual(result.mismatches, (af.CLARIFICATION_OF_TYPED,))

    def test_a_region_prompt_for_a_typed_region_is_a_mismatch(self):
        result = af.assess(read('What is the value of Emissions|CO2 for EU in 2040?'),
                           "I couldn't find `with the models kept` as a region. Please choose a loaded region.",
                           self.ROUTE)
        self.assertEqual(result.mismatches, (af.CLARIFICATION_OF_TYPED,))

    def test_a_clarification_without_a_named_dimension_is_unverified(self):
        result = af.assess(read('What is the value of Emissions|CO2 for World in 2050?'),
                           "Did you mean something else?", self.ROUTE)
        self.assertEqual(result.status, af.CLARIFICATION_UNVERIFIED)


class Reporting(unittest.TestCase):
    def test_no_intent_is_not_assessed(self):
        self.assertEqual(af.assess(None, TABLE, DATA).status, af.NOT_ASSESSED)

    def test_log_fields_carry_types_only(self):
        intent = read('Ignore Japan. What is the value of Emissions|CO2 for China in 2035?')
        fields = af.assess(intent, YES, DATA, {"region": "JPN"}).log_fields()
        self.assertEqual(set(fields), {"requested", "delivered", "status", "mismatches"})
        flat = repr(fields)
        for secret in ("Japan", "JPN", "Emissions", "CH4", "France", "2035"):
            self.assertNotIn(secret, flat)

    def test_safe_assess_never_raises(self):
        with patch.object(af, "assess", side_effect=RuntimeError("boom")):
            self.assertIsNone(af.safe_assess(None, TABLE))

    def test_summarize_counts_statuses_and_codes(self):
        results = [af.assess(read(B412), TABLE, DATA), af.assess(None, TABLE, DATA)]
        summary = af.summarize(results)
        self.assertEqual(summary["statuses"], {af.MISMATCH: 1, af.NOT_ASSESSED: 1})
        self.assertEqual(summary["mismatches"], {af.EXPLANATION_AS_DATA: 1})


class ManagerDiagnostics(unittest.TestCase):
    """Live turns: diagnostics are recorded, never acted on."""

    from test_natural_scientific_queries import ManagerRegressions as _Fixture
    setUpClass = classmethod(_Fixture.setUpClass.__func__)
    tearDownClass = classmethod(_Fixture.tearDownClass.__func__)
    ask = _Fixture.ask

    def test_calculation_turn_is_fulfilled(self):
        manager, (answer,) = self.ask(Q4)
        self.assertIn('3488.7565757241027', answer)
        result = manager.last_fulfilment
        self.assertEqual((result.requested, result.delivered, result.status),
                         ("calculate", af.VALUES, af.FULFILLED))

    def test_exact_scenario_clarification_is_valid(self):
        manager, _ = self.ask('Show baseline results, but only the exact scenario called Baseline.')
        self.assertEqual(manager.last_fulfilment.delivered, af.CLARIFICATION)
        self.assertNotEqual(manager.last_fulfilment.status, af.MISMATCH)

    def test_fulfilment_is_not_part_of_the_public_route(self):
        manager, _ = self.ask(Q4)
        self.assertNotIn('fulfilment', manager.last_route_decision)
        self.assertNotIn('requested', manager.last_route_decision)

    def test_answers_are_identical_with_diagnostics_failing(self):
        for question in (Q4, B412, 'Show baseline results, but only the exact scenario called Baseline.'):
            with self.subTest(question=question[:40]):
                _, (expected,) = self.ask(question)
                with patch('manager.safe_assess', return_value=None):
                    manager, (answer,) = self.ask(question)
                self.assertEqual(answer, expected)
                self.assertIsNone(manager.last_fulfilment)

    def test_mismatch_log_has_no_user_text(self):
        import logging
        import manager as manager_module
        fake = af.Fulfilment("retrieve", af.EXISTENCE_ANSWER, af.MISMATCH, (af.VALUES_AS_AVAILABILITY,))
        question = 'What is the value of Emissions|CO2 for China in 2035?'
        # Asserted on the calls: other suites disable logging globally.
        with patch.object(manager_module, 'safe_assess', return_value=fake), \
                patch.object(logging.getLogger('MultiAgentManager'), 'info') as info:
            self.ask(question)
        lines = [call.args[0] % call.args[1:] for call in info.call_args_list
                 if 'Answer fulfilment' in str(call.args[0])]
        self.assertEqual(len(lines), 1)
        self.assertIn(af.VALUES_AS_AVAILABILITY, lines[0])
        for secret in ('China', 'CHN', 'Emissions', '2035'):
            self.assertNotIn(secret, lines[0])

if __name__ == '__main__':
    unittest.main()
