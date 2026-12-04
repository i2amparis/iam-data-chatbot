import unittest
from scientific_intent import scientific_intent, ScientificIntent, scientific_intent_unavailable

SCOPE = "In workspace arbitrary, For model Model 2.0, scenario S, variable Maximum Metric, region R, in source unit kg/yr: "


class ScientificIntentTests(unittest.TestCase):
    def test_operations(self):
        cases = [
            ("What is the value in 2020?", "value", 2020, 2020),
            ("What is the absolute change from 2020 to 2050?", "absolute_change", 2020, 2050),
            ("What is the percentage change from 2020 to 2050?", "percentage_change", 2020, 2050),
            ("Does the value increase, decrease or stay unchanged between 2020 and 2050?", "direction", 2020, 2050),
            ("What is the maximum reported value between 2020 and 2050, inclusive?", "maximum", 2020, 2050),
        ]
        for q, op, start, end in cases:
            with self.subTest(op=op):
                self.assertEqual(scientific_intent(SCOPE+q), ScientificIntent(op,start,end))

    def test_metadata_and_discovery_untouched(self):
        for q in ("What is Model 2.0?", "Which models are available?", SCOPE+"Which years are available?", SCOPE+"What is the unit?", "What is the value in 2020?"):
            with self.subTest(q=q):
                self.assertIsNone(scientific_intent(q))

    def test_operation_not_taken_from_label(self):
        self.assertIsNone(scientific_intent(SCOPE+"Explain the model."))

    def test_no_trailing_second_intent(self):
        self.assertIsNone(scientific_intent(SCOPE+"What is the value in 2020? Tell me about the model."))

    def test_literal_label_and_case(self):
        text=SCOPE.replace("Maximum Metric", "'Economy|A & B|Value").replace("In workspace arbitrary", "WORKSPACE: arbitrary")
        self.assertEqual(scientific_intent(text+"WHAT IS THE VALUE IN 2020?"), ScientificIntent("value",2020,2020))

    def test_blocked_response(self):
        message=scientific_intent_unavailable(ScientificIntent("value",2020,2020))
        self.assertIn("No calculation was performed", message)
        self.assertIn("data service was not queried", message)


if __name__ == "__main__":
    unittest.main()
