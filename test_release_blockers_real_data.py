"""Release blockers on the real results cache, LLM disabled.

Values asserted here were checked against the raw cache records: the
world-headed study reports 38 World Emissions|CO2 series for 2050, 11 of them
from the GCAM family (label `gcam`), leaving 27; their mean is 32,493 Mt CO2/yr.
"""
import re
import unittest

from test_natural_scientific_real_data import RealCacheManager

TABLE_VALUE = re.compile(r"\|\s*-?[\d,]+(?:\.\d+)?\s*\|")
GCAM_LABELS = {"gcam", "gcam 7.0", "gcam 7_0"}

# The 22 wordings of the final audit (probe_excl.json), then independent paraphrases.
AUDIT_MODEL = [
    "Show Emissions|CO2 for World in 2050 in the world-headed study, leaving GCAM aside.",
    "Leave GCAM aside and show Emissions|CO2 for World in 2050 in the world-headed study.",
    "Ignore GCAM. Show Emissions|CO2 for World in 2050 in the world-headed study.",
    "Show Emissions|CO2 for World in 2050 in the world-headed study, excluding GCAM.",
    "Show Emissions|CO2 for World in 2050 in the world-headed study excluding GCAM.",
    "Excluding GCAM, show Emissions|CO2 for World in 2050 in the world-headed study.",
    "Show Emissions|CO2 for World in 2050 in the world-headed study for all models except GCAM.",
    "Show Emissions|CO2 for World in 2050 for all models except GCAM in the world-headed study.",
    "Show Emissions|CO2 for World in 2050 for models other than GCAM in the world-headed study.",
    "Apart from GCAM, show Emissions|CO2 for World in 2050 in the world-headed study.",
    "Show Emissions|CO2 for World in 2050 in the world-headed study but not GCAM.",
    "Show Emissions|CO2 for World in 2050 in the world-headed study without GCAM.",
    "Show Emissions|CO2 for World in 2050 in the world-headed study, not including GCAM.",
    "Set GCAM to one side and show Emissions|CO2 for World in 2050 in the world-headed study.",
]
AUDIT_REGION = [
    "Show Emissions|CO2 for 2050 in the world-headed study, leaving World aside.",
    "Ignore World. Show Emissions|CO2 for 2050 in the world-headed study.",
    "Show Emissions|CO2 for 2050 in the world-headed study, excluding World.",
    "Show Emissions|CO2 for 2050 in the world-headed study for every region except World.",
    "Show Emissions|CO2 for 2050 in the world-headed study for every region other than World.",
    "Excluding World, show Emissions|CO2 for 2050 in the world-headed study.",
    "Show Emissions|CO2 for 2050 in the world-headed study but not for World.",
    "Show Emissions|CO2 for 2050 in the world-headed study without World.",
]
HELD_OUT_MODEL = [
    "Show me Emissions|CO2 for World in 2050 in the world-headed study, but leave out GCAM.",
    "Disregard GCAM and report Emissions|CO2 for World in 2050 in the world-headed study.",
    "Omit GCAM: Emissions|CO2 for World in 2050 in the world-headed study.",
    "Without GCAM, what is Emissions|CO2 for World in 2050 in the world-headed study?",
    "Please do not use GCAM. Show Emissions|CO2 for World in 2050 in the world-headed study.",
    "Show Emissions|CO2 for World in 2050 in the world-headed study; put GCAM to one side.",
    "Show Emissions|CO2 for World in 2050 in the world-headed study, excluding model gcam.",
    "Don't count GCAM when you show Emissions|CO2 for World in 2050 in the world-headed study.",
    "Show Emissions|CO2 for World in 2050 in the world-headed study, ignoring GCAM results.",
    "Setting aside GCAM, show Emissions|CO2 for World in 2050 in the world-headed study.",
]


def shown_models(answer):
    """Model column of the answer table, before the exclusion note."""
    data = answer.partition("Left aside as requested")[0]
    return {line.split("|")[1].strip().casefold() for line in data.splitlines()
            if line.startswith("| ") and not line.startswith("| Model")}


class ExclusionEnforcement(RealCacheManager):
    def assert_without_gcam(self, manager, answer):
        self.assertIn("across 27 series", answer)
        self.assertFalse(shown_models(answer) & GCAM_LABELS, shown_models(answer))
        self.assertRegex(answer, r"Left aside as requested: model `(?i:gcam)`")
        self.assertNotIn("gcam", [m.casefold() for m in manager.response_entities().get("result_models", [])])

    def test_audited_model_wordings(self):
        for text in AUDIT_MODEL:
            with self.subTest(text=text):
                manager, (answer,) = self.ask(text)
                self.assert_without_gcam(manager, answer)

    def test_held_out_model_paraphrases(self):
        for text in HELD_OUT_MODEL:
            with self.subTest(text=text):
                manager, (answer,) = self.ask(text)
                self.assert_without_gcam(manager, answer)

    def test_audited_region_wordings_never_fall_back_to_the_excluded_region(self):
        for text in AUDIT_REGION + ["Show Emissions|CO2 for 2050 in the world-headed study, excluding the World region."]:
            with self.subTest(text=text):
                manager, (answer,) = self.ask(text)
                self.assertEqual(manager.last_route_decision["reason"], "excluded region needs a region")
                self.assertNotRegex(answer, TABLE_VALUE)

    def test_availability_list_leaves_the_family_out_but_keeps_gcam_pr(self):
        for text in ("Which models other than GCAM report Emissions|CO2 for World in 2050?",
                     "Other than GCAM, which models report Emissions|CO2 for World in 2050?"):
            with self.subTest(text=text):
                _, (answer,) = self.ask(text)
                listed = answer.split("**Models (", 1)[1].split("\n", 1)[0]
                self.assertNotRegex(listed, r"\bGCAM\b(?!-PR)|\bgcam\b")
                self.assertIn("GCAM-PR 5.3", listed)

    def test_calculation_uses_only_remaining_records(self):
        _, (answer,) = self.ask("What is the average Emissions|CO2 for World in 2050 in the world-headed study "
                                "across all models except GCAM?")
        self.assertIn("**Average across 27 series in 2050:** 32,493 Mt CO2/yr", answer)

    def test_scientific_scope_never_offers_the_excluded_model(self):
        manager, (answer,) = self.ask("How much does Emissions|CO2 change between 2030 and 2050 in World in "
                                      "workspace world-headed for all models except GCAM?")
        self.assertIn("Nothing was calculated", answer)
        self.assertNotIn("`gcam`", answer.partition("Left aside as requested")[0])

    def test_grouping_with_exclusion(self):
        _, (answer,) = self.ask("Show Emissions|CO2 for World in 2050 in the world-headed study excluding GCAM, "
                                "keep the models separate.")
        self.assertFalse(shown_models(answer) & GCAM_LABELS)

    def test_exact_version_is_not_the_family(self):
        _, (answer,) = self.ask("Show Emissions|CO2 for World in 2050 in the world-headed study, do not include "
                                "GCAM 7.0.")
        self.assertIn("Left aside as requested: model `GCAM 7.0`", answer)
        self.assertIn("gcam", shown_models(answer))  # world-headed reports GCAM as "gcam", not version 7.0

    def test_exact_scenario_code_is_not_the_family(self):
        _, (answer,) = self.ask("Show Emissions|CO2 for World in 2050 in the world-headed study excluding the "
                                "Baseline scenario.")
        self.assertIn("across 36 series", answer)
        self.assertIn("Left aside as requested: scenario `Baseline`.", answer)

    def test_unclear_exclusions_ask(self):
        for text in ("Show Emissions|CO2 for World in 2050 for all models except the Chinese ones.",
                     "Show Emissions|CO2 for World in 2050 in the world-headed study, setting aside REMIND.",
                     "Show Emissions|CO2 for 2050 excluding GCAM and World."):
            with self.subTest(text=text):
                manager, (answer,) = self.ask(text)
                self.assertEqual(manager.last_route_decision["reason"], "exclusion needs clarification")
                self.assertNotRegex(answer, TABLE_VALUE)

    def test_component_of_a_total_is_not_subtracted(self):
        manager, (answer,) = self.ask("Show Emissions|CO2 excluding Emissions|CO2|AFOLU for World in 2050.")
        self.assertEqual(manager.last_route_decision["reason"], "component exclusion unsupported")
        self.assertNotRegex(answer, TABLE_VALUE)


class ExclusionInConversation(RealCacheManager):
    FIRST = "Show Emissions|CO2 for World in 2050 in the world-headed study, excluding GCAM."

    def test_follow_ups_keep_the_exclusion(self):
        _, (_, year) = self.ask(self.FIRST, "And for 2030?")
        self.assertIn("across 27 series", year)
        self.assertFalse(shown_models(year) & GCAM_LABELS)
        _, (_, average) = self.ask(self.FIRST, "What about the average?")
        self.assertIn("**Average across 27 series in 2050:** 32,493 Mt CO2/yr", average)

    def test_reply_to_a_clarification_keeps_the_exclusion(self):
        _, (question, reply) = self.ask("Show carbon capture and storage for World in 2050 excluding GCAM.", "2")
        self.assertIn("Choose the variable:", question)
        self.assertIn("Carbon Capture|Geological Storage", reply)
        self.assertIn("Left aside as requested: model `GCAM`", reply)

    def test_reset_drops_the_exclusion(self):
        _, (_, answer) = self.ask(self.FIRST, "Now a separate question: show Emissions|CO2 for World in 2030 in "
                                              "the world-headed study.")
        self.assertIn("gcam", shown_models(answer))
        self.assertNotIn("Left aside", answer)

    def test_naming_the_excluded_model_again_asks_for_it(self):
        _, (_, answer) = self.ask(self.FIRST, "Show it for GCAM instead.")
        self.assertIn("GCAM", answer.partition("Relevant IAM PARIS links")[0])
        self.assertNotIn("Left aside", answer)

    def test_exclusion_only_follow_up_retrieves_nothing(self):
        manager, (_, answer) = self.ask("Show Emissions|CO2 for World in 2050 in the world-headed study.",
                                        "Now leave GCAM aside.")
        self.assertEqual(manager.last_route_decision["reason"], "model exclusion needs a named model")
        self.assertNotRegex(answer, TABLE_VALUE)
        self.assertNotIn("GCAM-PR", answer)  # GCAM-PR is not part of the GCAM family


class VariableSpecificity(RealCacheManager):
    def variable(self, manager):
        return manager.response_entities().get("variable")

    def test_ccs_is_asked_and_each_choice_is_kept(self):
        manager, (question,) = self.ask("Show carbon capture and storage for World in 2050.")
        self.assertEqual(manager.last_route_decision["reason"], "specific variable needs a choice")
        for number, variable in (("1", "Carbon Capture"), ("2", "Carbon Capture|Geological Storage")):
            with self.subTest(choice=number):
                manager, (_, answer) = self.ask("Show carbon capture and storage for World in 2050.", number)
                self.assertEqual(self.variable(manager), variable)
        manager, (_, answer) = self.ask("Show carbon capture and storage for World in 2050.", "2")
        self.assertIn("1,446 Mt CO2/yr", answer)

    def test_storage_wording_never_returns_total_capture(self):
        for text in ("How much CO2 is geologically stored in World in 2050?",
                     "What amount of CO2 goes into geological storage in World in 2050?"):
            with self.subTest(text=text):
                manager, (answer,) = self.ask(text)
                self.assertEqual(self.variable(manager), "Carbon Capture|Geological Storage")
        manager, _ = self.ask("How much CO2 is stored in the EU in 2040?")
        self.assertEqual(manager.last_route_decision["reason"], "specific variable needs a choice")
        manager, _ = self.ask("Show the amount of CO2 put into geological storage from biomass for World in 2050.")
        self.assertEqual(self.variable(manager), "Carbon Capture|Geological Storage|Biomass")

    def test_land_use_change_is_never_total_afolu(self):
        for text in ("Show land-use change CO2 emissions for Brazil in 2030.",
                     "Show emissions caused by land-use change in Brazil in 2030."):
            with self.subTest(text=text):
                manager, (answer,) = self.ask(text)
                self.assertEqual(manager.last_route_decision["reason"], "specific variable needs a choice")
                self.assertNotRegex(answer, TABLE_VALUE)

    def test_parent_and_exact_requests_are_preserved(self):
        for text, variable in (
            ("Show AFOLU CO2 emissions for Brazil in 2030.", "Emissions|CO2|AFOLU"),
            ("Show CO2 emissions from land use in Brazil in 2030.", "Emissions|CO2|AFOLU"),
            ("Show total AFOLU emissions of CO2 for World in 2050, not just land-use change.", "Emissions|CO2|AFOLU"),
            ("Show Carbon Capture for World in 2050.", "Carbon Capture"),
            ("Show Carbon Capture|Geological Storage for World in 2050.", "Carbon Capture|Geological Storage"),
            ("Report Emissions|CO2|AFOLU|Land|Land Use and Land-Use Change for Brazil in 2030.",
             "Emissions|CO2|AFOLU|Land|Land Use and Land-Use Change"),
            ("Show electricity generation for World in 2050.", "Secondary Energy|Electricity"),
        ):
            with self.subTest(text=text):
                manager, _ = self.ask(text)
                self.assertEqual(self.variable(manager), variable)

    def test_power_generation_co2_is_emissions_not_electricity(self):
        for text in ("Show CO2 emissions from the power sector for World in 2050.",
                     "Show power generation CO2 emissions in China in 2040.",
                     "Show carbon dioxide emissions from electricity production in EU in 2040."):
            with self.subTest(text=text):
                manager, (answer,) = self.ask(text)
                self.assertEqual(self.variable(manager), "Emissions|CO2|Energy|Supply|Electricity")
                self.assertNotIn("EJ/yr", answer)


if __name__ == "__main__":
    unittest.main()
