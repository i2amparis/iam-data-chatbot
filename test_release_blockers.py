"""Release blockers B1/B2 and review item R1 (no real data needed).

B1/R1: a specific quantity (geological storage, land-use change, CO2 from
power generation) is never resolved silently to a broader or different
variable; a general CCS wording is asked about.
B2: explicit exclusions are recognised for the dimension they name, and
enforced: excluded records are removed before retrieval and calculation, and
a data answer that still carries an excluded label is not delivered.
"""
import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

os.environ.setdefault("IAM_EVAL_FEEDBACK_LOG", str(Path(tempfile.gettempdir()) / "iam_eval_feedback_test.jsonl"))

from canonical_aliases import specific_variable_request  # noqa: E402
from canonical_identity import SourceIdentityIndex  # noqa: E402
from exclusion_guard import ExclusionGuard, excluded_view  # noqa: E402
from turn_intent import TurnCatalogue, interpret_turn  # noqa: E402

CCS = ("Carbon Capture", "Carbon Capture|Geological Storage", "Carbon Sequestration|CCS")
STORAGE = ("Carbon Capture|Geological Storage", "Carbon Sequestration|CCS")
LUC = ("Emissions|CO2|AFOLU|Land|Land Use and Land-Use Change", "Emissions|CO2|LULUCF")
POWER = "Emissions|CO2|Energy|Supply|Electricity"
VARIABLES = sorted({
    *CCS, *LUC, POWER, "Carbon Capture|Geological Storage|Biomass", "Carbon Sequestration|CCS|Biomass",
    "Emissions|CO2", "Emissions|CO2|AFOLU", "Emissions|CO2|AFOLU|Land", "Emissions|CH4|AFOLU|Land",
    "Secondary Energy|Electricity", "Investment|Energy Supply|CO2 Transport and Storage",
})


def choices(text, variables=VARIABLES):
    found = specific_variable_request(text, variables)
    return None if found is None else found.choices


class SpecificVariables(unittest.TestCase):
    def test_general_ccs_is_asked_about(self):
        for text in ("Show carbon capture and storage for World in 2050.", "carbon capture storage",
                     "How much did CCS deployment change from 2030 to 2050?",
                     "Find carbon capture & storage in Brazil for the year 2055."):
            with self.subTest(text=text):
                self.assertEqual(choices(text), CCS)

    def test_only_reported_choices_are_offered(self):
        self.assertEqual(choices("carbon capture and storage", ["Carbon Capture", "Emissions|CO2"]), ("Carbon Capture",))
        self.assertEqual(choices("carbon capture and storage", ["Emissions|CO2"]), ())

    def test_storage_is_never_total_capture(self):
        for text in ("How much CO2 is geologically stored in World in 2050?",
                     "What amount of CO2 goes into geological storage in World in 2050?"):
            with self.subTest(text=text):
                self.assertEqual(choices(text), STORAGE[:1])
        for text in ("How much CO2 is stored in the EU in 2040?", "Report CO2 sequestration for EU in 2040.",
                     "Show the amount of carbon sequestered for World in 2050.",
                     "Show stored CO2 for World in 2050."):
            with self.subTest(text=text):
                self.assertEqual(choices(text), STORAGE)
                self.assertNotIn("Carbon Capture", choices(text))

    def test_land_use_change_is_never_total_afolu(self):
        for text in ("Show land-use change CO2 emissions for Brazil in 2030.", "land use change emissions",
                     "Show emissions caused by land-use change in Brazil in 2030.",
                     "how much did land use change emissions change from 2030 to 2050",
                     "Show emissions from LULUCF for EU28 in 2030."):
            with self.subTest(text=text):
                self.assertEqual(choices(text), LUC)
                self.assertNotIn("Emissions|CO2|AFOLU", choices(text))

    def test_change_as_a_verb_is_not_land_use_change(self):
        for text in ("how much did co2 emissions from land use change from 2030 to 2050",
                     "How did land use change between 2030 and 2050?"):
            with self.subTest(text=text):
                self.assertIsNone(choices(text))

    def test_set_aside_wording_is_not_requested(self):
        self.assertIsNone(choices("Show total AFOLU emissions of CO2 for World in 2050, not just land-use change."))
        self.assertIsNone(choices("Show Carbon Capture for World rather than carbon capture and storage"))

    def test_other_gases_and_routes_keep_their_own_variables(self):
        self.assertIsNone(choices("Show methane emissions from land use change in Brazil in 2030."))
        self.assertIsNone(choices("How much CO2 is captured by BECCS in World in 2050?"))
        self.assertIsNone(choices("Investment in CO2 transport and storage for EU in 2040"))

    def test_power_generation_co2_is_an_emissions_variable(self):
        for text in ("For World, report co2 emissions from power generation in 2025.",
                     "Show CO2 emissions from the power sector for World in 2050.",
                     "Show power generation CO2 emissions in China in 2040.",
                     "Show carbon dioxide emissions from electricity production in EU in 2040."):
            with self.subTest(text=text):
                self.assertEqual(choices(text), (POWER,))
        self.assertIsNone(choices("Show electricity generation for World in 2050."))
        self.assertEqual(choices("CO2 emissions from power generation", ["Secondary Energy|Electricity"]), ())


CATALOGUE = TurnCatalogue(
    variables=frozenset({"Emissions|CO2", "Emissions|CO2|AFOLU", "Final Energy|Liquids"}),
    scenarios=frozenset({"Baseline", "PR_Baseline", "NDC_LTT"}),
    models=frozenset({"GCAM", "GCAM 7.0", "GCAM 7_0", "gcam", "GCAM-PR 5.3", "MUSE"}),
    workspaces=frozenset({"world-headed", "net-zero"}),
    regions=frozenset({"World", "EU", "China", "USA"}),
)


def read(text):
    intent = interpret_turn(text, CATALOGUE)
    return dict(intent.excluded), intent.unresolved_exclusions


class ExclusionRecognition(unittest.TestCase):
    def test_audited_wordings_exclude_the_named_model(self):
        for text in (
            "Which models other than GCAM report Emissions|CO2 for World in 2050?",
            "Show Emissions|CO2 for World in 2050 in the world-headed study excluding GCAM.",
            "Show Emissions|CO2 for World in 2050 in the world-headed study but not GCAM.",
            "Show Emissions|CO2 for World in 2050 in the world-headed study without GCAM.",
            "Show Emissions|CO2 for World in 2050 for all models except GCAM in the world-headed study.",
            "Set GCAM to one side and show Emissions|CO2 for World in 2050.",
            "Setting aside GCAM, show Emissions|CO2 for World in 2050.",
            "Ignore GCAM. Show Emissions|CO2 for World in 2050.",
            "Show Emissions|CO2 for World in 2050, do not include GCAM.",
        ):
            with self.subTest(text=text):
                self.assertEqual(read(text), ({"model": ("GCAM",)}, ()))

    def test_the_excluded_dimension_comes_from_the_words_after_the_trigger(self):
        excluded, _ = read("Show Emissions|CO2 for 2050 in the world-headed study for every region other than World.")
        self.assertEqual(excluded, {"region": ("World",)})
        excluded, _ = read("Exclude the net-zero study and show Emissions|CO2 for World in 2050.")
        self.assertEqual(excluded, {"workspace_code": ("net-zero",)})
        excluded, _ = read("Show Emissions|CO2 excluding Emissions|CO2|AFOLU for World in 2050.")
        self.assertEqual(excluded, {"variable": ("Emissions|CO2|AFOLU",)})

    def test_exact_version_and_lists(self):
        self.assertEqual(read("Show Emissions|CO2 for World in 2050, do not include GCAM 7.0.")[0], {"model": ("GCAM 7.0",)})
        self.assertEqual(read("Show Emissions|CO2 for World in 2050 excluding GCAM, GCAM-PR 5.3 and MUSE.")[0],
                         {"model": ("GCAM", "GCAM-PR 5.3", "MUSE")})

    def test_unclear_exclusions_are_ambiguous(self):
        self.assertEqual(read("Show Emissions|CO2 for World in 2050 for all models except the Chinese ones."),
                         ({}, ("the Chinese ones",)))
        excluded, unclear = read("Show Emissions|CO2 for 2050 excluding GCAM and World.")
        self.assertEqual((excluded, unclear), ({"model": ("GCAM",)}, ("World",)))
        self.assertEqual(read("Show Emissions|CO2 for World in 2050 setting aside REMIND.")[1], ("REMIND",))

    def test_negation_that_is_not_an_exclusion(self):
        for text in ("Find the amount of electricity generated by solar, not installed capacity.",
                     "Compare final energy demand for liquids, not all liquid fuels, in EU 2040.",
                     "Show Emissions|CO2 for World in 2050 without retrieving any data.",
                     "Show Emissions|CO2 for World in 2050 but not as a percentage.",
                     "What would Emissions|CO2 be in World 2050 without CCS?",
                     "Other than that, what does net zero mean?",
                     "I want greenhouse gases other than CO2."):
            with self.subTest(text=text):
                self.assertEqual(read(text), ({}, ()))

    def test_pronoun_exclusions_reset(self):
        for text in ("Ignore that. Show the same for 2050.", "Leave aside that question. Show Emissions|CO2 for EU."):
            with self.subTest(text=text):
                intent = interpret_turn(text, CATALOGUE)
                self.assertEqual((dict(intent.excluded), intent.carry), ({}, "reset"))


def record(model, scenario="Baseline", region="World", workspace="world-headed", value=1.0):
    return {"workspace_code": workspace, "modelName": model, "modelId": "1", "resultId": "1", "study": "s",
            "scenario": scenario, "variable": "Emissions|CO2", "region": region, "unit": "Mt CO2/yr",
            "years": {"2050": value}}


RECORDS = [record("GCAM"), record("GCAM 7.0"), record("GCAM 7_0"), record("gcam"), record("GCAM-PR 5.3"),
           record("MUSE"), record("MUSE", scenario="baseline"), record("MUSE", scenario="PR_Baseline"),
           record("MUSE", region="USA"), record("MUSE", region="United States")]


class ExclusionGuardLabels(unittest.TestCase):
    def test_family_and_exact_version(self):
        family = ExclusionGuard({"model": ("GCAM",)}, RECORDS).labels["model"]
        self.assertEqual(family, {"GCAM", "GCAM 7.0", "GCAM 7_0", "gcam"})
        exact = ExclusionGuard({"model": ("GCAM 7.0",)}, RECORDS).labels["model"]
        self.assertEqual(exact, {"GCAM 7.0", "GCAM 7_0"})

    def test_region_equivalents(self):
        self.assertEqual(ExclusionGuard({"region": ("United States",)}, RECORDS).labels["region"],
                         {"USA", "United States"})

    def test_scenario_code_or_family(self):
        exact = ExclusionGuard({"scenario": ("Baseline",)}, RECORDS, exact_scenarios={"Baseline"})
        self.assertEqual(exact.labels["scenario"], {"Baseline"})
        self.assertFalse(exact.label_excluded("scenario", "baseline"))
        family = ExclusionGuard({"scenario": ("Baseline",)}, RECORDS)
        self.assertTrue({"Baseline", "baseline", "PR_Baseline"} <= family.labels["scenario"])

    def test_records_and_index_are_filtered(self):
        guard = ExclusionGuard({"model": ("GCAM",)}, RECORDS)
        kept = guard.filter_records(RECORDS)
        self.assertEqual({r["modelName"] for r in kept}, {"GCAM-PR 5.3", "MUSE"})
        index = guard.filter_index(SourceIdentityIndex.capture(RECORDS))
        self.assertEqual(index.models["world-headed"], {"GCAM-PR 5.3", "MUSE"})
        self.assertEqual(index.record_count, len(kept))
        view = excluded_view({"ts": RECORDS, "source_identity": SourceIdentityIndex.capture(RECORDS)}, guard)
        self.assertEqual(len(view["ts"]), len(kept))
        self.assertIs(excluded_view({"ts": RECORDS}, guard)["ts"] is not RECORDS, True)

    def test_text_check_reads_result_positions_only(self):
        guard = ExclusionGuard({"model": ("GCAM",)}, RECORDS)
        table = "| Model | Scenario | 2050 | Unit |\n|---|---|---|---|\n| GCAM | Baseline | 1 | Mt CO2/yr |"
        self.assertEqual(guard.text_violations(table), [("model", "GCAM")])
        self.assertTrue(guard.text_violations("**Models (2):** MUSE, gcam"))
        self.assertTrue(guard.text_violations("**GCAM 7.0 - Baseline**\n| Year | Value | Unit |"))
        self.assertEqual(guard.text_violations(
            "Left aside as requested: model `GCAM` (also covering `gcam`, `GCAM 7.0`)."), [])
        self.assertEqual(guard.text_violations("| GCAM-PR 5.3 | Baseline | 1 | Mt CO2/yr |"), [])


class ManagerEnforcement(unittest.TestCase):
    """The final check replaces a data answer that still carries an excluded
    label, wherever it came from."""

    from test_natural_scientific_queries import ManagerRegressions as _Fixture
    setUpClass = classmethod(_Fixture.setUpClass.__func__)
    tearDownClass = classmethod(_Fixture.tearDownClass.__func__)
    ask = _Fixture.ask

    LEAK = ("### Emissions|CO2 in World\n\n| Model | Scenario | 2050 | Unit |\n|---|---|---|---|\n"
            "| GCAM | Baseline | 45,595 | Mt CO2/yr |\n| MUSE | Baseline | 1 | Mt CO2/yr |")

    def test_a_leaking_answer_is_not_delivered(self):
        from manager import MultiAgentManager
        with patch.object(MultiAgentManager, "_route_query_turn", return_value=self.LEAK):
            manager, (answer,) = self.ask("Show Emissions|CO2 for World in 2050 excluding GCAM.")
        self.assertNotIn("45,595", answer)
        self.assertIn("could not verify", answer)
        self.assertEqual(manager.last_route_decision["reason"], "exclusion could not be verified; nothing returned")
        self.assertEqual(manager.response_entities(), {})

    def test_retrieval_never_sees_excluded_records(self):
        from manager import MultiAgentManager
        seen = {}

        def route(manager, query, history=None):
            seen["models"] = {r["modelName"] for r in manager.shared_resources["ts"]}
            seen["agent"] = {r["modelName"] for r in manager.agents["data_query"].resources["ts"]}
            return "ok"

        with patch.object(MultiAgentManager, "_route_query_turn", autospec=True, side_effect=route):
            manager, (answer,) = self.ask("Show Emissions|CO2 for World in 2050 excluding GCAM.")
        self.assertNotIn("GCAM", seen["models"])
        self.assertNotIn("GCAM", seen["agent"])
        self.assertIn("GCAM", {r["modelName"] for r in manager.shared_resources["ts"]})  # restored after the turn
        self.assertIn("Left aside as requested: model `GCAM`", answer)

    def test_unclear_exclusion_retrieves_nothing(self):
        manager, (answer,) = self.ask("Show Emissions|CO2 for World in 2050 for all models except the Chinese ones.")
        self.assertEqual(manager.last_route_decision["reason"], "exclusion needs clarification")
        self.assertNotRegex(answer, r"\|\s*-?[\d,]+(?:\.\d+)?\s*\|")


if __name__ == "__main__":
    unittest.main()
