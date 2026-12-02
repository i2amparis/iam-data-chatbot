import math
import re
import unittest
from model_scenario_comparison import parse_model_scenario_comparison, select_comparable_records


def row(model, scenario, value=10, *, study="world-headed", region="World", unit="Mt CO2/yr"):
    return {"workspace_code": study, "region": region, "variable": "Emissions|CO2",
            "modelName": model, "scenario": scenario, "unit": unit, "years": {"2050": value}}


class Sprint2CSelectionTests(unittest.TestCase):
    def select(self, query, rows):
        request = parse_model_scenario_comparison(query)
        self.assertIsNotNone(request)
        return select_comparable_records(
            request, rows, region_matches=lambda a, b: a.casefold() == b.casefold(),
            family_key=lambda s: re.sub(r"\s+\d+(?:\.\d+)*$", "", s).casefold(),
            scenario_member=lambda s, f: {"Baseline": "baseline", "Current Policies": "curpol", "NDC": "ndc", "Net Zero": "nze"}[f] in s.casefold(),
            finite=lambda v: isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v),
            presentable=lambda s: bool(s) and not s.isdigit(),
        )

    def test_strict_parser_does_not_consume_extra_filters(self):
        for query in ["Compare baseline and current policies for EU CO2 emissions in 2050 using GCAM.",
                      "Compare GCAM and REMIND for Emissions|CO2 in World and EU in 2050.",
                      "Explain structural differences between GCAM and REMIND.",
                      "Compare baseline and NDC projections for India in 2030 without mixing models."]:
            self.assertIsNone(parse_model_scenario_comparison(query))

    def test_model_pair_uses_common_exact_scenario_only(self):
        q = "Compare GCAM and REMIND for Emissions|CO2 in World in 2050."
        rows = [row("GCAM", "PR_Baseline"), row("REMIND", "PR_Baseline"),
                row("GCAM", "Other"), row("REMIND", "PR_NDC_CP"), row("WITCH", "PR_Baseline")]
        result = self.select(q, rows)
        self.assertEqual({(r["modelName"], r["scenario"]) for r in result.rows},
                         {("GCAM", "PR_Baseline"), ("REMIND", "PR_Baseline")})

    def test_cross_study_and_unit_pairs_rejected(self):
        q = "Compare GCAM and REMIND for Emissions|CO2 in World in 2050."
        for other in [row("REMIND", "Baseline", study="eu-headed"),
                      row("REMIND", "Baseline", unit="Gt CO2/yr"), row("REMIND", "PR_Baseline")]:
            result = self.select(q, [row("GCAM", "Baseline"), other])
            self.assertFalse(result.rows)
            self.assertIn("No comparable data", result.message)

    def test_versions_preserved_related_families_not_merged(self):
        q = "For World, compare GCAM model variants on 2050 CO2 emissions."
        rows = [row("GCAM 5.3", "Baseline"), row("GCAM 7.0", "Baseline"), row("GCAM-PR 5.3", "Baseline")]
        result = self.select(q, rows)
        self.assertEqual({r["modelName"] for r in result.rows}, {"GCAM 5.3", "GCAM 7.0"})
        result = self.select(q, [row("GCAM", "Baseline"), row("GCAM-PR 5.3", "Baseline")])
        self.assertFalse(result.rows)
        self.assertIn("No comparable model variants", result.message)

    def test_unknown_version_never_substituted(self):
        result = self.select("Compare GCAM 99.0 and REMIND for Emissions|CO2 in World in 2050.",
                             [row("GCAM 5.3", "Baseline"), row("REMIND", "Baseline")])
        self.assertFalse(result.rows)
        self.assertIn("GCAM 99.0", result.message)

    def test_scenario_families_require_same_model(self):
        q = "Compare baseline and current policies for EU CO2 emissions in 2050."
        rows = [row("GCAM", "PR_Baseline", region="EU"), row("GCAM", "PR_CurPol_CP", region="EU"),
                row("GCAM", "PR_NDC_CP", region="EU"), row("MUSE", "PR_Baseline", region="EU"),
                row("REMIND", "PR_CurPol_CP", region="EU"), row("GCAM", "PR_Baseline")]
        result = self.select(q, rows)
        self.assertEqual({(r["modelName"], r["scenario"]) for r in result.rows},
                         {("GCAM", "PR_Baseline"), ("GCAM", "PR_CurPol_CP")})

    def test_single_model_requires_selection_then_limits_ranking(self):
        q = "Which scenario has the lowest 2050 CO2 emissions for World, for one model only"
        rows = [row("GCAM", "Baseline", 100), row("GCAM", "Policy", 20), row("MUSE", "Policy", 1)]
        result = self.select(q + "?", rows)
        self.assertFalse(result.rows)
        self.assertIn("Please choose one model", result.message)
        result = self.select(q + ": GCAM?", rows)
        self.assertEqual({r["modelName"] for r in result.rows}, {"GCAM"})
        self.assertIn("20 Mt CO2/yr", result.message)
        self.assertIn("`Policy`", result.message)

    def test_named_study_and_missing_observation(self):
        q = "Compare GCAM and REMIND for Emissions|CO2 in World in 2050 in eu-headed."
        rows = [row("GCAM", "Baseline"), row("REMIND", "Baseline"),
                row("GCAM", "Baseline", study="eu-headed"), row("REMIND", "Baseline", None, study="eu-headed")]
        self.assertFalse(self.select(q, rows).rows)

    def test_conflicting_duplicates_are_not_selected(self):
        q = "Compare GCAM and REMIND for Emissions|CO2 in World in 2050."
        self.assertFalse(self.select(q, [row("GCAM", "Baseline", 1), row("GCAM", "Baseline", 2),
                                         row("REMIND", "Baseline", 3)]).rows)


class Sprint2CManagerTests(unittest.TestCase):
    def manager(self, records):
        import test_manager_fallback
        from test_query_extractor_confidence import build_extractor_stub
        from agents import DataQueryAgent
        mgr = test_manager_fallback.ManagerFallbackTests()._build_manager({})
        mgr.entity_extractor = build_extractor_stub()
        mgr.entity_extractor.available_models = sorted({r["modelName"] for r in records})
        mgr.entity_extractor.available_years = [2050]
        mgr.entity_extractor.available_regions = ["World", "EU"]
        mgr.shared_resources["ts"] = records
        mgr.agents = {"data_query": DataQueryAgent(mgr.shared_resources, streaming=False)}
        return mgr

    def test_manager_numeric_model_pair(self):
        mgr = self.manager([row("GCAM", "Baseline", 100), row("REMIND", "Baseline", 80), row("MUSE", "Baseline", 999)])
        answer = mgr.route_query("Compare GCAM and REMIND for Emissions|CO2 in World in 2050.")
        self.assertIn("GCAM", answer)
        self.assertIn("REMIND", answer)
        self.assertNotIn("MUSE", answer)
        self.assertNotIn("999", answer)
        self.assertEqual(mgr.last_route_decision["reason"], "bounded model/scenario comparison")
        self.assertEqual(set(mgr.last_entities.get("result_models", []) or mgr.last_entities.get("models", [])), {"GCAM", "REMIND"})

    def test_manager_single_model_clarification_has_no_numeric_table(self):
        from resolved_scope import has_numeric_result_table
        mgr = self.manager([row("GCAM", "Baseline"), row("MUSE", "Policy")])
        answer = mgr.route_query("Which scenario has the lowest 2050 CO2 emissions for World, for one model only?")
        self.assertIn("Please choose one model", answer)
        self.assertFalse(has_numeric_result_table(answer))
        self.assertEqual(mgr.last_entities, {})
