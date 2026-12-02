import unittest
from electricity_comparison import parse_electricity_comparison
from agents import DataQueryAgent
import test_manager_fallback

QUERY = "For World, compare electricity generation from wind and solar in 2040 using the same units."
WIND = "Secondary Energy|Electricity|Wind"
SOLAR = "Secondary Energy|Electricity|Solar"
PV = "Secondary Energy|Electricity|Solar|PV"

class Sprint2BTests(unittest.TestCase):
    def manager(self, records):
        mgr = test_manager_fallback.ManagerFallbackTests()._build_manager({})
        mgr.shared_resources["ts"] = records
        mgr.entity_extractor.available_models = ["GCAM"]
        mgr.entity_extractor.available_variables = sorted({r["variable"] for r in records})
        mgr.entity_extractor.available_regions = ["World", "IND", "EU"]
        mgr.entity_extractor.available_years = [2040]
        mgr.entity_extractor.available_scenarios = ["Baseline"]
        mgr.agents = {"data_query": DataQueryAgent(mgr.shared_resources, streaming=False)}
        return mgr

    def row(self, variable, value, region="World", unit="EJ/yr"):
        return {"workspace_code": "world-headed", "variable": variable,
                "region": region, "scenario": "Baseline", "modelName": "GCAM",
                "unit": unit, "years": {"2040": value}}

    def test_parse_shared_generation(self):
        parsed = parse_electricity_comparison(QUERY)
        self.assertEqual(parsed.variables, (WIND, SOLAR))
        self.assertEqual((parsed.region, parsed.year, parsed.same_units), ("World", 2040, True))

    def test_parse_reverse_capacity(self):
        parsed = parse_electricity_comparison("Compare electricity capacity from solar PV versus wind for EU in 2040.")
        self.assertEqual(parsed.variables, ("Capacity|Electricity|Solar|PV", "Capacity|Electricity|Wind"))

    def test_unhandled_constraints_not_swallowed(self):
        for query in (QUERY.replace("2040", "2040 and 2050"), QUERY.replace("using the same units", "under Baseline"), "Compare electricity generation from wind and solar in 2040", "Compare solar capacity for India and China in 2040", "For EU and China, compare electricity generation from wind and solar in 2040."):
            self.assertIsNone(parse_electricity_comparison(query), query)

    def test_real_data_handler_uses_both_variables_only_world(self):
        mgr = self.manager([self.row(WIND, 12), self.row(SOLAR, 22), self.row(WIND, 999, "IND")])
        answer = mgr.route_query(QUERY)
        self.assertIn(WIND, answer)
        self.assertIn(SOLAR, answer)
        self.assertNotIn("999", answer)
        self.assertEqual(set(mgr.last_entities.get("variables", [])), {WIND, SOLAR})
        self.assertEqual(mgr.last_entities.get("regions") or [mgr.last_entities.get("region")], ["World"])
        self.assertEqual(mgr.last_entities.get("comparison"), "variable")

    def test_pv_is_not_substituted_by_total_solar(self):
        mgr = self.manager([self.row(WIND, 12), self.row(SOLAR, 22)])
        answer = mgr.route_query(QUERY.replace("and solar", "and solar PV"))
        self.assertIn(PV, answer)
        self.assertIn("No data found", answer)
        self.assertNotIn("| Model |", answer)

    def test_unknown_region_does_not_substitute(self):
        mgr = self.manager([self.row(WIND, 12), self.row(SOLAR, 22)])
        answer = mgr.route_query(QUERY.replace("World", "Atlantis"))
        self.assertIn("Atlantis", answer)
        self.assertIn("couldn't find", answer)
        self.assertNotIn("| Model |", answer)

    def test_same_units_mismatch_rejected(self):
        mgr = self.manager([self.row(WIND, 12), self.row(SOLAR, 22, unit="TWh/yr")])
        answer = mgr.route_query(QUERY)
        self.assertIn("same unit", answer)
        self.assertNotIn("| Model |", answer)

    def test_pv_exact_data(self):
        mgr = self.manager([self.row(WIND, 12), self.row(SOLAR, 999), self.row(PV, 22)])
        answer = mgr.route_query(QUERY.replace("and solar", "and solar PV"))
        self.assertIn(PV, answer)
        self.assertNotIn("999", answer)
        self.assertEqual(set(mgr.last_entities.get("variables", [])), {WIND, PV})
