import unittest
from unittest.mock import patch
import test_manager_fallback
from query_plan import build_query_plan
from test_scientific_intent import SCOPE


class ScientificIntentRoutingTests(unittest.TestCase):
    def test_planner_prioritizes_scientific(self):
        plan=build_query_plan(SCOPE+"What is the percentage change from 2020 to 2050?")
        self.assertEqual(plan.intent,"scientific")
        self.assertEqual(plan.availability_targets,())
        self.assertEqual(plan.scientific.operation,"percentage_change")
        self.assertEqual((plan.start_year,plan.end_year),(2020,2050))

    def test_manager_bypasses_agents_and_splitter(self):
        mgr=test_manager_fallback.ManagerFallbackTests()._build_manager({})
        mgr.last_entities={"variable":"prior"}
        mgr.agents={}
        with patch.object(mgr,"_split_multi_intent",side_effect=AssertionError("splitter called")), patch.object(mgr.entity_extractor,"extract",side_effect=AssertionError("extract called")):
            response=mgr.route_query(SCOPE+"Does the value increase, decrease or stay unchanged between 2020 and 2050?")
        self.assertIn("No calculation was performed",response)
        self.assertEqual(mgr.last_route_decision["agent"],"scientific_pending")
        self.assertEqual(mgr.last_entities,{"variable":"prior"})
        self.assertEqual(mgr.response_entities(),{})
        self.assertEqual(mgr.last_links,[])


if __name__ == "__main__":
    unittest.main()
