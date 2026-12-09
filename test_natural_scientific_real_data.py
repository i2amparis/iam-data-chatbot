"""Production questions of 2026-12-09 against the real results cache.

Asks the exact questions through the /query manager (LLM disabled) and checks
each answer against values recomputed from the raw records. A check against
the local cache, not an upstream verification. Skipped without a cache or with
IAM_SKIP_REAL_DATA_TESTS=1; run by quality_gate.py --real-data.
"""
import os
import tempfile
import unittest
from pathlib import Path

import model_aliases
from test_natural_scientific_queries import CO2, Q1, Q2, Q3, Q4, Q4_DATA_VARIANT, Q4_EXPECTED, ManagerRegressions


def _raw_series(records, ws, model, scenario, variable, region, unit):
    return [r for r in records if (r.get('workspace_code'), r.get('modelName'), r.get('scenario'),
                                   r.get('variable'), r.get('region'), r.get('unit'))
            == (ws, model, scenario, variable, region, unit)]


class RealCacheManager(unittest.TestCase):
    """Real results cache and an LLM-disabled /query manager (shared setup)."""

    @classmethod
    def setUpClass(cls):
        from test_golden_real_data import _largest, _results_cache_file
        if not _results_cache_file() or not _largest('cache/models*.json'):
            raise unittest.SkipTest('real data cache not available')
        import copy
        import pandas as pd
        from runtime_context import build_runtime_context
        cls._saved = (dict(model_aliases._CATALOGUE_FAMILY_DISPLAY), set(model_aliases._CATALOGUE_NUMERIC_NAMES))
        models = pd.read_json(_largest('cache/models*.json')).to_dict('records')
        ts = pd.read_json(_results_cache_file()).to_dict('records')
        cls.raw = copy.deepcopy([{k: r.get(k) for k in ('workspace_code', 'modelName', 'modelId', 'resultId',
                                                        'scenario', 'variable', 'region', 'unit', 'years')}
                                 for r in ts])
        cls._tmp = tempfile.TemporaryDirectory()
        cls.resources = build_runtime_context(
            models=models, ts=ts, vector_store=None, env={'OPENAI_API_KEY': 'test'},
            metadata_cache_file=str(Path(cls._tmp.name) / 'metadata.pkl'),
        )

    @classmethod
    def tearDownClass(cls):
        cls._tmp.cleanup()
        model_aliases._CATALOGUE_FAMILY_DISPLAY.clear()
        model_aliases._CATALOGUE_FAMILY_DISPLAY.update(cls._saved[0])
        model_aliases._CATALOGUE_NUMERIC_NAMES.clear()
        model_aliases._CATALOGUE_NUMERIC_NAMES.update(cls._saved[1])

    ask = ManagerRegressions.ask

    def one(self, *scope):
        (series,) = _raw_series(self.raw, *scope)
        return series


@unittest.skipIf(os.getenv('IAM_SKIP_REAL_DATA_TESTS', '').strip() == '1', 'real data disabled')
class RealCacheProductionQuestions(RealCacheManager):
    """The exact production questions against the real cache, checked against raw records."""

    def test_q4_matches_the_raw_series(self):
        series = self.one('world-headed', 'gcam', 'Baseline', CO2, 'World', 'Mt CO2/yr')
        expected = series['years']['2050'] - series['years']['2030']
        self.assertEqual(expected, Q4_EXPECTED)
        self.assertEqual(str(series['modelId']), '42088')
        manager, (answer,) = self.ask(Q4)
        scientific = manager.last_route_decision['scientific']
        self.assertEqual(scientific['result']['value'], expected)
        self.assertEqual(scientific['resolved_source_identity']['resultId'], str(series['resultId']))

    def test_q2_matches_the_raw_series(self):
        series = self.one('net-zero', 'GCAM', 'Baseline', CO2, 'World', 'Mt CO2/yr')
        manager, (answer,) = self.ask(Q2)
        scientific = manager.last_route_decision['scientific']
        self.assertEqual(scientific['result']['value'], series['years']['2050'])
        self.assertEqual(scientific['resolved_source_identity']['modelId'], str(series['modelId']))

    def test_q1_asks_for_the_region(self):
        regions = {r['region'] for r in self.raw if (r['workspace_code'], r['modelName'], r['variable']) ==
                   ('net-zero', 'GCAM', CO2) and r['scenario'] in ('Baseline', 'CP_EI')}
        self.assertGreater(len(regions), 1)  # so World cannot be assumed
        _, (answer,) = self.ask(Q1)
        self.assertIn('not a supported scientific operation', answer)
        self.assertIn('no default region is assumed', answer)

    def test_q3_unchanged(self):
        scenarios = {r['scenario'] for r in self.raw if (r['workspace_code'], r['modelName'], r['variable'],
                                                         r['region']) == ('net-zero', 'GCAM', CO2, 'World')}
        _, (answer,) = self.ask(Q3)
        self.assertIn(f"Scenarios ({len(scenarios)}):** " + ', '.join(sorted(scenarios)), answer)

    def test_data_variant_excludes_pr_baseline(self):
        self.assertTrue(_raw_series(self.raw, 'world-headed', 'gcam', 'PR_Baseline', CO2, 'World', 'Mt CO2/yr'))
        _, (answer,) = self.ask(Q4_DATA_VARIANT)
        self.assertNotIn('PR_Baseline', answer)
        self.assertIn('45,595', answer)


if __name__ == '__main__':
    unittest.main()
